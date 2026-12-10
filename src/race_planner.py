"""Head-to-head standing-start racing with pre-acceptance swept OBB collision checking."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import shapely as shp

from .controllers import simulate
from .track import BODY, WEATHER, TrackModel, boxes
from .vehicle_model import LOW, audit

LANE = 1.85  # symmetric standing-start lateral grid offset, m


def sample(r: SimpleNamespace, clock: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate vehicle pose and station at synchronized timestamps assuming constant segment accel."""
    i = np.clip(np.searchsorted(r.t, clock) - 1, 0, len(r.ds) - 1)
    f = np.clip((clock - r.t[i]) / (r.t[i + 1] - r.t[i]), 0.0, 1.0)
    h = f * (2.0 * r.v[i] + f * (r.v[i + 1] - r.v[i])) / (r.v[i] + r.v[i + 1])

    def mix(arr: np.ndarray) -> np.ndarray:
        return arr[i] + h * (arr[i + 1] - arr[i])

    return np.c_[mix(r.xy[:, 0]), mix(r.xy[:, 1])], mix(r.yaw), mix(r.s)


def clearance(pair: list[SimpleNamespace], dt: float = 0.02) -> float:
    """Minimum Separating Axis Theorem (SAT) oriented-rectangle clearance across synchronized time."""
    t_end = min(r.t[-1] for r in pair)
    clock = np.linspace(0.0, t_end, int(t_end / dt) + 2)
    (p, a, _), (q, b, _) = [sample(r, clock) for r in pair]
    diff = q - p
    along, across = abs(np.cos(a - b)), abs(np.sin(a - b))
    length, width = np.array(BODY) / 2.0
    gap = np.full(len(clock), -np.inf)
    for angle in (a, b):
        x = abs(diff[:, 0] * np.cos(angle) + diff[:, 1] * np.sin(angle))
        y = abs(diff[:, 1] * np.cos(angle) - diff[:, 0] * np.sin(angle))
        gap = np.maximum(
            gap,
            np.maximum(x - length * (1.0 + along) - width * across, y - width * (1.0 + along) - length * across),
        )
    return float(gap.min())


def candidate(
    track: TrackModel,
    qpath: SimpleNamespace,
    old: SimpleNamespace | None,
    side: int,
    goal: int,
    clock: float,
    sky: str,
    mode: str,
    tune: tuple[int, float],
) -> SimpleNamespace | None:
    """Generate a smooth quintic lane-change continuation and verify track containment."""
    s_grid = qpath.s
    cut = 0 if old is None else 4 * int(np.ceil(np.searchsorted(old.t, clock) / 4))
    if cut >= len(s_grid) - 8:
        return old
    prior = np.full_like(s_grid, side * LANE) if old is None else old.d
    u = np.clip((s_grid - s_grid[cut] - 15.0) / 125.0, 0.0, 1.0)
    destination = goal * LANE + (0.43 if goal else 0.95) * qpath.d
    path = track.route(s_grid, prior + (destination - prior) * u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u))
    path.yaw[0] = np.arctan2(*track.center(0, 1)[::-1])
    initial = (0.0, LOW) if old is None else (float(old.v[cut]), float(old.wing[cut]))
    r = simulate(track, path, sky, mode, tune, initial, cut=cut)
    if r is None or not track.inside(r):
        return None
    if old is not None:
        r.t += old.t[cut]
        for name, value in vars(r).items():
            setattr(r, name, np.concatenate([getattr(old, name)[:cut], value]))
    return r


def race(
    track: TrackModel,
    qpath: SimpleNamespace,
    sky: str,
    start: int,
    tune: tuple[int, float],
    drivers: tuple[str, str] = ("DRS", "MPC"),
) -> tuple[list[SimpleNamespace], list]:
    """Simulate a two-car standing-start race with 12 s opponent-aware replanning."""
    pair: list[SimpleNamespace | None] = [None, None]
    log = []
    clock = 0.0
    while pair[0] is None or clock < min(r.t[-1] for r in pair) - 2.0:
        menus = []
        for old, side, mode in zip(pair, (start, -start), drivers):
            menu = [] if old is None else [("hold", old)]
            for goal, label in [(0, "line"), (1, "left"), (-1, "right")]:
                r = candidate(track, qpath, old, side, goal, clock, sky, mode, tune)
                if r is not None:
                    menu.append((label, r))
            menus.append(menu)
        pairs = [(a, b) for a in menus[0] for b in menus[1]]

        def score(item):
            r = item[1]
            return float(np.interp(clock + 12.0, r.t, r.s) - 2.0 * r.t[-1])

        pairs.sort(key=lambda p: -sum(map(score, p)))
        for rank, items in enumerate(pairs):
            proposal = [item[1] for item in items]
            gap = clearance(proposal)
            if gap >= 0.45 and clearance(proposal, 0.005) >= 0.45:
                log.append(
                    (clock, rank, [x[0] for x in pairs[0]], [x[0] for x in items], gap, [r.ds.sum() for r in proposal])
                )
                pair = proposal
                break
        else:
            raise RuntimeError(f"{sky}, {clock:.0f} s: no safe joint path")
        clock += 12.0

    for r in pair:
        audit(r, track.lap)
        assert r.v[0] == r.t[0] == 0 and track.inside(r)

    a, b = pair
    tangent = np.array([np.cos(a.yaw[0]), np.sin(a.yaw[0])])
    assert a.yaw[0] == b.yaw[0] and abs((a.xy[0] - b.xy[0]) @ tangent) < 1e-6
    assert np.isclose(np.linalg.norm(a.xy[0] - b.xy[0]), 2.0 * LANE)
    assert clearance(pair, 0.005) >= 0.45

    clock_check = np.arange(0.0, min(a.t[-1], b.t[-1]), 0.01)
    polys = [boxes(*sample(r, clock_check)[:2]) for r in pair]
    assert np.min(shp.distance(*polys)) >= 0.40
    return pair, log


def run_head_to_head(
    track: TrackModel,
    qpath: SimpleNamespace,
    tune: tuple[int, float],
    drivers: tuple[str, str] = ("DRS", "MPC"),
) -> dict[tuple[str, int], tuple[list[SimpleNamespace], list]]:
    """Run deliberate conflict test + all 8 standing-start races (4 weather x 2 grid swaps)."""
    conflict = [
        candidate(track, qpath, None, side, 0, 0.0, "Dry", mode, tune)
        for side, mode in zip((1, -1), drivers)
    ]
    assert clearance(conflict) < 0  # deliberately request the same occupied line
    races = {(sky, side): race(track, qpath, sky, side, tune, drivers) for sky in WEATHER for side in (1, -1)}
    if not track.is_custom_csv:
        assert races["Dry", 1][1][0][1] > 0
    return races
