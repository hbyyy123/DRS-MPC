"""Baseline two-state heuristic DRS and finite-set receding-horizon MPC controllers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.ndimage import maximum_filter1d

from .track import WEATHER, TrackModel
from .vehicle_model import CL0, GRAVITY, HIGH, LOW, MASS, Q_AERO, control

ANGLE_GRID = np.arange(0.0, 35.5, 0.5)  # 71 target angles in degrees (0..35, 0.5 deg step)
HEIGHTS = ANGLE_GRID / 35.0
SHIFTS = (-2, -1, 0, 1, 2)

OPTIONS = {
    "DRS": [],
    "Timing": [(j, h) for j in SHIFTS for h in (0.0, 1.0)],
    "Angle": [(0, h) for h in HEIGHTS[1:]],
    "MPC": [(j, h) for j in SHIFTS for h in HEIGHTS],
}


def simulate(
    track: TrackModel,
    path: SimpleNamespace,
    sky: str,
    mode: str,
    tune: tuple[int, float],
    initial: tuple[float, float] = (0.0, LOW),
    step: int = 3,
    cut: int = 0,
    polar: bool = True,
) -> SimpleNamespace | None:
    """Simulate one lap (or continuation from cut) under a given weather preset and policy."""
    s, k, ds = path.s, path.k, path.ds
    friction, cross, gust = WEATHER[sky]
    wind2 = (cross + gust * np.sin(s / 48.0) * np.cos(s / 125.0)) ** 2
    grip = np.full_like(s, friction)
    if gust:
        grip *= 1.0 - 0.10 * np.exp(-((s / track.lap - 0.59) / 0.025) ** 2)

    base = (ds, k, wind2, grip)
    block = 12 // step
    empty = np.empty((0, 2))
    zero = np.zeros_like(ds)

    if mode in ("High", "Low"):
        target = zero + (HIGH if mode == "High" else LOW)
        initial = (initial[0], float(target[0]))
    else:
        _, ref, _, _, _ = control(*base, zero, block, 0.0, LOW, empty, polar)
        use = MASS * ref ** 2 * k / (grip * (MASS * GRAVITY + Q_AERO * CL0 * (ref ** 2 + wind2)))
        preview, threshold = tune
        span = round(preview / step)
        peak = maximum_filter1d(use, span + 1, origin=-(span // 2), mode="nearest")
        target = HIGH * (peak[:-1] >= threshold)

    if cut:
        path = SimpleNamespace(**{key: val[cut:] for key, val in vars(path).items()})
        wind2, grip, target = wind2[cut:], grip[cut:], target[cut:]
        base = (path.ds, path.k, wind2, grip)

    choices = np.array(OPTIONS.get(mode, []), float).reshape(-1, 2)
    cost, v, t, wing, cmd = control(*base, target, block, *initial, choices, polar)
    if not np.isfinite(cost):
        return None
    return SimpleNamespace(**vars(path), v=v, t=t, wing=wing, cmd=cmd, wind2=wind2, grip=grip)


def calibrate_drs(track: TrackModel, qpath: SimpleNamespace, polar: bool = True) -> tuple[int, float]:
    """Grid-search dry qualifying preview distance and grip threshold for the DRS baseline."""
    grid_search = [
        (lead, level)
        for lead in range(24, 361, 12)
        for level in (0.03, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.45, 0.65, 0.85, 0.95)
    ]
    return min(
        grid_search,
        key=lambda x: simulate(track, qpath, "Dry", "DRS", x, (45.0, LOW), 3, polar=polar).t[-1],
    )
