"""Track geometry, minimum-curvature racing line QP, and swept footprint checks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import shapely as shp
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.sparse import diags

DEFAULT_WIDTH = 12.0  # assumed full road width (m) when width_m is absent
BODY = (5.4, 2.0)     # vehicle footprint: length, width (m)

# Weather presets: (tire-road friction mu, steady crosswind m/s, gust amplitude m/s)
WEATHER = {
    "Dry": (1.50, 0.0, 0.0),
    "Wet": (1.03, 0.0, 0.0),
    "Dry wind": (1.50, 12.0, 0.0),
    "Wet gusts": (1.03, 8.0, 10.0),
}


def lengths(xy: np.ndarray) -> np.ndarray:
    """Euclidean segment lengths between consecutive 2D points."""
    return np.linalg.norm(np.diff(xy, axis=0), axis=1)


def unit(v: np.ndarray) -> np.ndarray:
    """Row-wise unit vectors."""
    return v / np.linalg.norm(v, axis=1)[:, None]


def boxes(xy: np.ndarray, yaw: np.ndarray, pad: float = 0.0) -> np.ndarray:
    """Build Shapely oriented rectangles for each vehicle pose."""
    along = np.c_[np.cos(yaw), np.sin(yaw)]
    left = np.c_[-along[:, 1], along[:, 0]]
    a, b = along * (BODY[0] / 2 + pad), left * (BODY[1] / 2 + pad)
    return shp.polygons(np.stack([xy + a + b, xy + a - b, xy - a - b, xy - a + b], axis=1))


@dataclass
class TrackModel:
    """Closed-circuit spline, track boundaries, and minimum-curvature racing line."""

    center: CubicSpline
    line: CubicSpline
    lap: float
    edges: list[np.ndarray]
    road: shp.Geometry
    is_custom_csv: bool

    def frame(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return centerline coordinates and unit left-hand normals at station(s) s."""
        tangent = unit(self.center(s, 1))
        return self.center(s), np.c_[-tangent[:, 1], tangent[:, 0]]

    def mesh(self, step: int) -> np.ndarray:
        """Uniform spatial mesh aligned to 12 m decision blocks."""
        return np.linspace(0.0, self.lap, round(self.lap / 12) * (12 // step) + 1)

    def route(self, s: np.ndarray, offset: np.ndarray) -> SimpleNamespace:
        """Sample a path offset laterally from the centerline and compute curvature."""
        base, left = self.frame(s)
        path = base + left * offset[:, None]
        tangent = unit(np.gradient(path, axis=0))
        heading = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        ds = lengths(path)
        k = np.abs(np.gradient(heading, np.r_[0.0, ds.cumsum()]))
        return SimpleNamespace(s=s, xy=path, yaw=heading, ds=ds, k=k, d=offset)

    def qualifying_path(self, step: int = 3) -> SimpleNamespace:
        """Minimum-curvature racing line sampled at spatial step (m)."""
        s = self.mesh(step)
        return self.route(s, self.line(s))

    def inside(self, r: SimpleNamespace, max_steer_deg: float = 30.0, wheelbase: float = 2.8) -> bool:
        """Verify swept 0.12 m-padded vehicle hulls remain inside the road polygon."""
        bodies = boxes(r.xy, r.yaw, 0.12)
        if max(abs(np.diff(r.yaw))) > 0.5 or max(np.arctan(wheelbase * r.k)) > np.deg2rad(max_steer_deg):
            return False
        coords = shp.get_coordinates(bodies).reshape(-1, 5, 2)
        sweeps = shp.convex_hull(shp.multipoints(np.concatenate([coords[:-1, :4], coords[1:, :4]], axis=1)))
        return bool(np.all(shp.contains(self.road, sweeps)))


def build_track(
    geojson_path: str | Path | None = None,
    csv_path: str | Path | None = None,
    width: float = DEFAULT_WIDTH,
) -> TrackModel:
    """Load COTA GeoJSON or custom closed-loop CSV and solve minimum-curvature line."""
    is_custom = csv_path is not None
    if is_custom:
        csv = pd.read_csv(csv_path)
        points = csv[["x_m", "y_m"]].to_numpy(float)
        widths = np.asarray(csv.get("width_m", np.full(len(points), width)), float)
    else:
        if geojson_path is None:
            geojson_path = Path(__file__).resolve().parent.parent / "data" / "cota_us_2012.geojson"
        coords = json.loads(Path(geojson_path).read_text(encoding="utf-8"))["features"][0]["geometry"]["coordinates"]
        ll = np.array(coords, dtype=float)
        points = np.deg2rad(ll - ll[0]) * 6371000.0 * [np.cos(np.deg2rad(ll[:, 1].mean())), 1.0]
        widths = np.full(len(points), width)

    if (
        len(points) < 5
        or not np.allclose(points[0], points[-1], rtol=0.0, atol=0.001)
        or min(lengths(points)) <= 0
        or min(widths) < 8
        or widths[0] != widths[-1]
    ):
        raise ValueError("Use a closed loop with distinct adjacent points and full width >= 8 m.")

    points[-1] = points[0]
    if not is_custom:
        assert np.sum(points[:-1, 0] * np.diff(points[:, 1])) > 0

    arc = np.r_[0.0, lengths(points).cumsum()]
    spline = CubicSpline(arc, points, bc_type="periodic")
    grid = np.linspace(0.0, arc[-1], round(arc[-1]), endpoint=False)
    smooth = gaussian_filter1d(spline(grid), 9, axis=0, mode="wrap")
    smooth = np.vstack([smooth, smooth[0]])
    station = np.r_[0.0, lengths(smooth).cumsum()]
    if not is_custom:
        scale = 5513.0 / station[-1]  # calibrate to F1 official COTA lap length
        smooth *= scale
        station *= scale

    center = CubicSpline(station, smooth, bc_type="periodic")
    half = np.interp(np.r_[grid, arc[-1]], arc, widths) / 2.0

    def frame_local(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tangent = unit(center(s, 1))
        return center(s), np.c_[-tangent[:, 1], tangent[:, 0]]

    lap = float(station[-1])
    knots = np.linspace(0.0, lap, round(lap / 6), endpoint=False)
    xy, normal = frame_local(knots)
    n = len(knots)
    d2 = diags([1, 1, -2, 1, 1], [1 - n, -1, 0, 1, n - 1], shape=(n, n), dtype=float).tocsr()
    room = np.interp(knots, station, half) - BODY[1] / 2.0 - 0.95
    bend = np.sum(normal * (d2 @ xy), axis=1)
    jac = d2 + diags((bend / (lap / n)) ** 2)

    def bending(d: np.ndarray) -> tuple[float, np.ndarray]:
        residual = bend + jac @ d
        return float(residual @ residual + 0.0001 * (d @ d)), 2.0 * (jac @ residual + 0.0001 * d)

    fit = minimize(
        bending,
        np.zeros(n),
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(-room, room)),
        options={"maxiter": 3000, "ftol": 1e-9},
    )
    assert fit.success, fit.message

    line = CubicSpline(np.r_[knots, lap], np.r_[fit.x, fit.x[0]], bc_type="periodic")
    road_xy, road_n = frame_local(station)
    edges = [road_xy + sign * half[:, None] * road_n for sign in (1, -1)]
    outer, inner = sorted([shp.Polygon(e) for e in edges], key=lambda p: p.area, reverse=True)
    road = outer.difference(inner)
    assert road.is_valid and outer.contains(inner), "Check road width and centerline."
    shp.prepare(road)

    return TrackModel(
        center=center,
        line=line,
        lap=lap,
        edges=edges,
        road=road,
        is_custom_csv=is_custom,
    )
