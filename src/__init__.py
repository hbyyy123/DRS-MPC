"""EE C220B / MEC 231A — Predictive Rear-Wing DRS Control (Team Nine)."""

from .track import BODY, DEFAULT_WIDTH, WEATHER, TrackModel, build_track
from .vehicle_model import (
    CD0,
    CD_HIGH,
    CL0,
    CL_ALPHA,
    DRIVE,
    HIGH,
    KB,
    LOW,
    POWER,
    RATE,
    VMAX,
    audit,
    build_casadi_model,
    ceiling,
    drag_coefficient,
)
from .controllers import OPTIONS, calibrate_drs, simulate
from .race_planner import clearance, race, run_head_to_head, sample
from .visualization import build_replay_html, plot_turn12_telemetry

__all__ = [
    "BODY",
    "CD0",
    "CD_HIGH",
    "CL0",
    "CL_ALPHA",
    "DEFAULT_WIDTH",
    "DRIVE",
    "HIGH",
    "KB",
    "LOW",
    "OPTIONS",
    "POWER",
    "RATE",
    "VMAX",
    "WEATHER",
    "TrackModel",
    "audit",
    "build_casadi_model",
    "build_replay_html",
    "build_track",
    "calibrate_drs",
    "ceiling",
    "clearance",
    "drag_coefficient",
    "plot_turn12_telemetry",
    "race",
    "run_head_to_head",
    "sample",
    "simulate",
]
