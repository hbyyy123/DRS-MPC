"""Build and execute standalone notebooks/DRS_MPC_COTA.ipynb using the unified src package."""

from __future__ import annotations

import os
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "DRS_MPC_COTA.ipynb"

CELLS = [
    (
        "markdown",
        """# Predictive Rear-Wing DRS Control (EE C220B / MEC 231A — Team Nine)

Unified CasADi dynamic model, spatial minimum-curvature qualifying benchmark, and opponent-aware head-to-head racing simulator on COTA (5.513 km).
""",
    ),
    (
        "code",
        """import sys
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import HTML, display

ROOT = Path("..").resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import (
    HIGH, LOW, WEATHER, audit, build_casadi_model, build_replay_html,
    build_track, calibrate_drs, clearance, plot_turn12_telemetry,
    run_head_to_head, sample, simulate,
)
""",
    ),
    (
        "markdown",
        """### 1. Unified Vehicle Model (CasADi Continuous, Discrete, Linearized & Piecewise)
Matches Team Nine's planar `[X, Y, V, psi]` bicycle equations and `[p_t, p_b, delta_f, alpha]` inputs with the realistic track-car spec (`A_ref = 1.5 m^2`, `CL in [1.80, 3.14]`, quadratic drag polar `CD in [0.65, 1.15]`, `P_avail = 680 kW`, `K_b = 28 kN`, `70 deg/s` flap rate).
""",
    ),
    (
        "code",
        """plant = build_casadi_model(ts=0.01)
x_bar = np.array([0.0, 0.0, 30.0, 0.0])
u_bar = np.array([1.0, 0.0, 0.0, 0.1])

xdot = np.array(plant.f_pw_fun(x=x_bar, u=u_bar)["xdot"]).reshape(-1)
x_next = np.array(plant.fd_fun(x=x_bar, u=u_bar)["x_next"]).reshape(-1)
A_d = np.array(plant.A_fun(x=x_bar, u=u_bar)["A"])
B_d = np.array(plant.B_fun(x=x_bar, u=u_bar)["B"])
c_d = x_next - A_d @ x_bar - B_d @ u_bar

print("xdot(x_bar, u_bar) =", np.round(xdot, 5))
print("A_d =\\n", np.round(A_d, 6))
print("B_d =\\n", np.round(B_d, 6))
print("c_d =", np.round(c_d, 6))
""",
    ),
    (
        "markdown",
        """### 2. Track Setup (COTA 5.513 km) & Minimum-Curvature Racing Line
""",
    ),
    (
        "code",
        """track = build_track()
qpath = track.qualifying_path(3)
assert qpath.yaw[145] - qpath.yaw[70] > 2.0
assert track.inside(qpath) and track.inside(track.qualifying_path(1))
print(f"Nominal centerline: {track.lap:,.1f} m | Qualifying line: {qpath.ds.sum():,.1f} m")
""",
    ),
    (
        "markdown",
        """### 3. Qualifying Simulation, Timing-vs.-Angle Ablation & Head-to-Head Races
""",
    ),
    (
        "code",
        """tune = calibrate_drs(track, qpath)
drivers = ("DRS", "MPC")
qual = {sky: [simulate(track, qpath, sky, mode, tune, (45.0, LOW), 3) for mode in drivers] for sky in WEATHER}
fine_path = track.qualifying_path(1)
fine = {sky: [simulate(track, fine_path, sky, mode, tune, (45.0, LOW), 1) for mode in drivers] for sky in WEATHER}
linear = {sky: [simulate(track, qpath, sky, mode, tune, (45.0, LOW), 3, polar=False) for mode in drivers] for sky in WEATHER}
binary = {sky: simulate(track, qpath, sky, "Timing", tune, (45.0, LOW), 3) for sky in WEATHER}
binary_fine = {sky: simulate(track, fine_path, sky, "Timing", tune, (45.0, LOW), 1) for sky in WEATHER}
ablation = {mode: simulate(track, qpath, "Wet gusts", mode, tune, (45.0, LOW), 3) for mode in ("DRS", "Timing", "Angle", "MPC")}
fixed = [simulate(track, qpath, "Dry", mode, tune, (45.0, LOW), 3) for mode in ("Low", "High")]

for pair in [*qual.values(), *fine.values(), fixed, list(ablation.values())]:
    for r in pair:
        audit(r, track.lap)
for sky in WEATHER:
    for r in linear[sky]:
        audit(r, track.lap, polar=False)
    audit(binary[sky], track.lap)
    audit(binary_fine[sky], track.lap)

races = run_head_to_head(track, qpath, tune, drivers)
print(f"Dry-calibrated DRS: {tune[0]} m preview, {tune[1]:.0%} grip trigger.")
print(f"Minimum sampled clearance over all 8 races: {min(clearance(p, 0.005) for p, _ in races.values()):.3f} m.")
""",
    ),
    (
        "markdown",
        """### 4. Interactive Ghost Race & Head-to-Head Replay + Summary Tables
""",
    ),
    (
        "code",
        """display(HTML(build_replay_html(track, qpath, qual, races, standalone=False)))

def delta_ms(pair):
    return 1000.0 * (pair[0].t[-1] - pair[1].t[-1])

def show_table(rows):
    display(HTML(pd.DataFrame(rows).to_html(index=False, border=0, float_format="{:.3f}".format)))

show_table([
    {"Qualifying": sky, "DRS (s)": a.t[-1], "MPC (s)": b.t[-1],
     "DRS - MPC (ms)": round(delta_ms([a, b]), 2), "1 m check (ms)": round(delta_ms(fine[sky]), 2),
     "Linear aero (ms)": round(delta_ms(linear[sky]), 2), "MPC targets": len(np.unique(b.cmd))}
    for sky, (a, b) in qual.items()
])
show_table([
    {"Timing control": sky, "DRS - binary MPC (ms)": delta_ms([a, binary[sky]]),
     "Binary - 71 (ms)": delta_ms([binary[sky], b]),
     "Binary - 71 at 1 m (ms)": delta_ms([binary_fine[sky], fine[sky][1]])}
    for sky, (a, b) in qual.items()
])
show_table([
    {"Race": sky, "DRS grid": "Left" if side == 1 else "Right",
     "DRS (s)": a.t[-1], "MPC (s)": b.t[-1],
     "MPC lead at 12 s (m)": round(float(np.diff([sample(r, np.array([12.0]))[2][0] for r in (a, b)])[0]), 2),
     "DRS - MPC (s)": a.t[-1] - b.t[-1]}
    for (sky, side), ((a, b), _) in races.items()
])

plot_turn12_telemetry(track, qpath, qual, save_path=None, show=True)
""",
    ),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    for kind, src in CELLS:
        cell = getattr(nbf.v4, f"new_{kind}_cell")(src)
        nb.cells.append(cell)

    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}})
    client.execute()
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB_PATH)
    print(f"Executed and saved {NB_PATH} ({NB_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
