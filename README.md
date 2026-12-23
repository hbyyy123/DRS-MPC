<div align="center">

<h1>Predictive Rear-Wing DRS Control via Model Predictive Control (DRS-MPC)</h1>

<p><sub>UC Berkeley · EE C220B / MEC 231A · Team Nine<br>Sofia Goulart · Alex Ye · Boyong (Edison) Huang</sub></p>

<p>
  <a href="https://raw.githubusercontent.com/hbyyy123/DRS-MPC/main/docs/ME231A_Final_Project.pdf">
    <img src="https://img.shields.io/badge/Report-PDF-003262?style=flat-square&logo=googledocs&logoColor=white&labelColor=374151" height="24" alt="Download Final Project Report (PDF)">
  </a>
  &nbsp;
  <a href="https://hbyyy123.github.io/DRS-MPC/outputs/replay.html">
    <img src="https://img.shields.io/badge/Replay-HTML5-0F766E?style=flat-square&logo=html5&logoColor=white&labelColor=374151" height="24" alt="Interactive HTML5 Replay">
  </a>
  &nbsp;
  <a href="https://github.com/hbyyy123/DRS-MPC/blob/main/notebooks/DRS_MPC_COTA.ipynb">
    <img src="https://img.shields.io/badge/Notebook-Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white&labelColor=374151" height="24" alt="Jupyter Notebook">
  </a>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" height="20" alt="Python"></a>
  <a href="https://web.casadi.org/"><img src="https://img.shields.io/badge/CasADi-0068B5?style=flat-square" height="20" alt="CasADi"></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" height="20" alt="NumPy"></a>
  <a href="https://scipy.org/"><img src="https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white" height="20" alt="SciPy"></a>
  <a href="https://numba.pydata.org/"><img src="https://img.shields.io/badge/Numba-00A3E0?style=flat-square&logo=numba&logoColor=white" height="20" alt="Numba"></a>
  <a href="https://shapely.readthedocs.io/"><img src="https://img.shields.io/badge/Shapely-5C3EE8?style=flat-square" height="20" alt="Shapely"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-15803D?style=flat-square&logo=opensourceinitiative&logoColor=white&labelColor=374151" height="20" alt="MIT License"></a>
</p>

<table width="100%">
  <thead>
    <tr>
      <th width="25%" align="center">
        <img src="https://api.iconify.design/lucide/flag.svg?color=%23B91C1C" width="16" height="16" align="absmiddle" alt="">&nbsp; Circuit
      </th>
      <th width="25%" align="center">
        <img src="https://api.iconify.design/lucide/sliders-horizontal.svg?color=%230068B5" width="16" height="16" align="absmiddle" alt="">&nbsp; Controller
      </th>
      <th width="25%" align="center">
        <img src="https://api.iconify.design/lucide/gauge.svg?color=%230F766E" width="16" height="16" align="absmiddle" alt="">&nbsp; Dry Gain
      </th>
      <th width="25%" align="center">
        <img src="https://api.iconify.design/lucide/shield-check.svg?color=%2315803D" width="16" height="16" align="absmiddle" alt="">&nbsp; Safety Check
      </th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="https://circuitoftheamericas.com/">COTA · 5.513 km</a></td>
      <td align="center">71-Target MPC (360 m)</td>
      <td align="center">+461.04 ms vs. DRS</td>
      <td align="center">SAT + Shapely (≥ 0.45 m)</td>
    </tr>
  </tbody>
</table>

</div>

This repository implements and benchmarks **receding-horizon Model Predictive Control (MPC)** for an active rear-wing Drag Reduction System (DRS) on the **5.513 km Circuit of the Americas (COTA)** layout (and arbitrary user-supplied closed-loop CSV tracks). Both a **single-line qualifying benchmark** (Ghost Race) and an **opponent-aware standing-start head-to-head race** with pre-acceptance swept collision checking are included, together with a standalone interactive HTML5 replay (`outputs/replay.html`).

![COTA Circuit Overview (Ghost Race at Start)](docs/figures/cota_overview.png)

<p align="center">
  <a href="#-key-highlights">Highlights</a> ·
  <a href="#-interactive-replay--visual-results">Visual Results</a> ·
  <a href="#-benchmark-summary">Benchmarks</a> ·
  <a href="#-repository-structure">Structure</a> ·
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-references--attributions">References</a>
</p>

---

## <img src="https://api.iconify.design/lucide/sparkles.svg?color=%23003262" width="20" height="20" align="absmiddle" alt=""> Key Highlights

| Module | Key Method &amp; Specs |
| :--- | :--- |
| **Unified Vehicle &amp; Aero Physics**<br>`src/vehicle_model.py` | Unifies the team's CasADi continuous-time, forward-Euler discretized, Jacobian-linearized, and piecewise traction-limited models with the spatial lap-time optimizer under a single track-car spec (`m = 800 kg`, `A_ref = 1.5 m^2`, `CL in [1.80, 3.14]`, quadratic induced-drag polar `CD in [0.65, 1.15]`, `P_avail = 680 kW`, `F_drive_max = 16.0 kN`, tire-limited braking `K_b = 28.0 kN`, and `70 deg/s` flap rate). Enforces a shared tire friction circle coupling lateral cornering demand ($mV^2\kappa$) with longitudinal drive and braking forces, counting rolling resistance and traction limits exactly once. |
| **Baseline vs. 71-Target MPC**<br>`src/controllers.py` | Compares a dry-calibrated two-state heuristic DRS baseline (`132 m` map preview, `25%` lateral-grip trigger) against a **71-target receding-horizon MPC** (`0°` to `35°` in `0.5°` steps, optimizing predicted travel time over a `360 m` lookahead horizon and committing only the next `12 m` block before replanning). Decouples **predictive switching timing** (`Binary Timing MPC`) from **intermediate-angle drag modulation** (`71-target MPC`), plus sensitivity checks on a finer `1 m` spatial mesh and the original linear-drag law. |
| **Head-to-Head Race Planner**<br>`src/race_planner.py` | Both cars launch side-by-side from rest ($t = 0$, $V_0 = 0$, lateral grid offsets $\pm 1.85\text{ m}$, identical heading $\psi_0$). Every `12 s`, a shared planner scores smooth quintic lane-change continuations (`hold`, `line`, `left`, `right`) and rejects track-boundary violations (`0.12 m`-padded swept convex hulls) and oriented-bounding-box conflicts (Separating Axis Theorem clearance $\ge 0.45\text{ m}$ at `20 ms` &amp; `5 ms`, cross-checked via Shapely polygon distance $\ge 0.40\text{ m}$ at `10 ms`) **before** committing either car. |

---

## <img src="https://api.iconify.design/lucide/activity.svg?color=%230F766E" width="20" height="20" align="absmiddle" alt=""> Interactive Replay & Visual Results

Open the [live interactive replay](https://hbyyy123.github.io/DRS-MPC/outputs/replay.html) directly in your browser (no setup required), or open [`outputs/replay.html`](outputs/replay.html) locally after cloning/regenerating via `scripts/run_all.py` to explore:

- **Ghost Race (Qualifying):** Synchronized same-line replay with magnified longitudinal gap ruler, live downforce/drag/grip-use telemetry, 7 clickable COTA sector splits, and cumulative gain curve.
- **Race (Standing Start):** Side-by-side standing start with grid-swap toggle (`DRS left` / `DRS right`), `Trackside` & `Full circuit` cameras, and `0.25x`–`5x` playback speed.

### Mid-Lap Telemetry & Section Splits (`t = 37.08 s`, `s = 1,847 m`)
![Ghost Replay Mid-Lap](docs/figures/ghost_replay.png)

### Turn 12 Heavy-Braking Approach Telemetry (Dry Qualifying)
![Turn 12 Telemetry](docs/figures/turn12_telemetry.png)

---

## <img src="https://api.iconify.design/lucide/bar-chart-3.svg?color=%230068B5" width="20" height="20" align="absmiddle" alt=""> Benchmark Summary

*All benchmarks run on the COTA 5,539.5 m minimum-curvature racing line.*

### 1. Single-Car Qualifying & Sensitivity Checks

| Condition | DRS (s) | MPC (s) | DRS − MPC (ms) | 1 m Check (ms) | Linear Aero (ms) | MPC Angles Used |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dry** | 108.920 | 108.459 | **+461.04** | +436.77 | +446.98 | 14 |
| **Wet** | 138.305 | 138.191 | **+113.91** | +116.13 | +114.66 | 11 |
| **Dry wind** | 107.028 | 106.518 | **+510.09** | +480.01 | +498.14 | 24 |
| **Wet gusts** | 136.691 | 136.562 | **+128.95** | +130.22 | +131.03 | 8 |

### 2. Timing vs. Intermediate-Angle Attribution

| Condition | Predictive Timing (`DRS − Binary MPC`) | Intermediate Angles (`Binary − 71`) | 1 m Check (`Binary − 71`) |
| :--- | :---: | :---: | :---: |
| **Dry** | +423.59 ms | **+37.45 ms** | **+36.92 ms** |
| **Wet** | +112.34 ms | +1.57 ms | +1.33 ms |
| **Dry wind** | +475.53 ms | +34.56 ms | +4.23 ms |
| **Wet gusts** | +126.44 ms | +2.51 ms | +2.89 ms |

- In **Wet / Wet gusts** ($\mu = 1.03$), tight-corner grip scarcity makes near-maximum downforce ($35^\circ$) optimal almost everywhere, so predictive switch timing provides nearly the entire gain (`+112` to `+126 ms`).
- In **Dry / Dry wind** ($\mu = 1.50$), fast sweeping corners sit right on the grip-vs-drag trade-off: at $s = 865\text{ m}$ in the Esses, fixed low wing (`210.0 km/h`) lacks grip and fixed high / two-state DRS (`288.2 km/h`) suffers steep $35^\circ$ induced drag, while 71-target MPC modulates to intermediate angles and reaches **`305.2 km/h`** (`+17.0 km/h`), adding **`+37.45 ms`** beyond binary timing.

### 3. Head-to-Head Standing-Start Races (Min Sampled Separation: `0.526 m`)

| Condition | DRS Grid | DRS (s) | MPC (s) | DRS − MPC (s) | Path Length DRS / MPC (m) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Dry** | Left | 116.643 | 116.063 | +0.580 | 5539.4 / 5542.3 |
| **Dry** | Right | 118.130 | 118.454 | -0.325 | 5546.0 / 5521.9 |
| **Wet** | Left | 151.333 | 147.150 | +4.183 | 5540.3 / 5540.1 |
| **Wet** | Right | 147.273 | 151.205 | -3.931 | 5540.1 / 5540.3 |
| **Dry wind** | Left | 116.224 | 113.861 | +2.363 | 5540.4 / 5542.3 |
| **Dry wind** | Right | 115.886 | 116.179 | -0.293 | 5546.0 / 5521.9 |
| **Wet gusts** | Left | 146.821 | 145.450 | +1.371 | 5542.3 / 5539.9 |
| **Wet gusts** | Right | 145.587 | 146.684 | -1.097 | 5539.9 / 5542.3 |

Swapping starting grid sides reverses individual race winners by `0.29–4.18 s` (confirming racing-line geometry dominates wheel-to-wheel results, while grid-swapped averages still favor MPC in all four weather presets). At the Dry start, 6 colliding candidate pairs (`['line', 'line']`) are rejected before accepting `['left', 'right']`.

---

## <img src="https://api.iconify.design/lucide/folder-tree.svg?color=%23B45309" width="20" height="20" align="absmiddle" alt=""> Repository Structure

```text
DRS-MPC/
├── data/
│   ├── cota_us_2012.geojson       # COTA centerline GeoJSON (MIT License)
│   └── LICENSE_cota.txt
├── docs/
│   ├── ME231A_Final_Project.pdf   # Final project report (PDF)
│   └── figures/                   # 300-DPI report figures & UI snapshots
├── notebooks/
│   └── DRS_MPC_COTA.ipynb         # Executed standalone Jupyter / Colab notebook
├── outputs/
│   ├── replay.html                # Interactive Ghost Race & Head-to-Head simulator
│   ├── qualifying_results.csv
│   ├── timing_ablation.csv
│   └── race_results.csv
├── scripts/
│   ├── run_all.py                 # Full CLI benchmark & artifact generator
│   └── build_notebook.py          # Rebuilds & executes notebooks/DRS_MPC_COTA.ipynb
├── src/
│   ├── track.py                   # Track loading, smoothing, min-curvature QP, swept bounds
│   ├── vehicle_model.py           # Unified CasADi plant + Numba spatial solver & physics audit
│   ├── controllers.py             # Dry-calibrated DRS baseline & receding-horizon MPC
│   ├── race_planner.py            # Standing-start multi-lane planner & SAT/Shapely collision checks
│   └── visualization.py           # 300-DPI Turn 12 telemetry & HTML5 Ghost Race generator
└── requirements.txt
```

---

## <img src="https://api.iconify.design/lucide/terminal.svg?color=%23374151" width="20" height="20" align="absmiddle" alt=""> Quick Start

```bash
pip install -r requirements.txt

# Run the full COTA benchmark (generates outputs/replay.html, CSV tables, and 300-DPI plot)
python scripts/run_all.py

# Or evaluate a custom closed-loop circuit CSV (columns: x_m, y_m, optional width_m)
python scripts/run_all.py --csv path/to/your_track.csv

# Rebuild & execute the Jupyter notebook
python scripts/build_notebook.py
```

---

## <img src="https://api.iconify.design/lucide/book-open.svg?color=%235C3EE8" width="20" height="20" align="absmiddle" alt=""> References & Attributions

1. **COTA GeoJSON Centerline:** Tomislav Bacinger, [`bacinger/f1-circuits`](https://github.com/bacinger/f1-circuits) (`us-2012.geojson`, MIT License), scaled to Formula 1's official [5.513 km COTA circuit length](https://www.formula1.com/en/latest/article/circuit-guide-everything-you-need-to-know-about-the-circuit-of-the-americas.3OjhBbugiQRmN4FnlpBtBc).
2. **Minimum-Curvature Racing Line QP:** A. Heilmeier et al., *"Minimum curvature trajectory planning and control for an autonomous race car,"* *Vehicle System Dynamics* (2020); [`TUMFTM/global_racetrajectory_optimization`](https://github.com/TUMFTM/global_racetrajectory_optimization).
3. **Aerodynamics & Vehicle Dynamics:** J. Katz, *Race Car Aerodynamics* (1995); W. F. Milliken & D. L. Milliken, *Race Car Vehicle Dynamics* (1995).
4. **Two-Pass Friction-Circle Speed Profile:** N. R. Kapania, *Trajectory Planning and Control for an Autonomous Race Vehicle*, Ph.D. thesis, Stanford Dynamic Design Lab (2016), [DDL Thesis](https://ddl.stanford.edu/publications/thesis/trajectory-planning-and-control-autonomous-race-vehicle).
5. **Continuous Swept Collision Checking:** TUM [CommonRoad Drivability Checker](https://commonroad.in.tum.de/docs/commonroad-drivability-checker/sphinx/api_collision.html) & opponent-occupancy context from [MDPI *Mathematics* 14(3):467](https://doi.org/10.3390/math14030467).

---

## <img src="https://api.iconify.design/lucide/scale.svg?color=%2315803D" width="20" height="20" align="absmiddle" alt=""> License

This project is released under the [MIT License](LICENSE). Copyright © 2026 Boyong Huang.
