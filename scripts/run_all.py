"""Run the complete DRS-MPC COTA (or custom CSV) benchmark and export all artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import (
    HIGH,
    LOW,
    WEATHER,
    audit,
    build_casadi_model,
    build_replay_html,
    build_track,
    calibrate_drs,
    ceiling,
    clearance,
    plot_turn12_telemetry,
    run_head_to_head,
    sample,
    simulate,
)


def delta_ms(pair) -> float:
    return float(1000.0 * (pair[0].t[-1] - pair[1].t[-1]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EE C220B / MEC 231A DRS-MPC experiments.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional closed-loop track CSV (x_m, y_m[, width_m]).")
    args = parser.parse_args()

    # 1. Verify unified CasADi continuous / discrete / linearized plant
    plant = build_casadi_model()
    x_bar = np.array([0.0, 0.0, 30.0, 0.0])
    u_bar = np.array([1.0, 0.0, 0.0, 0.1])
    xdot = np.array(plant.f_pw_fun(x=x_bar, u=u_bar)["xdot"]).reshape(-1)
    a_d = np.array(plant.A_fun(x=x_bar, u=u_bar)["A"])
    b_d = np.array(plant.B_fun(x=x_bar, u=u_bar)["B"])
    print(f"Unified CasADi plant @ V=30 m/s: xdot={np.round(xdot, 4).tolist()}, dV_dot/dalpha={b_d[2, 3]:.6f}")

    # 2. Track geometry and minimum-curvature racing line
    track = build_track(csv_path=args.csv)
    qpath = track.qualifying_path(3)
    if not track.is_custom_csv:
        assert qpath.yaw[145] - qpath.yaw[70] > 2.0
    for path_check in (qpath, track.qualifying_path(1)):
        assert track.inside(path_check), "Qualifying body crosses a road edge."

    # 3. Qualifying simulations & ablations
    tune = calibrate_drs(track, qpath)
    drivers = ("DRS", "MPC")
    qual = {sky: [simulate(track, qpath, sky, mode, tune, (45.0, LOW), 3) for mode in drivers] for sky in WEATHER}
    fine_path = track.qualifying_path(1)
    fine = {sky: [simulate(track, fine_path, sky, mode, tune, (45.0, LOW), 1) for mode in drivers] for sky in WEATHER}
    linear = {sky: [simulate(track, qpath, sky, mode, tune, (45.0, LOW), 3, polar=False) for mode in drivers] for sky in WEATHER}
    binary = {sky: simulate(track, qpath, sky, "Timing", tune, (45.0, LOW), 3) for sky in WEATHER}
    binary_fine = {sky: simulate(track, fine_path, sky, "Timing", tune, (45.0, LOW), 1) for sky in WEATHER}
    ablation = {
        mode: simulate(track, qpath, "Wet gusts", mode, tune, (45.0, LOW), 3)
        for mode in ("DRS", "Timing", "Angle", "MPC")
    }
    fixed = [simulate(track, qpath, "Dry", mode, tune, (45.0, LOW), 3) for mode in ("Low", "High")]

    for pair in [*qual.values(), *fine.values(), fixed, list(ablation.values())]:
        for res in pair:
            audit(res, track.lap)
    for sky in WEATHER:
        for ref in linear[sky]:
            audit(ref, track.lap, polar=False)
        audit(binary[sky], track.lap)
        audit(binary_fine[sky], track.lap)
        assert np.array_equal(qual[sky][0].xy, qual[sky][1].xy)
        assert set(np.unique(binary[sky].cmd)) <= {LOW, HIGH}
    assert np.array_equal(ablation["Angle"].cmd > 0, ablation["DRS"].cmd > 0)

    # 4. Head-to-head standing-start races & collision checks
    races = run_head_to_head(track, qpath, tune, drivers)

    # 5. Export tables, replay HTML, and 300-DPI telemetry plot
    out_dir = ROOT / "outputs"
    fig_dir = ROOT / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    qual_df = pd.DataFrame(
        [
            {
                "Condition": sky,
                "DRS_s": round(a.t[-1], 3),
                "MPC_s": round(b.t[-1], 3),
                "DRS_minus_MPC_ms": round(delta_ms([a, b]), 2),
                "Fine_1m_ms": round(delta_ms(fine[sky]), 2),
                "Linear_aero_ms": round(delta_ms(linear[sky]), 2),
                "MPC_targets_used": int(len(np.unique(b.cmd))),
            }
            for sky, (a, b) in qual.items()
        ]
    )
    ablation_df = pd.DataFrame(
        [
            {
                "Condition": sky,
                "DRS_minus_Binary_ms": round(delta_ms([a, binary[sky]]), 2),
                "Binary_minus_71_ms": round(delta_ms([binary[sky], b]), 2),
                "Binary_minus_71_1m_ms": round(delta_ms([binary_fine[sky], fine[sky][1]]), 2),
            }
            for sky, (a, b) in qual.items()
        ]
    )
    race_df = pd.DataFrame(
        [
            {
                "Condition": sky,
                "DRS_grid": "Left" if side == 1 else "Right",
                "DRS_s": round(a.t[-1], 3),
                "MPC_s": round(b.t[-1], 3),
                "MPC_lead_12s_m": round(float(np.diff([sample(r, np.array([12.0]))[2][0] for r in (a, b)])[0]), 2),
                "DRS_minus_MPC_s": round(a.t[-1] - b.t[-1], 3),
                "DRS_path_m": round(float(sum(a.ds)), 1),
                "MPC_path_m": round(float(sum(b.ds)), 1),
            }
            for (sky, side), ((a, b), _) in races.items()
        ]
    )

    qual_df.to_csv(out_dir / "qualifying_results.csv", index=False)
    ablation_df.to_csv(out_dir / "timing_ablation.csv", index=False)
    race_df.to_csv(out_dir / "race_results.csv", index=False)

    replay_html = build_replay_html(track, qpath, qual, races, standalone=True)
    (out_dir / "replay.html").write_text(replay_html, encoding="utf-8")
    plot_turn12_telemetry(track, qpath, qual, save_path=fig_dir / "turn12_telemetry.png", show=False)

    # Print clean summary
    print(f"\nCalibration: {tune[0]} m preview, {tune[1]:.0%} grip trigger | Qualifying path: {qpath.ds.sum():,.1f} m")
    print("\n--- Qualifying Results ---")
    print(qual_df.to_string(index=False))
    print("\n--- Timing vs Intermediate-Angle Decomposition ---")
    print(ablation_df.to_string(index=False))
    print("\n--- Head-to-Head Standing-Start Races ---")
    print(race_df.to_string(index=False))
    print(f"\nMinimum sampled vehicle separation across all races: {min(clearance(p, 0.005) for p, _ in races.values()):.3f} m")

    s_grid = qpath.s
    drs, mpc = qual["Dry"]
    peak = int(np.argmax((fixed[1].v - fixed[0].v) * (fixed[0].v ** 2 * qpath.k > 10)))
    print(
        f"Combined cornering at s={s_grid[peak]:.0f} m (Esses): "
        f"Fixed Low={3.6 * fixed[0].v[peak]:.1f}, Fixed High={3.6 * fixed[1].v[peak]:.1f}, "
        f"DRS={3.6 * drs.v[peak]:.1f}, MPC={3.6 * mpc.v[peak]:.1f} km/h"
    )
    print(f"Saved outputs to {out_dir} and {fig_dir}")


if __name__ == "__main__":
    main()
