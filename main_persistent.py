from __future__ import annotations

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .analytical_model import analytical_curves_for_k_sweep
    from .channel_models import get_p_det_fn
    from .config import K_FIXED_FOR_DISTANCE, K_SWEEP, N_RUNS_KSWEEP, SEED, get_scenarios
    from .plotting import save_all_plots, style_delay_axis
    from .sim_core import simulate_many_runs_streamed
except ImportError:  # direct script execution fallback
    from analytical_model import analytical_curves_for_k_sweep
    from channel_models import get_p_det_fn
    from config import K_FIXED_FOR_DISTANCE, K_SWEEP, N_RUNS_KSWEEP, SEED, get_scenarios
    from plotting import save_all_plots, style_delay_axis
    from sim_core import simulate_many_runs_streamed


def run_persistent_model(
    model_name: str,
    n_runs_ksweep: int = N_RUNS_KSWEEP,
    k_sweep: np.ndarray = K_SWEEP,
    k_fixed_for_distance: int = K_FIXED_FOR_DISTANCE,
    seed: int = SEED,
):
    p_det_fn = get_p_det_fn(model_name)
    scenarios = get_scenarios(model_name)

    figP, axsP = plt.subplots(len(scenarios), 1, figsize=(10, 4.8 * len(scenarios)), squeeze=False)
    figP.suptitle(f"{model_name} - Persistent-load simulation: probability metrics vs K", y=0.98)
    figD, axsD = plt.subplots(len(scenarios), 1, figsize=(10, 4.8 * len(scenarios)), squeeze=False)
    figD.suptitle(f"{model_name} - Persistent-load simulation: capped delay vs K", y=0.98)
    figU, axsU = plt.subplots(len(scenarios), 1, figsize=(10, 4.8 * len(scenarios)), squeeze=False)
    figU.suptitle(f"{model_name} - Persistent-load simulation: failure / throughput vs K", y=0.98)
    delay_compare = {}

    for i, sc in enumerate(scenarios):
        ksummaries = []
        for j, K in enumerate(k_sweep):
            summary_k = simulate_many_runs_streamed(
                K=int(K),
                scenario=sc,
                p_det_fn=p_det_fn,
                n_runs=n_runs_ksweep,
                seed=seed + 10000 * i + 37 * j,
            )
            ksummaries.append(summary_k)

        sim_first_det = np.array([s["usernorm_first_attempt_det_prob"] for s in ksummaries])
        sim_first_succ = np.array([s["usernorm_first_attempt_succ_prob"] for s in ksummaries])
        sim_delay_capped = np.array([s["usernorm_capped_delay_ms"] for s in ksummaries])
        sim_drop = np.array([s["usernorm_drop_probability"] for s in ksummaries])
        sim_throughput = np.array([s["throughput_success_per_slot"] for s in ksummaries])
        sim_completed_user_fraction = np.array([s["completed_user_fraction"] for s in ksummaries])

        ana = analytical_curves_for_k_sweep(sc, p_det_fn, k_sweep)
        ana_first_det = ana["first_det"]
        ana_first_succ = ana["first_succ"]
        ana_delay_capped = ana["delay_capped"]
        ana_drop = ana["drop"]

        delay_compare[sc.name] = {
            "sim_capped": sim_delay_capped,
            "ana_capped": ana_delay_capped,
        }

        ax = axsP[i, 0]
        ax.semilogx(k_sweep, sim_first_det, linewidth=2.2, label="Sim per-user $E[P_{det}]$")
        ax.semilogx(k_sweep, sim_first_succ, linewidth=2.2, label="Sim per-user $E[P_{succ}]$")
        ax.semilogx(k_sweep, ana_first_det, linestyle="--", label="Analytical $E[P_{det}]$")
        ax.semilogx(k_sweep, ana_first_succ, linestyle=":", label="Analytical thinned $E[P_{succ}]$")
        ax.axvline(k_fixed_for_distance, linestyle="--", linewidth=1.0, label="K_fixed")
        ax.set_title(sc.name + " | Prob vs K")
        ax.set_xlabel("Number of users K")
        ax.set_ylabel("Probability")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

        ax = axsD[i, 0]
        ax.semilogx(k_sweep, sim_delay_capped, linewidth=2.2, label="Sim per-user capped $E[D](K)$")
        ax.semilogx(k_sweep, ana_delay_capped, linestyle=":", label="Analytical capped $E[D](K)$")
        ax.axvline(k_fixed_for_distance, linestyle="--", linewidth=1.0, label="K_fixed")
        ax.set_title(sc.name + " | Capped delay vs K")
        ax.set_xlabel("Number of users K")
        ax.set_ylabel("Delay (ms)")
        style_delay_axis(ax, [sim_delay_capped, ana_delay_capped])
        ax.grid(True, which="both", axis="x", alpha=0.3)
        ax.legend()

        ax = axsU[i, 0]
        ax.semilogx(k_sweep, sim_drop, linewidth=2.2, label="Sim per-user episode failure prob")
        ax.semilogx(k_sweep, ana_drop, linestyle="--", label="Analytical failure probability")
        ax.semilogx(k_sweep, sim_throughput, linestyle=":", label="Sim success throughput / slot")
        ax.semilogx(k_sweep, sim_completed_user_fraction, linestyle="-.", label="Sim users with completed episode frac")
        ax.axvline(k_fixed_for_distance, linestyle="--", linewidth=1.0, label="K_fixed")
        ax.set_title(sc.name + " | Failure / throughput vs K")
        ax.set_xlabel("Number of users K")
        ax.set_ylabel("Metric value")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

        idx = int(np.argmin(np.abs(k_sweep - k_fixed_for_distance)))
        print(
            f"[Persistent usernorm | {model_name} | {sc.name}] "
            f"K={int(k_sweep[idx])}, "
            f"p_det={sim_first_det[idx]:.3f}, "
            f"p_succ={sim_first_succ[idx]:.3f}, "
            f"drop={sim_drop[idx]:.3f}, "
            f"capped_delay={sim_delay_capped[idx]:.1f} ms"
        )

    figC, axC = plt.subplots(1, 1, figsize=(9, 5.2))
    figC.suptitle(f"{model_name} - Frequency comparison: capped delay vs K", y=0.98)
    scenario_names = list(delay_compare.keys())
    if len(scenario_names) >= 2:
        sub6_name, mmw_name = scenario_names[0], scenario_names[1]
        axC.semilogx(k_sweep, delay_compare[sub6_name]["sim_capped"], linewidth=2.2, label="Sub-6 sim capped $E[D]$")
        axC.semilogx(k_sweep, delay_compare[sub6_name]["ana_capped"], linestyle=":", linewidth=2.0, label="Sub-6 analytical capped $E[D]$")
        axC.semilogx(k_sweep, delay_compare[mmw_name]["sim_capped"], linewidth=2.2, label="mmWave sim capped $E[D]$")
        axC.semilogx(k_sweep, delay_compare[mmw_name]["ana_capped"], linestyle=":", linewidth=2.0, label="mmWave analytical capped $E[D]$")
        axC.axvline(k_fixed_for_distance, linestyle="--", linewidth=1.0, label="K_fixed")
        axC.set_title(model_name + ": capped delay")
        axC.set_xlabel("Number of users K")
        axC.set_ylabel("Delay (ms)")
        style_delay_axis(axC, [
            delay_compare[sub6_name]["sim_capped"], delay_compare[sub6_name]["ana_capped"],
            delay_compare[mmw_name]["sim_capped"], delay_compare[mmw_name]["ana_capped"],
        ])
        axC.grid(True, which="both", axis="x", alpha=0.3)
        axC.legend()

    figP.tight_layout()
    figD.tight_layout()
    figU.tight_layout()
    figC.tight_layout()


def run_persistent_models(
    model_names=("UMa", "RMa"),
    n_runs_ksweep: int = N_RUNS_KSWEEP,
    k_sweep: np.ndarray = K_SWEEP,
    k_fixed_for_distance: int = K_FIXED_FOR_DISTANCE,
    seed: int = SEED,
):
    for idx, model_name in enumerate(model_names):
        run_persistent_model(
            model_name=model_name,
            n_runs_ksweep=n_runs_ksweep,
            k_sweep=k_sweep,
            k_fixed_for_distance=k_fixed_for_distance,
            seed=seed + 50000 * idx,
        )
    save_all_plots(prefix="persistent_usernorm")


if __name__ == "__main__":
    print("Starting persistent user-normalized simulation sequence...")
    run_persistent_models(("UMa", "RMa"))
    print("Simulation complete. Check the 'plots' directory for PNG files.")
