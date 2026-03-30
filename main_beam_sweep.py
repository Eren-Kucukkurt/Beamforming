from __future__ import annotations

import os
import sys
from typing import Dict, List

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .channel_models import get_p_det_fn
    from .config import (
        BEAM_SWEEP,
        K_FIXED_FOR_DISTANCE,
        K_SWEEP,
        N_RUNS_KSWEEP,
        SEED,
        SWEEP_LMAX_WITH_BEAMS,
        get_mmwave_scenario,
        scenario_with_beam_count,
    )
    from .plotting import save_all_plots, style_delay_axis
    from .sim_core import simulate_many_runs_streamed
except ImportError:  # direct script execution fallback
    from channel_models import get_p_det_fn
    from config import (
        BEAM_SWEEP,
        K_FIXED_FOR_DISTANCE,
        K_SWEEP,
        N_RUNS_KSWEEP,
        SEED,
        SWEEP_LMAX_WITH_BEAMS,
        get_mmwave_scenario,
        scenario_with_beam_count,
    )
    from plotting import save_all_plots, style_delay_axis
    from sim_core import simulate_many_runs_streamed


def run_mmwave_beam_sweep_model(
    model_name: str,
    beam_sweep: List[int] = BEAM_SWEEP,
    n_runs_ksweep: int = N_RUNS_KSWEEP,
    k_sweep: np.ndarray = K_SWEEP,
    k_fixed_for_distance: int = K_FIXED_FOR_DISTANCE,
    seed: int = SEED,
    sweep_lmax_with_beams: bool = SWEEP_LMAX_WITH_BEAMS,
) -> Dict[int, Dict[str, np.ndarray]]:
    p_det_fn = get_p_det_fn(model_name)
    base_scenario = get_mmwave_scenario(model_name)

    fig, axs = plt.subplots(2, 1, figsize=(10, 9), squeeze=False)
    fig.suptitle(f"{model_name} mmWave - beam sweep: success probability and capped delay vs K", y=0.98)

    results_by_beam: Dict[int, Dict[str, np.ndarray]] = {}
    all_delay_curves = []

    for beam_index, beam_count in enumerate(beam_sweep):
        scenario = scenario_with_beam_count(
            base_scenario,
            beam_count,
            sweep_lmax_with_beams=sweep_lmax_with_beams,
        )

        ksummaries = []
        for k_index, K in enumerate(k_sweep):
            summary_k = simulate_many_runs_streamed(
                K=int(K),
                scenario=scenario,
                p_det_fn=p_det_fn,
                n_runs=n_runs_ksweep,
                seed=seed + 10000 * beam_index + 37 * k_index,
            )
            ksummaries.append(summary_k)

        sim_first_succ = np.array([s["usernorm_first_attempt_succ_prob"] for s in ksummaries])
        sim_delay_capped = np.array([s["usernorm_capped_delay_ms"] for s in ksummaries])
        sim_first_det = np.array([s["usernorm_first_attempt_det_prob"] for s in ksummaries])
        sim_drop = np.array([s["usernorm_drop_probability"] for s in ksummaries])

        results_by_beam[int(beam_count)] = {
            "first_succ": sim_first_succ,
            "delay_capped": sim_delay_capped,
            "first_det": sim_first_det,
            "drop": sim_drop,
        }
        all_delay_curves.append(sim_delay_capped)

        axs[0, 0].semilogx(k_sweep, sim_first_succ, linewidth=2.2, label=f"B={int(beam_count)}")
        axs[1, 0].semilogx(k_sweep, sim_delay_capped, linewidth=2.2, label=f"B={int(beam_count)}")

        idx = int(np.argmin(np.abs(k_sweep - k_fixed_for_distance)))
        print(
            f"[Beam sweep | {model_name}] "
            f"B={int(beam_count)}, "
            f"K={int(k_sweep[idx])}, "
            f"p_det={sim_first_det[idx]:.3f}, "
            f"p_succ={sim_first_succ[idx]:.3f}, "
            f"drop={sim_drop[idx]:.3f}, "
            f"capped_delay={sim_delay_capped[idx]:.1f} ms"
        )

    axs[0, 0].axvline(k_fixed_for_distance, linestyle="--", linewidth=1.0, label="K_fixed")
    axs[0, 0].set_title(f"{model_name} mmWave | Success probability vs K")
    axs[0, 0].set_xlabel("Number of users K")
    axs[0, 0].set_ylabel("Per-user success probability")
    axs[0, 0].set_ylim(0.0, 1.05)
    axs[0, 0].grid(True, which="both", alpha=0.3)
    axs[0, 0].legend()

    axs[1, 0].axvline(k_fixed_for_distance, linestyle="--", linewidth=1.0, label="K_fixed")
    axs[1, 0].set_title(f"{model_name} mmWave | Capped delay vs K")
    axs[1, 0].set_xlabel("Number of users K")
    axs[1, 0].set_ylabel("Delay (ms)")
    style_delay_axis(axs[1, 0], all_delay_curves)
    axs[1, 0].grid(True, which="both", axis="x", alpha=0.3)
    axs[1, 0].legend()

    fig.tight_layout()
    return results_by_beam


def run_mmwave_beam_sweeps(
    model_names=("RMa", "UMa"),
    beam_sweep: List[int] = BEAM_SWEEP,
    n_runs_ksweep: int = N_RUNS_KSWEEP,
    k_sweep: np.ndarray = K_SWEEP,
    k_fixed_for_distance: int = K_FIXED_FOR_DISTANCE,
    seed: int = SEED,
    sweep_lmax_with_beams: bool = SWEEP_LMAX_WITH_BEAMS,
    save_prefix: str = "beam_sweep_mmwave",
) -> Dict[str, Dict[int, Dict[str, np.ndarray]]]:
    all_results: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for model_index, model_name in enumerate(model_names):
        all_results[model_name] = run_mmwave_beam_sweep_model(
            model_name=model_name,
            beam_sweep=beam_sweep,
            n_runs_ksweep=n_runs_ksweep,
            k_sweep=k_sweep,
            k_fixed_for_distance=k_fixed_for_distance,
            seed=seed + 50000 * model_index,
            sweep_lmax_with_beams=sweep_lmax_with_beams,
        )
    save_all_plots(prefix=save_prefix)
    return all_results


if __name__ == "__main__":
    print("Starting mmWave beam sweep simulation sequence...")
    run_mmwave_beam_sweeps(("RMa", "UMa"))
    print("Beam sweep simulation complete. Check the 'plots' directory for PNG files.")
