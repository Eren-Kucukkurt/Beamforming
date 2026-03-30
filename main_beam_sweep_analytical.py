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
    from .analytical_model import analytical_curves_for_k_sweep
    from .channel_models import get_p_det_fn
    from .config import (
        BEAM_SWEEP,
        K_FIXED_FOR_DISTANCE,
        K_SWEEP,
        SEED,
        SWEEP_LMAX_WITH_BEAMS,
        get_mmwave_scenario,
        scenario_with_beam_count,
    )
    from .plotting import save_all_plots, style_delay_axis
except ImportError:  # direct script execution fallback
    from analytical_model import analytical_curves_for_k_sweep
    from channel_models import get_p_det_fn
    from config import (
        BEAM_SWEEP,
        K_FIXED_FOR_DISTANCE,
        K_SWEEP,
        SEED,
        SWEEP_LMAX_WITH_BEAMS,
        get_mmwave_scenario,
        scenario_with_beam_count,
    )
    from plotting import save_all_plots, style_delay_axis


def _coverage_note(base_lmax: int, sweep_lmax_with_beams: bool) -> str:
    if sweep_lmax_with_beams:
        return "Selected max coverage in one burst: scales with B (Lmax = B)"
    return (
        f"Selected max coverage in one burst: {int(base_lmax)} beams fixed "
        f"(B > {int(base_lmax)} needs multiple SSB sweep sets)"
    )


def run_mmwave_beam_sweep_analytical_model(
    model_name: str,
    beam_sweep: List[int] = BEAM_SWEEP,
    k_sweep: np.ndarray = K_SWEEP,
    k_fixed_for_distance: int = K_FIXED_FOR_DISTANCE,
    seed: int = SEED,
    sweep_lmax_with_beams: bool = SWEEP_LMAX_WITH_BEAMS,
) -> Dict[int, Dict[str, np.ndarray]]:
    del seed  # deterministic analytical curves; kept for interface symmetry

    p_det_fn = get_p_det_fn(model_name)
    base_scenario = get_mmwave_scenario(model_name)

    fig, axs = plt.subplots(2, 1, figsize=(10, 9), squeeze=False)
    fig.suptitle(f"{model_name} mmWave - analytical beam sweep: success probability and capped delay vs K", y=0.985)
    fig.text(
        0.5,
        0.955,
        _coverage_note(base_scenario.Lmax, sweep_lmax_with_beams),
        ha="center",
        va="center",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.75"},
    )

    results_by_beam: Dict[int, Dict[str, np.ndarray]] = {}
    all_delay_curves = []

    for beam_count in beam_sweep:
        scenario = scenario_with_beam_count(
            base_scenario,
            beam_count,
            sweep_lmax_with_beams=sweep_lmax_with_beams,
        )
        ana = analytical_curves_for_k_sweep(scenario, p_det_fn, k_sweep)
        ana_first_det = ana["first_det"]
        ana_first_succ = ana["first_succ"]
        ana_delay_capped = ana["delay_capped"]
        ana_drop = ana["drop"]

        results_by_beam[int(beam_count)] = {
            "first_det": ana_first_det,
            "first_succ": ana_first_succ,
            "delay_capped": ana_delay_capped,
            "drop": ana_drop,
        }
        all_delay_curves.append(ana_delay_capped)

        axs[0, 0].semilogx(k_sweep, ana_first_succ, linewidth=2.2, label=f"B={int(beam_count)}")
        axs[1, 0].semilogx(k_sweep, ana_delay_capped, linewidth=2.2, label=f"B={int(beam_count)}")

        idx = int(np.argmin(np.abs(k_sweep - k_fixed_for_distance)))
        print(
            f"[Analytical beam sweep | {model_name}] "
            f"B={int(beam_count)}, "
            f"K={int(k_sweep[idx])}, "
            f"p_det={ana_first_det[idx]:.3f}, "
            f"p_succ={ana_first_succ[idx]:.3f}, "
            f"drop={ana_drop[idx]:.3f}, "
            f"capped_delay={ana_delay_capped[idx]:.1f} ms"
        )

    axs[0, 0].axvline(k_fixed_for_distance, linestyle="--", linewidth=1.0, label="K_fixed")
    axs[0, 0].set_title(f"{model_name} mmWave | Analytical success probability vs K")
    axs[0, 0].set_xlabel("Number of users K")
    axs[0, 0].set_ylabel("Analytical success probability")
    axs[0, 0].set_ylim(0.0, 1.05)
    axs[0, 0].grid(True, which="both", alpha=0.3)
    axs[0, 0].legend()

    axs[1, 0].axvline(k_fixed_for_distance, linestyle="--", linewidth=1.0, label="K_fixed")
    axs[1, 0].set_title(f"{model_name} mmWave | Analytical capped delay vs K")
    axs[1, 0].set_xlabel("Number of users K")
    axs[1, 0].set_ylabel("Delay (ms)")
    style_delay_axis(axs[1, 0], all_delay_curves)
    axs[1, 0].grid(True, which="both", axis="x", alpha=0.3)
    axs[1, 0].legend()

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return results_by_beam



def run_mmwave_beam_sweeps_analytical(
    model_names=("RMa", "UMa"),
    beam_sweep: List[int] = BEAM_SWEEP,
    k_sweep: np.ndarray = K_SWEEP,
    k_fixed_for_distance: int = K_FIXED_FOR_DISTANCE,
    seed: int = SEED,
    sweep_lmax_with_beams: bool = SWEEP_LMAX_WITH_BEAMS,
    save_prefix: str = "beam_sweep_analytical_mmwave",
) -> Dict[str, Dict[int, Dict[str, np.ndarray]]]:
    all_results: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for model_name in model_names:
        all_results[model_name] = run_mmwave_beam_sweep_analytical_model(
            model_name=model_name,
            beam_sweep=beam_sweep,
            k_sweep=k_sweep,
            k_fixed_for_distance=k_fixed_for_distance,
            seed=seed,
            sweep_lmax_with_beams=sweep_lmax_with_beams,
        )
    save_all_plots(prefix=save_prefix)
    return all_results


if __name__ == "__main__":
    print("Starting mmWave analytical beam sweep sequence...")
    run_mmwave_beam_sweeps_analytical(("RMa", "UMa"))
    print("Analytical beam sweep complete. Check the 'plots' directory for PNG files.")
