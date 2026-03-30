"""Modular beamforming initial-access simulation package."""

from .config import Scenario, get_scenarios
from .channel_models import get_p_det_fn, p_det_rma, p_det_umi, p_det_uma
from .analytical_model import analytical_curves_for_k_sweep
from .sim_core import simulate_one_run_persistent_usernorm, simulate_many_runs_streamed
from .main_persistent import run_persistent_model, run_persistent_models

__all__ = [
    "Scenario",
    "get_scenarios",
    "get_p_det_fn",
    "p_det_rma",
    "p_det_umi",
    "p_det_uma",
    "analytical_curves_for_k_sweep",
    "simulate_one_run_persistent_usernorm",
    "simulate_many_runs_streamed",
    "run_persistent_model",
    "run_persistent_models",
]
