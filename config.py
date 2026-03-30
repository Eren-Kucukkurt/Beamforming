from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

# ============================================================
# Global radio parameters
# ============================================================
c = 3e8
P_tx_dbm = 30.0
G_0_dbi = 10.0

gamma_th_db = -5.0
gamma_th_lin = 10 ** (gamma_th_db / 10.0)

N0_dbm_per_hz = -174.0
NF_db = 5.0
N_PREAMBLES = 64

# ============================================================
# Timing parameters
# ============================================================
T_SSB_MS = 20.0
T_SSB_BURST_WINDOW_MS = 5.0
T_PRACH_MS = 10.0
RAR_WINDOW_MS = 10.0
BACKOFF_MS = 20.0
MAX_PRACH_ATTEMPTS = 10

SSB_ALIGNED_BEAM_ONLY = True

T_FAIL_CYCLE_MS = T_PRACH_MS + RAR_WINDOW_MS + BACKOFF_MS
T_SUCCESS_MS = (T_PRACH_MS / 2.0) + (RAR_WINDOW_MS / 2.0)

T_TIME_UNIT_MS = 10.0
T_FAIL_CYCLE_UNITS = max(1, int(round(T_FAIL_CYCLE_MS / T_TIME_UNIT_MS)))

# ============================================================
# Simulation defaults
# ============================================================
SEED = 42
N_RUNS_KSWEEP = 120
K_FIXED_FOR_DISTANCE = 100
K_SWEEP = np.unique(np.round(np.logspace(0, 4, 20)).astype(int))  # includes 10k
W_INIT = 4
W_BACKOFF = 4
MAX_SLOTS_PERSISTENT = 3000

# Beam-sweep defaults
BEAM_SWEEP = [8, 16, 32, 64, 128]
SWEEP_LMAX_WITH_BEAMS = False

# Analytical mean-field thinning factors
ANALYTICAL_INIT_BINS = max(W_INIT, 1)
ANALYTICAL_BACKOFF_BINS = max(W_BACKOFF, 1)


@dataclass(frozen=True)
class Scenario:
    name: str
    model_name: str
    R_MAX: float
    f_ghz: float
    BW_hz: float
    B_GAIN: int
    B_COLL: int
    B_SSB: int
    Lmax: int


def get_scenarios(model_name: str):
    assert model_name in ("RMa", "UMi", "UMa")

    if model_name == "RMa":
        scenarios = [
            Scenario("RMa Sub-6 (0.8 GHz)", "RMa", 1500.0, 0.8, 20e6, 1, 1, 8, 8),
            Scenario("RMa mmWave (28 GHz)", "RMa", 1500.0, 28.0, 100e6, 64, 64, 64, 64),
        ]
    elif model_name == "UMa":
        scenarios = [
            Scenario("UMa Sub-6 (0.8 GHz)", "UMa", 1000.0, 0.8, 20e6, 1, 1, 8, 8),
            Scenario("UMa mmWave (28 GHz)", "UMa", 1000.0, 28.0, 100e6, 64, 64, 64, 64),
        ]
    else:
        scenarios = [
            Scenario("UMi Sub-6 (0.8 GHz)", "UMi", 500.0, 0.8, 20e6, 1, 1, 8, 8),
            Scenario("UMi mmWave (28 GHz)", "UMi", 500.0, 28.0, 100e6, 64, 64, 64, 64),
        ]
    return scenarios


def get_mmwave_scenario(model_name: str) -> Scenario:
    for scenario in get_scenarios(model_name):
        if "mmWave" in scenario.name:
            return scenario
    raise ValueError(f"No mmWave scenario found for model_name={model_name!r}")


def scenario_with_beam_count(
    base_scenario: Scenario,
    beam_count: int,
    *,
    sweep_lmax_with_beams: bool = SWEEP_LMAX_WITH_BEAMS,
) -> Scenario:
    beam_count = max(int(beam_count), 1)
    lmax = beam_count if sweep_lmax_with_beams else int(base_scenario.Lmax)
    return replace(
        base_scenario,
        name=f"{base_scenario.model_name} mmWave ({base_scenario.f_ghz:g} GHz) | B={beam_count}",
        B_GAIN=beam_count,
        B_COLL=beam_count,
        B_SSB=beam_count,
        Lmax=lmax,
    )
