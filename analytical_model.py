from __future__ import annotations

import numpy as np

try:
    from .config import (
        ANALYTICAL_BACKOFF_BINS,
        ANALYTICAL_INIT_BINS,
        BACKOFF_MS,
        MAX_PRACH_ATTEMPTS,
        N_PREAMBLES,
        RAR_WINDOW_MS,
        SSB_ALIGNED_BEAM_ONLY,
        T_PRACH_MS,
        T_SSB_BURST_WINDOW_MS,
        T_SSB_MS,
        T_SUCCESS_MS,
        T_TIME_UNIT_MS,
        T_FAIL_CYCLE_MS,
    )
except ImportError:  # direct script execution fallback
    from config import (
        ANALYTICAL_BACKOFF_BINS,
        ANALYTICAL_INIT_BINS,
        BACKOFF_MS,
        MAX_PRACH_ATTEMPTS,
        N_PREAMBLES,
        RAR_WINDOW_MS,
        SSB_ALIGNED_BEAM_ONLY,
        T_PRACH_MS,
        T_SSB_BURST_WINDOW_MS,
        T_SSB_MS,
        T_SUCCESS_MS,
        T_TIME_UNIT_MS,
        T_FAIL_CYCLE_MS,
    )


def radial_pdf_uniform_disk(r: np.ndarray, a: float) -> np.ndarray:
    f = 2.0 * r / (a * a)
    f[(r < 0.0) | (r > a)] = 0.0
    return f


def ssb_acq_prob_from_pdet(p_det_aligned, B_ssb: int):
    p = np.clip(p_det_aligned, 0.0, 1.0)
    if SSB_ALIGNED_BEAM_ONLY:
        return p
    B_ssb = max(int(B_ssb), 1)
    return 1.0 - (1.0 - p) ** B_ssb


def ssb_sweep_cycle_ms(B_ssb: int, L_max: int, T_ssb_ms: float) -> float:
    B_ssb = max(int(B_ssb), 1)
    L_max = max(int(L_max), 1)
    n_sets = int(np.ceil(B_ssb / L_max))
    return float(n_sets * T_ssb_ms)


def ssb_base_delay_ms(B_ssb: int, L_max: int) -> float:
    T_sweep = ssb_sweep_cycle_ms(B_ssb, L_max, T_SSB_MS)
    base = T_sweep / 2.0
    beams_in_set = min(int(B_ssb), int(L_max))
    if beams_in_set > 1:
        base += ((beams_in_set - 1.0) / (2.0 * beams_in_set)) * T_SSB_BURST_WINDOW_MS
    return float(base)


def expected_ssb_delay_ms(p_ssb, B_ssb: int, L_max: int):
    p = np.maximum(p_ssb, 1e-12)
    T_sweep = ssb_sweep_cycle_ms(B_ssb, L_max, T_SSB_MS)
    base = ssb_base_delay_ms(B_ssb, L_max)
    return base + (1.0 / p - 1.0) * T_sweep


def prach_delay_components_limited(p_rach, MAX_PRACH_ATTEMPTS=MAX_PRACH_ATTEMPTS, t_fail_ms: float | None = None):
    p = np.clip(np.asarray(p_rach, dtype=float), 1e-6, 1.0)
    T_fail = T_FAIL_CYCLE_MS if t_fail_ms is None else float(t_fail_ms)
    T_succ = T_SUCCESS_MS
    D_max = int(MAX_PRACH_ATTEMPTS) * T_fail

    d_capped = np.zeros_like(p, dtype=float)
    d_success_num = np.zeros_like(p, dtype=float)
    for m in range(1, int(MAX_PRACH_ATTEMPTS) + 1):
        prob_m = ((1.0 - p) ** (m - 1)) * p
        delay_m = ((m - 1) * T_fail) + T_succ
        d_capped += prob_m * delay_m
        d_success_num += prob_m * delay_m

    p_fail = (1.0 - p) ** int(MAX_PRACH_ATTEMPTS)
    p_success_within = 1.0 - p_fail
    d_capped += p_fail * D_max

    d_success_cond = d_success_num / np.maximum(p_success_within, 1e-12)
    d_success_cond = np.where(p_success_within > 1e-9, d_success_cond, D_max)

    if np.ndim(d_capped) == 0:
        return float(d_capped), float(d_success_cond), float(p_fail)
    return d_capped, d_success_cond, p_fail


def expected_uniform_extra_backoff_ms(n_bins: int, slot_ms: float = T_TIME_UNIT_MS) -> float:
    n_bins = max(int(n_bins), 1)
    return 0.5 * (n_bins - 1) * float(slot_ms)


def prach_fail_cycle_ms_analytical(n_bins: int = ANALYTICAL_BACKOFF_BINS) -> float:
    return T_PRACH_MS + RAR_WINDOW_MS + BACKOFF_MS + expected_uniform_extra_backoff_ms(n_bins)


def p_no_collision_fixedK_thinned(e_p_det: float, B_coll: int, K: int, N: int, n_bins: int) -> float:
    denom = max(int(B_coll), 1) * max(int(N), 1)
    n_bins = max(int(n_bins), 1)
    q = np.clip(e_p_det / denom, 0.0, 1.0) / n_bins
    return float((1.0 - q) ** max(int(K) - 1, 0))


def analytical_curves_for_k_sweep(scenario: Scenario, p_det_fn: Callable, k_sweep: np.ndarray):
    r_int = np.linspace(0.0, scenario.R_MAX, 1400)
    pdf_r = radial_pdf_uniform_disk(r_int, scenario.R_MAX)
    p_det_int = np.array([p_det_fn(r, scenario.f_ghz, scenario.BW_hz, scenario.B_GAIN) for r in r_int])
    e_p_det = float(np.trapezoid(p_det_int * pdf_r, r_int))

    ana_first_det = np.full_like(k_sweep, e_p_det, dtype=float)
    ana_first_succ = np.array([
        e_p_det * p_no_collision_fixedK_thinned(e_p_det, scenario.B_COLL, int(K), N_PREAMBLES, ANALYTICAL_INIT_BINS)
        for K in k_sweep
    ])

    p_ssb_int = ssb_acq_prob_from_pdet(p_det_int, scenario.B_SSB)
    e_d_ssb = float(np.trapezoid(expected_ssb_delay_ms(p_ssb_int, scenario.B_SSB, scenario.Lmax) * pdf_r, r_int))

    ana_delay_capped = []
    ana_drop = []
    for K in k_sweep:
        pnc_retry = p_no_collision_fixedK_thinned(e_p_det, scenario.B_COLL, int(K), N_PREAMBLES, ANALYTICAL_BACKOFF_BINS)
        p_rach_cond = np.full_like(r_int, pnc_retry, dtype=float)
        d_cap, _, p_fail = prach_delay_components_limited(
            p_rach_cond,
            MAX_PRACH_ATTEMPTS=MAX_PRACH_ATTEMPTS,
            t_fail_ms=prach_fail_cycle_ms_analytical(),
        )
        ana_delay_capped.append(e_d_ssb + float(np.trapezoid(d_cap * pdf_r, r_int)))
        ana_drop.append(float(np.trapezoid(p_fail * pdf_r, r_int)))

    return {
        "first_det": ana_first_det,
        "first_succ": np.array(ana_first_succ),
        "delay_capped": np.array(ana_delay_capped),
        "drop": np.array(ana_drop),
    }
