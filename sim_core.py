from __future__ import annotations

from typing import Callable, Dict

import numpy as np

try:
    from .analytical_model import ssb_base_delay_ms, ssb_sweep_cycle_ms
    from .config import (
        MAX_PRACH_ATTEMPTS,
        MAX_SLOTS_PERSISTENT,
        N_PREAMBLES,
        T_FAIL_CYCLE_MS,
        T_FAIL_CYCLE_UNITS,
        T_SUCCESS_MS,
        T_SSB_MS,
        T_TIME_UNIT_MS,
        W_BACKOFF,
        W_INIT,
    )
except ImportError:  # direct script execution fallback
    from analytical_model import ssb_base_delay_ms, ssb_sweep_cycle_ms
    from config import (
        MAX_PRACH_ATTEMPTS,
        MAX_SLOTS_PERSISTENT,
        N_PREAMBLES,
        T_FAIL_CYCLE_MS,
        T_FAIL_CYCLE_UNITS,
        T_SUCCESS_MS,
        T_SSB_MS,
        T_TIME_UNIT_MS,
        W_BACKOFF,
        W_INIT,
    )


def sample_users(K: int, scenario: Scenario, p_det_fn: Callable, rng: np.random.Generator):
    r = scenario.R_MAX * np.sqrt(rng.random(K))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=K)
    p_det = np.array([p_det_fn(ri, scenario.f_ghz, scenario.BW_hz, scenario.B_GAIN) for ri in r])
    beam_bin = np.floor(theta / (2.0 * np.pi / max(scenario.B_COLL, 1))).astype(int)
    beam_bin = np.clip(beam_bin, 0, max(scenario.B_COLL, 1) - 1)
    return p_det, beam_bin


def ssb_retry_delay_units(scenario: Scenario) -> int:
    t_sweep_ms = ssb_sweep_cycle_ms(scenario.B_SSB, scenario.Lmax, T_SSB_MS)
    return max(1, int(round(t_sweep_ms / T_TIME_UNIT_MS)))


def simulate_one_run_persistent_usernorm(
    K: int,
    scenario: Scenario,
    p_det_fn: Callable,
    rng: np.random.Generator,
    w_init: int = W_INIT,
    w_backoff: int = W_BACKOFF,
    l_max: int = MAX_PRACH_ATTEMPTS,
    max_slots: int = MAX_SLOTS_PERSISTENT,
    use_beam_preamble_resource: bool = True,
) -> Dict[str, float]:
    p_det, beam_bin = sample_users(K, scenario, p_det_fn, rng)

    episode_start_slot = rng.integers(0, max(int(w_init), 1), size=K)
    next_try_slot = episode_start_slot.copy()
    attempt_count = np.zeros(K, dtype=np.int16)

    ssb_retry_units = ssb_retry_delay_units(scenario)
    ssb_base_ms = ssb_base_delay_ms(scenario.B_SSB, scenario.Lmax)

    # Per-user bookkeeping for user-normalized metrics
    first_attempt_total_user = np.zeros(K, dtype=np.int32)
    first_attempt_detect_user = np.zeros(K, dtype=np.int32)
    first_attempt_success_user = np.zeros(K, dtype=np.int32)

    capped_delay_sum_user = np.zeros(K, dtype=float)
    completed_episode_count_user = np.zeros(K, dtype=np.int32)
    failed_episode_count_user = np.zeros(K, dtype=np.int32)

    total_attempts = 0
    detection_failures = 0
    collision_failures = 0
    success_count_total = 0

    for t in range(max_slots):
        active = np.where(next_try_slot == t)[0]
        if active.size == 0:
            continue

        total_attempts += int(active.size)
        attempt_count[active] += 1

        first_mask = attempt_count[active] == 1
        first_users = active[first_mask]
        if first_users.size > 0:
            first_attempt_total_user[first_users] += 1

        detected_mask = rng.random(active.size) < p_det[active]
        detected_idx = active[detected_mask]
        undetected_idx = active[~detected_mask]
        detection_failures += int(undetected_idx.size)

        if first_users.size > 0:
            first_attempt_detect_user[first_users] += detected_mask[first_mask].astype(np.int32)

        success_idx = np.array([], dtype=int)
        collided_idx = np.array([], dtype=int)

        if detected_idx.size > 0:
            preambles = rng.integers(0, N_PREAMBLES, size=detected_idx.size)
            if use_beam_preamble_resource:
                resource_ids = beam_bin[detected_idx] * N_PREAMBLES + preambles
            else:
                resource_ids = preambles

            _, inverse, counts = np.unique(resource_ids, return_inverse=True, return_counts=True)
            success_mask_det = counts[inverse] == 1
            success_idx = detected_idx[success_mask_det]
            collided_idx = detected_idx[~success_mask_det]
            collision_failures += int(collided_idx.size)

        if success_idx.size > 0:
            delay_ms = ssb_base_ms + (t - episode_start_slot[success_idx]) * T_TIME_UNIT_MS + T_SUCCESS_MS
            capped_delay_sum_user[success_idx] += delay_ms
            completed_episode_count_user[success_idx] += 1
            success_count_total += int(success_idx.size)

            success_first_mask = attempt_count[success_idx] == 1
            if np.any(success_first_mask):
                first_attempt_success_user[success_idx[success_first_mask]] += 1

            new_offsets = rng.integers(0, max(int(w_init), 1), size=success_idx.size)
            episode_start_slot[success_idx] = t + 1 + new_offsets
            next_try_slot[success_idx] = t + 1 + new_offsets
            attempt_count[success_idx] = 0

        if undetected_idx.size > 0:
            cap_mask = attempt_count[undetected_idx] >= int(l_max)
            fail_reset_idx = undetected_idx[cap_mask]
            retry_idx = undetected_idx[~cap_mask]

            if fail_reset_idx.size > 0:
                delay_ms = ssb_base_ms + (t - episode_start_slot[fail_reset_idx]) * T_TIME_UNIT_MS + ssb_retry_units * T_TIME_UNIT_MS
                capped_delay_sum_user[fail_reset_idx] += delay_ms
                completed_episode_count_user[fail_reset_idx] += 1
                failed_episode_count_user[fail_reset_idx] += 1

                new_offsets = rng.integers(0, max(int(w_init), 1), size=fail_reset_idx.size)
                episode_start_slot[fail_reset_idx] = t + 1 + new_offsets
                next_try_slot[fail_reset_idx] = t + 1 + new_offsets
                attempt_count[fail_reset_idx] = 0

            if retry_idx.size > 0:
                next_try_slot[retry_idx] = t + ssb_retry_units

        if collided_idx.size > 0:
            cap_mask = attempt_count[collided_idx] >= int(l_max)
            fail_reset_idx = collided_idx[cap_mask]
            retry_idx = collided_idx[~cap_mask]

            if fail_reset_idx.size > 0:
                delay_ms = ssb_base_ms + (t - episode_start_slot[fail_reset_idx]) * T_TIME_UNIT_MS + T_FAIL_CYCLE_MS
                capped_delay_sum_user[fail_reset_idx] += delay_ms
                completed_episode_count_user[fail_reset_idx] += 1
                failed_episode_count_user[fail_reset_idx] += 1

                new_offsets = rng.integers(0, max(int(w_init), 1), size=fail_reset_idx.size)
                episode_start_slot[fail_reset_idx] = t + 1 + new_offsets
                next_try_slot[fail_reset_idx] = t + 1 + new_offsets
                attempt_count[fail_reset_idx] = 0

            if retry_idx.size > 0:
                extra_units = rng.integers(0, max(int(w_backoff), 0) + 1, size=retry_idx.size)
                next_try_slot[retry_idx] = t + T_FAIL_CYCLE_UNITS + extra_units

    # Per-user normalized run-level metrics
    with np.errstate(invalid='ignore', divide='ignore'):
        user_pdet = np.divide(
            first_attempt_detect_user,
            first_attempt_total_user,
            out=np.full(K, np.nan, dtype=float),
            where=first_attempt_total_user > 0,
        )
        user_psucc = np.divide(
            first_attempt_success_user,
            first_attempt_total_user,
            out=np.full(K, np.nan, dtype=float),
            where=first_attempt_total_user > 0,
        )
        user_capped_delay = np.divide(
            capped_delay_sum_user,
            completed_episode_count_user,
            out=np.full(K, np.nan, dtype=float),
            where=completed_episode_count_user > 0,
        )
        user_fail_prob = np.divide(
            failed_episode_count_user,
            completed_episode_count_user,
            out=np.full(K, np.nan, dtype=float),
            where=completed_episode_count_user > 0,
        )

    completed_user_fraction = float(np.mean(completed_episode_count_user > 0))

    return {
        "usernorm_first_attempt_det_prob": float(np.nanmean(user_pdet)),
        "usernorm_first_attempt_succ_prob": float(np.nanmean(user_psucc)),
        "usernorm_capped_delay_ms": float(np.nanmean(user_capped_delay)),
        "usernorm_drop_probability": float(np.nanmean(user_fail_prob)),
        "completed_user_fraction": completed_user_fraction,
        "throughput_success_per_slot": float(success_count_total / max_slots),
        "detection_failure_rate": float(detection_failures / max(total_attempts, 1)),
        "collision_failure_rate": float(collision_failures / max(total_attempts, 1)),
    }


def simulate_many_runs_streamed(
    K: int,
    scenario: Scenario,
    p_det_fn: Callable,
    n_runs: int,
    seed: int,
    w_init: int = W_INIT,
    w_backoff: int = W_BACKOFF,
    l_max: int = MAX_PRACH_ATTEMPTS,
    max_slots: int = MAX_SLOTS_PERSISTENT,
    use_beam_preamble_resource: bool = True,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)

    sums = {
        "usernorm_first_attempt_det_prob": 0.0,
        "usernorm_first_attempt_succ_prob": 0.0,
        "usernorm_capped_delay_ms": 0.0,
        "usernorm_drop_probability": 0.0,
        "completed_user_fraction": 0.0,
        "throughput_success_per_slot": 0.0,
        "detection_failure_rate": 0.0,
        "collision_failure_rate": 0.0,
    }

    for _ in range(n_runs):
        res = simulate_one_run_persistent_usernorm(
            K=K,
            scenario=scenario,
            p_det_fn=p_det_fn,
            rng=rng,
            w_init=w_init,
            w_backoff=w_backoff,
            l_max=l_max,
            max_slots=max_slots,
            use_beam_preamble_resource=use_beam_preamble_resource,
        )
        for k in sums:
            sums[k] += res[k]

    return {k: v / n_runs for k, v in sums.items()}
