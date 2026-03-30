from __future__ import annotations

import numpy as np

try:
    from .config import c, G_0_dbi, N0_dbm_per_hz, NF_db, P_tx_dbm, gamma_th_lin
except ImportError:  # direct script execution fallback
    from config import c, G_0_dbi, N0_dbm_per_hz, NF_db, P_tx_dbm, gamma_th_lin


def get_expected_p_det(avg_snr_db, sigma, gamma_th_lin):
    nodes, weights = np.polynomial.hermite.hermgauss(11)
    p_total = 0.0
    for i in range(len(nodes)):
        shadowing_db = np.sqrt(2.0) * sigma * nodes[i]
        snr_inst_lin = 10.0 ** ((avg_snr_db - shadowing_db) / 10.0)
        p_det_inst = np.exp(-gamma_th_lin / max(snr_inst_lin, 1e-300))
        p_total += weights[i] * p_det_inst
    return float(p_total / np.sqrt(np.pi))


def p_det_rma(d_2d_m, f_ghz, BW_hz, B_gain, h_BS=35.0, h_UT=1.5, W=20.0, h=5.0):
    d_2d_m = max(float(d_2d_m), 1.0)
    G_total = G_0_dbi + 10.0 * np.log10(max(int(B_gain), 1))
    noise_dbm = N0_dbm_per_hz + 10.0 * np.log10(BW_hz) + NF_db
    d_bp = 2.0 * np.pi * h_BS * h_UT * (f_ghz * 1e9) / c

    p_los = 1.0 if d_2d_m <= 10.0 else np.exp(-(d_2d_m - 10.0) / 1000.0)
    p_los = float(np.clip(p_los, 0.0, 1.0))
    p_nlos = 1.0 - p_los

    d_3d = np.sqrt(d_2d_m**2 + (h_BS - h_UT)**2)
    t1 = 20.0 * np.log10(40.0 * np.pi * d_3d * f_ghz / 3.0)
    t2 = min(0.03 * (h**1.72), 10.0) * np.log10(d_3d)
    t3 = min(0.044 * (h**1.72), 14.77)
    t4 = 0.002 * np.log10(h) * d_3d
    pl1 = t1 + t2 - t3 + t4

    if d_2d_m <= d_bp:
        pl_l, sigma_l = pl1, 4.0
    else:
        d_3d_bp = np.sqrt(d_bp**2 + (h_BS - h_UT)**2)
        pl1_bp = (
            20.0 * np.log10(40.0 * np.pi * d_3d_bp * f_ghz / 3.0)
            + min(0.03 * (h**1.72), 10.0) * np.log10(d_3d_bp)
            - min(0.044 * (h**1.72), 14.77)
            + 0.002 * np.log10(h) * d_3d_bp
        )
        pl_l, sigma_l = pl1_bp + 40.0 * np.log10(d_3d / d_bp), 6.0

    pl_n_prime = (
        161.04 - 7.1 * np.log10(W) + 7.5 * np.log10(h)
        - (24.37 - 3.7 * (h / h_BS) ** 2) * np.log10(h_BS)
        + (43.42 - 3.1 * np.log10(h_BS)) * (np.log10(d_3d) - 3.0)
        + 20.0 * np.log10(f_ghz)
        - (3.2 * (np.log10(11.75 * h_UT)) ** 2 - 4.97)
    )
    pl_n, sigma_n = max(pl_l, pl_n_prime), 6.0

    avg_snr_l_db = P_tx_dbm + G_total - pl_l - noise_dbm
    avg_snr_n_db = P_tx_dbm + G_total - pl_n - noise_dbm

    p_det_l = get_expected_p_det(avg_snr_l_db, sigma_l, gamma_th_lin)
    p_det_n = get_expected_p_det(avg_snr_n_db, sigma_n, gamma_th_lin)
    return float(np.clip(p_los * p_det_l + p_nlos * p_det_n, 0.0, 1.0))


def p_det_umi(d_2d_m, f_ghz, BW_hz, B_gain, h_BS=10.0, h_UT=1.5):
    d_2d_m = max(float(d_2d_m), 1.0)
    G_total = G_0_dbi + 10.0 * np.log10(max(int(B_gain), 1))
    noise_dbm = N0_dbm_per_hz + 10.0 * np.log10(BW_hz) + NF_db

    h_BS_p = h_BS - 1.0
    h_UT_p = h_UT - 1.0
    d_bp = 4.0 * h_BS_p * h_UT_p * (f_ghz * 1e9) / c

    if d_2d_m <= 18.0:
        p_los = 1.0
    else:
        p_los = (18.0 / d_2d_m) + np.exp(-d_2d_m / 36.0) * (1.0 - 18.0 / d_2d_m)
    p_los = float(np.clip(p_los, 0.0, 1.0))
    p_nlos = 1.0 - p_los

    d_3d = np.sqrt(d_2d_m**2 + (h_BS - h_UT)**2)

    if d_2d_m <= d_bp:
        pl_l = 32.4 + 21.0 * np.log10(d_3d) + 20.0 * np.log10(f_ghz)
    else:
        pl_l = (
            32.4 + 40.0 * np.log10(d_3d) + 20.0 * np.log10(f_ghz)
            - 9.5 * np.log10(d_bp**2 + (h_BS - h_UT)**2)
        )

    pl_n_prime = 35.3 * np.log10(d_3d) + 22.4 + 21.3 * np.log10(f_ghz) - 0.3 * (h_UT - 1.5)
    pl_n = max(pl_l, pl_n_prime)

    sigma_l, sigma_n = 4.0, 7.82
    avg_snr_l_db = P_tx_dbm + G_total - pl_l - noise_dbm
    avg_snr_n_db = P_tx_dbm + G_total - pl_n - noise_dbm

    p_det_l = get_expected_p_det(avg_snr_l_db, sigma_l, gamma_th_lin)
    p_det_n = get_expected_p_det(avg_snr_n_db, sigma_n, gamma_th_lin)
    return float(np.clip(p_los * p_det_l + p_nlos * p_det_n, 0.0, 1.0))


def p_det_uma(d_2d_m, f_ghz, BW_hz, B_gain, h_BS=25.0, h_UT=1.5):
    d_2d_m = max(float(d_2d_m), 1.0)
    G_total = G_0_dbi + 10.0 * np.log10(max(int(B_gain), 1))
    noise_dbm = N0_dbm_per_hz + 10.0 * np.log10(BW_hz) + NF_db
    d_3d = np.sqrt(d_2d_m**2 + (h_BS - h_UT)**2)

    if d_2d_m <= 18.0:
        p_los = 1.0
    else:
        p_los = (18.0 / d_2d_m) + np.exp(-d_2d_m / 63.0) * (1.0 - 18.0 / d_2d_m)
    p_los = float(np.clip(p_los, 0.0, 1.0))
    p_nlos = 1.0 - p_los

    h_BS_p = h_BS - 1.0
    h_UT_p = h_UT - 1.0
    d_bp = 4.0 * h_BS_p * h_UT_p * (f_ghz * 1e9) / c

    if d_2d_m <= d_bp:
        pl_l = 28.0 + 22.0 * np.log10(d_3d) + 20.0 * np.log10(f_ghz)
    else:
        pl_l = (
            28.0 + 40.0 * np.log10(d_3d) + 20.0 * np.log10(f_ghz)
            - 9.0 * np.log10(d_bp**2 + (h_BS - h_UT)**2)
        )
    sigma_l = 4.0

    pl_n_prime = 13.54 + 39.08 * np.log10(d_3d) + 20.0 * np.log10(f_ghz) - 0.6 * (h_UT - 1.5)
    pl_n = max(pl_l, pl_n_prime)
    sigma_n = 6.0

    avg_snr_l_db = P_tx_dbm + G_total - pl_l - noise_dbm
    avg_snr_n_db = P_tx_dbm + G_total - pl_n - noise_dbm

    p_det_l = get_expected_p_det(avg_snr_l_db, sigma_l, gamma_th_lin)
    p_det_n = get_expected_p_det(avg_snr_n_db, sigma_n, gamma_th_lin)
    return float(np.clip(p_los * p_det_l + p_nlos * p_det_n, 0.0, 1.0))


def get_p_det_fn(model_name: str):
    if model_name == "RMa":
        return p_det_rma
    if model_name == "UMi":
        return p_det_umi
    if model_name == "UMa":
        return p_det_uma
    raise ValueError(f"Unsupported model_name: {model_name}")
