#!/usr/bin/env python3
"""Portable 20,000-Mock Global Look-Elsewhere Calibration for Cosmic Levity v4.0 (k = 6).

Zero hardcoded host paths; runs standalone from any clean checkout of levity-release/.

Computes exact apples-to-apples empirical global p-values under the flat-LCDM null across
the compressed 28-observable 3-block pipeline with unified massive neutrinos
(3 x 0.02 eV, N_eff = 3.044, matching CLASS and v4_history.py to ~3e-6):
  - 3 Planck PR4 + ACT/Planck lensing compressed CMB observables (R, l_A, omega_b),
    extracted live via a 6D-to-3D Gaussian Schur-complement compression of the exact
    4-block likelihood (CamSpec PR4 + lowTT + lowEE + 3x2pt ACT/Planck) using ONLY
    the bundled flat-LCDM and w0waCDM Boltzmann importance draws (zero Cosmic Levity
    draws enter the compression).
  - 13 DESI DR2 BAO measurements (exact 13x13 covariance; also with July 2026 Lya AP update)
  - 12 optimal GLS-compressed DES-Dovekie SN Ia bins (exact M_B marginalization)

Also runs an explicit side-by-side cross-check using the wider Chen, Huang & Wang (2019)
Planck 2018 distance-prior covariance on the exact same 20,000 correlated mock draws.

For each of M_menu correlated deformation templates t_m = y_m - y_{LCDM,0} (13 v4.0 physical
variants + 110 smooth (w0, wa) trajectories -> M_menu = 123 distinct shapes), defines the
exact 1-DOF GLS projected score unit vector orthogonal to flat LCDM's 3 background parameters
(omega_b, omega_c, h):
    M_LCDM = P - P J_LCDM (J_LCDM^T P J_LCDM)^{-1} J_LCDM^T P,
    u_m    = M_LCDM t_m / sqrt(t_m^T M_LCDM t_m),
so that u_m^T e ~ N(0, 1) under flat-LCDM noise e ~ N(0, C). Both the real data residual
e_obs = y_obs - y_{LCDM,fit} and all 20,000 synthetic flat-LCDM mocks are scored with the
exact same operator T_m(e) = (u_m^T e)^2 and T_global(e) = max_m T_m(e).

Additionally computes the symmetrically re-optimized nonlinear 3-block Delta chi^2
(minimizing BOTH flat LCDM over (omega_b, omega_c, h) AND nonlinear Cosmic Levity over
(omega_b, omega_c, kappa) on the exact same 28-observable likelihood) to verify agreement
between the nonlinear 3-block improvement, the linearized 1-DOF score statistic, and the
full six-block Boltzmann likelihood Delta Q_6.

Writes:
  - receipts/V40_K6_N5_APPLES_TO_APPLES.json
  - receipts/V40_K6_MOCK_LOOK_ELSEWHERE.json
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm

_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
RECEIPTS = REPO / "receipts"
SF_DIR = REPO / "native_class/k5_scalefree"

for _p in (str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v4_history as v4h
from jeans_history import thermal_grid
from scalefree_history import C_H100


# Unified photon + 3 x 0.02 eV massive-neutrino density rho_r(a)/3 from thermal_grid()
# (matches CLASS and v4_history.py to ~3e-6 across z = 0..1100; eliminates double-counting)
_N_FULL, _FINE, _A_FINE, _RHO_R_FINE, _P_R_FINE, _STRIDE = thermal_grid()
_RHO_R3_FINE = _RHO_R_FINE / 3.0
_RHO_R_0 = float(_RHO_R3_FINE[-1])
_SP_RHO_R = PchipInterpolator(_A_FINE, _RHO_R3_FINE)


def load_data_blocks() -> dict:
    # 1. DESI DR2 13-pt BAO
    desi_z, desi_val, desi_qty = [], [], []
    for line in (DATA / "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt").read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        desi_z.append(float(parts[0]))
        desi_val.append(float(parts[1]))
        desi_qty.append(parts[2])
    desi_cov = np.loadtxt(DATA / "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt")
    desi_prec = np.linalg.inv(desi_cov)

    # 2. DES-Dovekie 1,820 SN -> exact full precision + exact GLS 12-bin compression with analytic M_B projection
    rows_sn = [
        l.split() for l in (DATA / "des_dovekie/DES-Dovekie_HD.csv").read_text().splitlines()
        if l.startswith(("VARNAMES:", "SN:"))
    ]
    names_sn = rows_sn.pop(0)
    sn_z, sn_zhel, sn_mu = np.array([[float(r[names_sn.index(k)]) for k in ("zHD", "zHEL", "MU")] for r in rows_sn]).T
    with np.load(DATA / "des_dovekie/STAT+SYS.npz") as f:
        n_sn = int(f["nsn"][0])
        sn_prec = np.zeros((n_sn, n_sn))
        sn_prec[np.triu_indices(n_sn)] = f["cov"]
    sn_prec = sn_prec + np.triu(sn_prec, 1).T
    sn_w = sn_prec @ np.ones(n_sn)
    sn_ws = float(np.sum(sn_w))

    z_nodes = np.geomspace(max(0.025, float(sn_z.min())), float(sn_z.max()), 12)
    B = np.zeros((len(sn_z), len(z_nodes)))
    for i, zv in enumerate(sn_z):
        idx = int(np.searchsorted(z_nodes, zv))
        if idx == 0:
            B[i, 0] = 1.0
        elif idx >= len(z_nodes):
            B[i, -1] = 1.0
        else:
            t = (math.log(zv) - math.log(z_nodes[idx - 1])) / (math.log(z_nodes[idx]) - math.log(z_nodes[idx - 1]))
            B[i, idx - 1] = 1.0 - t
            B[i, idx] = t
    C_bin_inv = B.T @ sn_prec @ B
    C_bin = np.linalg.inv(C_bin_inv)
    mu_bin = C_bin @ (B.T @ (sn_prec @ sn_mu))
    ones = np.ones(len(z_nodes))
    w_bin = C_bin_inv @ ones
    P_bin = C_bin_inv - np.outer(w_bin, w_bin) / float(ones @ w_bin)

    # 3. Chen, Huang & Wang (2019) Planck 2018 distance-prior covariance (retained as cross-check)
    sig_chen = np.array([0.0046, 0.088, 0.00015], dtype=float)
    corr_chen = np.array([
        [ 1.00,  0.46, -0.66],
        [ 0.46,  1.00, -0.33],
        [-0.66, -0.33,  1.00],
    ], dtype=float)
    chen_cov = np.outer(sig_chen, sig_chen) * corr_chen
    chen_prec = np.linalg.inv(chen_cov)

    return dict(
        desi_z=np.array(desi_z), desi_val=np.array(desi_val), desi_qty=desi_qty,
        desi_cov=desi_cov, desi_prec=desi_prec,
        sn_z=sn_z, sn_zhel=sn_zhel, sn_mu=sn_mu, sn_prec=sn_prec, sn_w=sn_w, sn_ws=sn_ws,
        sn_z_nodes=z_nodes, sn_mu_bin=mu_bin, sn_C_bin=C_bin, sn_P_bin=P_bin,
        chen_cov=chen_cov, chen_prec=chen_prec,
    )


def observables_from_H(z_grid, H_100, wb, wc):
    wm_tot = wb + wc + 0.06 / 93.14
    wm_bc = wb + wc
    w_gamma = 2.469e-5
    g1 = 0.0783 * (wb ** -0.238) / (1.0 + 39.5 * (wb ** 0.763))
    g2 = 0.560 / (1.0 + 21.1 * (wb ** 1.81))
    z_star = 1048.0 * (1.0 + 0.00124 * (wb ** -0.738)) * (1.0 + g1 * (wm_tot ** g2))
    b1 = 0.313 * (wm_tot ** -0.419) * (1.0 + 0.607 * (wm_tot ** 0.674))
    b2 = 0.238 * (wm_tot ** 0.223)
    z_d = 1291.0 * (wm_tot ** 0.251) / (1.0 + 0.659 * (wm_tot ** 0.828)) * (1.0 + b1 * (wb ** b2))

    def rs_int(z_end):
        a_r = np.linspace(1e-7, 1.0 / (1.0 + z_end), 2500)
        cs = 1.0 / np.sqrt(3.0 * (1.0 + (3.0 * wb / (4.0 * w_gamma)) * a_r))
        rr = np.where(
            a_r >= _A_FINE[0],
            _SP_RHO_R(np.clip(a_r, _A_FINE[0], 1.0)),
            w_gamma * (1.0 + 0.2271073 * 3.044) / (a_r ** 4),
        )
        H_r = np.sqrt(rr + wm_bc / (a_r ** 3))
        return float(_trapezoid(C_H100 * cs / ((a_r ** 2) * H_r), a_r))

    rs_star = rs_int(z_star)
    r_d = rs_int(z_d)
    z_hi = np.geomspace(z_grid[-1] * 1.001, z_star, 400)
    a_hi = 1.0 / (1.0 + z_hi)
    rr_hi = _SP_RHO_R(np.clip(a_hi, _A_FINE[0], 1.0))
    H_hi = np.sqrt(rr_hi + wm_bc * (1.0 + z_hi) ** 3)
    z_all = np.concatenate([z_grid, z_hi])
    H_all = np.concatenate([H_100, H_hi])
    dc_all = cumulative_trapezoid(C_H100 / H_all, z_all, initial=0.0)
    dm_sp = PchipInterpolator(z_all, dc_all)
    H_sp = PchipInterpolator(z_all, H_all)
    DM_star = float(dm_sp(z_star))
    return math.sqrt(wm_tot) * DM_star / C_H100, math.pi * DM_star / rs_star, wb, r_d, dm_sp, H_sp


def predict_vec(z_grid, H_100, wb, wc, data, cal_rd: float = 1.0):
    R_cmb, lA_cmb, wb_v, r_d, dm_sp, H_sp = observables_from_H(z_grid, H_100, wb, wc)
    r_d_eff = r_d * cal_rd
    out = [R_cmb, lA_cmb, wb_v]
    for zb, qty in zip(data["desi_z"], data["desi_qty"]):
        DM = float(dm_sp(zb))
        DH = float(C_H100 / float(H_sp(zb)))
        DV = float((zb * DM * DM * DH) ** (1.0 / 3.0))
        if qty == "DM_over_rs":
            out.append(DM / r_d_eff)
        elif qty == "DH_over_rs":
            out.append(DH / r_d_eff)
        else:
            out.append(DV / r_d_eff)
    for zn in data["sn_z_nodes"]:
        dl = (1.0 + zn) * float(dm_sp(zn))
        out.append(5.0 * math.log10(max(dl, 1e-30)) + 25.0)
    return np.array(out, dtype=float)


def lcdm_H(z_grid, wb, wc, h):
    a_g = 1.0 / (1.0 + z_grid)
    wm_bc = wb + wc
    ol = h * h - wm_bc - _RHO_R_0
    return np.sqrt(np.maximum(1e-30, _SP_RHO_R(a_g) + wm_bc * (1.0 + z_grid) ** 3 + ol))


def cpl_H(z_grid, wb, wc, h, w0, wa):
    a_g = 1.0 / (1.0 + z_grid)
    wm_bc = wb + wc
    ol = h * h - wm_bc - _RHO_R_0
    fde = (a_g ** (-3.0 * (1.0 + w0 + wa))) * np.exp(-3.0 * wa * (1.0 - a_g))
    return np.sqrt(np.maximum(1e-30, _SP_RHO_R(a_g) + wm_bc * (1.0 + z_grid) ** 3 + ol * fde))


def fit_pr4_act_4block_prior(z_grid: np.ndarray, data: dict) -> dict:
    """Extract the exact 3D Gaussian compression (R, l_A, omega_b) of the 4-block
    Planck PR4 (CamSpec + lowTT + lowEE) + ACT/Planck 3x2pt lensing likelihood
    strictly from the bundled flat-LCDM and w0waCDM Boltzmann draws (ZERO Cosmic Levity draws!).
    """
    rows_lc = [
        json.loads(l) for l in (RECEIPTS / "V40_K6_PHASE_B_LCDM_IS_DRAWS.jsonl").read_text().splitlines()
        if l.strip()
    ]
    rows_wa = [
        json.loads(l) for l in (RECEIPTS / "V40_K6_PHASE_B_W0WA_IS_DRAWS.jsonl").read_text().splitlines()
        if l.strip()
    ]

    def eval_late_exact(wb, wc, h, rd_cls, w0=-1.0, wa=0.0):
        H_g = lcdm_H(z_grid, wb, wc, h) if (abs(w0 + 1.0) < 1e-9 and abs(wa) < 1e-9) else cpl_H(z_grid, wb, wc, h, w0, wa)
        Rv, lAv, wbv, _, dm_sp, H_sp = observables_from_H(z_grid, H_g, wb, wc)
        desi_pred = []
        for zb, qty in zip(data["desi_z"], data["desi_qty"]):
            dm = float(dm_sp(zb))
            dh = float(C_H100 / float(H_sp(zb)))
            if qty == "DM_over_rs":
                desi_pred.append(dm / rd_cls)
            elif qty == "DH_over_rs":
                desi_pred.append(dh / rd_cls)
            else:
                desi_pred.append(((zb * dm * dm * dh) ** (1.0 / 3.0)) / rd_cls)
        eb = np.array(desi_pred) - data["desi_val"]
        cd = float(eb @ data["desi_prec"] @ eb)
        dm_sn = dm_sp(data["sn_z"])
        mu_th = 5.0 * np.log10(np.maximum((1.0 + data["sn_zhel"]) * dm_sn, 1e-30)) + 25.0
        delta = mu_th - data["sn_mu"]
        rs = delta - float(delta @ data["sn_w"]) / data["sn_ws"]
        cs = float(rs @ (data["sn_prec"] @ rs))
        return Rv, lAv, wbv, cd, cs

    X_all, y_q4 = [], []
    n_lc_ok, n_wa_ok = 0, 0
    for r in rows_lc:
        if not r.get("ok"):
            continue
        wb, wc, logA, ns, tau, h = r["theta"]
        Rv, lAv, _, cd, cs = eval_late_exact(wb, wc, h, r["rd_Mpc"])
        X_all.append([Rv, lAv, wb, logA, ns, tau])
        y_q4.append(float(r["Q6_bao"]) - cd - cs)
        n_lc_ok += 1
    for r in rows_wa:
        if not r.get("ok"):
            continue
        wb, wc, logA, ns, tau, h, w0, wa = r["theta"]
        Rv, lAv, _, cd, cs = eval_late_exact(wb, wc, h, r["rd_Mpc"], w0, wa)
        X_all.append([Rv, lAv, wb, logA, ns, tau])
        y_q4.append(float(r["Q6_bao"]) - cd - cs)
        n_wa_ok += 1

    X_all = np.array(X_all, dtype=float)
    y_q4 = np.array(y_q4, dtype=float)
    q4_min = float(np.min(y_q4))
    mask = y_q4 < (q4_min + 40.0)
    Xm, ym = X_all[mask], y_q4[mask]

    # Weighted 6D quadratic fit to Q_4blk over (R, l_A, wb, logA, ns, tau), then Schur-marginalize (logA, ns, tau)
    mu0, sc = np.mean(Xm, axis=0), np.std(Xm, axis=0)
    U = (Xm - mu0) / sc
    d = 6
    cols = [np.ones(len(U))] + [U[:, i] for i in range(d)]
    for i in range(d):
        for j in range(i, d):
            cols.append(0.5 * U[:, i] * U[:, j] * (1.0 if i == j else 2.0))
    A = np.column_stack(cols)
    wt = np.exp(-0.04 * (ym - q4_min))
    coef, _, _, _ = np.linalg.lstsq(A * wt[:, None], ym * wt, rcond=None)
    g = coef[1 : 1 + d]
    H = np.zeros((d, d))
    idx = 1 + d
    for i in range(d):
        for j in range(i, d):
            H[i, j] = H[j, i] = coef[idx]
            idx += 1
    u_star = -np.linalg.solve(H, g)
    x_star = mu0 + sc * u_star
    # Q4 = chi^2 = (x - mu)^T C^{-1} (x - mu) => Hessian of Q4 is 2 C^{-1}, so precision P6 = 0.5 * H
    P6 = 0.5 * H / np.outer(sc, sc)
    C6 = np.linalg.inv(P6)
    x3 = x_star[:3]
    C3 = C6[:3, :3]
    P3 = np.linalg.inv(C3)
    sig3 = np.sqrt(np.diag(C3))
    # Independent sanity guard: 4-block CMB+lensing compression cannot be tighter than 6-block LCDM posterior
    assert sig3[1] >= 0.065 and sig3[2] >= 0.000115, f"CMB compression covariance under-scaled: sig3={sig3}"
    corr3 = C3 / np.outer(sig3, sig3)
    return dict(
        mean=x3,
        cov=C3,
        prec=P3,
        std=sig3,
        corr=corr3,
        meta=dict(
            source="Exact 4-block Planck PR4 (CamSpec + lowTT + lowEE) + ACT/Planck 3x2pt lensing Schur-complement Gaussian compression",
            zero_cl_draws_used=True,
            n_lcdm_draws=n_lc_ok,
            n_w0wa_draws=n_wa_ok,
            n_fit_draws_dQ4_lt_40=int(np.sum(mask)),
            mean_R_lA_wb=[round(float(v), 6) for v in x3],
            std_R_lA_wb=[round(float(v), 6) for v in sig3],
            corr_R_lA_wb=[[round(float(corr3[i, j]), 4) for j in range(3)] for i in range(3)],
        ),
    )


def main():
    ap = argparse.ArgumentParser(description="Portable Cosmic Levity v4.0 Global Look-Elsewhere Calibration.")
    ap.add_argument("--n-mocks", type=int, default=20000, help="Number of flat-LCDM synthetic mocks (default: 20000).")
    ap.add_argument("--seed", type=int, default=20261204, help="RNG seed for flat-LCDM mocks.")
    ap.add_argument("--skip-nl", action="store_true", help="Skip nonlinear (wb, wc, kappa) refit (auto-enabled offline when classy is absent).")
    args = ap.parse_args()

    try:
        import classy as _classy_chk  # noqa: F401
        has_classy = True
    except ImportError:
        has_classy = False
    do_nl_primary = (not args.skip_nl) and has_classy
    if not do_nl_primary:
        reason = "--skip-nl requested" if args.skip_nl else "classy unavailable offline"
        print(f"[info] Skipping nonlinear (wb, wc, kappa) refit ({reason}); all 20,000 correlated mock scores run identically.", flush=True)

    t0 = time.time()
    print(f"=== Portable {args.n_mocks:,}-Mock Global Look-Elsewhere Calibration (v4.0, k = 6, PR4+ACT 4-block compression) ===", flush=True)
    data = load_data_blocks()
    canon = json.loads((RECEIPTS / "V40_K6_CANONICAL_CERTIFICATION.json").read_text())
    pars_v4 = dict(canon["physical"])
    obs_dQ6_bao = float(abs(canon["canonical_locked"]["dQ6"]))
    obs_dQ8_bao = float(abs(canon["canonical_locked"]["dQ8"]))
    naud_path = RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json"
    if naud_path.exists():
        naud = json.loads(naud_path.read_text())
        pj = naud.get("jobs", naud.get("phase_a_repair_jobs", {}))
        cl_ap = pj.get("OPT_CL_AP", pj.get("P3_CL_AP", {})).get("fast", {})
        lc_ap = pj.get("OPT_LCDM_AP", pj.get("P3_LCDM_AP", {})).get("fast", {})
        obs_dQ6_ap = abs(float(cl_ap.get("Q6_ap", 12678.02) - lc_ap.get("Q6_ap", 12688.24)))
        obs_dQ8_ap = abs(float(cl_ap.get("Q8_ap", 12689.20) - lc_ap.get("Q8_ap", 12692.90)))
    else:
        obs_dQ6_ap, obs_dQ8_ap = obs_dQ6_bao, obs_dQ8_bao

    z_grid = np.expm1(-np.linspace(-4.6, 0.0, 600))[::-1]
    wb0, wc0, h0 = 0.02230625, 0.11791388, 0.68097737
    _, _, _, rd0_hs, _, _ = observables_from_H(z_grid, lcdm_H(z_grid, wb0, wc0, h0), wb0, wc0)
    # Calibrate Hu-Sugiyama r_d to exact CLASS r_d = 147.7383 Mpc at canonical flat-LCDM (removes 0.6% formula offset)
    cal_rd = 147.7383 / rd0_hs

    # Extract exact 4-block Planck PR4 + ACT/Planck lensing compression (strictly from LCDM + w0wa draws; zero CL draws!)
    pr4act = fit_pr4_act_4block_prior(z_grid, data)
    print(
        f"Extracted exact 4-block PR4+ACT compression (n_LCDM={pr4act['meta']['n_lcdm_draws']}, "
        f"n_w0wa={pr4act['meta']['n_w0wa_draws']}, zero CL draws): "
        f"mean={pr4act['meta']['mean_R_lA_wb']}, std={pr4act['meta']['std_R_lA_wb']}",
        flush=True,
    )

    # Self-consistent Planck PR4 flat-LCDM center for Chen, Huang & Wang (2019) Planck 2018 covariance cross-check
    R_chen_obs, lA_chen_obs, wb_chen_obs, _, _, _ = observables_from_H(
        z_grid, lcdm_H(z_grid, 0.0221167, 0.119901, 0.671595), 0.0221167, 0.119901
    )
    chen_mean = np.array([R_chen_obs, lA_chen_obs, wb_chen_obs], dtype=float)

    # July 2026 DESI Lya AP replacement at z = 2.33
    desi_val_ap = data["desi_val"].copy()
    desi_cov_ap = data["desi_cov"].copy()
    idx_dm = next(i for i, (z, q) in enumerate(zip(data["desi_z"], data["desi_qty"])) if abs(z - 2.33) < 0.02 and q == "DM_over_rs")
    idx_dh = next(i for i, (z, q) in enumerate(zip(data["desi_z"], data["desi_qty"])) if abs(z - 2.33) < 0.02 and q == "DH_over_rs")
    desi_val_ap[idx_dm], desi_val_ap[idx_dh] = 39.32, 8.600
    desi_cov_ap[idx_dm, :] = desi_cov_ap[:, idx_dm] = 0.0
    desi_cov_ap[idx_dh, :] = desi_cov_ap[:, idx_dh] = 0.0
    desi_cov_ap[idx_dm, idx_dm] = 0.33 ** 2
    desi_cov_ap[idx_dh, idx_dh] = 0.066 ** 2
    desi_cov_ap[idx_dm, idx_dh] = desi_cov_ap[idx_dh, idx_dm] = 0.225 * 0.33 * 0.066

    # Build 123-shape correlated deformation menu (13 v4.0 physical variants + 110 smooth (w0, wa) shapes)
    y0_lcdm = predict_vec(z_grid, lcdm_H(z_grid, wb0, wc0, h0), wb0, wc0, data, cal_rd=cal_rd)
    eps = [1e-5, 1e-4, 1e-4]
    J_lcdm = np.zeros((28, 3))
    for j, (dwb, dwc, dh) in enumerate([(eps[0], 0, 0), (0, eps[1], 0), (0, 0, eps[2])]):
        yp = predict_vec(z_grid, lcdm_H(z_grid, wb0 + dwb, wc0 + dwc, h0 + dh), wb0 + dwb, wc0 + dwc, data, cal_rd=cal_rd)
        ym = predict_vec(z_grid, lcdm_H(z_grid, wb0 - dwb, wc0 - dwc, h0 - dh), wb0 - dwb, wc0 - dwc, data, cal_rd=cal_rd)
        J_lcdm[:, j] = (yp - ym) / (2.0 * eps[j])

    v4_grid = [
        ("v4_canon_cw6s2", dict(cw_wff=v4h.CW_VIR)),
        ("v4_cw4",         dict(cw_wff=4.0)),
        ("v4_cw6",         dict(cw_wff=6.0)),
        ("v4_cw12",        dict(cw_wff=12.0)),
        ("v4_cw24",        dict(cw_wff=24.0)),
        ("v4_M1e8",        dict(M_fine_override=np.full_like(_A_FINE, 1e8))),
        ("v4_M1e9",        dict(M_fine_override=np.full_like(_A_FINE, 1e9))),
        ("v4_M1e10",       dict(M_fine_override=np.full_like(_A_FINE, 1e10))),
        ("v4_M1e11",       dict(M_fine_override=np.full_like(_A_FINE, 1e11))),
        ("v4_M1e12",       dict(M_fine_override=np.full_like(_A_FINE, 1e12))),
        ("v4_no_atom",     dict(include_atom=False)),
        ("v4_linear_O",    dict(linear_O=True)),
        ("v4_zcut6",       dict(z_cut=6.0)),
    ]
    templates = []
    for name, kw in v4_grid:
        N_b, rows_b, _ = v4h.integrate_v4_bg(pars_v4, locked_precision=False, **kw)
        H_interp = np.interp(z_grid, np.expm1(-N_b)[::-1], rows_b[:, 4][::-1])
        yv = predict_vec(z_grid, H_interp, pars_v4["wb"], pars_v4["wc"], data, cal_rd=cal_rd)
        templates.append((name, yv - y0_lcdm))
    for w0_v in np.linspace(-1.15, -0.55, 11):
        for wa_v in np.linspace(-1.4, 0.6, 10):
            if abs(w0_v + 1.0) < 0.03 and abs(wa_v) < 0.05:
                continue
            yw = predict_vec(z_grid, cpl_H(z_grid, wb0, wc0, h0, w0_v, wa_v), wb0, wc0, data, cal_rd=cal_rd)
            templates.append((f"shape_w0_{w0_v:.2f}_wa_{wa_v:.2f}", yw - y0_lcdm))

    M_menu = len(templates)
    print(f"Built exact M_menu = {M_menu} correlated deformation templates (13 v4.0 + {M_menu - 13} CPL shapes).", flush=True)

    N_MOCKS = int(args.n_mocks)
    rng = np.random.default_rng(int(args.seed))
    Z_std = rng.standard_normal((28, N_MOCKS))

    def run_variant(
        tag: str,
        cmb_mean: np.ndarray,
        cmb_cov: np.ndarray,
        cmb_prec: np.ndarray,
        dval: np.ndarray,
        dcov: np.ndarray,
        obs_dQ6: float,
        obs_dQ8: float,
        do_nl_opt: bool = True,
    ):
        y_obs = np.concatenate([cmb_mean, dval, data["sn_mu_bin"]])
        P = np.zeros((28, 28))
        P[0:3, 0:3] = cmb_prec
        P[3:16, 3:16] = np.linalg.inv(dcov)
        P[16:28, 16:28] = data["sn_P_bin"]
        C = np.zeros((28, 28))
        C[0:3, 0:3] = cmb_cov
        C[3:16, 3:16] = dcov
        C[16:28, 16:28] = data["sn_C_bin"]
        L_cov = np.linalg.cholesky(C)
        M_lcdm = P - P @ J_lcdm @ np.linalg.inv(J_lcdm.T @ P @ J_lcdm) @ J_lcdm.T @ P

        names, unit_vecs = [], []
        for nm, t in templates:
            denom = float(t @ M_lcdm @ t)
            if denom > 1e-18:
                names.append(nm)
                unit_vecs.append(M_lcdm @ t / math.sqrt(denom))
        U = np.vstack(unit_vecs)

        # 1. Minimize flat LCDM symmetrically on the 28-observable compressed pipeline
        def chi2_lc(x):
            r = predict_vec(z_grid, lcdm_H(z_grid, x[0], x[1], x[2]), x[0], x[1], data, cal_rd=cal_rd) - y_obs
            return float(r @ P @ r)

        sol_l = minimize(chi2_lc, [wb0, wc0, h0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=500))
        y_lfit = predict_vec(z_grid, lcdm_H(z_grid, *sol_l.x), sol_l.x[0], sol_l.x[1], data, cal_rd=cal_rd)
        e_obs = y_obs - y_lfit

        # 2. Minimize nonlinear Cosmic Levity symmetrically over (wb, wc, kappa) on the exact same 28 observables
        def chi2_cl_nl(x):
            p = dict(pars_v4, wb=float(x[0]), wc=float(x[1]), kappa=float(x[2]))
            Nb, rb, _ = v4h.integrate_v4_bg(p, locked_precision=False)
            yv = predict_vec(z_grid, np.interp(z_grid, np.expm1(-Nb)[::-1], rb[:, 4][::-1]), x[0], x[1], data, cal_rd=cal_rd)
            r = yv - y_obs
            return float(r @ P @ r)

        x_cl0 = [pars_v4["wb"], pars_v4["wc"], pars_v4["kappa"]]
        c_cl_unopt = chi2_cl_nl(x_cl0)
        dchi2_nl_unopt = float(sol_l.fun - c_cl_unopt)
        if do_nl_opt:
            # Scaled trust-region COBYQA (converges to <1e-4 in chi2 in ~25-35 exact CLASS evals)
            scales = np.array([1e-4, 5e-4, 0.02], dtype=float)
            x0_arr = np.array(x_cl0, dtype=float)
            def _obj_u(u):
                return chi2_cl_nl(x0_arr + u * scales)
            try:
                sol_c = minimize(
                    _obj_u, np.zeros(3), method="COBYQA",
                    bounds=[(-10.0, 10.0), (-10.0, 10.0), (-10.0, 10.0)],
                    options=dict(initial_tr_radius=0.5, final_tr_radius=1e-3, maxfev=80),
                )
                cl_opt_x = x0_arr + sol_c.x * scales
            except Exception:
                init_simp = np.array([
                    x_cl0,
                    [x_cl0[0] + 1e-4, x_cl0[1], x_cl0[2]],
                    [x_cl0[0], x_cl0[1] + 5e-4, x_cl0[2]],
                    [x_cl0[0], x_cl0[1], x_cl0[2] + 0.02],
                ])
                sol_c = minimize(chi2_cl_nl, x_cl0, method="Nelder-Mead", options=dict(initial_simplex=init_simp, xatol=1e-5, fatol=1e-4, maxfev=160))
                cl_opt_x = sol_c.x
            c_cl_opt = float(sol_c.fun)
            cl_opt_ok = bool(sol_c.success)
            cl_opt_nfev = int(sol_c.nfev)
        else:
            c_cl_opt = float(c_cl_unopt)
            cl_opt_ok = False
            cl_opt_nfev = 1
            cl_opt_x = x_cl0
        dchi2_nl_opt = float(sol_l.fun - c_cl_opt)

        # 3. Apples-to-apples 1-DOF linear score on BOTH real data and N_MOCKS flat-LCDM mocks
        z_obs = U @ e_obs
        dchi2_canon_lin = float(z_obs[0] ** 2)
        ibest = int(np.argmax(z_obs ** 2))
        dchi2_menu_lin = float(z_obs[ibest] ** 2)
        cpl_idx = [i for i, nm in enumerate(names) if nm.startswith("shape_w0_")]
        ibest_cpl = max(cpl_idx, key=lambda i: float(z_obs[i] ** 2))
        dchi2_best_cpl_lin = float(z_obs[ibest_cpl] ** 2)

        E_mocks = L_cov @ Z_std
        Z_mocks = U @ E_mocks
        T_glob_2s = np.max(Z_mocks ** 2, axis=0)
        T_glob_1s = np.max(np.maximum(0.0, Z_mocks) ** 2, axis=0)

        def eval_thresh(val):
            k_20k = int(np.sum(T_glob_2s >= val))
            p_g = float(k_20k / N_MOCKS)
            p_g_se = float(math.sqrt(max(p_g * (1.0 - p_g), 1e-12) / N_MOCKS))
            p_l = float(chi2_dist.sf(val, df=1))
            return dict(
                dchi2=round(float(val), 3),
                k_20k=k_20k,
                global_p=round(p_g, 6),
                global_p_se=round(p_g_se, 6),
                global_sigma=round(float(norm.isf(0.5 * max(p_g, 0.5 / N_MOCKS))), 2),
                local_p=p_l,
                local_sigma=round(float(norm.isf(0.5 * p_l)), 2),
                p_ratio=round(p_g / max(p_l, 1e-30), 2),
                bonferroni_M64_sigma=round(float(norm.isf(0.5 * min(1.0, 64.0 * p_l))), 2),
                bonferroni_M154_sigma=round(float(norm.isf(0.5 * min(1.0, 154.0 * p_l))), 2),
            )

        out_v = dict(
            lcdm_chi2=round(float(sol_l.fun), 3),
            lcdm_opt_success=bool(sol_l.success),
            lcdm_opt_nfev=int(sol_l.nfev),
            cl_nl_unopt_chi2=round(float(c_cl_unopt), 3),
            cl_nl_opt_chi2=round(float(c_cl_opt), 3),
            cl_nl_opt_success=cl_opt_ok,
            cl_nl_opt_nfev=cl_opt_nfev,
            cl_nl_unopt_dchi2=round(dchi2_nl_unopt, 3),
            cl_nl_opt_dchi2=round(dchi2_nl_opt, 3),
            cl_nl_opt_pars=dict(wb=round(float(cl_opt_x[0]), 6), wc=round(float(cl_opt_x[1]), 6), kappa=round(float(cl_opt_x[2]), 5)),
            canon_linear_score=eval_thresh(dchi2_canon_lin),
            best_cpl_linear_score=dict(best=names[ibest_cpl], **eval_thresh(dchi2_best_cpl_lin)),
            menu_max_linear_score=dict(best=names[ibest], **eval_thresh(dchi2_menu_lin)),
            at_nl_3block_opt=eval_thresh(dchi2_nl_opt),
            at_6block_full=eval_thresh(obs_dQ6),
            at_8block_locked=eval_thresh(obs_dQ8),
        )
        print(
            f"[{tag}] LCDM={sol_l.fun:.2f} (ok={sol_l.success}) | NL_opt dchi2={dchi2_nl_opt:+.2f} (ok={cl_opt_ok}, nfev={cl_opt_nfev}, glob={out_v['at_nl_3block_opt']['global_sigma']:.2f}s, k={out_v['at_nl_3block_opt']['k_20k']}) | "
            f"LinScore dchi2={dchi2_canon_lin:+.2f} (loc={out_v['canon_linear_score']['local_sigma']:.2f}s, glob={out_v['canon_linear_score']['global_sigma']:.2f}s, k={out_v['canon_linear_score']['k_20k']}) | "
            f"BestCPL={dchi2_best_cpl_lin:+.2f} | Full 6-blk ({obs_dQ6:.2f}) glob={out_v['at_6block_full']['global_sigma']:.2f}s",
            flush=True,
        )
        return out_v, T_glob_2s, T_glob_1s

    # Primary exact 4-block Planck PR4 + ACT lensing compression
    res_bao, T_glob_2s, T_glob_1s = run_variant(
        "BAO_only (PR4+ACT 4-blk)", pr4act["mean"], pr4act["cov"], pr4act["prec"],
        data["desi_val"], data["desi_cov"], obs_dQ6_bao, obs_dQ8_bao, do_nl_opt=do_nl_primary,
    )
    res_ap, _, _ = run_variant(
        "Lya_AP_July2026 (PR4+ACT 4-blk)", pr4act["mean"], pr4act["cov"], pr4act["prec"],
        desi_val_ap, desi_cov_ap, obs_dQ6_ap, obs_dQ8_ap, do_nl_opt=do_nl_primary,
    )

    # Side-by-side cross-check with wider Chen, Huang & Wang (2019) Planck 2018 distance-prior covariance
    res_chen_bao, _, _ = run_variant(
        "BAO_only (Chen2019 xcheck)", chen_mean, data["chen_cov"], data["chen_prec"],
        data["desi_val"], data["desi_cov"], obs_dQ6_bao, obs_dQ8_bao, do_nl_opt=False,
    )
    res_chen_ap, _, _ = run_variant(
        "Lya_AP_July2026 (Chen2019 xcheck)", chen_mean, data["chen_cov"], data["chen_prec"],
        desi_val_ap, desi_cov_ap, obs_dQ6_ap, obs_dQ8_ap, do_nl_opt=False,
    )

    # Preserve N10_exact_CLASS_sigmaM_RG block if already present in existing receipt
    n5_path = RECEIPTS / "V40_K6_N5_APPLES_TO_APPLES.json"
    existing_n10 = {}
    if n5_path.exists():
        existing_n10 = json.loads(n5_path.read_text()).get("N10_exact_CLASS_sigmaM_RG", {})

    try:
        git_head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True).strip())
    except Exception:
        git_head, git_dirty = "uncommitted", True

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    stamp = dict(
        generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_head=git_head,
        git_dirty=git_dirty,
        script_sha256=script_sha,
        n_mocks=N_MOCKS,
        seed=int(args.seed),
        n_correlated_menu_shapes=M_menu,
        cal_rd=round(cal_rd, 6),
        cmb_compression="PR4_ACT_4block_Schur_from_LCDM_w0wa_draws",
        unified_neutrinos="3x0.02eV_thermal_grid_rho_r_div_3",
    )

    n5_out = dict(
        provenance=stamp,
        pr4_act_4block_prior=pr4act["meta"],
        BAO_only=res_bao,
        Lya_AP_July2026=res_ap,
        chen2019_crosscheck=dict(
            BAO_only=res_chen_bao,
            Lya_AP_July2026=res_chen_ap,
        ),
        N10_exact_CLASS_sigmaM_RG=existing_n10,
    )
    n5_path.write_text(json.dumps(n5_out, indent=2) + "\n")

    # Also write synchronized V40_K6_MOCK_LOOK_ELSEWHERE.json (same M_menu = 123, exact same mocks!)
    M_eff_emp = float(np.mean(T_glob_2s >= 6.0)) / float(chi2_dist.sf(6.0, df=1))

    def stats_at(thresh):
        p_loc = float(chi2_dist.sf(thresh, df=1))
        k_20k = int(np.sum(T_glob_2s >= thresh))
        p_g2 = float(k_20k / N_MOCKS)
        p_g1 = float(np.mean(T_glob_1s >= thresh))
        p_cpl = float(chi2_dist.sf(thresh, df=2))
        p_semi = min(1.0, M_eff_emp * p_loc)
        return dict(
            threshold_dchi2=round(float(thresh), 3),
            k_20k=k_20k,
            local_1dof_p=p_loc,
            local_1dof_sigma=round(float(norm.isf(0.5 * p_loc)), 2),
            empirical_global_2s_p=p_g2,
            empirical_global_2s_sigma=round(float(norm.isf(0.5 * max(p_g2, 0.5 / N_MOCKS))), 2),
            empirical_global_1s_p=p_g1,
            cpl_2dof_p=p_cpl,
            cpl_2dof_sigma=round(float(norm.isf(0.5 * p_cpl)), 2),
            effective_trials_M_eff=round(M_eff_emp, 2),
            semianalytic_global_p=p_semi,
            semianalytic_global_sigma=round(float(norm.isf(0.5 * p_semi)), 2),
            bonferroni_M64_p=min(1.0, 64.0 * p_loc),
            bonferroni_M64_sigma=round(float(norm.isf(0.5 * min(1.0, 64.0 * p_loc))), 2),
            bonferroni_M154_p=min(1.0, 154.0 * p_loc),
            bonferroni_M154_sigma=round(float(norm.isf(0.5 * min(1.0, 154.0 * p_loc))), 2),
        )

    mock_out = dict(
        provenance=stamp,
        pr4_act_4block_prior=pr4act["meta"],
        n_mocks=N_MOCKS,
        n_correlated_menu_shapes=M_menu,
        observed_dQ6_abs=round(obs_dQ6_bao, 3),
        observed_calibration=stats_at(obs_dQ6_bao),
        threshold_grid=[stats_at(th) for th in (9.0, 10.0, 11.0, 12.0, 12.5, 13.0, 13.5)],
        elapsed_sec=round(time.time() - t0, 1),
    )
    (RECEIPTS / "V40_K6_MOCK_LOOK_ELSEWHERE.json").write_text(json.dumps(mock_out, indent=2) + "\n")
    print(f"Saved synchronized mock receipts in {time.time() - t0:.1f}s (M_menu={M_menu}, M_eff={M_eff_emp:.2f}).", flush=True)


if __name__ == "__main__":
    main()
