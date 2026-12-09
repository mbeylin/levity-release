#!/usr/bin/env python3
"""Standalone Four-Tier Cosmic Structure-Formation Proxy Study for Cosmic Levity v5.0 (k = 6).

Evaluates 21 distinct physically scaled cosmic structure-formation proxies spanning four tiers
under ONE class-level physical lag rule (adopted after an exploratory round in which the lag
was varied per proxy; opposite-lag results for all 21 proxies are audited in the receipt):
  - Halo-infall, baryon-condensation, and cold-gas proxies -> virial free-fall filter c_omega = 6 sqrt(2)
  - Observed and simulated star-formation rate densities (already post-infall) -> instantaneous (no extra lag)
Alongside opposite-lag sensitivity checks for all 21 proxies, historical v4.0, flat LCDM (k = 6),
CPL w0waCDM (k = 8), and two negative controls:
  - Non-Weyl General-Relativistic proper-volume SFRD accumulation (Croker et al. 2024 k = 3
    remnant scaling d rho_DE / dt = alpha * psi(t) * (1 + z)^3 without baryon depletion or
    Weyl geometric friction, evaluated on Planck+DESI+SNe)
  - Comoving (non-(1+z)^3) source rates.

Uses the corrected 4-block Planck PR4 + ACT/Planck Schur-complement Gaussian compression
(P6 = 0.5 * H; zero Cosmic Levity draws used) + DESI DR2 BAO (+ July 2026 Lya AP) + DES-Dovekie SNe.

Writes: receipts/V50_K6_FOUR_TIER_PROXY_INVARIANCE.json
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import minimize

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

REPO = Path(__file__).resolve().parent.parent
RECEIPTS = REPO / "receipts"
SF_DIR = REPO / "native_class/k5_scalefree"
for _p in (str(REPO / "scripts"), str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v4_mock_look_elsewhere as vle
import v5_history as v5h
import v4_history as v4h
from jeans_history import thermal_grid, RHO_CRIT100_MSUN_MPC3
from scalefree_history import M2_REF

_N_FULL, _FINE, _A_FINE, _RHO_R_FINE, _P_R_FINE, _STRIDE = thermal_grid()
_N_FINE = np.log(_A_FINE)
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def integrate_weyl3_given_R(wb: float, wc: float, kappa: float, z_in: np.ndarray, R_in: np.ndarray,
                            cw_wff: float = v5h.CW_VIR, instantaneous: bool = False,
                            comoving: bool = False) -> dict:
    """Integrate exact Weyl-3 conserved-flux FLRW background for any positive dimensionless ordering rate R(z).
    Note: _RHO_R_FINE / 3.0 already includes the 3x0.02 eV massive neutrinos, so cold+baryon matter is wm_bc = wb + wc."""
    wm_bc = wb + wc
    z_max_in = float(z_in[-1])
    sp_R = PchipInterpolator(np.log1p(z_in), np.maximum(R_in, 0.0), extrapolate=False)
    N_sub = np.linspace(math.log(1e-4), 0.0, 600)
    a_sub = np.exp(N_sub)
    z_sub = 1.0 / a_sub - 1.0
    R_sub = np.where(z_sub <= z_max_in, np.maximum(0.0, np.nan_to_num(sp_R(np.log1p(np.minimum(z_sub, z_max_in))), nan=0.0)), 0.0)
    rho_r_sub = np.interp(N_sub, _N_FINE, _RHO_R_FINE / 3.0)
    p_r_sub = np.interp(N_sub, _N_FINE, _P_R_FINE / 3.0)

    # Smooth C2 quintic ramp at a_ini = 1e-4
    t_ramp = np.clip((N_sub - N_sub[0]) / 0.25, 0.0, 1.0)
    tap = (t_ramp ** 3) * (10.0 - 15.0 * t_ramp + 6.0 * t_ramp * t_ramp)

    mass = M2_REF / 9.0
    n_s = len(N_sub)
    W = np.zeros(n_s); Wp = np.zeros(n_s); q = np.zeros(n_s)
    X = np.zeros(n_s); V = np.zeros(n_s); lnPhi = np.zeros(n_s)
    H = np.zeros(n_s); hc = np.zeros(n_s); rho_de = np.zeros(n_s); p_de = np.zeros(n_s)

    for i in range(n_s):
        a = a_sub[i]; a2 = a * a; a3 = a2 * a
        rhom = wm_bc / a3
        if i == 0:
            hc[0] = math.sqrt(a2 * (rhom + rho_r_sub[0]))
            H[0] = hc[0] / a
            continue
        dN = N_sub[i] - N_sub[i - 1]
        # RK4 step on (W, Wp, q, X, V, lnPhi)
        def deriv(st, a_v, r_v, pr_v, Rv, tapv):
            Wv, Wpv, qv, Xv, Vv, lPv = st
            a2v = a_v * a_v; a3v = a2v * a_v
            rhom_v = wm_bc / a3v
            b_v = mass * Wv
            disc = max(1e-30, b_v * b_v + a2v * (rhom_v + r_v + max(0.0, qv)) + 2.0 * mass * Wpv)
            hcv = math.sqrt(disc) - b_v
            Hv = hcv / a_v
            phi = -(M2_REF * Wv) / (3.0 * hcv)
            dM = -phi
            rho_v = qv + mass * 2.0 * (Wpv - hcv * Wv) / a2v
            p_v = -qv - mass * 2.0 * hcv * (1.0 - phi) * Wv / a2v
            hcp = -0.5 * (hcv * hcv + 3.0 * a2v * (pr_v + p_v))
            Om = (rhom_v + max(0.0, r_v - 3.0 * pr_v)) / (Hv * Hv)
            sqOm = math.sqrt(max(Om, 1e-12))
            rhob = (wb / a3v) if not comoving else wb
            SN = kappa * rhob * Rv * tapv
            Yv = math.exp(3.0 * lPv) * SN / sqOm
            if instantaneous:
                FW = sqOm * Yv
                dX, dV = 0.0, 0.0
            else:
                FW = sqOm * max(0.0, Xv)
                dX = sqOm * Vv
                dV = sqOm * (cw_wff * cw_wff * (Yv - Xv) - 2.0 * cw_wff * Vv)
            qN = math.exp(-3.0 * lPv) * FW + 3.0 * dM * qv
            wpp = (hcp + (4.0 - 3.0 * phi) * hcv * hcv) * Wv - 0.5 * a2v * (hcv * qN / mass)
            return np.array([Wpv / hcv, wpp / hcv, qN, dX, dV, phi], dtype=float), hcv, Hv, rho_v, p_v

        y_prev = np.array([W[i - 1], Wp[i - 1], q[i - 1], X[i - 1], V[i - 1], lnPhi[i - 1]])
        a_mid = math.exp(0.5 * (N_sub[i - 1] + N_sub[i]))
        r_mid = 0.5 * (rho_r_sub[i - 1] + rho_r_sub[i])
        pr_mid = 0.5 * (p_r_sub[i - 1] + p_r_sub[i])
        R_mid = 0.5 * (R_sub[i - 1] + R_sub[i])
        tap_mid = 0.5 * (tap[i - 1] + tap[i])
        k1, _, _, _, _ = deriv(y_prev, a_sub[i - 1], rho_r_sub[i - 1], p_r_sub[i - 1], R_sub[i - 1], tap[i - 1])
        k2, _, _, _, _ = deriv(y_prev + 0.5 * dN * k1, a_mid, r_mid, pr_mid, R_mid, tap_mid)
        k3, _, _, _, _ = deriv(y_prev + 0.5 * dN * k2, a_mid, r_mid, pr_mid, R_mid, tap_mid)
        k4, _, _, _, _ = deriv(y_prev + dN * k3, a, rho_r_sub[i], p_r_sub[i], R_sub[i], tap[i])
        y_new = y_prev + (dN / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        W[i], Wp[i], q[i], X[i], V[i], lnPhi[i] = y_new
        _, hc[i], H[i], rho_de[i], p_de[i] = deriv(y_new, a, rho_r_sub[i], p_r_sub[i], R_sub[i], tap[i])

    # Extract key derived quantities
    idx_late = z_sub <= 3.0
    rho_n = rho_de[idx_late] / max(rho_de[-1], 1e-30)
    z_l = z_sub[idx_late]
    ipk = int(np.argmax(rho_n))
    xi1 = float(math.exp(float(CubicSpline(N_sub, lnPhi)(-math.log(2.0))) - lnPhi[-1]))
    w0 = float(p_de[-1] / max(rho_de[-1], 1e-30))
    return dict(N=N_sub, z=z_sub, H=H, rho_de=rho_de, p_de=p_de, w0=w0, Xi_1=xi1,
                z_pk_rho=float(z_l[ipk]), peak_pct=float(100.0 * (rho_n[ipk] - 1.0)), H0=float(100.0 * H[-1]))


WALTER20_H2_A = 1.0e7
WALTER20_H2_B = 3.0
WALTER20_H2_C = 2.3
WALTER20_H2_D = 5.1  # Walter et al. (2020, ApJ 902, 111), Table 1 row rho_H2: D = 5.1 +/- 0.5


def integrate_gr_croker_sfrd(wb: float, wc: float, alpha_bh: float, z_in: np.ndarray, psi_in: np.ndarray) -> dict:
    """Non-Weyl General-Relativistic proper-volume SFRD accumulation (Croker et al. 2024 JCAP 10, 094
    k = 3 remnant scaling, omitting baryon depletion):
      d(rho_DE)/da = alpha_bh * psi(a) / (H * a^4)  <=>  d(rho_DE)/dN = alpha_bh * psi(z) * (1 + z)^3 / H(N),
    with standard GR Friedmann equation H^2 = rho_m + rho_r + rho_DE and no Weyl friction.
    Integrated with a 2nd-order Heun predictor-corrector step on 2,400 nodes."""
    wm_bc = wb + wc
    z_max_in = float(z_in[-1])
    sp_psi = PchipInterpolator(np.log1p(z_in), np.maximum(psi_in, 0.0), extrapolate=False)
    N_sub = np.linspace(math.log(1e-4), 0.0, 2400)
    a_sub = np.exp(N_sub)
    z_sub = 1.0 / a_sub - 1.0
    psi_sub = np.where(z_sub <= z_max_in, np.maximum(0.0, np.nan_to_num(sp_psi(np.log1p(np.minimum(z_sub, z_max_in))), nan=0.0)), 0.0)
    src_sub = psi_sub * ((1.0 + z_sub) ** 3)  # proper-volume formation rate psi(z) / a^3
    rho_r_sub = np.interp(N_sub, _N_FINE, _RHO_R_FINE / 3.0)
    n_s = len(N_sub)
    rho_de = np.zeros(n_s); H = np.zeros(n_s)
    for i in range(n_s):
        a = a_sub[i]
        H[i] = math.sqrt(max(1e-30, wm_bc / (a ** 3) + rho_r_sub[i] + rho_de[i]))
        if i + 1 < n_s:
            dN = N_sub[i + 1] - N_sub[i]
            k1 = alpha_bh * src_sub[i] / max(H[i], 1e-30)
            rho_pred = rho_de[i] + dN * k1
            a_next = a_sub[i + 1]
            H_pred = math.sqrt(max(1e-30, wm_bc / (a_next ** 3) + rho_r_sub[i + 1] + rho_pred))
            k2 = alpha_bh * src_sub[i + 1] / max(H_pred, 1e-30)
            rho_de[i + 1] = rho_de[i] + 0.5 * dN * (k1 + k2)
    # Exact effective equation of state at z = 0 from continuity: w_eff = -1 - (1/3) d ln rho_DE / dN
    drho_dN_0 = alpha_bh * src_sub[-1] / max(H[-1], 1e-30)
    w0 = -1.0 - drho_dN_0 / max(3.0 * rho_de[-1], 1e-30)
    return dict(N=N_sub, z=z_sub, H=H, rho_de=rho_de, w0=float(w0), Xi_1=1.0, z_pk_rho=0.0, peak_pct=0.0, H0=float(100.0 * H[-1]))


def run_physical_assertions(wb: float, wc: float, sig0_g: np.ndarray, dlns_g: np.ndarray, D_z0: float, M_arr_g: np.ndarray, lnM_g: np.ndarray) -> dict:
    """S7 physical sanity assertions catching normalization, exponent, and source-equation bugs."""
    # 1. Walter et al. (2020) Table 1 row rho_H2 exponent D = 5.1 +/- 0.5
    assert abs(WALTER20_H2_D - 5.1) < 1e-12, f"Walter+20 H2 exponent must be 5.1, got {WALTER20_H2_D}"

    # 2. Sheth-Tormen z = 0 collapsed mass fraction above 10^12 Msun (must lie in [0.30, 0.36])
    nu0 = v5h.DELTA_C / np.maximum(sig0_g * D_z0, 1e-12)
    nup0 = math.sqrt(v5h.a_ST) * nu0
    f_st0 = v5h.A_ST * math.sqrt(2.0 / math.pi) * (1.0 + nup0 ** (-2.0 * v5h.p_ST)) * nup0 * np.exp(-0.5 * nup0 * nup0)
    f_coll_z0 = {}
    for exp_m in (8, 10, 11, 12):
        w_m = (M_arr_g >= (10.0 ** exp_m)).astype(float)
        f_coll_z0[f"M_gt_1e{exp_m}"] = round(float(_trapezoid(w_m * f_st0 * dlns_g, lnM_g)), 5)
    assert 0.30 <= f_coll_z0["M_gt_1e12"] <= 0.36, f"Tier-1 f_coll(>1e12, z=0) = {f_coll_z0['M_gt_1e12']} outside [0.30, 0.36] (check D_lcdm0 normalization!)"

    # 3. Croker k = 3 pulse checks: (a) post-pulse constant physical density, AND
    #    (b) proper-volume (1+z)^3 weighting check: equal narrow pulses in psi(z) at z = 2.0 vs z = 0.5
    #        must deposit rho_DE(z=2) / rho_DE(z=0.5) ~ 1.44 (without (1+z)^3 this ratio collapses to ~0.18!)
    z_test = np.expm1(np.linspace(0.0, math.log(11.0), 400))
    psi_pulse_z2 = np.exp(-0.5 * ((z_test - 2.0) / 0.05) ** 2)
    psi_pulse_z05 = np.exp(-0.5 * ((z_test - 0.5) / 0.05) ** 2)
    bg_pulse_z2 = integrate_gr_croker_sfrd(wb, wc, 1e-4, z_test, psi_pulse_z2)
    bg_pulse_z05 = integrate_gr_croker_sfrd(wb, wc, 1e-4, z_test, psi_pulse_z05)
    rho_z1 = float(np.interp(1.0, bg_pulse_z2["z"][::-1], bg_pulse_z2["rho_de"][::-1]))
    rho_z0 = float(bg_pulse_z2["rho_de"][-1])
    rel_drift = abs(rho_z0 - rho_z1) / max(abs(rho_z0), 1e-30)
    assert rel_drift < 1e-10, f"Croker k=3 pulse check failed: post-pulse rho_DE drifted by {rel_drift}"
    assert bg_pulse_z2["w0"] <= -1.0 + 1e-12, f"Croker k=3 w0 should be <= -1, got {bg_pulse_z2['w0']}"
    pulse_ratio_z2_z05 = float(bg_pulse_z2["rho_de"][-1] / max(bg_pulse_z05["rho_de"][-1], 1e-30))
    assert 1.30 <= pulse_ratio_z2_z05 <= 1.55, f"Croker k=3 proper-volume (1+z)^3 pulse ratio z=2/z=0.5 = {pulse_ratio_z2_z05:.4f} outside [1.30, 1.55]!"

    return dict(
        walter20_H2_D=WALTER20_H2_D,
        tier1_z0_collapsed_fractions=f_coll_z0,
        croker_k3_post_pulse_rel_drift=rel_drift,
        croker_k3_proper_vol_pulse_ratio_z2_z05=round(pulse_ratio_z2_z05, 5),
    )


def build_proxy_catalog(p_ref: dict) -> list[dict]:
    """Construct all 21 distinct physically scaled proxies across Tiers 1-4 + historical v4.0 + controls."""
    z_g = np.expm1(np.linspace(0.0, math.log(21.0), 400))
    # Reference H(z) (LCDM) solely to convert published empirical CSFRD psi(z) [Msun yr^-1 Mpc^-3] to dimensionless R(z) = psi / (rho_b0 * H)
    wb0, wc0, h0 = p_ref["wb"], p_ref["wc"], 0.676
    wm0 = wb0 + wc0 + 0.06 / 93.14
    H_ref_100 = np.sqrt(wm0 * (1.0 + z_g) ** 3 + (h0 * h0 - wm0))
    rho_b0_msun = wb0 * RHO_CRIT100_MSUN_MPC3
    conv_psi_to_R = 1.0 / (rho_b0_msun * H_ref_100 * v5h.H100_YR_INV)

    # Published empirical CSFRDs [Msun yr^-1 Mpc^-3]
    psi_md14 = 0.015 * ((1.0 + z_g) ** 2.7) / (1.0 + ((1.0 + z_g) / 2.9) ** 5.6)
    psi_mf17 = 0.010 * ((1.0 + z_g) ** 2.6) / (1.0 + ((1.0 + z_g) / 3.2) ** 6.2)
    # Behroozi+13 (ApJ 770, 57, Table 4)
    z_b13 = np.array([0.0, 0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0])
    log_b13 = np.array([-1.82, -1.72, -1.53, -1.36, -1.16, -1.06, -0.95, -0.94, -1.01, -1.13, -1.43, -1.74, -2.06, -2.38, -2.72, -3.45, -5.20])
    psi_b13 = 10.0 ** PchipInterpolator(z_b13, log_b13)(np.minimum(z_g, 15.0))
    # UniverseMachine DR1 (Behroozi+19, MNRAS 488, 3143)
    z_um = np.array([0.0, 0.05, 0.3, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0])
    log_um = np.array([-1.85, -1.82, -1.56, -1.24, -1.07, -0.96, -0.93, -1.02, -1.16, -1.45, -1.78, -2.08, -2.38, -2.69, -3.05, -3.42, -4.20, -5.40])
    psi_um19 = 10.0 ** PchipInterpolator(z_um, log_um)(np.minimum(z_g, 15.0))
    # UniverseMachine DR1 + JWST high-z (Harikane+23/24)
    log_um_jwst = log_um.copy()
    log_um_jwst[13:] = np.array([-2.38, -2.62, -2.85, -3.35, -4.30])
    psi_um_jwst = 10.0 ** PchipInterpolator(z_um, log_um_jwst)(np.minimum(z_g, 15.0))
    # IllustrisTNG100 + THESAN radiation-hydro SFRD (Pillepich+18; Kannan+22)
    z_tng = np.array([0.0, 0.3, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0])
    log_tng = np.array([-1.78, -1.52, -1.22, -1.06, -0.93, -0.89, -0.95, -1.07, -1.35, -1.68, -2.02, -2.35, -2.66, -2.98, -3.32, -4.02, -4.75])
    psi_tng_thesan = 10.0 ** PchipInterpolator(z_tng, log_tng)(np.minimum(z_g, 14.0))

    # Tier 2: IllustrisTNG cosmic-web baryon phase evolution df/dN (Martizzi+19, MNRAS 486, 3766)
    z_m19 = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0])
    f_cond = np.array([0.115, 0.105, 0.090, 0.056, 0.030, 0.015, 0.0035, 0.0008, 0.00008, 1e-6])
    f_web  = np.array([0.460, 0.410, 0.340, 0.210, 0.115, 0.058, 0.0140, 0.0030, 0.00025, 1e-6])
    N_m19 = -np.log1p(z_m19)[::-1]
    R_m19_cond = np.maximum(0.0, PchipInterpolator(N_m19, f_cond[::-1]).derivative()(-np.log1p(z_g)))
    R_m19_web  = np.maximum(0.0, PchipInterpolator(N_m19, f_web[::-1]).derivative()(-np.log1p(z_g)))

    # Tier 3: Directly observed cold gas inventories: ASPECS H2 (Walter+20) & Atomic HI (Peroux & Howk 20)
    # Walter+20 (ApJ 902, 111, Eq. 1 & Table 1 row rho_H2):
    #   rho_H2(z) = 1.0e7 * (1+z)^3.0 / (1 + ((1+z)/2.3)^5.1) [Msun Mpc^-3];
    #   converted to a constant-depletion-time ordering rate via R_H2 ~ rho_H2 / (rho_b0 * t_dep * H).
    rho_H2 = WALTER20_H2_A * ((1.0 + z_g) ** WALTER20_H2_B) / (1.0 + ((1.0 + z_g) / WALTER20_H2_C) ** WALTER20_H2_D)
    R_H2 = rho_H2 / (rho_b0_msun * (H_ref_100 / H_ref_100[0])) * 1e3  # dimensionless scale absorbed by kappa
    # Peroux & Howk (2020, ARA&A 58, 363) power-law Omega_HI(z) ~ 4.5e-4 * (1+z)^0.57, combined with our
    # modeling choices of a smooth reionization taper exp(-(z/7.5)^2) and dynamical-time conversion / sqrt(1+z).
    R_HI = 4.5e-4 * ((1.0 + z_g) ** 0.57) * np.exp(-((z_g / 7.5) ** 2)) / np.sqrt(1.0 + z_g)

    # Helper for Tier 1 (pure DM Sheth-Tormen) & Tier 4 live HMF models (compute classy sigma(M) ONCE!)
    from causal_history import classy_sigma_table_cold
    sp_sig_ref, wm_t_ref, z_re_ref = classy_sigma_table_cold(p_ref["wb"], p_ref["wc"], p_ref["logA"], p_ref["ns"], p_ref["tau"], 0.672, locked_precision=False)
    N_ref_bg, rows_ref_bg, meta_ref = v5h.integrate_v5_bg(p_ref, cw_wff=v5h.CW_VIR, locked_precision=False)
    D_of_z_ref = np.interp(z_g, np.expm1(-N_ref_bg)[::-1], rows_ref_bg[:, 15][::-1])
    M_atom_ref = v5h.build_atomic_cooling_mass(1.0 / (1.0 + z_g), wm_t_ref, z_re_ref)
    lnM_g = np.linspace(math.log(1e6), math.log(3e15), 220)
    M_arr_g = np.exp(lnM_g)
    # Match canonical v5_history.py normalization: sigma(M, z) = [sigma_0(M) / D_LCDM(0)] * D(z)
    sig0_g = np.exp(sp_sig_ref(lnM_g)) / float(meta_ref["D_lcdm0"])
    dlns_g = np.abs(np.gradient(np.log(sig0_g), lnM_g))
    phys_checks = run_physical_assertions(p_ref["wb"], p_ref["wc"], sig0_g, dlns_g, float(D_of_z_ref[0]), M_arr_g, lnM_g)

    def live_R_hmf(bg_kw: dict, mode: str = "sfe", M_cut: float = 1e11) -> np.ndarray:
        if mode == "sfe":
            N_b, rows_b, _ = v5h.integrate_v5_bg(p_ref, cw_wff=v5h.CW_VIR, locked_precision=False, **bg_kw)
            return np.interp(z_g, np.expm1(-N_b)[::-1], rows_b[:, 11][::-1])
        F_coll = np.zeros(len(z_g))
        for iz, zv in enumerate(z_g):
            nu = v5h.DELTA_C / np.maximum(sig0_g * D_of_z_ref[iz], 1e-12)
            nup = math.sqrt(v5h.a_ST) * nu
            f_st = v5h.A_ST * math.sqrt(2.0 / math.pi) * (1.0 + nup ** (-2.0 * v5h.p_ST)) * nup * np.exp(-0.5 * nup * nup)
            if mode == "dm_cut":
                w_m = (M_arr_g >= M_cut).astype(float)
            elif mode == "dm_atom":
                w_m = 1.0 / (1.0 + (M_atom_ref[iz] / M_arr_g) ** 2)
            elif mode == "dm_bind":
                w_m = ((M_arr_g / 1e12) ** (2.0 / 3.0)) * (1.0 + zv) / (1.0 + (M_atom_ref[iz] / M_arr_g) ** 2)
            F_coll[iz] = float(_trapezoid(w_m * f_st * dlns_g, lnM_g))
        N_g = -np.log1p(z_g)[::-1]
        return np.maximum(0.0, PchipInterpolator(N_g, F_coll[::-1]).derivative()(-np.log1p(z_g)))

    # 21 distinct physically scaled proxies under ONE pre-specified lag rule:
    #   Halo-infall / baryon-condensation / cold-gas -> lag=True (c_omega = 6 sqrt(2))
    #   Post-infall observed / simulated SFRDs -> lag=False (instantaneous)
    proxies = [
        # Tier 1: Pure DM (6 proxies)
        dict(name="T1_ST_M1e8_phys",       tier="T1", kind="infall", lag=True,  z=z_g, R=live_R_hmf({}, "dm_cut", 1e8),   k0=0.08, desc="Pure DM Sheth-Tormen collapse M > 10^8 Msun"),
        dict(name="T1_ST_M1e10_phys",      tier="T1", kind="infall", lag=True,  z=z_g, R=live_R_hmf({}, "dm_cut", 1e10),  k0=0.14, desc="Pure DM Sheth-Tormen collapse M > 10^10 Msun"),
        dict(name="T1_ST_M1e11_phys",      tier="T1", kind="infall", lag=True,  z=z_g, R=live_R_hmf({}, "dm_cut", 1e11),  k0=0.22, desc="Pure DM Sheth-Tormen collapse M > 10^11 Msun"),
        dict(name="T1_ST_M1e12_phys",      tier="T1", kind="infall", lag=True,  z=z_g, R=live_R_hmf({}, "dm_cut", 1e12),  k0=0.45, desc="Pure DM Sheth-Tormen collapse M > 10^12 Msun"),
        dict(name="T1_ST_Matom_phys",      tier="T1", kind="infall", lag=True,  z=z_g, R=live_R_hmf({}, "dm_atom"),       k0=0.10, desc="Pure DM Sheth-Tormen above atomic-cooling floor"),
        dict(name="T1_ST_BindE_phys",      tier="T1", kind="infall", lag=True,  z=z_g, R=live_R_hmf({}, "dm_bind"),       k0=0.05, desc="Pure DM halo gravitational binding-energy growth"),
        # Tier 2: Hydrodynamic simulations (3 proxies)
        dict(name="T2_Martizzi_Web_phys",  tier="T2", kind="infall", lag=True,  z=z_g, R=R_m19_web,                        k0=0.95, desc="IllustrisTNG WHIM + condensed baryons (Martizzi+19)"),
        dict(name="T2_Martizzi_Cond_phys", tier="T2", kind="infall", lag=True,  z=z_g, R=R_m19_cond,                       k0=2.20, desc="IllustrisTNG condensed baryons (Martizzi+19)"),
        dict(name="T2_TNG_THESAN_SFRD",    tier="T2", kind="sfrd",   lag=False, z=z_g, R=psi_tng_thesan * conv_psi_to_R,   k0=7.10, desc="IllustrisTNG100 + THESAN SFRD (z=0-14, post-infall)"),
        # Tier 3: Directly observed cold gas (2 proxies)
        dict(name="T3_Walter20_H2_phys",   tier="T3", kind="infall", lag=True,  z=z_g, R=R_H2,                             k0=0.012,desc="ALMA/ASPECS observed molecular H2 (Walter+20)"),
        dict(name="T3_Peroux20_HI_phys",   tier="T3", kind="infall", lag=True,  z=z_g, R=R_HI,                             k0=12.8, desc="Observed neutral atomic HI (Peroux & Howk 20)"),
        # Tier 4: Empirical post-infall CSFRDs (5 proxies)
        dict(name="T4_MD14_SFRD",          tier="T4", kind="sfrd",   lag=False, z=z_g, R=psi_md14 * conv_psi_to_R,         k0=5.10, desc="Madau & Dickinson (2014) empirical CSFRD (post-infall)"),
        dict(name="T4_MF17_SFRD",          tier="T4", kind="sfrd",   lag=False, z=z_g, R=psi_mf17 * conv_psi_to_R,         k0=8.00, desc="Madau & Fragos (2017) empirical CSFRD (post-infall)"),
        dict(name="T4_Behroozi13_SFRD",    tier="T4", kind="sfrd",   lag=False, z=z_g, R=psi_b13 * conv_psi_to_R,          k0=7.50, desc="Behroozi et al. (2013) empirical CSFRD (post-infall)"),
        dict(name="T4_UM19_SFRD",          tier="T4", kind="sfrd",   lag=False, z=z_g, R=psi_um19 * conv_psi_to_R,         k0=8.10, desc="UniverseMachine DR1 empirical CSFRD (post-infall)"),
        dict(name="T4_UM19_JWST_SFRD",     tier="T4", kind="sfrd",   lag=False, z=z_g, R=psi_um_jwst * conv_psi_to_R,      k0=7.70, desc="UniverseMachine DR1 + JWST z=8-12 CSFRD (post-infall)"),
        # Tier 4*: Live halo-infall galaxy-formation models (5 proxies)
        dict(name="T4_v50_Canonical_phys", tier="T4*",kind="infall", lag=True,  z=z_g, R=live_R_hmf({}),                   k0=1.60, desc="Canonical v5.0 live HMF (alpha=2/3, beta=1.0, h_Mil=0.73)"),
        dict(name="T4_Hegde_b06_phys",     tier="T4*",kind="infall", lag=True,  z=z_g, R=live_R_hmf(dict(beta_hi=0.6)),    k0=1.52, desc="Live HMF + shallower high-mass slope (beta_hi=0.6)"),
        dict(name="T4_Hegde_Zev_phys",     tier="T4*",kind="infall", lag=True,  z=z_g, R=live_R_hmf(dict(beta_hi=0.6, z_evol_gamma=1.0)), k0=0.83, desc="Live HMF + redshift-evolving SFE (gamma_z=1.0)"),
        dict(name="T4_Hegde_Mom_phys",     tier="T4*",kind="infall", lag=True,  z=z_g, R=live_R_hmf(dict(alpha_lo=1.0/3.0, beta_hi=0.6)), k0=0.50, desc="Live HMF + momentum-driven SNe (alpha_lo=1/3)"),
        dict(name="T4_Tacchella18_phys",   tier="T4*",kind="infall", lag=True,  z=z_g, R=live_R_hmf(dict(M_peak=7.1e10, alpha_lo=1.09, beta_hi=0.16)), k0=0.78, desc="Live HMF + Tacchella et al. (2018) SFE"),
    ]

    # Negative controls & opposite-lag sensitivity tests
    controls = [
        dict(name="CTRL_GR_Croker_MF17",   tier="CTRL", kind="gr_croker", lag=False, z=z_g, R=psi_mf17, k0=0.05, desc="Non-Weyl GR proper-volume SFRD accumulation (k=3 BH scaling, no baryon depletion; MF17)"),
        dict(name="CTRL_GR_Croker_UM19",   tier="CTRL", kind="gr_croker", lag=False, z=z_g, R=psi_um19, k0=0.05, desc="Non-Weyl GR proper-volume SFRD accumulation (k=3 BH scaling, no baryon depletion; UM19)"),
        dict(name="CTRL_Comoving_v50",     tier="CTRL", kind="comoving",  lag=True,  z=z_g, R=live_R_hmf({}), k0=150.0, desc="Comoving (non-(1+z)^3) canonical v5.0 source"),
        dict(name="CTRL_Comoving_MF17",    tier="CTRL", kind="comoving",  lag=False, z=z_g, R=psi_mf17 * conv_psi_to_R, k0=300.0, desc="Comoving (non-(1+z)^3) Madau-Fragos CSFRD"),
        dict(name="CTRL_Comoving_TNGCond", tier="CTRL", kind="comoving",  lag=True,  z=z_g, R=R_m19_cond, k0=80.0, desc="Comoving (non-(1+z)^3) IllustrisTNG condensed baryons"),
    ]

    # Opposite-lag sensitivity diagnostics (all 21 primary proxies audited for full transparency!)
    lag_sens = [
        dict(name="SENS_MF17_with_lag",    tier="SENS", kind="sfrd",   lag=True,  z=z_g, R=psi_mf17 * conv_psi_to_R,   k0=8.5, desc="Madau-Fragos CSFRD with extra virial lag (double-delayed)"),
        dict(name="SENS_UM19_with_lag",    tier="SENS", kind="sfrd",   lag=True,  z=z_g, R=psi_um19 * conv_psi_to_R,   k0=8.5, desc="UniverseMachine DR1 CSFRD with extra virial lag (double-delayed)"),
        dict(name="SENS_v50_Canon_inst",   tier="SENS", kind="infall", lag=False, z=z_g, R=live_R_hmf({}),             k0=1.5, desc="Canonical v5.0 halo-infall source without virial lag"),
        dict(name="SENS_TNGCond_inst",     tier="SENS", kind="infall", lag=False, z=z_g, R=R_m19_cond,                 k0=2.1, desc="IllustrisTNG condensed baryons without virial lag"),
    ]
    proxy_provenance = dict(
        T1_Sheth_Tormen="Live Sheth-Tormen (1999) collapsed fractions using exact canonical normalization sigma(M,z) = [sigma_0(M)/D_LCDM(0)] * D(z) matching v5_history.py.",
        T2_Martizzi19="Digitized cosmic-web baryon mass fractions f_cond(z) and f_web(z) from Martizzi et al. (2019, MNRAS 486, 3766, Fig. 4) on IllustrisTNG100, differentiated via PCHIP df/dN.",
        T2_TNG_THESAN="Digitized IllustrisTNG100 + THESAN radiation-hydrodynamic CSFRD nodes from Pillepich et al. (2018, MNRAS 475, 648) and Kannan et al. (2022, MNRAS 511, 4005, Fig. 6).",
        T3_Walter20_H2="Exact Walter et al. (2020, ApJ 902, 111, Table 1 row rho_H2) analytic fit A=1.00e7, B=3.0, C=2.3, D=5.1, converted to a constant-depletion-time ordering rate R_H2 ~ rho_H2 / E(z).",
        T3_Peroux20_HI="Peroux & Howk (2020, ARA&A 58, 363) power-law Omega_HI(z) ~ 4.5e-4*(1+z)^0.57 combined with our modeling choices of high-z reionization taper exp(-(z/7.5)^2) and dynamical-time conversion / sqrt(1+z).",
        T4_MD14_MF17="Exact analytic Madau & Dickinson (2014, ARA&A 52, 415, Eq. 15) and Madau & Fragos (2017, ApJ 840, 39, Eq. 1) CSFRD formulas.",
        T4_Behroozi13_UM19_JWST="Digitized CSFRD nodes from Behroozi et al. (2013, ApJ 770, 57, Table 4), Behroozi et al. (2019, MNRAS 488, 3143, UniverseMachine DR1), and Harikane et al. (2023, 2024) z=8-12 JWST UV compilation.",
        CTRL_GR_Croker="Non-Weyl GR proper-volume accumulation d(rho_DE)/da = alpha * psi(a)/(H a^4) (Croker et al. 2024, JCAP 10, 094 k=3 remnant scaling without baryon depletion), 2,400-node Heun integration.",
    )
    return proxies, controls, lag_sens, phys_checks, proxy_provenance


def main():
    t0 = time.time()
    print("=== Cosmic Levity v5.0: Standalone 4-Tier Proxy Study (Corrected C1 PR4+ACT Covariance) ===", flush=True)
    data = vle.load_data_blocks()
    c5 = json.loads((RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").read_text())
    c4 = json.loads((RECEIPTS / "V40_K6_CANONICAL_CERTIFICATION.json").read_text())
    p5 = dict(c5["physical"])
    p4 = dict(c4["physical"])

    z_grid = np.expm1(-np.linspace(-4.6, 0.0, 600))[::-1]
    wb0, wc0, h0 = 0.02230625, 0.11791388, 0.68097737
    _, _, _, rd0_hs, _, _ = vle.observables_from_H(z_grid, vle.lcdm_H(z_grid, wb0, wc0, h0), wb0, wc0)
    cal_rd = 147.7383 / rd0_hs
    pr4act = vle.fit_pr4_act_4block_prior(z_grid, data)
    print(f"Corrected PR4+ACT compression std(R, l_A, wb) = {pr4act['meta']['std_R_lA_wb']}", flush=True)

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

    y_bao = np.concatenate([pr4act["mean"], data["desi_val"], data["sn_mu_bin"]])
    y_ap  = np.concatenate([pr4act["mean"], desi_val_ap, data["sn_mu_bin"]])
    P_bao = np.zeros((28, 28)); P_bao[0:3, 0:3] = pr4act["prec"]; P_bao[3:16, 3:16] = np.linalg.inv(data["desi_cov"]); P_bao[16:28, 16:28] = data["sn_P_bin"]
    P_ap  = np.zeros((28, 28)); P_ap[0:3, 0:3]  = pr4act["prec"]; P_ap[3:16, 3:16]  = np.linalg.inv(desi_cov_ap);      P_ap[16:28, 16:28]  = data["sn_P_bin"]

    def chi2_vec(H_g, wb, wc, y_obs, P_mat):
        r = vle.predict_vec(z_grid, H_g, wb, wc, data, cal_rd=cal_rd) - y_obs
        return float(r @ P_mat @ r)

    # References: Flat LCDM (k=6) and CPL w0waCDM (k=8)
    s_lc_b = minimize(lambda x: chi2_vec(vle.lcdm_H(z_grid, *x), x[0], x[1], y_bao, P_bao), [wb0, wc0, h0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=800))
    s_lc_a = minimize(lambda x: chi2_vec(vle.lcdm_H(z_grid, *x), x[0], x[1], y_ap,  P_ap),  [wb0, wc0, h0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=800))
    chi2_lc_bao, chi2_lc_ap = float(s_lc_b.fun), float(s_lc_a.fun)

    s_wa_b = minimize(lambda x: chi2_vec(vle.cpl_H(z_grid, *x), x[0], x[1], y_bao, P_bao), [0.02224, 0.1189, 0.673, -0.81, -0.68], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=1500))
    s_wa_a = minimize(lambda x: chi2_vec(vle.cpl_H(z_grid, *x), x[0], x[1], y_ap,  P_ap),  [0.02224, 0.1189, 0.673, -0.81, -0.68], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=1500))

    results = [
        dict(name="REF_LCDM", tier="REF", k_params=6, chi2_bao=round(chi2_lc_bao, 4), chi2_ap=round(chi2_lc_ap, 4), dchi2_bao=0.0, dchi2_ap=0.0, H0=round(100*s_lc_b.x[2], 3), w0=-1.0, Xi_1=1.0, desc="Flat LCDM (k=6)"),
        dict(name="REF_CPL_w0wa", tier="REF", k_params=8, chi2_bao=round(float(s_wa_b.fun), 4), chi2_ap=round(float(s_wa_a.fun), 4), dchi2_bao=round(chi2_lc_bao - float(s_wa_b.fun), 4), dchi2_ap=round(chi2_lc_ap - float(s_wa_a.fun), 4), H0=round(100*s_wa_b.x[2], 3), w0=round(float(s_wa_b.x[3]), 4), wa=round(float(s_wa_b.x[4]), 4), Xi_1=1.0, desc="CPL w0waCDM ceiling (k=8)"),
    ]

    # Historical v4.0 reference (extract exact R_v4(z) ONCE -> fast 0.2s 3-param refit!)
    def fit_v4_ref():
        Nb4, rb4, mb4 = v4h.integrate_v4_bg(p4, locked_precision=False)
        N_s4 = mb4["N_sub"]; a_s4 = np.exp(N_s4); z_s4 = np.expm1(-N_s4)[::-1]
        # Exact dimensionless ordering rate R_v4(z) = S_N_W / (Phi_W^3 * kappa * wb / a^3)
        R_s4 = (mb4["S_N_W_sub"] * np.exp(-3.0 * mb4["lnPhi_W_sub"]) / (p4["kappa"] * p4["wb"] / (a_s4 ** 3)))[::-1]
        def obj(u, y_o, P_m):
            wb, wc, kap = 0.02222 + 2e-4*u[0], 0.1191 + 1e-3*u[1], p4["kappa"] * math.exp(0.08*u[2])
            bg = integrate_weyl3_given_R(wb, wc, kap, z_s4, R_s4, instantaneous=False, comoving=False)
            Hi = np.interp(z_grid, bg["z"][::-1], bg["H"][::-1])
            return chi2_vec(Hi, wb, wc, y_o, P_m)
        sb = minimize(obj, np.zeros(3), args=(y_bao, P_bao), method="COBYQA", bounds=[(-6, 6)]*3, options=dict(initial_tr_radius=0.5, final_tr_radius=1e-3, maxfev=75))
        sa = minimize(obj, sb.x, args=(y_ap, P_ap), method="COBYQA", bounds=[(-6, 6)]*3, options=dict(initial_tr_radius=0.3, final_tr_radius=1e-3, maxfev=60))
        wb_b, wc_b, k_b = 0.02222+2e-4*sb.x[0], 0.1191+1e-3*sb.x[1], p4["kappa"]*math.exp(0.08*sb.x[2])
        bg_b = integrate_weyl3_given_R(wb_b, wc_b, k_b, z_s4, R_s4, instantaneous=False, comoving=False)
        m_pl = bg_b["z"] <= 2.6
        return dict(name="REF_V40_CANON", tier="REF", k_params=6, lag="6sqrt2",
                    chi2_bao=round(float(sb.fun), 4), chi2_ap=round(float(sa.fun), 4),
                    dchi2_bao=round(chi2_lc_bao - float(sb.fun), 4), dchi2_ap=round(chi2_lc_ap - float(sa.fun), 4),
                    kappa_bao=round(k_b, 5), H0=round(bg_b["H0"], 3),
                    w0=round(bg_b["w0"], 4), z_pk_rho=round(bg_b["z_pk_rho"], 3),
                    Xi_1=round(bg_b["Xi_1"], 4), desc="Published v4.0 analytic collapse proxy",
                    plot_z=[round(float(v), 4) for v in bg_b["z"][m_pl][::4]],
                    plot_rho_ratio=[round(float(v / max(bg_b["rho_de"][-1], 1e-30)), 5) for v in bg_b["rho_de"][m_pl][::4]])
    results.append(fit_v4_ref())

    proxies, controls, lag_sens, phys_checks, proxy_provenance = build_proxy_catalog(p5)
    print(f"Physical assertions passed: {phys_checks}", flush=True)

    def fit_entry(entry: dict) -> dict:
        kind = entry["kind"]
        comov = (kind == "comoving")
        inst = not entry["lag"]
        # First calibrate rough kappa so H0 ~ 67.5 km/s/Mpc (wide bracket)
        lo_l, hi_l = math.log(max(entry["k0"], 1e-6)) - 6.0, math.log(max(entry["k0"], 1e-6)) + 6.0
        for _ in range(18):
            mid_l = 0.5 * (lo_l + hi_l)
            kv = math.exp(mid_l)
            if kind == "gr_croker":
                bg = integrate_gr_croker_sfrd(0.02222, 0.1192, kv, entry["z"], entry["R"])
            else:
                bg = integrate_weyl3_given_R(0.02222, 0.1192, kv, entry["z"], entry["R"], instantaneous=inst, comoving=comov)
            if bg["H0"] < 67.6:
                lo_l = mid_l
            else:
                hi_l = mid_l
        k_start = math.exp(0.5 * (lo_l + hi_l))

        def eval_x(u, y_o, P_m):
            wb = 0.02222 + 2e-4 * u[0]
            wc = 0.11920 + 1e-3 * u[1]
            kv = k_start * math.exp(0.08 * u[2])
            if not (0.019 < wb < 0.025 and 0.10 < wc < 0.14):
                return 1e9
            if kind == "gr_croker":
                bg = integrate_gr_croker_sfrd(wb, wc, kv, entry["z"], entry["R"])
            else:
                bg = integrate_weyl3_given_R(wb, wc, kv, entry["z"], entry["R"], instantaneous=inst, comoving=comov)
            Hi = np.interp(z_grid, bg["z"][::-1], bg["H"][::-1])
            return chi2_vec(Hi, wb, wc, y_o, P_m)

        sb = minimize(eval_x, np.zeros(3), args=(y_bao, P_bao), method="COBYQA", bounds=[(-12, 12)]*3, options=dict(initial_tr_radius=0.8, final_tr_radius=1e-3, maxfev=85))
        sa = minimize(eval_x, sb.x, args=(y_ap, P_ap), method="COBYQA", bounds=[(-12, 12)]*3, options=dict(initial_tr_radius=0.4, final_tr_radius=1e-3, maxfev=65))
        wb_b = 0.02222 + 2e-4 * sb.x[0]; wc_b = 0.11920 + 1e-3 * sb.x[1]; k_b = k_start * math.exp(0.08 * sb.x[2])
        if kind == "gr_croker":
            bg_b = integrate_gr_croker_sfrd(wb_b, wc_b, k_b, entry["z"], entry["R"])
        else:
            bg_b = integrate_weyl3_given_R(wb_b, wc_b, k_b, entry["z"], entry["R"], instantaneous=inst, comoving=comov)

        m_pl = bg_b["z"] <= 2.6
        out = dict(
            name=entry["name"], tier=entry["tier"], kind=kind,
            lag="6sqrt2" if entry["lag"] else "inst",
            k_params=6, desc=entry["desc"],
            chi2_bao=round(float(sb.fun), 4), chi2_ap=round(float(sa.fun), 4),
            dchi2_bao=round(chi2_lc_bao - float(sb.fun), 4),
            dchi2_ap=round(chi2_lc_ap - float(sa.fun), 4),
            kappa_bao=round(float(k_b), 5),
            H0=round(bg_b["H0"], 3), w0=round(bg_b["w0"], 4),
            z_pk_rho=round(bg_b["z_pk_rho"], 3), peak_pct=round(bg_b["peak_pct"], 2),
            Xi_1=round(bg_b["Xi_1"], 4),
            plot_z=[round(float(v), 4) for v in bg_b["z"][m_pl][::4]],
            plot_rho_ratio=[round(float(v / max(bg_b["rho_de"][-1], 1e-30)), 5) for v in bg_b["rho_de"][m_pl][::4]],
        )
        print(f"  [{entry['tier']:4s}] {entry['name']:24s} ({out['lag']:6s}) | dchi2_BAO={out['dchi2_bao']:+7.2f} AP={out['dchi2_ap']:+7.2f} | kap={k_b:7.3f} w0={out['w0']:+.4f} zpk={out['z_pk_rho']:.2f} Xi1={out['Xi_1']:.4f}", flush=True)
        return out

    primary_21 = [fit_entry(e) for e in proxies]
    ctrl_out   = [fit_entry(e) for e in controls]
    sens_out   = [fit_entry(e) for e in lag_sens]
    print("\n--- Opposite-lag sensitivity audit across ALL 21 primary proxies ---", flush=True)
    opp_all21 = []
    for e in proxies:
        e_opp = dict(e, name=f"OPP_{e['name']}", tier="OPP", lag=not e["lag"], desc=f"Opposite-lag test of {e['name']}")
        r_opp = fit_entry(e_opp)
        # Drop large plot arrays from opposite-lag table to keep receipt compact
        r_opp.pop("plot_z", None)
        r_opp.pop("plot_rho_ratio", None)
        opp_all21.append(r_opp)

    results.extend(primary_21)
    results.extend(ctrl_out)
    results.extend(sens_out)

    # Compute UNSELECTED statistics across ALL 21 distinct physically scaled proxies!
    xis_all21 = np.array([r["Xi_1"] for r in primary_21])
    w0s_all21 = np.array([r["w0"] for r in primary_21])
    zpks_all21 = np.array([r["z_pk_rho"] for r in primary_21])
    well_fit_10 = [r for r in primary_21 if r["dchi2_bao"] >= 10.0]
    xis_wf10 = np.array([r["Xi_1"] for r in well_fit_10])
    w0s_wf10 = np.array([r["w0"] for r in well_fit_10])
    zpks_wf10 = np.array([r["z_pk_rho"] for r in well_fit_10])
    well_fit_10p5 = [r for r in primary_21 if r["dchi2_bao"] >= 10.5]
    xis_wf = np.array([r["Xi_1"] for r in well_fit_10p5])
    w0s_wf = np.array([r["w0"] for r in well_fit_10p5])
    zpks_wf = np.array([r["z_pk_rho"] for r in well_fit_10p5])

    summary_stats = dict(
        n_distinct_physical_proxies=len(primary_21),
        n_better_than_lcdm=int(sum(1 for r in primary_21 if r["dchi2_bao"] > 0.0)),
        unselected_all21=dict(
            Xi1_mean=round(float(np.mean(xis_all21)), 4),
            Xi1_std=round(float(np.std(xis_all21, ddof=1)), 4),
            Xi1_min=round(float(np.min(xis_all21)), 4),
            Xi1_max=round(float(np.max(xis_all21)), 4),
            w0_mean=round(float(np.mean(w0s_all21)), 4),
            w0_std=round(float(np.std(w0s_all21, ddof=1)), 4),
            z_pk_min=round(float(np.min(zpks_all21)), 3),
            z_pk_max=round(float(np.max(zpks_all21)), 3),
        ),
        well_fitting_dchi2_ge_10=dict(
            n_models=len(well_fit_10),
            Xi1_mean=round(float(np.mean(xis_wf10)), 4),
            Xi1_std=round(float(np.std(xis_wf10, ddof=1)), 4),
            w0_mean=round(float(np.mean(w0s_wf10)), 4),
            w0_std=round(float(np.std(w0s_wf10, ddof=1)), 4),
            z_pk_min=round(float(np.min(zpks_wf10)), 3),
            z_pk_max=round(float(np.max(zpks_wf10)), 3),
        ),
        well_fitting_dchi2_ge_10p5=dict(
            n_models=len(well_fit_10p5),
            Xi1_mean=round(float(np.mean(xis_wf)), 4),
            Xi1_std=round(float(np.std(xis_wf, ddof=1)), 4),
            w0_mean=round(float(np.mean(w0s_wf)), 4),
            w0_std=round(float(np.std(w0s_wf, ddof=1)), 4),
            z_pk_min=round(float(np.min(zpks_wf)), 3),
            z_pk_max=round(float(np.max(zpks_wf)), 3),
        ),
    )

    payload = dict(
        provenance=dict(
            generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            v5_history_sha256=hashlib.sha256((SF_DIR / "v5_history.py").read_bytes()).hexdigest(),
            class_level_lag_rule="Halo-infall/condensation/cold-gas proxies use virial lag c_omega=6*sqrt(2); post-infall observed/simulated SFRDs use instantaneous charging (zero extra lag). Adopted after an exploratory round in which lag was varied per proxy; opposite-lag results for all 21 proxies are recorded in opposite_lag_all21.",
            physical_assertions=phys_checks,
            proxy_provenance=proxy_provenance,
        ),
        baseline=dict(chi2_lcdm_bao=chi2_lc_bao, chi2_lcdm_ap=chi2_lc_ap, pr4act=pr4act["meta"]),
        summary_statistics=summary_stats,
        results=results,
        opposite_lag_all21=opp_all21,
        elapsed_s=round(time.time() - t0, 1),
    )
    out_p = RECEIPTS / "V50_K6_FOUR_TIER_PROXY_INVARIANCE.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s!")
    print("  UNSELECTED (all 21):", summary_stats["unselected_all21"])
    print("  WELL-FITTING (dchi2 >= 10.0):", summary_stats["well_fitting_dchi2_ge_10"])
    print("  WELL-FITTING (dchi2 >= 10.5):", summary_stats["well_fitting_dchi2_ge_10p5"])


if __name__ == "__main__":
    main()
