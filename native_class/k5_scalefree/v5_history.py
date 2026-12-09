#!/usr/bin/env python3
"""Canonical Cosmic Levity v5.0 background & table.bin builder (k = 6, equal to flat LCDM).

Replaces v4.0's bespoke analytic Lee-Shandarin / 3p^2-2p^3 / v_circ(R_ta) proxy with a
100% community-standard, cosmology-coupled galaxy-formation source law inside the exact
Weyl-3 conserved-flux metric equations (Lambda = 0, exact Bianchi & Weyl-charge conservation):

  1. Halo Mass Function (live from CLASS sigma(M, z=0) & D(N)):
       Sheth & Tormen (1999, 2001): A_ST = 0.3222, a_ST = 0.707, p_ST = 0.3, delta_c = 1.686.
  2. Mean Halo Mass Accretion Rate:
       Fakhouri, Ma & Boylan-Kolchin (2010, MNRAS 406, 2267, Eq. 2; Millennium cosmology h = 0.73):
         (dM_h / dN) / M_h = A_acc * (M_h / 10^12 M_sun)^0.1 * (1 + 1.11 z),
         with A_acc = 46.1 M_sun yr^-1 / (10^12 M_sun * H_{0,Mil}) = 0.61748.
  3. Feedback-Regulated Baryon-to-Galaxy Ordering Efficiency (zero cosmology-tuned parameters):
       Furlanetto et al. (2017) / Hegde & Furlanetto (2025, 2026) energy-regulated supernova
       feedback (alpha_lo = 2/3 from E_SN ~ v_esc^2 ~ M_h^{2/3}) + Birnboim & Dekel (2003) /
       Rees-Ostriker virial-shock & AGN quenching (beta_hi = 1.0 above M_peak = 10^12 M_sun),
       smoothly floored at the Barkana & Loeb (2001) atomic-cooling threshold M_atom(z)
       (T_vir = 10^4 K):
         f_hat(M_h) = 2 / [(M_h / M_peak)^(-alpha_lo) + (M_h / M_peak)^(beta_hi)].
  4. Exact Physical Proper-Volume Ordering Rate:
         S_N(N) = kappa * rho_b(a) * R_HMF(N)
                = kappa * (1 + z)^3 * psi_hat(N) / H(N),
       passed through the exact Weyl-charge-conserving virial free-fall filter (c_w = 6 sqrt(2),
       delay tau_ff(rho_vir) from R_vir infall to disk collapse; int Phi_W^3 R_q dtau = int Phi_W^3 S_micro dtau).
  5. Exact Linear Perturbations (sf_mode == 14, flags = 4):
       Exact textbook Sheth-Tormen (1999) peak-background-split SFR-weighted Lagrangian bias
         b_L(N) = <b_L^ST(M_h, N)>_SFR
       and exact synchronous-gauge time-shift covariance via d(ln F)/dN where
         Y_bg(N) = Phi_W^3(N) * rho_b(N) * F(N),
       producing exact sub-horizon Eulerian galaxy bias b_E(N) = 1 + b_L(N).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicHermiteSpline, CubicSpline

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent
for _p in (str(HERE), str(NATIVE / "k6_causal"), str(NATIVE / "k6_jeans")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scalefree_history import M2_REF, C_H100
from causal_history import classy_sigma_table_cold
from jeans_history import (
    H100, G_SI, KB_SI, MP_SI, MSUN_SI, RHO_CRIT100_SI, RHO_CRIT100_MSUN_MPC3,
    lcdm_D0, thermal_grid,
)

# Canonical physical constants (exact textbook values; zero cosmology-fitted astrophysics knobs)
CW_VIR = 6.0 * math.sqrt(2.0)                  # Virial free-fall rate 1/(tau_ff(rho_vir)*omega_ff_bar), Delta_vir = 18 pi^2
SEC_PER_YR = 365.25 * 86400.0
MPC_IN_M = 3.085677581491367e22
H100_SI = 100.0e3 / MPC_IN_M                   # 3.240779e-18 s^-1
H100_YR_INV = H100_SI * SEC_PER_YR             # 1.022712e-10 yr^-1
H0_MIL_YR_INV = 0.73 * H100_YR_INV             # Millennium H0 = 73 km/s/Mpc (h = 0.73, Fakhouri+ 2010)
A_ACC_FAKHOURI = 46.1 / (1.0e12 * H0_MIL_YR_INV)  # Dimensionless e-fold accretion norm = 0.61748...

# Sheth & Tormen (1999, 2001) HMF & Peak-Background-Split constants
A_ST = 0.3222
a_ST = 0.707
p_ST = 0.3
DELTA_C = 1.686

# Canonical Furlanetto+ (2017) / Hegde & Furlanetto (2025, 2026) + Birnboim & Dekel (2003) efficiency
M_PEAK_CANON = 1.0e12                          # Virial-shock cooling mass [Msun]
ALPHA_LO_CANON = 2.0 / 3.0                     # Energy-regulated SNe feedback (E_SN ~ v_esc^2 ~ M^{2/3})
BETA_HI_CANON = 1.0                            # Virial-shock / kinetic-AGN high-mass quenching (t_cool/t_dyn ~ M)
T_VIR_ATOM_CANON = 1.0e4                       # Barkana & Loeb (2001) atomic-cooling floor [K]


def build_atomic_cooling_mass(
    a_fine: np.ndarray,
    wm_tot: float,
    z_re: float,
    T_vir: float = T_VIR_ATOM_CANON,
) -> np.ndarray:
    """Barkana & Loeb (2001) atomic-cooling virial mass M_atom(z) at T_vir = 10^4 K,
    smoothly transitioning mean molecular weight mu from neutral (1.22) to ionized (0.59) across z_re."""
    z_f = 1.0 / a_fine - 1.0
    f_ion = 0.5 * (1.0 - np.tanh((z_f - float(z_re)) / 0.8))
    rho_m = RHO_CRIT100_SI * wm_tot * (a_fine ** -3)
    Delta_c = 18.0 * (math.pi ** 2)
    v2_n = (2.0 * KB_SI * float(T_vir)) / (1.22 * MP_SI * G_SI)
    v2_i = (2.0 * KB_SI * float(T_vir)) / (0.59 * MP_SI * G_SI)
    M_atom_n = (v2_n ** 1.5) / np.sqrt((4.0 * math.pi / 3.0) * Delta_c * rho_m) / MSUN_SI
    M_atom_i = (v2_i ** 1.5) / np.sqrt((4.0 * math.pi / 3.0) * Delta_c * rho_m) / MSUN_SI
    return np.exp(f_ion * np.log(M_atom_i) + (1.0 - f_ion) * np.log(M_atom_n))


def integrate_v5_bg(
    pars: dict,
    cw_wff: float = CW_VIR,
    kappa: float | None = None,
    locked_precision: bool = False,
    M_peak: float = M_PEAK_CANON,
    alpha_lo: float = ALPHA_LO_CANON,
    beta_hi: float = BETA_HI_CANON,
    T_vir: float = T_VIR_ATOM_CANON,
    z_evol_gamma: float = 0.0,
    z_cut: float | None = None,
    rho_L_bare: float = 0.0,
    instantaneous: bool = False,
    n_mass_quad: int = 72,
):
    """8193-node RK4 background integration of the canonical Cosmic Levity v5.0 law."""
    wb = float(pars["wb"])
    wc = float(pars["wc"])
    logA = float(pars["logA"])
    ns = float(pars["ns"])
    tau = float(pars["tau"])
    kap = float(pars["kappa"]) if kappa is None else float(kappa)
    cw = float(cw_wff)

    wm = wb + wc
    mass = M2_REF / 9.0
    N_full, fine, a_fine, rho_r, p_r, stride = thermal_grid()
    N_sub = N_full[::stride]
    n_sub = len(N_sub)
    step = float(N_sub[1] - N_sub[0])
    step_full = float(N_full[1] - N_full[0])

    # Smooth initial turn-on taper identical to v4_history.py
    dN_on_arr = fine - N_full[0]
    t_arr = np.clip(dN_on_arr / 0.25, 0.0, 1.0)
    tap_arr = np.where(
        dN_on_arr <= 0.0, 0.0,
        np.where(dN_on_arr < 0.25, (t_arr ** 3) * (10.0 - 15.0 * t_arr + 6.0 * t_arr * t_arr), 1.0),
    )

    # Single reference h_ref = 0.672 preserves exact physical transfer-function h-invariance (< 3.5e-6)
    sig_sp, wm_tot, z_re = classy_sigma_table_cold(
        wb, wc, logA, ns, tau, 0.672, locked_precision=locked_precision,
    )
    D_lcdm0 = lcdm_D0(wb, wc, 0.672)
    M_atom_fine = build_atomic_cooling_mass(a_fine, wm_tot, z_re, T_vir=T_vir)

    # Dense logarithmic halo-mass quadrature grid M in [10^6, 3e15] Msun
    lnM_q = np.linspace(math.log(1.0e6), math.log(3.0e15), int(n_mass_quad))
    M_q = np.exp(lnM_q)
    dlnM = float(lnM_q[1] - lnM_q[0])
    sig0_q = np.exp(sig_sp(lnM_q)) / D_lcdm0
    dlnsig_q = np.abs(sig_sp(lnM_q, 1))

    # Dimensionless e-fold baryonic ordering rate kernel:
    #   R_HMF(N) = (1 / rho_m0) * int (dM_h / dN) * f_hat(M_h, z) * (dn_ST / dM_h) dM_h
    #            = A_acc * (1 + 1.11 z) * int (M_h / 10^12)^0.1 * cut(M_h) * f_hat(M_h, z) * f_ST(nu) * |d ln sigma / d ln M| d ln M
    # Note exact cancellation of rho_m0! Units of R_HMF are pure dimensionless [per e-fold].
    # Thus S_N(N) = kappa * (wb / a^3) * R_HMF(N) has exact density units [H100^2 = Omega h^2]!
    base_mass_fac = A_ACC_FAKHOURI * ((M_q / 1.0e12) ** 0.1) * dlnsig_q * dlnM
    sfe_static = 2.0 / (((M_q / float(M_peak)) ** (-float(alpha_lo))) + ((M_q / float(M_peak)) ** float(beta_hi)))
    sqrt_2_pi = math.sqrt(2.0 / math.pi)
    sqrt_a = math.sqrt(a_ST)

    a0 = float(a_fine[0])
    wr_eff = (float(rho_r[0]) / 3.0) * (a0 ** 4)
    a_eq = wr_eff / wm
    D0 = (2.0 / 3.0) * a_eq * (1.0 + 1.5 * (a0 / a_eq))
    Dp0 = a0

    def eval_hmf_rate_and_bias(i: int, z_cur: float, D: float):
        """Return (R_HMF(N), b_L_eff(N), f_coll_gt_atom(N)) live at (i, z, D)."""
        D_pos = max(D, 1e-30)
        nu = DELTA_C / (sig0_q * D_pos)
        nu_p = sqrt_a * nu
        mask = nu_p < 9.5
        if not np.any(mask):
            return 0.0, 0.0, 0.0
        nu_m = nu[mask]
        np_m = nu_p[mask]
        np2 = np_m * np_m
        f_st = A_ST * sqrt_2_pi * (1.0 + (np2 ** (-p_ST))) * np_m * np.exp(-0.5 * np2)
        M_cut = float(M_atom_fine[i])
        cut_w = 1.0 / (1.0 + (M_cut / M_q[mask]) ** 2)
        if abs(float(z_evol_gamma)) > 1e-12:
            sfe_m = 2.0 / (
                ((M_q[mask] / float(M_peak)) ** (-float(alpha_lo))) * (((1.0 + z_cur) / 3.0) ** (-float(z_evol_gamma)))
                + ((M_q[mask] / float(M_peak)) ** float(beta_hi))
            )
        else:
            sfe_m = sfe_static[mask]

        w_sfr = base_mass_fac[mask] * cut_w * sfe_m * f_st
        s_sum = float(np.sum(w_sfr))
        if s_sum <= 1e-35:
            return 0.0, 0.0, 0.0
        # Exact Sheth & Tormen (1999) Lagrangian peak-background-split bias
        b_L_m = (np2 - 1.0) / DELTA_C + (2.0 * p_ST / DELTA_C) / (1.0 + (np2 ** p_ST))
        b_L_eff = float(np.sum(w_sfr * b_L_m)) / s_sum
        R_hmf = s_sum * (1.0 + 1.11 * z_cur)
        f_coll = float(np.sum(cut_w * f_st * dlnsig_q[mask] * dlnM))
        return R_hmf, b_L_eff, min(1.0, max(0.0, f_coll))

    # State vector y = [W, Wp, D, Dp, q_bg, lnPhi_W, X_bg, V_bg]
    def eval_rhs(y, i):
        W, Wp, D, Dp, q_bg, lnPhi_W, X_bg, V_bg = y
        aa = float(a_fine[i])
        a2 = aa * aa
        z_cur = 1.0 / aa - 1.0
        tap = float(tap_arr[i])
        if z_cut is not None and z_cur > float(z_cut):
            tap = 0.0

        b = mass * W
        disc = b * b + a2 * (wm / (aa * a2) + float(rho_r[i]) / 3.0 + max(0.0, q_bg) + float(rho_L_bare)) + 2.0 * mass * Wp
        if not np.isfinite(disc) or disc <= 0.0:
            raise ArithmeticError(f"Negative discriminant at i={i}")
        hc = math.sqrt(disc) - b
        H = hc / aa
        phi = -(M2_REF * W) / (3.0 * hc)
        dM = -phi
        rho_de = q_bg + float(rho_L_bare) + mass * 2.0 * (Wp - hc * W) / a2
        p_de = -q_bg - float(rho_L_bare) - mass * 2.0 * hc * (1.0 - phi) * W / a2
        hcp = -0.5 * (hc * hc + a2 * (float(p_r[i]) + 3.0 * p_de))
        eps_H = hcp / (hc * hc) - 1.0
        Om_a = (wm / (aa * a2)) / (H * H)
        sqOm = math.sqrt(max(Om_a, 1e-8))
        rho_b = wb / (aa * a2)

        R_hmf, b_L_eff, f_coll = eval_hmf_rate_and_bias(i, z_cur, D)
        S_N = tap * kap * rho_b * R_hmf

        PhiW_p3 = math.exp(3.0 * lnPhi_W)
        PhiW_m3 = math.exp(-3.0 * lnPhi_W)
        S_N_W = PhiW_p3 * S_N
        Y_bg = S_N_W / sqOm
        # F_cov = Y_bg / (Phi_W^3 * rho_b) = tap * kap * R_hmf / sqrt(Om_a)
        # (exact residual-time-shift factor for covariant synchronous-gauge perturbation!)
        F_cov = max(tap * kap * R_hmf / sqOm, 1e-35)

        if instantaneous:
            dX_dN = 0.0
            dV_dN = 0.0
            FW = S_N_W
        else:
            dX_dN = sqOm * V_bg
            dV_dN = sqOm * ((cw * cw) * (Y_bg - X_bg) - 2.0 * cw * V_bg)
            FW = sqOm * max(0.0, X_bg)
        q_N = PhiW_m3 * FW + 3.0 * dM * q_bg

        up_q = hc * q_N
        wpp = (hcp + (4.0 - 3.0 * phi) * hc * hc) * W - 0.5 * a2 * (up_q / mass)
        pn = -(
            up_q + mass * (2.0 / a2) * ((hcp - 2.0 * (1.0 - phi) * hc * hc) * W + (1.0 - 2.0 * phi) * hc * Wp)
        ) / hc
        Dpp = -(2.0 + eps_H) * Dp + 1.5 * Om_a * D

        dy = np.array([Wp / hc, wpp / hc, Dp, Dpp, q_N, phi, dX_dN, dV_dN], dtype=np.float64)
        extra = (
            q_bg, hc * R_hmf, H, hc, hcp, rho_de, p_de, pn,
            f_coll, R_hmf, b_L_eff, b_L_eff, Om_a, D, Dp, f_coll, q_N, F_cov,
            lnPhi_W, X_bg, V_bg, Y_bg, dX_dN, dV_dN, S_N_W, FW,
        )
        return dy, extra

    y = np.array([0.0, 0.0, D0, Dp0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rows_sub = np.empty((n_sub, 28), dtype=np.float64)
    n_fine = len(fine)
    for r_idx in range(n_sub):
        i = 2 * r_idx
        k1, ex = eval_rhs(y, i)
        rows_sub[r_idx, :2] = y[:2]
        rows_sub[r_idx, 2:28] = ex
        if i + 2 < n_fine:
            k2, _ = eval_rhs(y + 0.5 * step * k1, i + 1)
            k3, _ = eval_rhs(y + 0.5 * step * k2, i + 1)
            k4, _ = eval_rhs(y + step * k3, i + 2)
            y = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    drho_sub = CubicSpline(N_sub, rows_sub[:, 7])(N_sub, 1)
    H2_sub = rows_sub[:, 4] ** 2
    bianchi_sub = float(np.max(np.abs(drho_sub + 3.0 * (rows_sub[:, 7] + rows_sub[:, 8])) / np.maximum(H2_sub, 1e-12)))

    S_N_W_sub = rows_sub[:, 26]
    FW_sub = rows_sub[:, 27]
    int_S = float(trapezoid(S_N_W_sub, N_sub))
    int_F_z0 = float(trapezoid(FW_sub, N_sub))
    if instantaneous:
        int_F_future = 0.0
    else:
        int_F_future = (2.0 / cw) * float(y[6]) + (1.0 / (cw * cw)) * float(y[7])
    cons_ratio_z0 = int_F_z0 / max(int_S, 1e-30)
    cons_ratio_tot = (int_F_z0 + int_F_future) / max(int_S, 1e-30)

    rows = CubicSpline(N_sub, rows_sub[:, :20], axis=0)(N_full)
    rows[:, 7] = CubicHermiteSpline(N_sub, rows_sub[:, 7], -3.0 * (rows_sub[:, 7] + rows_sub[:, 8]))(N_full)

    # Smooth log(F_cov) derivative (zero out where R_hmf is negligible at very high z to avoid spline oscillation)
    F_cov_sub = rows_sub[:, 19]
    active_m = F_cov_sub > 1e-25 * max(float(np.max(F_cov_sub)), 1e-30)
    lnF_sub = np.log(np.maximum(F_cov_sub, 1e-35))
    dlnF_sub = np.where(active_m, np.gradient(lnF_sub, N_sub), 0.0)
    Y_N_sub = CubicSpline(N_sub, rows_sub[:, 23])(N_sub, 1)

    meta = dict(
        N_sub=N_sub,
        step=0.5 * step_full,
        bianchi_res=bianchi_sub,
        z_re=float(z_re),
        kappa=float(kap),
        cw_wff=float(cw),
        M_peak=float(M_peak),
        alpha_lo=float(alpha_lo),
        beta_hi=float(beta_hi),
        T_vir=float(T_vir),
        z_evol_gamma=float(z_evol_gamma),
        instantaneous=bool(instantaneous),
        q_bg_sub=rows_sub[:, 2].copy(),
        q_N_sub=rows_sub[:, 18].copy(),
        R_hmf_sub=rows_sub[:, 11].copy(),
        b_L_sub=rows_sub[:, 12].copy(),
        F_cov_sub=F_cov_sub.copy(),
        lnF_cov_sub=lnF_sub,
        dlnF_cov_sub=dlnF_sub,
        lnPhi_W_sub=rows_sub[:, 20].copy(),
        X_bg_sub=rows_sub[:, 21].copy(),
        V_bg_sub=rows_sub[:, 22].copy(),
        Y_bg_sub=rows_sub[:, 23].copy(),
        X_N_sub=rows_sub[:, 24].copy(),
        V_N_sub=rows_sub[:, 25].copy(),
        Y_N_sub=Y_N_sub,
        S_N_W_sub=S_N_W_sub.copy(),
        FW_sub=FW_sub.copy(),
        D_lcdm0=float(D_lcdm0),
        wm_tot=float(wm_tot),
        weyl_cons_z0=float(cons_ratio_z0),
        weyl_cons_tot=float(cons_ratio_tot),
        weyl_cons_err=float(abs(cons_ratio_tot - 1.0)),
    )
    return N_full, rows, meta


def build_v5_table(
    folder: Path,
    pars: dict,
    cw_wff: float = CW_VIR,
    kappa: float | None = None,
    locked_precision: bool = False,
    c_E: float = 0.25,
    alpha_D: float = 0.5,
    homog_mode: bool = False,
    **bg_kwargs,
) -> dict:
    """Build background.npz and CLASS table.bin for v5.0 (sf_mode == 14, flags = 4 [or 6 if homog])."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    N, rows, p = integrate_v5_bg(
        pars, cw_wff=cw_wff, kappa=kappa, locked_precision=locked_precision, **bg_kwargs,
    )
    W, Wp, q_bg, R_tau, H, h, hp, rho, pr, pN, f_coll, R_hmf, b_L_val, b_L_dup, Om, D, Dp, f_coll2, q_N, F_cov = rows.T
    delta_M = M2_REF * W / (3.0 * h)
    phi_arr = -delta_M
    lnPhi_W_full = CubicSpline(p["N_sub"], p["lnPhi_W_sub"])(N)
    X_full = CubicSpline(p["N_sub"], p["X_bg_sub"])(N)
    V_full = CubicSpline(p["N_sub"], p["V_bg_sub"])(N)
    Y_full = CubicSpline(p["N_sub"], p["Y_bg_sub"])(N)
    S_N_W_full = CubicSpline(p["N_sub"], p["S_N_W_sub"])(N)
    FW_full = CubicSpline(p["N_sub"], p["FW_sub"])(N)

    np.savez(
        folder / "background.npz",
        N=N, H=H, hc=h, hcp=hp, rho=rho, p=pr, q_bg=q_bg, q_N=q_N,
        delta_M=delta_M, phi=phi_arr, lnPhi_W=lnPhi_W_full,
        W=W, Wp=Wp, f_coll=f_coll, R_hmf=R_hmf, b_L=b_L_val, F_cov=F_cov,
        X_bg=X_full, V_bg=V_full, Y_bg=Y_full, S_N_W=S_N_W_full, FW=FW_full,
        Om=Om, D=D, Dp=Dp,
    )

    N_half = np.linspace(N[0], 0.0, 2 * (len(N) - 1) + 1)
    vals = np.column_stack([f_coll, R_tau * H100, W / H100, Wp, rho * (H100 ** 2), pr * (H100 ** 2)])
    ds = CubicSpline(N, vals)(N, 1)
    ds[:, 2] = Wp / (h * H100)
    ds[:, 4] = -3.0 * (rho + pr) * (H100 ** 2)
    ds[:, 5] = pN * (H100 ** 2)

    # In v5_hmf_mode (flags bit 4):
    #   force block (b.w) = SFR-weighted Sheth-Tormen Lagrangian bias b_L(N)
    #   lnW block (dlnW_dN) = ln(F_cov(N)) -> derivative d(ln F_cov)/dN for exact gauge covariance
    bL_sp = CubicSpline(p["N_sub"], p["b_L_sub"])
    force = np.column_stack([bL_sp(N_half), bL_sp(N_half, 1)])

    H100_2 = H100 ** 2
    qbg_sp = CubicHermiteSpline(p["N_sub"], p["q_bg_sub"] * H100_2, p["q_N_sub"] * H100_2)
    qbg_block = np.column_stack([qbg_sp(N_half), qbg_sp(N_half, 1)])

    X_sp = CubicHermiteSpline(p["N_sub"], p["X_bg_sub"] * H100_2, p["X_N_sub"] * H100_2)
    V_sp = CubicHermiteSpline(p["N_sub"], p["V_bg_sub"] * H100_2, p["V_N_sub"] * H100_2)
    Y_sp = CubicHermiteSpline(p["N_sub"], p["Y_bg_sub"] * H100_2, p["Y_N_sub"] * H100_2)
    phi_m3_sub = np.exp(-3.0 * p["lnPhi_W_sub"])
    dlnPhi_sub = CubicSpline(p["N_sub"], p["lnPhi_W_sub"])(p["N_sub"], 1)
    phi_m3_sp = CubicHermiteSpline(p["N_sub"], phi_m3_sub, -3.0 * dlnPhi_sub * phi_m3_sub)
    lnF_sp = CubicHermiteSpline(p["N_sub"], p["lnF_cov_sub"], p["dlnF_cov_sub"])

    X_block = np.column_stack([X_sp(N_half), X_sp(N_half, 1)])
    V_block = np.column_stack([V_sp(N_half), V_sp(N_half, 1)])
    Y_block = np.column_stack([Y_sp(N_half), Y_sp(N_half, 1)])
    phim3_block = np.column_stack([phi_m3_sp(N_half), phi_m3_sp(N_half, 1)])
    lnW_block = np.column_stack([lnF_sp(N_half), lnF_sp(N_half, 1)])

    flags = 6.0 if homog_mode else 4.0  # bit 4 = v5_hmf_mode; bit 2 = homog_mode
    with (folder / "table.bin").open("wb") as f:
        header = np.array([
            len(N) - 1, N[0], 2.0 * p["step"], 14.0,
            M2_REF * H100_2, float(cw_wff),
            3.0, float(p["kappa"]), float(c_E), float(alpha_D), flags,
        ], dtype="=f8")
        header.tofile(f)
        CubicHermiteSpline(N, vals, ds).c.transpose(1, 0, 2).astype("=f8").tofile(f)
        force.astype("=f8").tofile(f)
        qbg_block.astype("=f8").tofile(f)
        X_block.astype("=f8").tofile(f)
        V_block.astype("=f8").tofile(f)
        Y_block.astype("=f8").tofile(f)
        phim3_block.astype("=f8").tofile(f)
        lnW_block.astype("=f8").tofile(f)

    # Derived summary diagnostics
    sp_lnPhi = CubicSpline(N, lnPhi_W_full)
    xi1 = float(math.exp(sp_lnPhi(-math.log(2.0)) - sp_lnPhi(0.0)))
    w_arr = pr / np.maximum(rho, 1e-30)
    z_arr = np.exp(-N) - 1.0
    mask_w = (z_arr < 3.0) & (z_arr > 0.01)
    idx_w = np.where(mask_w)[0]
    z_w_m1 = float("nan")
    for k_i in range(len(idx_w) - 1):
        i0, i1 = idx_w[k_i], idx_w[k_i + 1]
        if (w_arr[i0] + 1.0) * (w_arr[i1] + 1.0) <= 0.0:
            frac = (-1.0 - w_arr[i0]) / (w_arr[i1] - w_arr[i0])
            z_w_m1 = float(z_arr[i0] + frac * (z_arr[i1] - z_arr[i0]))
            break

    sp_SNW = CubicSpline(p["N_sub"], p["S_N_W_sub"])
    N0_grid = float(p["N_sub"][0])
    int_S_tot = float(sp_SNW.integrate(N0_grid, 0.0))
    pct_src_lt6 = 100.0 * float(sp_SNW.integrate(-math.log(7.0), 0.0)) / max(int_S_tot, 1e-30)
    pct_src_gt6 = 100.0 * float(sp_SNW.integrate(N0_grid, -math.log(7.0))) / max(int_S_tot, 1e-30)
    pct_src_gt10 = 100.0 * float(sp_SNW.integrate(N0_grid, -math.log(11.0))) / max(int_S_tot, 1e-30)

    q_weyl_full = np.exp(3.0 * lnPhi_W_full) * q_bg
    sp_qw = CubicSpline(N, q_weyl_full)
    pct_dep_gt6 = 100.0 * float(sp_qw(-math.log(7.0))) / max(float(q_weyl_full[-1]), 1e-30)
    pct_dep_gt10 = 100.0 * float(sp_qw(-math.log(11.0))) / max(float(q_weyl_full[-1]), 1e-30)

    idx_pk_rho = int(np.argmax(rho))
    peak_pct = 100.0 * (float(rho[idx_pk_rho]) / max(float(rho[-1]), 1e-30) - 1.0)
    bE_z0 = 1.0 + float(bL_sp(0.0))
    bE_z2 = 1.0 + float(bL_sp(-math.log(3.0)))

    return dict(
        h=float(H[-1]),
        H0=float(H[-1] * 100.0),
        w0=float(w_arr[-1]),
        z_w_eq_m1=z_w_m1,
        peak_pct=peak_pct,
        Omega_DE=float(rho[-1] / (H[-1] ** 2)),
        delta_M0=float(delta_M[-1]),
        Phi_W0=float(math.exp(lnPhi_W_full[-1])),
        Xi1=xi1,
        bE_z0=bE_z0,
        bE_z2=bE_z2,
        bianchi_res=float(p["bianchi_res"]),
        weyl_cons_z0=float(p["weyl_cons_z0"]),
        weyl_cons_tot=float(p["weyl_cons_tot"]),
        weyl_cons_err=float(p["weyl_cons_err"]),
        weyl_src_pct_lt6=pct_src_lt6,
        weyl_src_pct_gt6=pct_src_gt6,
        weyl_src_pct_gt10=pct_src_gt10,
        weyl_dep_pct_lt6=100.0 - pct_dep_gt6,
        weyl_dep_pct_gt6=pct_dep_gt6,
        weyl_dep_pct_gt10=pct_dep_gt10,
        z_re=float(p["z_re"]),
        kappa=float(p["kappa"]),
        cw_wff=float(cw_wff),
        M_peak=float(p["M_peak"]),
        alpha_lo=float(p["alpha_lo"]),
        beta_hi=float(p["beta_hi"]),
    )


if __name__ == "__main__":
    import tempfile
    pars_test = dict(wb=0.02224, wc=0.1187, logA=3.042, ns=0.964, tau=0.054, kappa=1.65)
    with tempfile.TemporaryDirectory() as td:
        m = build_v5_table(Path(td), pars_test)
        print("v5_history.py self-test:")
        for k, v in m.items():
            print(f"  {k:22s}: {v}")
        assert m["bianchi_res"] < 1e-9, f"Bianchi residual too large: {m['bianchi_res']}"
        assert m["weyl_cons_err"] < 1e-7, f"Weyl conservation error: {m['weyl_cons_err']}"
        assert 0.85 < m["Xi1"] < 0.92, f"Unexpected Xi1: {m['Xi1']}"
        print("ALL v5_history.py SELF-TESTS PASSED!")
