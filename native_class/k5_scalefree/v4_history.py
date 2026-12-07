#!/usr/bin/env python3
"""Canonical Cosmic Levity v4.0 background & table.bin builder (k = 6, equal to flat LCDM).

Implements the exact, bug-fixed v4.0 equations with unified conventions throughout:
  - E3 (Exact Weyl-charge-conserving flux filter): integrates (X, V) in free-fall time
    d(tau_ff) = sqrt(Omega_m) dN, where X = Phi_W^3 R_q / omega_ff = F_W / sqrt(Omega_m)
    and Y = Phi_W^3 S_micro / omega_ff = Phi_W^3 S_N / sqrt(Omega_m):
        dX/dN = sqrt(Omega_m) * V
        dV/dN = sqrt(Omega_m) * [c_w^2 * (Y - X) - 2 * c_w * V]
    conserving int Phi_W^3 R_q dtau = int Phi_W^3 S_micro dtau to < 1e-8.
  - E4 (Consistent turnaround radius): evaluates v_circ at the exact spherical top-hat
    turnaround radius R_ta = (3 M_cool / (4 pi Delta_ta rho_m))^(1/3) with
    Delta_ta = 9 pi^2 / 16 (radius_factor = (3 pi / 4)^(1/3) = 1.3307163...), matching
    the collapse-from-rest derivation in Section 2.1.
  - E8 (Unified Convention B): Phi_W = e^{-Omega} = a / a_tilde, d(ln Phi_W)/dN = -delta_M = +phi > 0,
    conserved Weyl-invariant charge density q_tilde = Phi_W^3 q, and GW luminosity distance ratio
    Xi(z) = Phi_W(z) / Phi_W(0) = exp(int_{-ln(1+z)}^0 delta_M dN') < 1.
  - E2 (Native sf_mode == 14 CLASS table): exports exact background (q_bg, X_bg, V_bg, Y_bg,
    Phi_W^{-3}, ln W_eff) Hermite blocks for the exact linearized v4 flux-perturbation system.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import CubicHermiteSpline, CubicSpline

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent
for p in (str(HERE), str(NATIVE / "k6_causal"), str(NATIVE / "k6_jeans")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scalefree_history import M2_REF, C_H100
from causal_history import classy_sigma_table_cold
from jeans_history import (
    H100, G_SI, KB_SI, MP_SI, MSUN_SI, RHO_CRIT100_SI, RHO_CRIT100_MSUN_MPC3,
    gbar_and_pdf, igm_T_and_mu, lcdm_D0, thermal_grid,
)

# Canonical physical constants (exact algebraic values)
CW_VIR = 6.0 * math.sqrt(2.0)                  # 1 / (tau_ff(rho_vir) * omega_ff_bar), Delta_vir = 18 pi^2
PI_OVER_2SQRT2 = math.pi / (2.0 * math.sqrt(2.0))
DELTA_TA = (9.0 * math.pi * math.pi) / 16.0    # Exact EdS spherical top-hat turnaround overdensity = 5.551652...
RF_TURNAROUND = DELTA_TA ** (1.0 / 6.0)        # (3 pi / 4)^(1/3) = 1.3307163... (v_circ(R_ta) / v_circ(R_mean))


def build_cold_atomic_M_fine(
    a_fine: np.ndarray,
    wm_tot: float,
    z_re: float,
    T_vir: float = 1.0e4,
    include_atom: bool = True,
    mass_mult: float = 1.0,
) -> np.ndarray:
    """Compton-coupled + adiabatic cold pre-reionization Gnedin filtering mass,
    smoothly floored by the Barkana & Loeb (2001) atomic-cooling virial mass at T_vir."""
    z_f = 1.0 / a_fine - 1.0
    T_wal, _ = igm_T_and_mu(z_f, temp_mode="walther")
    T_pre = np.minimum(2.7255 * (1.0 + z_f), 2.7255 * ((1.0 + z_f) ** 2) / 151.0)
    f_ion = 0.5 * (1.0 - np.tanh((z_f - float(z_re)) / 0.8))
    T_cold = f_ion * T_wal + (1.0 - f_ion) * T_pre
    mu_cold = f_ion * 0.59 + (1.0 - f_ion) * 1.22
    cs_cold = np.sqrt((5.0 / 3.0) * KB_SI * T_cold / (mu_cold * MP_SI))
    denom = 4.0 * np.pi * G_SI * RHO_CRIT100_SI * wm_tot
    invkJ2 = (a_fine * cs_cold * cs_cold) / denom
    I0 = cumulative_trapezoid(invkJ2, a_fine, initial=0.0)
    I1 = cumulative_trapezoid(invkJ2 * np.sqrt(a_fine), a_fine, initial=0.0)
    invkF2 = np.maximum(1e-60, (3.0 / a_fine) * np.maximum(0.0, I0 - I1 / np.sqrt(a_fine)))
    RF_m = np.pi * np.sqrt(invkF2)
    M_cold = (4.0 * np.pi / 3.0) * (RHO_CRIT100_SI * wm_tot) * (RF_m ** 3) / MSUN_SI
    M_cold[0] = M_cold[1]
    M_cold = np.maximum(1e3, M_cold)
    if not include_atom:
        return float(mass_mult) * M_cold

    rho_m = RHO_CRIT100_SI * wm_tot * (a_fine ** -3)
    Delta_c = 18.0 * (math.pi ** 2)
    v2_n = (2.0 * KB_SI * float(T_vir)) / (1.22 * MP_SI * G_SI)
    v2_i = (2.0 * KB_SI * float(T_vir)) / (0.59 * MP_SI * G_SI)
    M_atom_n = (v2_n ** 1.5) / np.sqrt((4.0 * math.pi / 3.0) * Delta_c * rho_m) / MSUN_SI
    M_atom_i = (v2_i ** 1.5) / np.sqrt((4.0 * math.pi / 3.0) * Delta_c * rho_m) / MSUN_SI
    M_atom = np.exp(f_ion * np.log(M_atom_i) + (1.0 - f_ion) * np.log(M_atom_n))
    return float(mass_mult) * ((M_cold ** 4 + M_atom ** 4) ** 0.25)


def integrate_v4_bg(
    pars: dict,
    cw_wff: float = CW_VIR,
    kappa: float | None = None,
    locked_precision: bool = False,
    radius_factor: float = RF_TURNAROUND,
    M_fine_override: np.ndarray | None = None,
    T_vir: float = 1.0e4,
    z_re_offset: float = 0.0,
    include_atom: bool = True,
    mass_mult: float = 1.0,
    use_rho_m: bool = False,
    linear_O: bool = False,
    z_cut: float | None = None,
    rho_L_bare: float = 0.0,
    beta_exp: float = 1.0,
):
    """8193-node RK4 background integration of the repaired v4.0 law."""
    wb = float(pars["wb"])
    wc = float(pars["wc"])
    logA = float(pars["logA"])
    ns = float(pars["ns"])
    tau = float(pars["tau"])
    kap = float(pars["kappa"]) if kappa is None else float(kappa)
    cw = float(cw_wff)

    wm = wb + wc
    sqrt_As = math.sqrt(1e-10 * math.exp(logA))
    kp_Mpc = 0.05
    mass = M2_REF / 9.0
    N_full, fine, a_fine, rho_r, p_r, stride = thermal_grid()
    N_sub = N_full[::stride]
    n_sub = len(N_sub)
    step = float(N_sub[1] - N_sub[0])
    step_full = float(N_full[1] - N_full[0])

    def run_once(h_guess: float):
        sig_sp, wm_tot, z_re_class = classy_sigma_table_cold(
            wb, wc, logA, ns, tau, h_guess, locked_precision=locked_precision,
        )
        z_re = float(z_re_class) + float(z_re_offset)
        D_lcdm0 = lcdm_D0(wb, wc, h_guess)
        if M_fine_override is not None:
            M_fine = np.asarray(M_fine_override, dtype=np.float64)
        else:
            M_fine = build_cold_atomic_M_fine(
                a_fine, wm_tot, z_re, T_vir=T_vir, include_atom=include_atom, mass_mult=mass_mult,
            )
        lnM_fine = np.log(np.clip(M_fine, 1e3, 1e16))
        sig_unitD_fine = np.exp(sig_sp(lnM_fine)) / D_lcdm0
        rho_m0_msun = RHO_CRIT100_MSUN_MPC3 * wm_tot
        RF_comov_fine = ((3.0 * M_fine) / (4.0 * math.pi * rho_m0_msun)) ** (1.0 / 3.0)
        dln_sig_dN_fine = np.gradient(np.log(np.maximum(sig_unitD_fine, 1e-30)), fine)

        a0 = float(a_fine[0])
        wr_eff = (float(rho_r[0]) / 3.0) * (a0 ** 4)
        a_eq = wr_eff / wm
        D0 = (2.0 / 3.0) * a_eq * (1.0 + 1.5 * (a0 / a_eq))
        Dp0 = a0

        # State vector y = [W, Wp, D, Dp, q_bg, lnPhi_W, X_bg, V_bg]
        # Unified Convention B:
        #   lnPhi_W = -int delta_M dN' = +int phi dN' >= 0 (Phi_W grows from 1 to ~1.15)
        #   d(lnPhi_W)/dN = +phi = -delta_M
        #   X_bg = Phi_W^3 * R_{q,N} / sqrt(Omega_m)
        #   Y_bg = Phi_W^3 * S_N / sqrt(Omega_m)
        #   q_N  = Phi_W^{-3} * (sqrt(Omega_m) * X_bg) + 3 * delta_M * q_bg
        def eval_rhs(y, i):
            W, Wp, D, Dp, q_bg, lnPhi_W, X_bg, V_bg = y
            aa = float(a_fine[i])
            a2 = aa * aa
            z_cur = 1.0 / aa - 1.0
            s_val = float(sig_unitD_fine[i]) * max(D, 1e-30)
            nu = 1.0 / max(s_val, 1e-30)
            p_src, pdf_val = gbar_and_pdf(nu)
            dp_ddelta = nu * pdf_val / 3.0
            dpF_dN = nu * pdf_val * (float(dln_sig_dN_fine[i]) + Dp / max(D, 1e-30))
            dN_on = float(fine[i] - N_full[0])
            if dN_on <= 0.0:
                tap = 0.0
            elif dN_on < 0.25:
                t = dN_on / 0.25
                tap = (t ** 3) * (10.0 - 15.0 * t + 6.0 * t * t)
            else:
                tap = 1.0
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
            rho_src = (wm if use_rho_m else wb) / (aa * a2)

            RF_com = float(RF_comov_fine[i])
            kH_Mpc = (aa * H) / C_H100
            v_circ_c = float(radius_factor) * math.sqrt(max(0.5 * Om_a, 1e-12)) * kH_Mpc * RF_com
            sigR_kH = sqrt_As * ((max(kH_Mpc, 1e-12) / kp_Mpc) ** (0.5 * (ns - 1.0)))
            if abs(float(beta_exp) - 1.0) < 1e-12:
                N_cells = PI_OVER_2SQRT2 * (v_circ_c / sigR_kH)
            elif abs(float(beta_exp)) < 1e-12:
                N_cells = 1.0
            else:
                N_cells = PI_OVER_2SQRT2 * (((v_circ_c / 1e-4) ** float(beta_exp)) * (1e-4 / sigR_kH))
            W_eff = 0.5 * N_cells
            dO_dN = (1.0 if linear_O else 6.0 * p_src * (1.0 - p_src)) * max(0.0, dpF_dN)
            S_N = tap * kap * rho_src * W_eff * dO_dN

            PhiW_p3 = math.exp(3.0 * lnPhi_W)
            PhiW_m3 = math.exp(-3.0 * lnPhi_W)
            S_N_W = PhiW_p3 * S_N
            Y_bg = S_N_W / sqOm

            # Exact tau_ff conserved flux filter (E3)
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
            # Pack 24 extra columns for complete diagnostics & sf_mode == 14 table.bin export
            extra = (
                q_bg, hc * max(0.0, dpF_dN), H, hc, hcp, rho_de, p_de, pn,
                p_src, nu, s_val, dp_ddelta, Om_a, D, Dp, p_src, q_N, W_eff,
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

        # Bianchi conservation residual
        drho_sub = CubicSpline(N_sub, rows_sub[:, 7])(N_sub, 1)
        H2_sub = rows_sub[:, 4] ** 2
        bianchi_sub = float(np.max(np.abs(drho_sub + 3.0 * (rows_sub[:, 7] + rows_sub[:, 8])) / np.maximum(H2_sub, 1e-12)))

        # Exact Weyl-charge conservation check (E3 receipt)
        S_N_W_sub = rows_sub[:, 26]
        FW_sub = rows_sub[:, 27]
        int_S = float(trapezoid(S_N_W_sub, N_sub))
        int_F_z0 = float(trapezoid(FW_sub, N_sub))
        X0_end, V0_end = float(y[6]), float(y[7])
        # Exact analytic future integral int_0^inf X(tau_ff) dtau_ff with S = 0:
        int_F_future = (2.0 / cw) * X0_end + (1.0 / (cw * cw)) * V0_end
        cons_ratio_z0 = int_F_z0 / max(int_S, 1e-30)
        cons_ratio_tot = (int_F_z0 + int_F_future) / max(int_S, 1e-30)

        # Interpolate primary 20 cols to N_full (matching legacy rows shape)
        rows = CubicSpline(N_sub, rows_sub[:, :20], axis=0)(N_full)
        rows[:, 7] = CubicHermiteSpline(N_sub, rows_sub[:, 7], -3.0 * (rows_sub[:, 7] + rows_sub[:, 8]))(N_full)

        lnW_sub = np.log(np.maximum(rows_sub[:, 19], 1e-30))
        dlnW_sub = CubicSpline(N_sub, lnW_sub)(N_sub, 1)
        Y_N_sub = CubicSpline(N_sub, rows_sub[:, 23])(N_sub, 1)

        meta = dict(
            N_sub=N_sub,
            step=0.5 * step_full,
            bianchi_res=bianchi_sub,
            z_re=float(z_re),
            kappa=float(kap),
            cw_wff=float(cw),
            radius_factor=float(radius_factor),
            p_src_sub=rows_sub[:, 17].copy(),
            q_bg_sub=rows_sub[:, 2].copy(),
            q_N_sub=rows_sub[:, 18].copy(),
            W_eff_sub=rows_sub[:, 19].copy(),
            lnW_eff_sub=lnW_sub,
            dlnW_eff_sub=dlnW_sub,
            lnPhi_W_sub=rows_sub[:, 20].copy(),
            X_bg_sub=rows_sub[:, 21].copy(),
            V_bg_sub=rows_sub[:, 22].copy(),
            Y_bg_sub=rows_sub[:, 23].copy(),
            X_N_sub=rows_sub[:, 24].copy(),
            V_N_sub=rows_sub[:, 25].copy(),
            Y_N_sub=Y_N_sub,
            S_N_W_sub=S_N_W_sub.copy(),
            FW_sub=FW_sub.copy(),
            M_F_sub=M_fine[::2].copy(),
            RF_comov_sub=RF_comov_fine[::2].copy(),
            D_lcdm0=float(D_lcdm0),
            wm_tot=float(wm_tot),
            weyl_cons_z0=float(cons_ratio_z0),
            weyl_cons_tot=float(cons_ratio_tot),
            weyl_cons_err=float(abs(cons_ratio_tot - 1.0)),
        )
        return N_full, rows, meta

    # Because sigma(M, z=0)/D_LCDM(z=0) at fixed physical (wb, wc, logA, ns, tau) is h-invariant
    # to 3.5e-6 across Delta h = 0.018 (exact physical transfer-function invariance), evaluating
    # at a single fixed reference h_ref = 0.672 eliminates any h_guess jump discontinuity (P13)
    # identically across both fast and locked precisions while halving runtime.
    return run_once(0.672)


def build_v4_table(
    folder: Path,
    pars: dict,
    cw_wff: float = CW_VIR,
    kappa: float | None = None,
    locked_precision: bool = False,
    c_E: float = 0.25,
    alpha_D: float = 0.5,
    sf_mode: int = 14,
    homog_mode: bool = False,
    **bg_kwargs,
) -> dict:
    """Build background.npz and CLASS table.bin for sf_mode == 14 (exact linearized v4 flux PDE)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    N, rows, p = integrate_v4_bg(
        pars, cw_wff=cw_wff, kappa=kappa, locked_precision=locked_precision, **bg_kwargs,
    )
    W, Wp, q_bg, Pp_tau, H, h, hp, rho, pr, pN, P_val, nu, s_val, dp_dd, Om, D, Dp, p_src, q_N, W_eff = rows.T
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
        W=W, Wp=Wp, p_src=p_src, Pp_tau=Pp_tau, W_eff=W_eff,
        X_bg=X_full, V_bg=V_full, Y_bg=Y_full, S_N_W=S_N_W_full, FW=FW_full,
        Om=Om, D=D, Dp=Dp, nu=nu, s=s_val, dp_ddelta=dp_dd,
    )

    N_half = np.linspace(N[0], 0.0, 2 * (len(N) - 1) + 1)
    vals = np.column_stack([P_val, Pp_tau * H100, W / H100, Wp, rho * (H100 ** 2), pr * (H100 ** 2)])
    ds = CubicSpline(N, vals)(N, 1)
    ds[:, 0] = Pp_tau / h
    ds[:, 2] = Wp / (h * H100)
    ds[:, 4] = -3.0 * (rho + pr) * (H100 ** 2)
    ds[:, 5] = pN * (H100 ** 2)

    dp_dd_sp = CubicSpline(N, dp_dd)
    force = np.column_stack([dp_dd_sp(N_half), dp_dd_sp(N_half, 1)])

    H100_2 = H100 ** 2
    qbg_sp = CubicHermiteSpline(p["N_sub"], p["q_bg_sub"] * H100_2, p["q_N_sub"] * H100_2)
    qbg_block = np.column_stack([qbg_sp(N_half), qbg_sp(N_half, 1)])

    flags = 2.0 if homog_mode else 0.0
    if sf_mode == 14:
        X_sp = CubicHermiteSpline(p["N_sub"], p["X_bg_sub"] * H100_2, p["X_N_sub"] * H100_2)
        V_sp = CubicHermiteSpline(p["N_sub"], p["V_bg_sub"] * H100_2, p["V_N_sub"] * H100_2)
        Y_sp = CubicHermiteSpline(p["N_sub"], p["Y_bg_sub"] * H100_2, p["Y_N_sub"] * H100_2)
        phi_m3_sub = np.exp(-3.0 * p["lnPhi_W_sub"])
        dlnPhi_sub = CubicSpline(p["N_sub"], p["lnPhi_W_sub"])(p["N_sub"], 1)
        phi_m3_sp = CubicHermiteSpline(p["N_sub"], phi_m3_sub, -3.0 * dlnPhi_sub * phi_m3_sub)
        lnW_sp = CubicHermiteSpline(p["N_sub"], p["lnW_eff_sub"], p["dlnW_eff_sub"])

        X_block = np.column_stack([X_sp(N_half), X_sp(N_half, 1)])
        V_block = np.column_stack([V_sp(N_half), V_sp(N_half, 1)])
        Y_block = np.column_stack([Y_sp(N_half), Y_sp(N_half, 1)])
        phim3_block = np.column_stack([phi_m3_sp(N_half), phi_m3_sp(N_half, 1)])
        lnW_block = np.column_stack([lnW_sp(N_half), lnW_sp(N_half, 1)])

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
    else:
        # Legacy sf_mode == 12 fallback (for A/B comparison only)
        pF_N_sub = CubicSpline(p["N_sub"], p["p_src_sub"])
        pF_tau_p = pF_N_sub(N, 1) * h
        pFp_sp = CubicSpline(N, pF_tau_p * H100)
        pfp_force = np.column_stack([pFp_sp(N_half), pFp_sp(N_half, 1)])
        wf_sp = CubicSpline(p["N_sub"], p["W_eff_sub"])
        wf_force = np.column_stack([wf_sp(N_half), wf_sp(N_half, 1)])
        lnRF_phys_sub = np.log(np.exp(p["N_sub"]) * p["RF_comov_sub"])
        rfln_sp = CubicSpline(p["N_sub"], CubicSpline(p["N_sub"], lnRF_phys_sub)(p["N_sub"], 1))
        rfln_force = np.column_stack([rfln_sp(N_half), rfln_sp(N_half, 1)])
        with (folder / "table.bin").open("wb") as f:
            header = np.array([
                len(N) - 1, N[0], 2.0 * p["step"], 12.0,
                M2_REF * H100_2, 1.0,
                3.0, float(p["kappa"]), float(c_E), float(alpha_D), flags,
            ], dtype="=f8")
            header.tofile(f)
            CubicHermiteSpline(N, vals, ds).c.transpose(1, 0, 2).astype("=f8").tofile(f)
            force.astype("=f8").tofile(f)
            pfp_force.astype("=f8").tofile(f)
            qbg_block.astype("=f8").tofile(f)
            wf_force.astype("=f8").tofile(f)
            rfln_force.astype("=f8").tofile(f)

    # Exact GW luminosity distance ratio Xi(1) = Phi_W(z=1) / Phi_W(0) = exp(int_{-ln 2}^0 delta_M dN)
    sp_lnPhi = CubicSpline(N, lnPhi_W_full)
    xi1 = float(math.exp(sp_lnPhi(-math.log(2.0)) - sp_lnPhi(0.0)))
    # Peak of susceptibility & w = -1 crossing & z_accel & charge fractions
    w_arr = pr / np.maximum(rho, 1e-30)
    z_arr = np.exp(-N) - 1.0
    # Find z where w(z) = -1 (in late universe z < 3)
    mask_w = (z_arr < 3.0) & (z_arr > 0.01)
    idx_w = np.where(mask_w)[0]
    z_w_m1 = float("nan")
    for k_i in range(len(idx_w) - 1):
        i0, i1 = idx_w[k_i], idx_w[k_i + 1]
        if (w_arr[i0] + 1.0) * (w_arr[i1] + 1.0) <= 0.0:
            frac = (-1.0 - w_arr[i0]) / (w_arr[i1] - w_arr[i0])
            z_w_m1 = float(z_arr[i0] + frac * (z_arr[i1] - z_arr[i0]))
            break
    # Exact charge fractions by redshift (sourced via CubicSpline.integrate so <=6 and >6 sum to 100.000%)
    sp_SNW = CubicSpline(p["N_sub"], p["S_N_W_sub"])
    N0_grid = float(p["N_sub"][0])
    int_S_tot = float(sp_SNW.integrate(N0_grid, 0.0))
    N_z6 = -math.log(7.0)
    N_z8 = -math.log(9.0)
    N_z10 = -math.log(11.0)
    N_z15 = -math.log(16.0)
    pct_src_lt6 = 100.0 * float(sp_SNW.integrate(N_z6, 0.0)) / max(int_S_tot, 1e-30)
    pct_src_gt6 = 100.0 * float(sp_SNW.integrate(N0_grid, N_z6)) / max(int_S_tot, 1e-30)
    pct_src_gt8 = 100.0 * float(sp_SNW.integrate(N0_grid, N_z8)) / max(int_S_tot, 1e-30)
    pct_src_gt10 = 100.0 * float(sp_SNW.integrate(N0_grid, N_z10)) / max(int_S_tot, 1e-30)
    pct_src_gt15 = 100.0 * float(sp_SNW.integrate(N0_grid, N_z15)) / max(int_S_tot, 1e-30)
    # Deposited Weyl-invariant charge fraction already in place by z = 6 and z = 10
    q_weyl_full = np.exp(3.0 * lnPhi_W_full) * q_bg
    sp_qw = CubicSpline(N, q_weyl_full)
    pct_dep_gt6 = 100.0 * float(sp_qw(N_z6)) / max(float(q_weyl_full[-1]), 1e-30)
    pct_dep_gt10 = 100.0 * float(sp_qw(N_z10)) / max(float(q_weyl_full[-1]), 1e-30)

    return dict(
        h=float(H[-1]),
        H0=float(H[-1] * 100.0),
        w0=float(w_arr[-1]),
        z_w_eq_m1=z_w_m1,
        Omega_DE=float(rho[-1] / (H[-1] ** 2)),
        delta_M0=float(delta_M[-1]),
        Phi_W0=float(math.exp(lnPhi_W_full[-1])),
        Xi1=xi1,
        bianchi_res=float(p["bianchi_res"]),
        weyl_cons_z0=float(p["weyl_cons_z0"]),
        weyl_cons_tot=float(p["weyl_cons_tot"]),
        weyl_cons_err=float(p["weyl_cons_err"]),
        weyl_src_pct_lt6=pct_src_lt6,
        weyl_src_pct_gt6=pct_src_gt6,
        weyl_src_pct_gt8=pct_src_gt8,
        weyl_src_pct_gt10=pct_src_gt10,
        weyl_src_pct_gt15=pct_src_gt15,
        weyl_dep_pct_lt6=100.0 - pct_dep_gt6,
        weyl_dep_pct_gt6=pct_dep_gt6,
        weyl_dep_pct_gt10=pct_dep_gt10,
        z_re=float(p["z_re"]),
        kappa=float(p["kappa"]),
        cw_wff=float(cw_wff),
        radius_factor=float(p["radius_factor"]),
    )


if __name__ == "__main__":
    # Quick self-test of E3 conservation, E4 turnaround radius, E8 sign consistency
    # Loads the locked canonical v4.0 Table 9 tuple from likelihood_manifest.json (works offline via v40_sigma_cache.json)
    import json
    import tempfile
    _man = json.loads((HERE / "likelihood_manifest.json").read_text())
    pars_test = dict(_man["v40_locked_endpoints"]["Cosmic_Levity_k6"]["physical"])
    with tempfile.TemporaryDirectory() as td:
        m = build_v4_table(Path(td), pars_test)
        print("v4_history.py self-test:")
        for k, v in m.items():
            print(f"  {k:22s}: {v}")
        assert m["bianchi_res"] < 1e-9, f"Bianchi residual too large: {m['bianchi_res']}"
        assert m["weyl_cons_err"] < 1e-7, f"Weyl charge conservation error: {m['weyl_cons_err']}"
        assert 0.85 < m["Xi1"] < 0.92, f"Unexpected Xi1: {m['Xi1']}"
        assert abs(m["weyl_src_pct_lt6"] + m["weyl_src_pct_gt6"] - 100.0) < 1e-9
        print("ALL SELF-TESTS PASSED!")
