#!/usr/bin/env python3
"""Standalone v4.0 Local-Gravity (Solar-System PPN & LLR) Verification Script.

Integrates the certified Cosmic Levity v4.0 (k = 6, sf_mode = 14) cosmological background
to obtain (H_0, delta_M(0), d ln |A_0| / dN), then solves the exact nonlinear static
spherically symmetric exterior ODEs from r = R_sun through 1 AU and 100 AU to 1 pc for
both c_E = 0.25 (canonical) and c_E = 0.00 (unregulated), comparing directly against the
exact closed-form weak-field PPN expansion and Cassini / Lunar Laser Ranging bounds.

Zero hardcoded host paths; runs cleanly from any clean checkout of levity-release/.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

REPO = Path(__file__).resolve().parent.parent
SF_DIR = REPO / "native_class/k5_scalefree"
RECEIPTS = REPO / "receipts"

for _p in (str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v5_history as v5h

C_SI = 299792458.0
G_SI = 6.67430e-11
MSUN_SI = 1.98847e30
AU_SI = 1.495978707e11
RSUN_SI = 6.957e8
R_EM_SI = 3.844e8
MPC_SI = 3.085677581491367e22
RS_SUN_SI = 2.0 * G_SI * MSUN_SI / (C_SI ** 2)


def run_v4_ppn(pars: dict | None = None, bg_override: tuple[float, float, float] | None = None) -> dict:
    if bg_override is not None:
        H0_kms, delta_M0, dlnA0_dN = bg_override
    else:
        if pars is None:
            manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
            pars = dict(manifest["v50_locked_endpoints"]["Cosmic_Levity_k6"]["physical"])

        # 1. Integrate exact canonical v5.1 cosmological background
        N_bg, rows_bg, meta = v5h.integrate_v5_bg(pars, cw_wff=v5h.CW_VIR, locked_precision=False)
        H0_kms = float(rows_bg[-1, 4] * 100.0)
        dM_arr = v5h.M2_REF * rows_bg[:, 0] / (3.0 * rows_bg[:, 5])
        H_arr = rows_bg[:, 4]
        delta_M0 = float(dM_arr[-1])
        sp_lnA0 = CubicSpline(N_bg[-40:], np.log(np.abs(dM_arr[-40:]) * H_arr[-40:]))
        dlnA0_dN = float(sp_lnA0(0.0, 1))

    H0_SI = (H0_kms * 1e3) / MPC_SI
    R_H_SI = C_SI / H0_SI

    eps_sun = RS_SUN_SI / R_H_SI
    u_sun = RSUN_SI / R_H_SI
    u_au = AU_SI / R_H_SI
    u_100au = 100.0 * u_au
    u_pc = (MPC_SI / 1e6) / R_H_SI
    u_em = R_EM_SI / R_H_SI

    results = {}
    for c_E in (0.25, 0.00):
        # Exact closed-form static exterior integrals from T^r_t = 0 and radial Bianchi:
        #   A_t(r) = A_0 exp(2 alpha / (1 - c_E)),  p = 2 (1 + c_E) / (1 - c_E)
        #   Delta T^t_t(alpha) = A_0^2 * [-(c_E + 3)/(c_E + 1)] * (exp(p alpha) - 1)
        #   Delta T^r_r(alpha) = A_0^2 * [-(1 - c_E)/(c_E + 1)] * (exp(p alpha) - 1)
        p_exp = 2.0 * (1.0 + c_E) / (1.0 - c_E)
        c_T = -(c_E + 3.0) / (c_E + 1.0)
        c_R = -(1.0 - c_E) / (c_E + 1.0)
        f_T = c_T * p_exp
        f_R = c_R * p_exp

        def rhs(lnu, y):
            u = math.exp(lnu)
            m_bar, al_bar, psi_bar = y
            f_schw = 1.0 - eps_sun / u
            al_tot = 0.5 * math.log1p(-eps_sun / u) + eps_sun * al_bar
            em1 = math.expm1(p_exp * al_tot)
            dtt = (delta_M0 ** 2) * c_T * em1
            dtr = (delta_M0 ** 2) * c_R * em1
            dm_dlnu = 0.5 * (u ** 3) * (dtt / eps_sun)
            dal_dlnu = (2.0 * m_bar / u - (u ** 2) * (dtr / eps_sun)) / (2.0 * f_schw)
            # Isotropic-radius map d ln(r/R) / d ln r = 1 - exp(beta):
            # linearizing around Schwarzschild gives d(psi_bar)/d ln u = -m_bar / (u * f_schw^(3/2))
            dpsi_dlnu = -m_bar / (u * (f_schw ** 1.5))
            return [dm_dlnu, dal_dlnu, dpsi_dlnu]

        sol = solve_ivp(
            rhs,
            (math.log(u_sun), math.log(u_pc)),
            [0.0, 0.0, 0.0],
            method="Radau",
            t_eval=[math.log(u_sun), math.log(u_au), math.log(u_100au), math.log(u_pc)],
            rtol=1e-12,
            atol=1e-45,
        )
        assert sol.success, sol.message

        def extract(idx, u_here):
            m_bar, al_bar, psi_bar = float(sol.y[0, idx]), float(sol.y[1, idx]), float(sol.y[2, idx])
            # Areal-radius metric ratio beta/(-alpha) - 1 (retained for diagnostic reference)
            frac_beta = 2.0 * m_bar
            frac_alpha = -2.0 * u_here * al_bar
            dgamma_areal_num = frac_beta - frac_alpha
            dgamma_areal_ana = 0.5 * (f_R - f_T) * ((delta_M0 * u_here) ** 2)
            # Isotropic-coordinate spatial-to-temporal potential ratio U_sp(R)/U_t(R) - 1:
            #   U_sp(R) = (m/R) * (1 + 2 u psi_bar),  U_t(R) = (m/R) * (1 - 2 u al_bar)
            #   => U_sp/U_t - 1 = 2 u (psi_bar + al_bar) = (f_R / 2) * (A_0 R)^2 = -(A_0 R)^2
            dgamma_iso_num = 2.0 * u_here * (psi_bar + al_bar)
            dgamma_iso_ana = 0.5 * f_R * ((delta_M0 * u_here) ** 2)
            _, dal_dlnu_here, _ = rhs(math.log(u_here), [m_bar, al_bar, psi_bar])
            # Exact coordinate-invariant circular-orbit Keplerian acceleration: Omega^2 = alpha'(r)/r
            dG_over_G = 2.0 * u_here * dal_dlnu_here
            return dict(
                r_over_RH=u_here,
                gamma_iso_minus_1_num=dgamma_iso_num,
                gamma_iso_minus_1_ana=dgamma_iso_ana,
                rel_diff_iso_num_vs_ana=abs(dgamma_iso_num - dgamma_iso_ana) / max(abs(dgamma_iso_ana), 1e-60),
                gamma_areal_minus_1_num=dgamma_areal_num,
                gamma_areal_minus_1_ana=dgamma_areal_ana,
                gamma_PPN_minus_1_num=dgamma_iso_num,
                gamma_PPN_minus_1_ana=dgamma_iso_ana,
                rel_diff_num_vs_ana=abs(dgamma_iso_num - dgamma_iso_ana) / max(abs(dgamma_iso_ana), 1e-60),
                delta_G_eff_over_G=dG_over_G,
            )

        at_1au = extract(1, u_au)
        at_100au = extract(2, u_100au)
        at_1pc = extract(3, u_pc)
        dG_em = 0.25 * (2.0 * f_R - f_T) * ((delta_M0 * u_em) ** 2)
        Gdot_over_GH0_LLR = 2.0 * dG_em * dlnA0_dN
        # Shapiro frequency-shift fractional deviation in the (t,t)+(r,r) closure at fixed heliocentric distances:
        #   delta_y / y_GR = ((1 + c_E)/(1 - c_E)) * (A_0 b)^2 * (0.5 * ln(4 r1 r2 / b^2) - 1)
        # Evaluated for equal 1 AU legs (ln(2L/b) - 1) and for Cassini geometry (r1 = 1 AU, r2 = 8.43 AU).
        # Note: since Shapiro delay scales as (1 + gamma), comparing against Cassini's |gamma - 1| < 2.3e-5
        # uses 2 * |delta_y / y_GR|.
        u_b_cas = 1.6 * u_sun
        u_r2_cas = 8.43 * u_au
        cassini_shapiro_frac_eq1AU = ((1.0 + c_E) / (1.0 - c_E)) * ((delta_M0 * u_b_cas) ** 2) * (math.log(2.0 * u_au / u_b_cas) - 1.0)
        cassini_shapiro_frac_cassini_geom = ((1.0 + c_E) / (1.0 - c_E)) * ((delta_M0 * u_b_cas) ** 2) * (0.5 * math.log(4.0 * u_au * u_r2_cas / (u_b_cas ** 2)) - 1.0)
        # Exact linearized unsubtracted 2 A_0^2 uniform-offset metric ratio at 1 AU:
        #   alpha + beta = -A_0^2 r^2 / 2  =>  |alpha + beta| / |alpha| = A_0^2 r^3 / (2 m)
        unsub_1au = 0.5 * ((delta_M0 * u_au) ** 2) / (eps_sun / (2.0 * u_au))

        results[f"cE_{c_E:.2f}"] = dict(
            c_E=c_E,
            p_exp=p_exp,
            f_T=f_T,
            f_R=f_R,
            at_1AU=at_1au,
            at_100AU=at_100au,
            at_1pc=at_1pc,
            cassini_shapiro_frac_b1p6Rsun_L1AU=cassini_shapiro_frac_eq1AU,
            cassini_shapiro_frac_cassini_1AU_8p43AU=cassini_shapiro_frac_cassini_geom,
            Gdot_over_GH0_LLR=Gdot_over_GH0_LLR,
            cassini_iso_margin_orders=round(math.log10(2.3e-5 / abs(at_1au["gamma_iso_minus_1_ana"])), 2),
            cassini_shapiro_margin_orders=round(math.log10(2.3e-5 / (2.0 * abs(cassini_shapiro_frac_cassini_geom))), 2),
            cassini_margin_orders=round(math.log10(2.3e-5 / abs(at_1au["gamma_iso_minus_1_ana"])), 2),
            LLR_margin_orders=round(math.log10(2.2e-3 / abs(Gdot_over_GH0_LLR)), 2),
            unsubtracted_2A0sq_offset_1AU=unsub_1au,
        )

    return dict(
        H0_kms_Mpc=round(H0_kms, 4),
        delta_M0=round(delta_M0, 6),
        dlnA0_dN=round(dlnA0_dN, 5),
        R_H_m=R_H_SI,
        bounds=results,
    )


if __name__ == "__main__":
    out = run_v4_ppn()
    b25 = out["bounds"]["cE_0.25"]
    b00 = out["bounds"]["cE_0.00"]
    print(f"=== Cosmic Levity v5.1 Local-Gravity (Quasi-Static Patch & LLR) Verification ===")
    print(f"  background: H0 = {out['H0_kms_Mpc']:.3f} km/s/Mpc, delta_M(0) = {out['delta_M0']:+.4f}, d ln|A_0|/dN = {out['dlnA0_dN']:+.4f}")
    print(
        f"  c_E = 0.25: (A0*1AU)^2 = {abs(b25['at_1AU']['gamma_iso_minus_1_ana']):.3e} "
        f"(num={abs(b25['at_1AU']['gamma_iso_minus_1_num']):.3e}, Cassini margin 10^{b25['cassini_iso_margin_orders']:.2f}) | "
        f"Shapiro (1+8.43 AU) = {b25['cassini_shapiro_frac_cassini_1AU_8p43AU']:.3e} (margin 10^{b25['cassini_shapiro_margin_orders']:.2f}) | "
        f"|Gdot/(G H0)|_LLR = {abs(b25['Gdot_over_GH0_LLR']):.3e} (margin 10^{b25['LLR_margin_orders']:.2f}) | "
        f"unsub 2A0^2 = {b25['unsubtracted_2A0sq_offset_1AU']:.3e}"
    )
    print(
        f"  c_E = 0.00: (A0*1AU)^2 = {abs(b00['at_1AU']['gamma_iso_minus_1_ana']):.3e} "
        f"(num={abs(b00['at_1AU']['gamma_iso_minus_1_num']):.3e}) | "
        f"|Gdot/(G H0)|_LLR = {abs(b00['Gdot_over_GH0_LLR']):.3e}"
    )
    assert abs(b25["at_1AU"]["gamma_iso_minus_1_ana"]) < 1.0e-31
    assert abs(b25["Gdot_over_GH0_LLR"]) < 2.0e-36
    assert b25["at_1pc"]["rel_diff_iso_num_vs_ana"] < 1e-6
    print("  [PASS] All v5.1 Solar-System local-patch & LLR checks verified.")
