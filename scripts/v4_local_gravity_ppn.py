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

import v4_history as v4h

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
            pars = dict(manifest["v40_locked_endpoints"]["Cosmic_Levity_k6"]["physical"])

        # 1. Integrate exact v4.0 cosmological background (no stale v3.x hardcodes)
        N_bg, rows_bg, meta = v4h.integrate_v4_bg(pars, cw_wff=v4h.CW_VIR, locked_precision=False)
        H0_kms = float(rows_bg[-1, 4] * 100.0)
        dM_arr = v4h.M2_REF * rows_bg[:, 0] / (3.0 * rows_bg[:, 5])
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
            m_bar, al_bar = y
            al_tot = 0.5 * math.log1p(-eps_sun / u) + eps_sun * al_bar
            em1 = math.expm1(p_exp * al_tot)
            dtt = (delta_M0 ** 2) * c_T * em1
            dtr = (delta_M0 ** 2) * c_R * em1
            dm_dlnu = 0.5 * (u ** 3) * (dtt / eps_sun)
            dal_dlnu = (2.0 * m_bar / u - (u ** 2) * (dtr / eps_sun)) / (2.0 * (1.0 - eps_sun / u))
            return [dm_dlnu, dal_dlnu]

        sol = solve_ivp(
            rhs,
            (math.log(u_sun), math.log(u_pc)),
            [0.0, 0.0],
            method="Radau",
            t_eval=[math.log(u_sun), math.log(u_au), math.log(u_100au), math.log(u_pc)],
            rtol=1e-12,
            atol=1e-45,
        )
        assert sol.success, sol.message

        def extract(idx, u_here):
            m_bar, al_bar = float(sol.y[0, idx]), float(sol.y[1, idx])
            frac_beta = 2.0 * m_bar
            frac_alpha = -2.0 * u_here * al_bar
            dgamma_num = frac_beta - frac_alpha
            dgamma_ana = 0.5 * (f_R - f_T) * ((delta_M0 * u_here) ** 2)
            _, dal_dlnu_here = rhs(math.log(u_here), [m_bar, al_bar])
            dG_over_G = 2.0 * u_here * dal_dlnu_here
            return dict(
                r_over_RH=u_here,
                gamma_PPN_minus_1_num=dgamma_num,
                gamma_PPN_minus_1_ana=dgamma_ana,
                rel_diff_num_vs_ana=abs(dgamma_num - dgamma_ana) / max(abs(dgamma_ana), 1e-60),
                delta_G_eff_over_G=dG_over_G,
            )

        at_1au = extract(1, u_au)
        at_100au = extract(2, u_100au)
        at_1pc = extract(3, u_pc)
        dG_em = 0.25 * (2.0 * f_R - f_T) * ((delta_M0 * u_em) ** 2)
        Gdot_over_GH0_LLR = 2.0 * dG_em * dlnA0_dN
        # Unsubtracted 2 A_0^2 static vacuum curvature contribution at 1 AU (for transparency)
        unsub_1au = 2.0 * (delta_M0 ** 2) * (u_au ** 2) / (eps_sun / (2.0 * u_au))

        results[f"cE_{c_E:.2f}"] = dict(
            c_E=c_E,
            p_exp=p_exp,
            f_T=f_T,
            f_R=f_R,
            at_1AU=at_1au,
            at_100AU=at_100au,
            at_1pc=at_1pc,
            Gdot_over_GH0_LLR=Gdot_over_GH0_LLR,
            cassini_margin_orders=round(math.log10(2.3e-5 / abs(at_1au["gamma_PPN_minus_1_num"])), 2),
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
    print(f"=== Cosmic Levity v4.0 Local-Gravity (PPN & LLR) Verification ===")
    print(f"  v4.0 background: H0 = {out['H0_kms_Mpc']:.3f} km/s/Mpc, delta_M(0) = {out['delta_M0']:+.4f}, d ln|A_0|/dN = {out['dlnA0_dN']:+.4f}")
    print(
        f"  c_E = 0.25: |gamma_PPN(1 AU) - 1| = {abs(b25['at_1AU']['gamma_PPN_minus_1_num']):.3e} "
        f"(ana={abs(b25['at_1AU']['gamma_PPN_minus_1_ana']):.3e}, Cassini margin 10^{b25['cassini_margin_orders']:.2f}) | "
        f"|Gdot/(G H0)|_LLR = {abs(b25['Gdot_over_GH0_LLR']):.3e} (margin 10^{b25['LLR_margin_orders']:.2f})"
    )
    print(
        f"  c_E = 0.00: |gamma_PPN(1 AU) - 1| = {abs(b00['at_1AU']['gamma_PPN_minus_1_num']):.3e} "
        f"(Cassini margin 10^{b00['cassini_margin_orders']:.2f}) | "
        f"|Gdot/(G H0)|_LLR = {abs(b00['Gdot_over_GH0_LLR']):.3e}"
    )
    assert abs(b25["at_1AU"]["gamma_PPN_minus_1_num"]) < 3.0e-31
    assert abs(b25["Gdot_over_GH0_LLR"]) < 2.0e-36
    assert b25["at_1pc"]["rel_diff_num_vs_ana"] < 1e-6
    print("  [PASS] All v4.0 Solar-System PPN & LLR screening checks verified.")
