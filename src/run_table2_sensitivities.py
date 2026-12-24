#!/usr/bin/env python3
"""Path-independent live-CLASS Table 2 sensitivity suite for Cosmic Levity v6.0.

Recomputes every sensitivity row of Table 2 directly inside live CLASS + our
six-state background integrator and writes receipts/V6_TABLE2_SENSITIVITIES.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import ndtr

SRC_DIR = Path(__file__).resolve().parent
REPO = SRC_DIR.parent
RECEIPTS = REPO / "receipts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from levity_v6_model import (
    DELTA_C,
    G_MPC_KMS2_MSUN,
    V_LYA_MP_KMS,
    classy_sigma_table,
    doroshkevich_first_axis_spline,
    integrate_v6_background,
    lcdm_D0,
    thermal_grid,
)


def make_F_spline(dc: float = DELTA_C, lam_thr: float = 1.0, mode: str = "both1") -> CubicSpline:
    nu = np.arange(1, 1601, dtype=np.float64) * 0.01
    if mode == "density_only":
        return CubicSpline(nu, ndtr(-nu))
    if mode == "st":
        a_st, p_st, A_st = 0.707, 0.3, 0.3222
        nu_p = math.sqrt(a_st) * nu
        f_nu = A_st * math.sqrt(2.0 / math.pi) * (1.0 + nu_p ** (-2.0 * p_st)) * nu_p * np.exp(-0.5 * nu_p * nu_p) / nu
        dnu = np.diff(nu)
        tail = np.cumsum((0.5 * (f_nu[:-1] + f_nu[1:]) * dnu)[::-1])[::-1]
        return CubicSpline(nu, np.concatenate([tail, [0.0]]))
    return doroshkevich_first_axis_spline(dc=dc, lam_thr=lam_thr)


def run_pre_reio_bg(pars: dict, sig_sp: CubicSpline, F_sp: CubicSpline, vc_kms: float, z_sw: float, dz_sw: float, vc_pre: float) -> dict:
    """Exact adaptive DOP853 solver for a smooth pre-reionization threshold switch
    v_c(z) = vc_kms + (vc_pre - vc_kms) * (1 + tanh((z - z_sw) / dz_sw)) / 2
    with matched early growth from z_D = 10,000 and an exact event-driven running
    maximum on F_snap(nu) (stopping additions whenever dF/dx < 0 and resuming
    when nu crosses back below its prior minimum).
    """
    wb, wc = float(pars["wb"]), float(pars["wc"])
    wm = wb + wc
    D_lcdm0 = lcdm_D0(wb, wc, 0.674)
    _, x_th, a_th, rho_th_grid, p_th_grid, _ = thermal_grid()
    th_rho = CubicSpline(x_th, rho_th_grid / 3.0)
    th_p = CubicSpline(x_th, p_th_grid / 3.0)
    sp_dB = F_sp.derivative()

    a0 = float(a_th[0])
    aeq = float(rho_th_grid[0]) * (a0 ** 4) / (3.0 * wm)
    E0 = math.sqrt(wm / (a0 ** 3) + float(rho_th_grid[0]) / 3.0)
    x_start = -math.log(31.0)

    def early_rhs(x: float, uv: np.ndarray) -> list[float]:
        aa = math.exp(x)
        E = math.sqrt(wm / (aa ** 3) + float(th_rho(x)))
        return [uv[1] / (aa * aa * E), 1.5 * wm * uv[0] / (aa * E)]

    early_sol = solve_ivp(
        early_rhs,
        (float(x_th[0]), x_start),
        [a0 + (2.0 / 3.0) * aeq, (a0 ** 3) * E0],
        method="DOP853",
        rtol=2e-11,
        atol=1e-16,
    )
    assert early_sol.success
    D_i, W_i = float(early_sol.y[0, -1]), float(early_sol.y[1, -1])

    ln_1e7, ln_1e15 = math.log(1e7), math.log(1e15)
    s_lo_val, s_hi_val = float(sig_sp(ln_1e7)), float(sig_sp(ln_1e15))
    s_lo_slope = float((sig_sp(math.log(2e7)) - s_lo_val) / math.log(2.0))
    s_hi_slope = float((s_hi_val - sig_sp(math.log(5e14))) / math.log(2.0))

    def _lnsig_and_slope(lnM: float) -> tuple[float, float]:
        if lnM < ln_1e7:
            return s_lo_val + s_lo_slope * (lnM - ln_1e7), s_lo_slope
        if lnM > ln_1e15:
            return s_hi_val + s_hi_slope * (lnM - ln_1e15), s_hi_slope
        return float(sig_sp(lnM)), float(sig_sp(lnM, 1))

    nu_min_prev = [1e9]

    def rhs(x: float, uv: np.ndarray, mode: str = "live"):
        L, L1, L2, L3, Z, D, W, F_m = uv
        aa = math.exp(x)
        rm = wm / (aa ** 3)
        R = rm + float(th_rho(x))
        Q = 1.5 * (R + float(th_p(x)))
        y = L1 / aa
        h = math.sqrt(max(R + Z * math.exp(-2.0 * L), 1e-30))
        E = h + y
        dD = W / (aa * aa * E)
        dW = 1.5 * wm * D / (aa * E)
        dlnM = (Q + y * h - L2 / (aa * aa) + E * y) / (E * E)
        t = math.tanh((1.0 / aa - 1.0 - z_sw) / dz_sw)
        v = vc_kms + (vc_pre - vc_kms) * 0.5 * (1.0 + t)
        dlnM -= 3.0 * (vc_pre - vc_kms) * (1.0 - t * t) / (2.0 * dz_sw * aa * v)
        lm = math.log(max((v ** 3) / (3.0 * math.pi * G_MPC_KMS2_MSUN * 100.0 * E), 1e2))
        lnsig, dln_sig = _lnsig_and_slope(lm)
        nu = DELTA_C * D_lcdm0 / max(D * math.exp(lnsig), 1e-30)
        rate_arg = (dD / max(D, 1e-30)) + dln_sig * dlnM
        if mode == "stop":
            return rate_arg
        if mode == "cross":
            return nu - nu_min_prev[0]
        if mode == "off" or nu >= 16.0:
            jf = 0.0
        else:
            nu_c = max(0.01, nu)
            jf = max(0.0, -nu_c * float(sp_dB(nu_c)) * rate_arg)
        return [L1 / (aa * E), L2 / (aa * E), L3 / (aa * E), 3.0 * wb * E * jf, 2.0 * math.exp(2.0 * L) * y * (Q - R) / E, dD, dW, jf]

    def ev_stop(x, uv):
        return rhs(x, uv, "stop")

    def ev_cross(x, uv):
        return rhs(x, uv, "cross")

    ev_stop.direction = -1
    ev_stop.terminal = True
    ev_cross.direction = -1
    ev_cross.terminal = True

    opts = dict(method="DOP853", rtol=1e-10, atol=1e-14, max_step=0.008)
    y_cur = np.array([0.0, 0.0, 0.0, 0.0, 0.0, D_i, W_i, 0.0], dtype=np.float64)
    x_cur = x_start
    while x_cur < -1e-12:
        sol = solve_ivp(rhs, (x_cur, 0.0), y_cur, events=ev_stop, **opts)
        assert sol.success
        x_cur = float(sol.t[-1])
        y_cur = sol.y[:, -1].copy()
        if x_cur >= -1e-12:
            break
        # Record minimum nu attained before threshold rose; hold source off until nu drops below it again
        nu_min_prev[0] = rhs(x_cur, y_cur, "cross") + nu_min_prev[0]
        step0 = solve_ivp(lambda t, u: rhs(t, u, "off"), (x_cur, min(0.0, x_cur + 1e-4)), y_cur, **opts)
        assert step0.success
        wait = solve_ivp(lambda t, u: rhs(t, u, "off"), (float(step0.t[-1]), 0.0), step0.y[:, -1], events=ev_cross, **opts)
        assert wait.success
        x_cur = float(wait.t[-1])
        y_cur = wait.y[:, -1].copy()

    L, L1, _, _, Z, _, _, F_m = y_cur
    H0 = 100.0 * (math.sqrt(wm + float(th_rho(0.0)) + Z * math.exp(-2.0 * L)) + L1)
    return dict(h=float(H0 / 100.0), H0=float(H0), F0=float(F_m), L0=float(L))


def main() -> None:
    t0 = time.time()
    p18 = json.loads((RECEIPTS / "PHASE18_LIVE_NESTING_AND_LOCKED.json").read_text())["locked_verification"]
    pars = p18["Both1_Lya18pi2_Q6"]["pars"]
    wb, wc, logA, ns, tau = (float(pars[k]) for k in ("wb", "wc", "logA", "ns", "tau"))
    vc0 = float(V_LYA_MP_KMS)

    print("Building live CLASS sigma splines...", flush=True)
    sig_base = classy_sigma_table(wb, wc, logA, ns, tau)
    sig_cb = classy_sigma_table(wb, wc, logA, ns, tau, use_cb=True)
    sig_gauss = classy_sigma_table(wb, wc, logA, ns, tau, window="gaussian")
    sig_run_m0045 = classy_sigma_table(wb, wc, logA, ns, tau, alpha_s=-0.0045)
    sig_run_p0067 = classy_sigma_table(wb, wc, logA, ns, tau, alpha_s=+0.0067)
    sig_run_m0067 = classy_sigma_table(wb, wc, logA, ns, tau, alpha_s=-0.0067)
    sig_nu010 = classy_sigma_table(wb, wc, logA, ns, tau, m_nu_tot=0.10)

    F_base = make_F_spline(1.686, 1.0, "both1")
    F_dc1675 = make_F_spline(1.675, 1.0, "both1")
    F_dc1700 = make_F_spline(1.700, 1.0, "both1")
    F_lam09 = make_F_spline(1.686, 0.9, "both1")
    F_lam11 = make_F_spline(1.686, 1.1, "both1")
    F_dens = make_F_spline(1.686, 1.0, "density_only")
    F_st = make_F_spline(1.686, 1.0, "st")

    bg0 = integrate_v6_background(pars, vc_kms=vc0, sig_sp=sig_base, F_sp=F_base)
    H0_base = float(bg0["H0"])
    print(f"Baseline H0 = {H0_base:.5f} (F0={bg0['F0']:.6f}, L0={bg0['L0']:.6f})", flush=True)

    def dH(sig, Fsp, vc=vc0, dc=DELTA_C, vm="18pi2"):
        b = integrate_v6_background(pars, vc_kms=vc, vir_mode=vm, dc=dc, sig_sp=sig, F_sp=Fsp)
        return round(float(b["H0"]) - H0_base, 4), b

    def match_vc(sig, Fsp, dc=DELTA_C, lo=15.0, hi=95.0):
        v_eq = brentq(lambda v: float(integrate_v6_background(pars, vc_kms=v, dc=dc, sig_sp=sig, F_sp=Fsp)["H0"]) - H0_base, lo, hi, xtol=1e-3)
        b = integrate_v6_background(pars, vc_kms=v_eq, dc=dc, sig_sp=sig, F_sp=Fsp)
        return round(float(v_eq), 3), b

    out = {"H0_base": round(H0_base, 5), "rows": {}}
    out["rows"]["pk_cb"] = {"dH0": dH(sig_cb, F_base)[0]}
    out["rows"]["delta_c"] = {
        "dH0_1675": dH(sig_base, F_dc1675, dc=1.675)[0],
        "dH0_1700": dH(sig_base, F_dc1700, dc=1.700)[0],
        "vc_equiv_1675": match_vc(sig_base, F_dc1675, dc=1.675, lo=28.0, hi=36.0)[0],
    }
    out["rows"]["Delta_c_200"] = {"dH0": dH(sig_base, F_base, vm="200")[0]}
    vc_dens, bg_dens = match_vc(sig_base, F_dens, lo=32.0, hi=45.0)
    out["rows"]["first_axis"] = {
        "dH0_0p9": dH(sig_base, F_lam09)[0],
        "dH0_1p1": dH(sig_base, F_lam11)[0],
        "vc_0p9": match_vc(sig_base, F_lam09, lo=30.0, hi=42.0)[0],
        "vc_1p1": match_vc(sig_base, F_lam11, lo=22.0, hi=32.0)[0],
        "vc_density_only": vc_dens,
        "F0_density_only": round(float(bg_dens["F0"]), 5),
    }
    out["rows"]["gaussian_window"] = {"vc_equiv": match_vc(sig_gauss, F_base, lo=18.0, hi=28.0)[0]}
    out["rows"]["running_alpha_s"] = {
        "dH0_m0045": dH(sig_run_m0045, F_base)[0],
        "dH0_p0067": dH(sig_run_p0067, F_base)[0],
        "dH0_m0067": dH(sig_run_m0067, F_base)[0],
        "vc_m0045": match_vc(sig_run_m0045, F_base, lo=25.0, hi=34.0)[0],
    }
    out["rows"]["M_nu_0p10_CLASS"] = {"dH0": dH(sig_nu010, F_base)[0]}
    out["rows"]["helium_28p24"] = {"dH0": dH(sig_base, F_base, vc=28.24)[0]}
    pre_ref = run_pre_reio_bg(pars, sig_base, F_base, vc0, 7.7, 0.5, vc0)["H0"]
    assert abs(pre_ref - H0_base) < 1e-4, f"No-switch control mismatch: {pre_ref} vs {H0_base}"
    out["rows"]["pre_reionization"] = {
        "control_H0": round(pre_ref, 5),
        "control_abs_diff": round(abs(pre_ref - H0_base), 8),
        **{
            lbl: round(run_pre_reio_bg(pars, sig_base, F_base, vc0, z_sw, dz_sw, vc_p)["H0"] - pre_ref, 4)
            for lbl, z_sw, dz_sw, vc_p in [
                ("16p7_z7p7_w0p5", 7.7, 0.5, 16.7),
                ("16p7_z7p0_w0p5", 7.0, 0.5, 16.7),
                ("16p7_z8p5_w0p5", 8.5, 0.5, 16.7),
                ("25p0_z7p7_w0p5", 7.7, 0.5, 25.0),
            ]
        },
    }
    vc_st, bg_st = match_vc(sig_base, F_st, lo=60.0, hi=90.0)
    out["rows"]["sheth_tormen"] = {"vc_equiv": vc_st, "F0": round(float(bg_st["F0"]), 5)}
    out["elapsed_s"] = round(time.time() - t0, 1)

    out_path = RECEIPTS / "V6_TABLE2_SENSITIVITIES.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
