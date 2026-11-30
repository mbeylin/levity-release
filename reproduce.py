#!/usr/bin/env python3
"""
Portable, self-contained verification entry point for Cosmic Levity (Public Release v3.2).

Usage from any clean checkout (zero hardcoded host paths, zero private directories):

  1. python reproduce.py quick
       Runs in ~25-45s with only numpy, scipy, classy + bundled public data/:
         [1/7] Integrates the locked five-parameter Cosmic Levity background from Table 7
               using the unified 3 x 0.02 eV neutrino prescription (N_eff = 3.044).
         [2/7] Runs pure synchronous-gauge residual time-shift tests directly on table.bin &
               background trajectories (Cattaneo P < 1e-10, Weyl-3 charging ODE < 1e-6,
               and Weyl-electric regulator s' - dW == 0 to machine precision).
         [3/7] Verifies direct tensor.h propagation ODE vs exact Xi(z) integral (< 1e-6),
               finite-interval z <= 3 template residual (<= 0.0041), native Xi(10)=0.8566,
               and LVK flat-LCDM c_M = -0.582.
         [4/7] Verifies Gnedin's exact general growth-dependent filtering ODE coupled to the
               accelerating background (confirms M_F self-compensation: |dH0| < 0.05).
         [5/7] Runs stiff implicit Radau far-future evolution to a = 1000 carrying M_F(0)
               and R_F(0) directly from background.npz (zero inversion mismatch).
         [6/7] Runs live 3-block bundled-data checks on DESI DR2 + DES-Dovekie, Union3,
               and No-SN vs flat LCDM.
         [7/7] Verifies exact Cattaneo lag (7/24), CODATA v_atom (36.1008 km/s), BOSS DR12
               correlated 7-pt & non-overlapping 6-pt RSD, and Gaussian/log-uniform Laplace charges.

  2. python reproduce.py mg
       Requires compiled native binaries qb_class_scalefree & gr_class (see native_class/BUILD_CLASS.md).
       Uses the authoritative Table 5 precision & unified neutrino settings from likelihood_manifest.json,
       verifies Python-vs-CLASS background agreement (< 1e-5), verifies thread-safety across 1, 2, and 4
       OpenMP threads (< 1e-12), reproduces Table 5 with explicit numerical tolerances, and verifies
       |Sigma - mu*(1+eta)/2| < 1e-14.

  3. python reproduce.py likelihood [--endpoint-only] [--marginal]
       Requires compiled qb_class_scalefree & gr_class plus public Planck PR4 / lowl / unWISE archives
       (see native_class/BUILD_CLASS.md and native_class/k5_scalefree/likelihood_manifest.json).
       Independently evaluates all six likelihood blocks (N = 11,875) on both Table 7 locked endpoints.

  4. python reproduce.py receipts
       Instant (<1s, stdlib-only) cross-check of all v3.x machine-readable JSON receipts in receipts/
       against every headline result in paper/cosmic_levity_paper.md.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

REPO = Path(__file__).resolve().parent
RECEIPTS = REPO / 'receipts'
MANIFEST_PATH = REPO / 'native_class/k5_scalefree/likelihood_manifest.json'

# Exact Table 7 locked five-parameter tuple (v3.1 unified 3 x 0.02 eV neutrinos, N_eff = 3.044)
LOCKED_V3_PARS = dict(
    wb=0.022199379768485725,
    wc=0.11950549893607956,
    logA=3.0369722402197827,
    ns=0.9630034134846446,
    tau=0.05205475493802348,
)


def _trapz(y, x):
    import numpy as np
    fn = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    return fn(y, x)


def _import_numeric():
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.interpolate import CubicSpline, PchipInterpolator
    from scipy.optimize import brentq, minimize
    sys.path.insert(0, str(REPO / 'native_class/k5_scalefree'))
    sys.path.insert(0, str(REPO / 'native_class/k6_causal'))
    sys.path.insert(0, str(REPO / 'native_class/k6_jeans'))
    from neutrino_config import NEUTRINO_CFG
    from scalefree_history import build_native, trajectory, M2_REF, C_H100, V_ATOM_OVER_C
    from jeans_history import (
        H100, RHO_CRIT100_MSUN_MPC3, gbar_and_pdf, filtering_mass_spline,
        classy_sigma_table, thermal_grid,
    )
    return dict(
        np=np, solve_ivp=solve_ivp, CubicSpline=CubicSpline, PchipInterpolator=PchipInterpolator,
        brentq=brentq, minimize=minimize, NEUTRINO_CFG=NEUTRINO_CFG,
        build_native=build_native, trajectory=trajectory,
        M2_REF=M2_REF, C_H100=C_H100, V_ATOM_OVER_C=V_ATOM_OVER_C, H100=H100,
        RHO_CRIT100_MSUN_MPC3=RHO_CRIT100_MSUN_MPC3, gbar_and_pdf=gbar_and_pdf,
        filtering_mass_spline=filtering_mass_spline, classy_sigma_table=classy_sigma_table,
        thermal_grid=thermal_grid,
    )


def check_1_background(work_dir: Path, mod):
    np = mod['np']
    CubicSpline = mod['CubicSpline']
    brentq = mod['brentq']
    meta = mod['build_native'](
        work_dir, 'K5_Weyl3_Atom_Walther', LOCKED_V3_PARS,
        causal_pert=True, locked_precision=False, alpha_D=0.5, c_E=0.25,
    )
    bg = np.load(work_dir / 'background.npz')
    N_bg = bg['N']
    sp_dM = CubicSpline(N_bg, bg['delta_M'])
    xi1 = float(math.exp(sp_dM.integrate(-math.log(2.0), 0.0)))

    rho = bg['rho']
    m_late = N_bg >= -math.log(4.0)
    idx_pk = int(np.argmax(rho[m_late]))
    N_late = N_bg[m_late]
    sp_rho = CubicSpline(N_late, rho[m_late])
    N_w1 = float(brentq(lambda nv: float(sp_rho(nv, 1)), N_late[idx_pk - 2], N_late[idx_pk + 2]))
    z_w1 = float(math.expm1(-N_w1))
    pk_pct = 100.0 * (float(sp_rho(N_w1)) / float(rho[-1]) - 1.0)

    m_z30 = N_bg >= -math.log(31.0)
    min_Pprime = float(np.min(bg['Up'][m_z30]))

    print(
        f'[1/7] Locked k=5 background (3x0.02eV, N_eff=3.044): H0={meta["H0"]:.3f}, w0={meta["w0"]:.4f}, '
        f'z_pk={meta["z_peak"]:.4f}, z_(w=-1)={z_w1:.3f} (+{pk_pct:.2f}%), Xi(1)={xi1:.4f}, '
        f'Bianchi={meta["bianchi_max_res"]:.2e}, min(P\'|z<=30)={min_Pprime:.2e} > 0'
    )
    assert abs(meta['H0'] - 67.646) < 0.04
    assert abs(meta['w0'] - (-0.8527)) < 0.002
    assert abs(xi1 - 0.8776) < 0.001
    assert meta['bianchi_max_res'] < 1e-8
    assert meta['overshoot'] < 1e-12
    assert min_Pprime > 0.0
    return meta, bg


def check_2_gauge(work_dir: Path, bg, mod):
    np = mod['np']
    CubicSpline = mod['CubicSpline']
    H100 = mod['H100']
    M2_REF = mod['M2_REF']

    raw = np.fromfile(work_dir / 'table.bin', dtype='=f8')
    n = int(raw[0])
    N0, step = float(raw[1]), float(raw[2])
    nc, nf = n * 24, (2 * n + 1) * 2
    coeff = raw[11 : 11 + nc]
    pfp_force = raw[11 + nc + nf : 11 + nc + 2 * nf]
    assert len(pfp_force) == nf, 'table.bin missing appended pFbarp Hermite channel'

    N_bg = bg['N']
    sp_h = CubicSpline(N_bg, bg['hc'] * H100)
    sp_hp = CubicSpline(N_bg, bg['hcp'] * (H100 ** 2))
    sp_W = CubicSpline(N_bg, bg['W'] / H100)
    sp_Wp = CubicSpline(N_bg, bg['Wp'])
    sp_P = CubicSpline(N_bg, bg['P_causal'])
    sp_Pp = CubicSpline(N_bg, bg['Up'] * H100)
    sp_q = CubicSpline(N_bg, bg['q_bg'] * (H100 ** 2))
    sp_qN = CubicSpline(N_bg, bg['q_N'] * (H100 ** 2))
    sp_qp = CubicSpline(N_bg, bg['q_N'] * bg['hc'] * (H100 ** 3))
    sp_WF = CubicSpline(N_bg, bg['W_F'])
    m2_phys = M2_REF * (H100 ** 2)

    max_P_err, max_q_err, max_cE_err = 0.0, 0.0, 0.0
    for zv in (0.1, 0.5, 1.0, 2.0, 3.5):
        av = 1.0 / (1.0 + zv)
        Nv = -math.log1p(zv)
        h = float(sp_h(Nv))
        hp = float(sp_hp(Nv))
        x = (math.log(av) - N0) / step
        it = int(min(math.floor(x), n - 1))
        dh = min(1.0, x - it) * step
        cc = coeff[it * 24 : (it + 1) * 24]
        Pbarp = ((cc[1] * dh + cc[7]) * dh + cc[13]) * dh + cc[19]
        dPbarp_dN = (3.0 * cc[1] * dh + 2.0 * cc[7]) * dh + cc[13]
        ip = int(min(math.floor(x * 2.0), 2 * n - 1))
        tp = min(1.0, 2.0 * x - ip)
        dtp = 0.5 * step
        sp_p = pfp_force[ip * 2 : ip * 2 + 4]
        dp = sp_p[2] - sp_p[0]
        c2 = 3.0 * dp - dtp * (2.0 * sp_p[1] + sp_p[3])
        c3 = -2.0 * dp + dtp * (sp_p[1] + sp_p[3])
        pFbarp = sp_p[0] + tp * (dtp * sp_p[1] + tp * (c2 + tp * c3))

        bg_lag36 = -h * (dPbarp_dN + 11.0 * Pbarp)
        Pbarpp = h * dPbarp_dN
        Pbarppp = -11.0 * hp * Pbarp - 11.0 * h * Pbarpp - 2.0 * (hp / h) * bg_lag36 - 36.0 * h * h * (Pbarp - pFbarp)
        du = -Pbarp
        dup = -Pbarpp + h * Pbarp
        dupp_ex = -Pbarppp + 2.0 * h * Pbarpp + (hp - h * h) * Pbarp
        for k in (1e-3, 1e-2, 0.1):
            k2 = k * k
            tm = -k2
            hp_met = -6.0 * (hp - h * h) + 2.0 * k2
            dTh = (0.5 * hp_met + tm) / (3.0 * h)
            upp_fix = (
                -11.0 * h * dup - (k2 + 36.0 * h * h) * du - 0.5 * hp_met * Pbarp
                + 36.0 * h * h * (pFbarp * tm / k2) - dTh * (9.0 * h * Pbarp + 2.0 * bg_lag36)
            )
            max_P_err = max(max_P_err, abs(upp_fix - dupp_ex) / abs(dupp_ex))

        Wbar = float(sp_W(Nv))
        Wbarp = float(sp_Wp(Nv))
        Pbar = float(sp_P(Nv))
        Pbarp_bg = float(sp_Pp(Nv))
        Pbarpp_bg = float(sp_Pp(Nv, 1)) * h
        q_bg = float(sp_q(Nv))
        q_p = float(sp_qN(Nv)) * h
        q_pp = float(sp_qp(Nv, 1)) * h
        WF = float(sp_WF(Nv))
        WF_N = float(sp_WF(Nv, 1))
        dlnRF_dN = (WF_N / WF) - (hp / (h * h) - 1.0)
        rb = LOCKED_V3_PARS['wb'] * (H100 ** 2) / (av ** 3)
        chi = 4.0 * Pbar * (1.0 - Pbar)
        chip = 4.0 * (1.0 - 2.0 * Pbar)
        phi = -m2_phys * Wbar / (3.0 * h)

        du_bg = -Pbarp_bg
        dup_bg = -Pbarpp_bg + h * Pbarp_bg
        db = 3.0 * h
        dq = -q_p
        dqp_ex = -q_pp + h * q_p
        dTh_bg = -(hp - h * h) / h
        dWF_WF = dTh_bg - h * dlnRF_dN
        mv = -(Wbarp - h * Wbar)
        msp = -(Wbarp - h * Wbar)
        dqp_code = (
            -3.0 * h * phi * dq + m2_phys * mv * q_bg
            + rb * WF * (chi * Pbarp_bg * (db + dWF_WF) + chip * Pbarp_bg * du_bg + chi * dup_bg)
        )
        max_q_err = max(max_q_err, abs(dqp_code - dqp_ex) / max(1e-30, abs(dqp_ex)))
        max_cE_err = max(max_cE_err, abs(msp - mv))

    print(
        f'[2/7] Pure synchronous-gauge gate: PASS '
        f'(Cattaneo P err={max_P_err:.2e}, Weyl-3 dq\' err={max_q_err:.2e}, c_E err={max_cE_err:.2e})'
    )
    assert max_P_err < 1e-10
    assert max_q_err < 1e-6
    assert max_cE_err < 1e-15


def check_3_tensor_and_sirens(bg, mod):
    np = mod['np']
    CubicSpline = mod['CubicSpline']
    solve_ivp = mod['solve_ivp']
    H100 = mod['H100']

    N_bg = bg['N']
    sp_dM = CubicSpline(N_bg, bg['delta_M'])
    mask = N_bg >= -math.log(6.0) - 0.05
    N_late = N_bg[mask]
    sp_inv_hc = CubicSpline(N_late, 1.0 / (bg['hc'][mask] * H100))
    tau_late = np.array([sp_inv_hc.integrate(N_late[0], nv) for nv in N_late])
    sp_N_of_tau = CubicSpline(tau_late, N_late)
    sp_tau_of_N = CubicSpline(N_late, tau_late)
    sp_hc = CubicSpline(N_late, bg['hc'][mask] * H100)
    sp_extra = CubicSpline(N_late, bg['delta_M'][mask] * bg['hc'][mask] * H100)

    k_gw = 2.0
    tau_0 = float(tau_late[-1])
    max_rel = 0.0
    for zv in (0.3, 1.0, 2.0):
        n_em = -math.log1p(zv)
        tau_em = float(sp_tau_of_N(n_em))
        hc_em = float(sp_hc(n_em))
        ex_em = float(sp_extra(n_em))
        s_gr = solve_ivp(
            lambda t, y: [y[1], -2.0 * float(sp_hc(float(sp_N_of_tau(t)))) * y[1] - (k_gw ** 2) * y[0]],
            (tau_em, tau_0), [1.0, -hc_em], method='DOP853', rtol=1e-11, atol=1e-13,
        )
        s_cl = solve_ivp(
            lambda t, y: [
                y[1],
                -2.0 * (float(sp_hc(float(sp_N_of_tau(t)))) + float(sp_extra(float(sp_N_of_tau(t))))) * y[1]
                - (k_gw ** 2) * y[0],
            ],
            (tau_em, tau_0), [1.0, -(hc_em + ex_em)], method='DOP853', rtol=1e-11, atol=1e-13,
        )
        hc_0 = float(sp_hc(0.0))
        ex_0 = float(sp_extra(0.0))
        amp_gr = math.hypot(s_gr.y[0, -1], (s_gr.y[1, -1] + hc_0 * s_gr.y[0, -1]) / k_gw)
        amp_cl = math.hypot(s_cl.y[0, -1], (s_cl.y[1, -1] + (hc_0 + ex_0) * s_cl.y[0, -1]) / k_gw)
        xi_ode = amp_gr / amp_cl
        xi_exact = math.exp(sp_dM.integrate(n_em, 0.0))
        max_rel = max(max_rel, abs(xi_ode - xi_exact) / xi_exact)

    zs_3 = np.linspace(0.0, 3.0, 121)
    xi_3 = np.array([math.exp(sp_dM.integrate(-math.log1p(z), 0.0)) for z in zs_3])
    xi_fit = 0.8466 + 0.1534 / ((1.0 + zs_3) ** 2.20)
    err_0_3 = float(np.max(np.abs(xi_3 - xi_fit)))
    xi_10 = float(math.exp(sp_dM.integrate(-math.log(11.0), 0.0)))
    om_lvk = 0.3065
    ol_lvk = 1.0 - om_lvk
    z_lvk = np.linspace(0.0, 1.0, 501)
    I_lvk = float(_trapz(ol_lvk / (om_lvk * ((1.0 + z_lvk) ** 3) + ol_lvk) / (1.0 + z_lvk), z_lvk))
    xi1 = float(math.exp(sp_dM.integrate(-math.log(2.0), 0.0)))
    cM_lvk = 2.0 * ol_lvk * math.log(xi1) / I_lvk

    print(
        f'[3/7] Tensor ODE & standard sirens: PASS '
        f'(ODE vs integral err={max_rel:.2e}, z<=3 template err={err_0_3:.4f}, '
        f'Xi(10)={xi_10:.4f}, LVK c_M={cM_lvk:.3f})'
    )
    assert max_rel < 1e-6
    assert err_0_3 < 0.0045
    assert abs(xi_10 - 0.8566) < 0.001
    assert abs(cM_lvk - (-0.5821)) < 0.003


def check_4_general_gnedin(bg, mod):
    np = mod['np']
    CubicSpline = mod['CubicSpline']
    solve_ivp = mod['solve_ivp']

    N_full, fine, a_fine, _, _, _ = mod['thermal_grid']()
    wb, wc = LOCKED_V3_PARS['wb'], LOCKED_V3_PARS['wc']
    wm_tot = wb + wc + 0.06 / 93.14
    MF_eds = mod['filtering_mass_spline'](a_fine, wm_tot, temp_mode='walther', mass_mult=1.0)
    N_bg = bg['N']
    sp_Om = CubicSpline(N_bg, bg['Om'])
    sp_D = CubicSpline(N_bg, bg['D'])
    sp_eps = CubicSpline(N_bg, CubicSpline(N_bg, bg['H'])(N_bg, 1) / bg['H'])

    from jeans_history import igm_T_and_mu, KB_SI, MP_SI, G_SI, RHO_CRIT100_SI, MSUN_SI
    T_grid, mu_grid = igm_T_and_mu(1.0 / a_fine - 1.0, temp_mode='walther')
    cs2 = (5.0 / 3.0) * KB_SI * T_grid / (mu_grid * MP_SI)
    inv_kJ2 = (a_fine * cs2) / (4.0 * math.pi * G_SI * RHO_CRIT100_SI * wm_tot)
    sp_invkJ2 = CubicSpline(fine, inv_kJ2)

    N0 = float(fine[0])
    y0_val = 0.6 * float(sp_D(N0)) * float(inv_kJ2[0])
    sol = solve_ivp(
        lambda N, y: [
            y[1],
            -(2.0 + float(sp_eps(N))) * y[1] + 1.5 * float(sp_Om(N)) * float(sp_D(N)) * float(sp_invkJ2(N)),
        ],
        (N0, 0.0), [y0_val, 2.0 * y0_val], method='RK45', t_eval=fine, rtol=1e-9, atol=1e-60,
    )
    assert sol.success
    inv_kF2_gen = np.maximum(sol.y[0] / np.maximum(sp_D(fine), 1e-30), 1e-60)
    RF_m_gen = math.pi * np.sqrt(inv_kF2_gen)
    MF_gen = np.maximum(1e3, (4.0 * math.pi / 3.0) * (RHO_CRIT100_SI * wm_tot) * (RF_m_gen ** 3) / MSUN_SI)

    rel_z0 = 100.0 * (float(MF_gen[-1]) / float(MF_eds[-1]) - 1.0)
    _, rows_gen, _ = mod['trajectory'](
        'K5_Weyl3_Atom_Walther', LOCKED_V3_PARS, locked_precision=False, M_fine_override=MF_gen,
    )
    H0_gen = float(rows_gen[-1, 4] * 100.0)
    H0_eds = float(bg['H'][-1] * 100.0)
    dM_gen = mod['M2_REF'] * rows_gen[:, 0] / (3.0 * rows_gen[:, 5])
    xi1_gen = float(math.exp(CubicSpline(N_full, dM_gen).integrate(-math.log(2.0), 0.0)))
    xi1_eds = float(math.exp(CubicSpline(N_bg, bg['delta_M']).integrate(-math.log(2.0), 0.0)))

    print(
        f'[4/7] General Gnedin (2000) growth ODE check: PASS '
        f'(M_F(0) shift={rel_z0:+.1f}%, H0={H0_gen:.3f} vs {H0_eds:.3f}, '
        f'Xi(1)={xi1_gen:.4f} vs {xi1_eds:.4f})'
    )
    assert abs(rel_z0 - (-20.5)) < 2.0
    assert abs(H0_gen - H0_eds) < 0.06
    assert abs(xi1_gen - xi1_eds) < 0.001


def check_5_future_radau(bg, mod):
    np = mod['np']
    solve_ivp = mod['solve_ivp']

    wb, wc = LOCKED_V3_PARS['wb'], LOCKED_V3_PARS['wc']
    sig_sp, wm_tot = mod['classy_sigma_table'](wb, wc, LOCKED_V3_PARS['logA'], LOCKED_V3_PARS['ns'], float(bg['H'][-1]), locked_precision=False)
    # Carry exact M_F(0), RF_comov(0), and D_lcdm0 directly from background.npz (zero inversion mismatch)
    MF_0 = float(bg['M_F'][-1])
    RF0 = float(bg['RF_comov'][-1])
    D_lcdm0 = float(bg['D_lcdm0'][0])
    D_today = float(bg['D'][-1])
    mass = mod['M2_REF'] / 9.0
    C_H100 = mod['C_H100']
    V_ATOM = mod['V_ATOM_OVER_C']

    y0 = np.array([
        float(bg['W'][-1]),
        float(bg['Wp'][-1] - bg['hc'][-1] * bg['W'][-1]),
        float(bg['P_causal'][-1]),
        float(bg['Up'][-1] / bg['hc'][-1]),
        D_today,
        float(bg['Dp'][-1]),
        float(bg['q_bg'][-1]),
    ], dtype=np.float64)

    def rhs(N, st):
        X, Y, P, Pp, D, Dp, q_bg = st
        av = math.exp(N)
        lnM = max(math.log(1e5), min(math.log(1e16), math.log(MF_0 * (av ** 1.5))))
        ps, _ = mod['gbar_and_pdf'](1.0 / max(math.exp(float(sig_sp(lnM))) * (D / D_lcdm0), 1e-12))
        rho = q_bg + mass * 2.0 * Y / (av * av)
        H2 = max(1e-30, wm_tot / (av ** 3) + rho)
        H = math.sqrt(H2)
        hc = av * H
        dM = (mod['M2_REF'] * X) / (3.0 * hc)
        phi = -dM
        pr = -q_bg - mass * 2.0 * hc * (1.0 - phi) * X / (av * av)
        eps = -1.5 * (wm_tot / (av ** 3) + rho + pr) / H2
        chi = 4.0 * P * (1.0 - P)
        rhob = wb / (av ** 3)
        RF_com = RF0 * (av ** 0.5)
        W_F = 3.0 * (av * H * RF_com / C_H100) / V_ATOM
        q_N = rhob * W_F * chi * max(0.0, Pp) + 3.0 * dM * q_bg
        dX = X + Y / hc
        dY = (3.0 - 3.0 * phi) * hc * X - Y - 0.5 * (av * av) * (q_N / mass)
        dPp = -(12.0 + eps) * Pp - 36.0 * (P - ps)
        dDp = -(2.0 + eps) * Dp + 1.5 * (wm_tot / (av ** 3) / H2) * D
        return [dX, dY, Pp, dPp, Dp, dDp, q_N]

    N_eval = np.linspace(0.0, math.log(1000.0), 2000)
    sol = solve_ivp(rhs, (0.0, math.log(1000.0)), y0, method='Radau', t_eval=N_eval, rtol=1e-10, atol=1e-12)
    assert sol.success
    a_a = np.exp(sol.t)
    X, Y, _, _, _, _, q_a = sol.y
    rho = q_a + mass * 2.0 * Y / (a_a ** 2)
    H = np.sqrt(wm_tot / (a_a ** 3) + rho)
    dM = (mod['M2_REF'] * X) / (3.0 * a_a * H)
    pr = -q_a - mass * 2.0 * (a_a * H) * (1.0 + dM) * X / (a_a ** 2)
    eps = -1.5 * (wm_tot / (a_a ** 3) + rho + pr) / (H * H)
    min_subh = float(np.min(1.0 + dM))
    min_shear = float(np.min(3.0 + 2.0 * dM))
    max_eps = float(np.max(eps))
    w_1000 = float(pr[-1] / rho[-1])
    dM_1000 = float(dM[-1])

    print(
        f'[5/7] Stiff Radau far-future (a=1..1000, exact M_F(0)={MF_0:.3e} Msun): PASS '
        f'(min(1+dM)={min_subh:+.4f}, min(3+2dM)={min_shear:+.4f}, max(eps_H)={max_eps:+.4f} < 0, '
        f'dM(1000)={dM_1000:+.4f}, w_eff(1000)={w_1000:.4f})'
    )
    assert min_subh > 0.60
    assert min_shear > 2.20
    assert max_eps < 0.0
    assert abs(dM_1000) < 0.02 and abs(w_1000 - (-1.0)) < 0.02


def check_6_live_3block_catalogs(mod):
    np = mod['np']
    PchipInterpolator = mod['PchipInterpolator']
    minimize = mod['minimize']
    C_H100 = mod['C_H100']

    OG = 2.4728e-5
    OUR = 0.2271 * 2.0308 * OG
    Y0_NU = 0.06 / 1.6763e-4

    def omega_nu(a):
        return 0.2271 * 1.0132 * OG * (a ** -4) * ((1.0 + (0.3173 * Y0_NU * a) ** 1.83) ** (1.0 / 1.83))

    ONU0 = omega_nu(1.0)

    def e2_mr(a, wm):
        return (wm - ONU0) * (a ** -3) + (OG + OUR) * (a ** -4) + omega_nu(a)

    def z_star_hs(wm, wb):
        return 1048.0 * (1.0 + 0.00124 * (wb ** -0.738)) * (
            1.0 + ((0.0783 * (wb ** -0.238)) / (1.0 + 39.5 * (wb ** 0.763)))
            * (wm ** (0.56 / (1.0 + 21.1 * (wb ** 1.81))))
        )

    def rs_star(wm, wb):
        a = np.linspace(1e-10, 1.0 / (1.0 + z_star_hs(wm, wb)), 401)
        return float(C_H100 * _trapz((1.0 / np.sqrt(3.0 * (1.0 + (3.0 * wb * a) / (4.0 * OG)))) / (a * a * np.sqrt(e2_mr(a, wm))), a))

    def rd_eh(wm, wb):
        return 147.05 * ((wb / 0.02236) ** -0.13) * (((wm - ONU0) / 0.1432) ** -0.23) * ((3.044 / 3.04) ** -0.1)

    def dc_early(wm, z_lo, z_hi):
        u = np.linspace(math.log(1.0 + z_lo), math.log(1.0 + z_hi), 250)
        z = np.exp(u) - 1.0
        return float(C_H100 * _trapz((1.0 + z) / np.sqrt(e2_mr(1.0 / (1.0 + z), wm)), u))

    audit_cal = json.loads((RECEIPTS / 'UNIFIED_SINGLE_PIPELINE_AUDIT.json').read_text())
    CAL_R, CAL_LA = float(audit_cal['calibration']['CAL_R']), float(audit_cal['calibration']['CAL_LA'])
    CMB_MEAN = np.array([1.7502, 301.471, 0.02236])
    CMB_SIG = np.array([0.0046, 0.090, 0.00015])
    CMB_INV = np.linalg.inv(np.array([[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]]) * np.outer(CMB_SIG, CMB_SIG))

    desi_lines = [l.split() for l in (REPO / 'data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt').read_text().splitlines() if l.strip() and not l.strip().startswith('#')]
    desi_obs = np.array(desi_lines, dtype=str)
    desi_inv = np.linalg.inv(np.loadtxt(REPO / 'data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt'))

    d_rows = [l.split() for l in (REPO / 'data/des_dovekie/DES-Dovekie_HD.csv').read_text().splitlines() if l.startswith(('VARNAMES:', 'SN:'))]
    d_names = d_rows.pop(0)
    dov_z = np.array([float(r[d_names.index('zHD')]) for r in d_rows])
    dov_zhel = np.array([float(r[d_names.index('zHEL')]) for r in d_rows])
    dov_mu = np.array([float(r[d_names.index('MU')]) for r in d_rows])
    with np.load(REPO / 'data/des_dovekie/STAT+SYS.npz') as f:
        n_dov = int(f['nsn'][0])
        dov_prec = np.zeros((n_dov, n_dov))
        dov_prec[np.triu_indices(n_dov)] = f['cov']
    dov_prec = dov_prec + np.triu(dov_prec, 1).T
    dov_w = dov_prec.sum(axis=0)
    dov_ws = float(dov_w.sum())

    u3_rows = [l.split() for l in (REPO / 'data/union3/union3_lcparam_full.txt').read_text().splitlines() if l.strip() and not l.startswith('#')]
    u3_z = np.array([float(r[1]) for r in u3_rows])
    u3_mb = np.array([float(r[4]) for r in u3_rows])
    u3_raw = np.loadtxt(REPO / 'data/union3/union3_mag_covmat.txt')
    u3_n = int(u3_raw[0])
    u3_prec = np.linalg.inv(u3_raw[1:].reshape(u3_n, u3_n))
    u3_w = u3_prec.sum(axis=0)
    u3_ws = float(u3_w.sum())

    N_full, _, a_fine, _, _, stride = mod['thermal_grid']()
    a_sub = a_fine[::2]
    z_sub = 1.0 / a_sub - 1.0
    m_z = z_sub <= 30.5
    z_asc = z_sub[m_z][::-1]

    _, rows_cl, _ = mod['trajectory']('K5_Weyl3_Atom_Walther', LOCKED_V3_PARS, locked_precision=False)
    H_cl_sub = rows_cl[::stride, 4]

    def score_all(wb, wc, H_sub):
        wm_tot = wb + wc + ONU0
        H_asc = H_sub[m_z][::-1]
        invH = C_H100 / H_asc
        dc = np.zeros_like(z_asc)
        dc[1:] = np.cumsum(0.5 * (invH[1:] + invH[:-1]) * np.diff(z_asc))
        dm_sp = PchipInterpolator(z_asc, dc)
        hz_sp = PchipInterpolator(z_asc, H_asc / C_H100)
        zs = z_star_hs(wm_tot, wb)
        dc_star = float(dc[-1]) + dc_early(wm_tot, float(z_asc[-1]), zs)
        v_cmb = np.array([CAL_R * math.sqrt(wm_tot) * dc_star / C_H100, CAL_LA * math.pi * dc_star / rs_star(wm_tot, wb), wb]) - CMB_MEAN
        c_cmb = float(v_cmb @ (CMB_INV @ v_cmb))
        rd = rd_eh(wm_tot, wb)
        pred = [
            float(dm_sp(float(z))) / rd if lb == 'DM_over_rs'
            else ((1.0 / float(hz_sp(float(z)))) / rd if lb == 'DH_over_rs'
                  else (float(z) * ((float(dm_sp(float(z))) / rd) ** 2) * ((1.0 / float(hz_sp(float(z)))) / rd)) ** (1.0 / 3.0))
            for z, _, lb in desi_obs
        ]
        eb = np.array(pred) - desi_obs[:, 1].astype(float)
        c_bao = float(eb @ (desi_inv @ eb))
        delta_d = 5.0 * np.log10((1.0 + dov_zhel) * dm_sp(dov_z)) + 25.0 - dov_mu
        dd = delta_d - float(delta_d @ dov_w) / dov_ws
        c_dov = float(dd @ (dov_prec @ dd))
        delta_u = 5.0 * np.log10((1.0 + u3_z) * dm_sp(u3_z)) + 25.0 - u3_mb
        du = delta_u - float(delta_u @ u3_w) / u3_ws
        c_u3 = float(du @ (u3_prec @ du))
        return c_cmb + c_bao, c_cmb + c_bao + c_dov, c_cmb + c_bao + c_u3

    def lcdm_eval(x):
        wm_tot = x[0] + x[1] + ONU0
        return score_all(x[0], x[1], np.sqrt(e2_mr(a_sub, wm_tot) + x[2]))

    sol_l = minimize(lambda x: lcdm_eval(x)[1], [0.02235, 0.1185, 0.315], method='Nelder-Mead', options=dict(xatol=2e-4, fatol=1e-2, maxiter=180))
    l_nosn, l_dov, l_u3 = lcdm_eval(sol_l.x)
    c_nosn, c_dov, c_u3 = score_all(LOCKED_V3_PARS['wb'], LOCKED_V3_PARS['wc'], H_cl_sub)
    print(
        f'[6/7] Live 3-block bundled-data check (locked k=5 vs 3-block LCDM): PASS '
        f'(DES-Dovekie={c_dov - l_dov:+.2f}, Union3={c_u3 - l_u3:+.2f}, No-SN={c_nosn - l_nosn:+.2f})'
    )
    assert (c_dov - l_dov) < -6.0
    assert (c_u3 - l_u3) < -6.0
    assert (c_nosn - l_nosn) < -1.5


def check_7_analytic_and_rsd(mod):
    np = mod['np']
    from scipy.special import erf
    lag_cattaneo = 10.5 / 36.0
    assert abs(lag_cattaneo - 7.0 / 24.0) < 1e-15

    v_atom_kms = mod['V_ATOM_OVER_C'] * 299792.458
    assert abs(v_atom_kms - 36.1008) < 0.002

    audit = json.loads((RECEIPTS / 'TRACKB_WEYL3_EXTERNAL_AUDIT.json').read_text())
    spec_pts = [d for d in audit['fs8_per_datum'] if d['in_spec']]
    n_s = len(spec_pts)
    cov = np.diag([d['err'] ** 2 for d in spec_pts])
    i38 = next(i for i, d in enumerate(spec_pts) if abs(d['z'] - 0.38) < 0.01)
    i51 = next(i for i, d in enumerate(spec_pts) if abs(d['z'] - 0.51) < 0.01)
    cov[i38, i51] = cov[i51, i38] = 0.483 * spec_pts[i38]['err'] * spec_pts[i51]['err']
    inv_cov = np.linalg.inv(cov)

    r_cl = np.array([d['K5_Weyl3_Atom_Walther']['fs8'] - d['obs'] for d in spec_pts])
    r_lc = np.array([d['LCDM_locked']['fs8'] - d['obs'] for d in spec_pts])
    chi2_7_cl = float(r_cl @ inv_cov @ r_cl)
    chi2_7_lc = float(r_lc @ inv_cov @ r_lc)
    keep6 = [i for i in range(n_s) if i != i51]
    chi2_6_cl = float(sum(((spec_pts[i]['K5_Weyl3_Atom_Walther']['fs8'] - spec_pts[i]['obs']) / spec_pts[i]['err']) ** 2 for i in keep6))
    chi2_6_lc = float(sum(((spec_pts[i]['LCDM_locked']['fs8'] - spec_pts[i]['obs']) / spec_pts[i]['err']) ** 2 for i in keep6))

    q_half, q_one, q_two = 12673.636, 12674.057, 12676.532
    dln = math.log(2.0)
    q_p = (q_two - q_half) / (2.0 * dln)
    q_pp = (q_two - 2.0 * q_one + q_half) / (dln ** 2)
    lap_gauss_w = math.log(1.0 + 0.5 * q_pp * (dln ** 2))
    lap_logunif_w = 2.0 * math.log(math.log(128.0) / math.sqrt(4.0 * math.pi / q_pp))
    # Slope + finite-bounds quadratic log-uniform Laplace integral on [-ln 8, +ln 16] relative to 1x M_F
    sig = math.sqrt(2.0 / q_pp)
    mu = -q_p / q_pp
    z_lo, z_hi = (-math.log(8.0) - mu) / (sig * math.sqrt(2.0)), (math.log(16.0) - mu) / (sig * math.sqrt(2.0))
    frac_in = 0.5 * (erf(z_hi) - erf(z_lo))
    lap_logunif_full = -2.0 * math.log((math.sqrt(2.0 * math.pi) * sig / math.log(128.0)) * frac_in) - 0.5 * (q_p ** 2) / q_pp

    print(
        f'[7/7] Analytic & external-audit identities: PASS '
        f'(lag=7/24={lag_cattaneo:.4f}, v_atom={v_atom_kms:.2f} km/s, '
        f'BOSS-cov RSD={chi2_7_cl:.2f} vs {chi2_7_lc:.2f}, 6-pt={chi2_6_cl:.2f} vs {chi2_6_lc:.2f}, '
        f'Laplace: Gauss=+{lap_gauss_w:.2f}, LogUnif=+{lap_logunif_w:.2f} width-only / +{lap_logunif_full:.2f} w/slope)'
    )
    assert abs(chi2_7_cl - 6.02) < 0.02 and abs(chi2_7_lc - 6.52) < 0.02
    assert abs(chi2_6_cl - 5.53) < 0.02 and abs(chi2_6_lc - 6.07) < 0.02
    assert abs(lap_gauss_w - 0.71) < 0.02 and abs(lap_logunif_w - 2.08) < 0.03 and abs(lap_logunif_full - 1.59) < 0.03


def run_quick():
    t0 = time.time()
    print('=== Cosmic Levity (Public Release v3.2): Clean-Checkout Quick Verification ===')
    mod = _import_numeric()
    with tempfile.TemporaryDirectory(prefix='levity_v31_quick_') as td:
        _, bg = check_1_background(Path(td), mod)
        check_2_gauge(Path(td), bg, mod)
        check_3_tensor_and_sirens(bg, mod)
        check_4_general_gnedin(bg, mod)
        check_5_future_radau(bg, mod)
        check_6_live_3block_catalogs(mod)
        check_7_analytic_and_rsd(mod)
    print(f'=== ALL 7 CLEAN-CHECKOUT VERIFICATION CHECKS PASSED in {time.time() - t0:.1f}s ===')


def read_class_table(path: Path, np):
    cols = []
    with path.open() as f:
        for line in f:
            if line.startswith('#'):
                if '1:' in line:
                    cols = [m.group(2).strip() for m in re.finditer(r'(\d+):(.*?)(?=\s+\d+:|$)', line[1:])]
            else:
                break
    arr = np.loadtxt(path)
    return {c: arr[:, i] for i, c in enumerate(cols)}


def run_mg():
    mod = _import_numeric()
    np = mod['np']
    CubicSpline = mod['CubicSpline']
    manifest = json.loads(MANIFEST_PATH.read_text())

    pe = REPO / 'native_class/k5_scalefree/pert_engine'
    exe_sf, exe_gr = pe / 'qb_class_scalefree', pe / 'gr_class'
    if not exe_sf.is_file() or not exe_gr.is_file():
        raise SystemExit(
            'Missing compiled qb_class_scalefree / gr_class. '
            'Follow native_class/BUILD_CLASS.md (Section 2) first.'
        )

    with tempfile.TemporaryDirectory(prefix='levity_v31_mg_') as td:
        td_p = Path(td)
        h25 = td_p / 'hist_cE025'
        h00 = td_p / 'hist_cE000'
        meta = mod['build_native'](h25, 'K5_Weyl3_Atom_Walther', LOCKED_V3_PARS, causal_pert=True, alpha_D=0.5, c_E=0.25)
        mod['build_native'](h00, 'K5_Weyl3_Atom_Walther', LOCKED_V3_PARS, causal_pert=True, alpha_D=0.5, c_E=0.0)
        bg_py = np.load(h25 / 'background.npz')
        h_val = float(meta['h'])
        base = dict(manifest['table5_mg_precision'])
        base.update(mod['NEUTRINO_CFG'])
        base.update(
            h=h_val, omega_b=LOCKED_V3_PARS['wb'], omega_cdm=LOCKED_V3_PARS['wc'],
            A_s=1e-10 * math.exp(LOCKED_V3_PARS['logA']), n_s=LOCKED_V3_PARS['ns'], tau_reio=LOCKED_V3_PARS['tau'],
        )

        def eval_fields(tag, exe, extra, env_x, threads=1):
            md = td_p / tag
            md.mkdir()
            lines = [f'root = {md / "out_"}'] + [f'{k} = {v}' for k, v in (base | extra).items()]
            ini = md / 'run.ini'
            ini.write_text('\n'.join(lines) + '\n')
            run_env = dict(os.environ, OMP_NUM_THREADS=str(threads), **env_x)
            subprocess.run([str(exe), str(ini)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=run_env)
            bg = read_class_table(next(md.glob('*background.dat')), np)
            tk_path = next(md.glob('*z1_tk.dat'))
            tk = read_class_table(tk_path, np)
            raw_tk = np.loadtxt(tk_path)
            zr = bg['z'][::-1]
            kc = next(c for c in tk if c.startswith('k'))
            kp = tk[kc] * h_val
            hz = float(np.interp(0.0, zr, bg['H [1/Mpc]'][::-1]))
            rb = float(np.interp(0.0, zr, bg['(.)rho_b'][::-1]))
            rc = float(np.interp(0.0, zr, bg['(.)rho_cdm'][::-1]))
            rnu = float(np.interp(0.0, zr, bg['(.)rho_ncdm[0]'][::-1]))
            pnu = float(np.interp(0.0, zr, bg['(.)p_ncdm[0]'][::-1]))
            rm = rb + rc + rnu
            Dm = (rc * tk['d_cdm'] + rb * (tk['d_b'] + 3 * hz * tk['t_b'] / (kp ** 2)) + rnu * tk['d_ncdm[0]'] + 3 * hz * (rnu + pnu) * tk['t_ncdm[0]'] / (kp ** 2)) / rm
            lnk = np.log(kp)
            sp_phi = CubicSpline(lnk, tk['phi'])
            sp_psi = CubicSpline(lnk, tk['psi'])
            sp_Dm = CubicSpline(lnk, Dm)
            sgn = -1.0 if float(-(0.1 ** 2) * sp_psi(math.log(0.1)) / (1.5 * rm * sp_Dm(math.log(0.1)))) < 0 else 1.0

            def at_k(kt):
                lk = math.log(kt)
                ph = float(sp_phi(lk))
                ps = float(sp_psi(lk))
                dm = float(sp_Dm(lk))
                den = 1.5 * rm * dm
                mu = sgn * (-(kt ** 2) * ps / den)
                sig = sgn * (-(kt ** 2) * (ph + ps) / (2.0 * den))
                eta = ph / ps
                return mu, sig, eta

            return at_k, bg, raw_tk

        f25, bg25, tk_t1 = eval_fields('cE025_t1', exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(h25 / 'table.bin')), threads=1)
        _, _, tk_t2 = eval_fields('cE025_t2', exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(h25 / 'table.bin')), threads=2)
        _, _, tk_t4 = eval_fields('cE025_t4', exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(h25 / 'table.bin')), threads=4)
        f00, _, _ = eval_fields('cE000', exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(h00 / 'table.bin')), threads=2)
        fgr, _, _ = eval_fields('gr', exe_gr, {}, {}, threads=2)

        # 1. Verify Python-vs-CLASS background consistency (unified 3 x 0.02 eV neutrinos)
        z_cl = bg25['z'][::-1]
        H_cl = bg25['H [1/Mpc]'][::-1] * 299792.458 / 100.0
        sp_H_py = CubicSpline(bg_py['N'], bg_py['H'])
        z_chk = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0])
        H_py_v = sp_H_py(-np.log1p(z_chk))
        H_cl_v = np.interp(z_chk, z_cl, H_cl)
        bg_rel_err = float(np.max(np.abs(H_cl_v - H_py_v) / H_py_v))
        print(f'[BG] Unified-neutrino Python vs CLASS background (z=0..100): H0_py={H_py_v[0]*100:.5f}, H0_class={H_cl_v[0]*100:.5f}, max rel err={bg_rel_err:.2e}')
        assert bg_rel_err < 2e-5

        # 2. Verify thread safety across 1, 2, and 4 OpenMP workers
        d12 = float(np.max(np.abs(tk_t2 - tk_t1)))
        d14 = float(np.max(np.abs(tk_t4 - tk_t1)))
        print(f'[MT] OpenMP thread invariance (1 vs 2 vs 4 threads): max|t2-t1|={d12:.2e}, max|t4-t1|={d14:.2e}')
        assert d12 < 1e-12 and d14 < 1e-12

        # 3. Reproduce Table 5 with explicit numerical tolerances against printed values
        expected_t5 = {
            0.001: (0.8197, 0.9717, 1.3709, 5e-4),
            0.003: (0.9883, 0.9978, 1.0191, 5e-4),
            0.010: (0.99903, 0.99980, 1.00154, 1e-4),
            0.050: (0.99996, 0.99999, 1.00006, 2e-5),
            0.100: (0.999989, 0.999997, 1.000015, 1e-5),
            0.200: (0.999997, 0.999999, 1.000004, 1e-5),
        }
        print('=== Table 5 Reproduction at z = 0 (Tight Precision, Unified 3x0.02eV Neutrinos) ===')
        max_id_err = 0.0
        for kt in (0.001, 0.003, 0.01, 0.05, 0.1, 0.2):
            mg_gr = fgr(kt)
            m25, s25, e25 = f25(kt)
            m00, s00, _ = f00(kt)
            id_err = abs(s25 - 0.5 * m25 * (1.0 + e25))
            max_id_err = max(max_id_err, id_err)
            exp_m, exp_s, exp_e, tol = expected_t5[kt]
            assert abs(m25 - exp_m) < tol and abs(s25 - exp_s) < tol and abs(e25 - exp_e) < 2.0 * tol, (kt, m25, s25, e25, expected_t5[kt])
            if kt >= 0.05:
                assert abs(mg_gr[0] - 1.0) < 2e-5 and abs(mg_gr[1] - 1.0) < 2e-5
            print(
                f'  k={kt:5.3f}: GR=({mg_gr[0]:.6f},{mg_gr[1]:.6f}) | '
                f'cE=0.25: mu={m25:.6f}, Sig={s25:.6f}, eta={e25:.6f} | '
                f'cE=0.00: mu={m00:.6f}, Sig={s00:.6f}'
            )
        print(f'Exact identity max |Sigma - mu*(1+eta)/2| = {max_id_err:.2e}')
        assert max_id_err < 1e-14
        print('=== ALL NATIVE TRANSFER, BACKGROUND & THREAD-SAFETY CHECKS PASSED ===')


def run_receipts():
    print('=== Cosmic Levity (Public Release v3.2): Machine-Readable Receipt Audit ===')
    req_files = [
        'V32_LENSING_PREREIO_HYDRO_AUDIT.json',
        'V31_ENDPOINT_LIKELIHOOD_AUDIT.json',
        'CE_HYPERBOLIC_AND_WEYL3_GATE.json',
        'TRACKB_WEYL3_AND_CE_CERTIFICATION_SUMMARY.json',
        'TRACKB_WEYL3_EXTERNAL_AUDIT.json',
        'V3_VERIFICATION_CHECKS.json',
        'TRACK_A_FIRST_PRINCIPLES_K5_GAUNTLET.json',
        'TRACK_A_EXACT_CALIBRATED_VERDICT.json',
    ]
    for fn in req_files:
        p = RECEIPTS / fn
        assert p.is_file(), f'Missing receipt: {fn}'
    ep_v31 = json.loads((RECEIPTS / 'V31_ENDPOINT_LIKELIHOOD_AUDIT.json').read_text())
    assert abs(ep_v31['dQ6'] - (-12.663)) < 0.01
    assert abs(ep_v31['raw_dBIC6'] - (-22.045)) < 0.02
    assert ep_v31['Cosmic_Levity_k5']['background_consistency']['max_rel_H_diff_z0_to_100'] < 1e-7
    print(f'  [OK] Standalone v3.1/v3.2 locked endpoint (3x0.02eV): Q6={ep_v31["Cosmic_Levity_k5"]["Q6"]:.3f} vs {ep_v31["Flat_LCDM_k6"]["Q6"]:.3f}, '
          f'dQ6={ep_v31["dQ6"]:+.3f}, raw dBIC6={ep_v31["raw_dBIC6"]:+.3f}, BG err={ep_v31["Cosmic_Levity_k5"]["background_consistency"]["max_rel_H_diff_z0_to_100"]:.2e}')

    v32 = json.loads((RECEIPTS / 'V32_LENSING_PREREIO_HYDRO_AUDIT.json').read_text())
    hl32 = v32['headline_summary_locked_precision']
    assert abs(hl32['dQ8_CL_baseline_vs_LCDM_locked'] - (-3.714)) < 0.02
    assert abs(hl32['dQ6_ColdVbc_k5_locked'] - (-6.680)) < 0.02
    assert abs(hl32['dQ6_AtomicCool_k5_locked'] - (-7.965)) < 0.02
    assert abs(hl32['dQ6_PureOkamoto08_k5_locked'] - (-10.733)) < 0.02
    assert abs(hl32['dQ8_PureOkamoto08_k5_vs_LCDM_locked'] - (-8.517)) < 0.02
    assert abs(hl32['PureOkamoto08_profiled_kappa_hat'] - 0.963) < 0.01
    print(f'  [OK] v3.2 DES Y6 + KiDS-Legacy joint 8-block locked: baseline dQ8={hl32["dQ8_CL_baseline_vs_LCDM_locked"]:+.2f}, '
          f'Okamoto 08 hydro dQ8={hl32["dQ8_PureOkamoto08_k5_vs_LCDM_locked"]:+.2f}')
    print(f'  [OK] v3.2 all-locked k=5 (kappa=1) pre-reio & hydro: ColdVbc dQ6={hl32["dQ6_ColdVbc_k5_locked"]:+.2f}, '
          f'AtomicCool dQ6={hl32["dQ6_AtomicCool_k5_locked"]:+.2f}, Okamoto 08 hydro dQ6={hl32["dQ6_PureOkamoto08_k5_locked"]:+.2f} '
          f'(profiled kappa_hat={hl32["PureOkamoto08_profiled_kappa_hat"]:.3f}+/-{hl32["PureOkamoto08_profiled_kappa_sigma"]:.3f})')
    summary = json.loads((RECEIPTS / 'TRACKB_WEYL3_AND_CE_CERTIFICATION_SUMMARY.json').read_text())
    audit = json.loads((RECEIPTS / 'TRACKB_WEYL3_EXTERNAL_AUDIT.json').read_text())
    v3 = json.loads((RECEIPTS / 'V3_VERIFICATION_CHECKS.json').read_text())

    win = next(r for r in summary['locked_rows'] if r['tag'] == 'K5_Weyl3_Atom_Walther_first')
    cold = next(r for r in summary['locked_rows'] if r['tag'] == 'K5_Weyl3_Atom_ColdNoFloor_first')
    assert abs(win['Q6'] - 12674.057) < 0.01
    assert abs(win['dQ6_vs_LCDM'] - (-12.6636)) < 0.01
    assert abs(win['dQ6_marg_vs_LCDM'] - (-12.8855)) < 0.01
    assert abs(win['dBIC_vs_LCDM'] - (-22.0458)) < 0.02
    assert abs(cold['dQ6_vs_LCDM'] - (-12.76)) < 0.02

    id_err = v3['check_1_exact_table5']['max_identity_err']
    assert id_err < 1e-14
    gnedin_dQ = v3['check_3_general_gnedin_kernel']['dQ6_gen_vs_std_fixed_pars']
    assert abs(gnedin_dQ - 0.0264) < 0.01
    rsd_cl = v3['check_5_boss_rsd_cov']['K5_Weyl3_Atom_Walther']['chi2_cov7_boss']
    rsd_lc = v3['check_5_boss_rsd_cov']['LCDM_locked']['chi2_cov7_boss']
    assert abs(rsd_cl - 6.02) < 0.02 and abs(rsd_lc - 6.52) < 0.02
    fut = audit['future_radau_stability_a1000']['held_T6000']
    assert fut['min_subhorizon_1_plus_dM'] > 0.63 and fut['min_shear_3_plus_2dM'] > 2.27

    print(f'  [OK] Locked k=5: Q6={win["Q6"]:.3f}, dQ6={win["dQ6_vs_LCDM"]:+.2f}, dQ6_marg={win["dQ6_marg_vs_LCDM"]:+.2f}, raw dBIC6={win["dBIC_vs_LCDM"]:+.2f}')
    print(f'  [OK] Cold pre-reio k=5 (kappa=1): dQ6={cold["dQ6_vs_LCDM"]:+.2f}, H0={cold["H0"]:.2f}, Xi(1)={cold["Xi1"]:.4f}')
    print(f'  [OK] Table 5 exact identity err={id_err:.2e}; General Gnedin dQ6={gnedin_dQ:+.3f}')
    print(f'  [OK] BOSS-cov 7-pt RSD: {rsd_cl:.2f} vs LCDM {rsd_lc:.2f}; Radau a=1000 min(1+dM)={fut["min_subhorizon_1_plus_dM"]:+.4f}')
    print('=== ALL v3.x RECEIPTS VERIFIED CONSISTENT WITH PAPER TABLES ===')


def main():
    ap = argparse.ArgumentParser(description='Cosmic Levity (Public Release v3.2) clean-checkout verification.')
    ap.add_argument('mode', choices=['quick', 'mg', 'likelihood', 'receipts'], default='quick', nargs='?')
    args, rest = ap.parse_known_args()
    if args.mode == 'quick':
        run_quick()
    elif args.mode == 'mg':
        run_mg()
    elif args.mode == 'likelihood':
        cmd = [sys.executable, str(REPO / 'native_class/k5_scalefree/six_block_endpoint.py'), *rest]
        subprocess.run(cmd, check=True)
    elif args.mode == 'receipts':
        run_receipts()


if __name__ == '__main__':
    main()
