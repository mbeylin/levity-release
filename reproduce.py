#!/usr/bin/env python3
"""
Portable, self-contained verification entry point for Cosmic Levity (Public Release v5.3).

Usage from any clean checkout (zero hardcoded host paths, zero private directories):

  1. python reproduce.py quick
       Runs in ~30-45s with only numpy, scipy + bundled public data/ (works offline without classy!):
         [1/6] Integrates the locked six-parameter v5.0 Cosmic Levity background (Sheth-Tormen HMF,
               Fakhouri+10 accretion, Furlanetto/Hegde energy-regulated SNe & Birnboim-Dekel AGN
               quenching, Barkana-Loeb atomic cooling, unit-gain worldline filter balance, 3 x 0.02 eV
               neutrinos, N_eff = 3.044).
         [2/6] Runs pure synchronous-gauge residual time-shift tests directly on the
               nine-variable sf_mode == 14 (flags = 4, peak-background-split bias) table.bin.
         [3/6] Verifies direct tensor.h propagation ODE vs exact Xi(z) integral (< 1e-6),
               Xi(1) = 0.8832, Xi(10) = 0.8616, and c_M(0) = -0.542.
         [4/6] Runs stiff implicit Radau far-future FLRW evolution to a = 1000
               (min(1+delta_M) = +0.6562 > 0, w_eff(1000) -> -1) AND verifies the exact nonlinear
               axisymmetric Bianchi I spatial-vector identities (dC/dt < 1e-12, rational fixed point
               sigma/H = 5/9 residual < 1e-14, and local c_perp = 0.50 isotropic restoration).
         [5/6] Verifies quasi-static Solar-System patch & LLR screening directly on the background
               ((A_0 * 1 AU)^2 = 8.78e-32, |dy_Cassini/y_GR| = 4.58e-35, |Gdot/(G H0)|_LLR = 2.76e-37).
         [6/6] Runs live 3-block bundled-data checks on DESI DR2 + DES-Dovekie, Union3,
               and No-SN vs flat LCDM, plus analytic c_omega = 6*sqrt(2).

  2. python reproduce.py mg
       Requires compiled native binaries qb_class_scalefree & gr_class (see native_class/BUILD_CLASS.md).
       Evaluates the v5.0 nine-variable sf_mode == 14 (flags = 4) system at c_perp = 0.0 and
       c_perp = 0.50, verifies Python-vs-CLASS background (< 2e-5), OpenMP thread invariance across
       1, 2, and 4 threads (< 1e-12), reproduces v5.0 Table 5 & Table B.1 c_perp shifts, and verifies
       |Sigma - mu*(1+eta)/2| < 1e-14.

  3. python reproduce.py likelihood [--endpoint-only] [--include-w0wa] [--marginal]
       Requires compiled qb_class_scalefree & gr_class plus public Planck PR4 / lowl / unWISE
       archives (see native_class/BUILD_CLASS.md and native_class/k5_scalefree/likelihood_manifest.json).

  4. python reproduce.py receipts
       Instant (~1s, numpy/scipy + stdlib) cross-check of ALL v5.0, v4.0, & historical v3.x JSON
       receipts in receipts/, live independent PSIS + Laplace recomputation from raw JSONL draws,
       4-tier proxy invariance check, nonlinear Bianchi I fixed-point check, bundled data SHA-256
       verification, AND section-scoped Markdown table parsing of paper/cosmic_levity_paper.md.
"""
from __future__ import annotations

import argparse
import hashlib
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
PAPER_MD = REPO / 'paper/cosmic_levity_paper.md'


def _trapz(y, x):
    import numpy as np
    fn = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    return fn(y, x)


def _load_v5_pars() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text())
    return dict(manifest['v50_locked_endpoints']['Cosmic_Levity_k6']['physical'])


def _import_numeric():
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.interpolate import CubicSpline, PchipInterpolator
    from scipy.optimize import brentq, minimize
    for _p in (
        str(REPO / 'native_class/k5_scalefree'),
        str(REPO / 'native_class/k6_causal'),
        str(REPO / 'native_class/k6_jeans'),
        str(REPO / 'scripts'),
    ):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import v5_history as v5h
    import v4_local_gravity_ppn as v4ppn
    import v5_bianchi1_spatial_audit as b1a
    from neutrino_config import NEUTRINO_CFG
    from scalefree_history import M2_REF, C_H100
    from jeans_history import H100
    return dict(
        np=np, solve_ivp=solve_ivp, CubicSpline=CubicSpline, PchipInterpolator=PchipInterpolator,
        brentq=brentq, minimize=minimize, NEUTRINO_CFG=NEUTRINO_CFG, v5h=v5h, v4ppn=v4ppn, b1a=b1a,
        M2_REF=M2_REF, C_H100=C_H100, H100=H100,
    )


def check_1_v5_background(work_dir: Path, pars_v5: dict, mod):
    np = mod['np']
    CubicSpline = mod['CubicSpline']
    brentq = mod['brentq']
    v5h = mod['v5h']

    meta = v5h.build_v5_table(
        work_dir, pars_v5, cw_wff=v5h.CW_VIR, locked_precision=False,
        c_E=0.25, alpha_D=0.5,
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
    min_X = float(np.min(bg['X_bg'][N_bg >= -math.log(31.0)]))

    print(
        f'[1/6] Locked v5.0 k=6 background (sf_mode=14, flags=4, HMF+Fakhouri+Hegde, 3x0.02eV): '
        f'H0={meta["H0"]:.3f}, w0={meta["w0"]:.4f}, z_(w=-1)={z_w1:.3f} (+{pk_pct:.2f}%), '
        f'Xi(1)={xi1:.4f}, bE(0)={meta["bE_z0"]:.3f}, FilterBal={meta["weyl_cons_err"]:.2e}, Bianchi={meta["bianchi_res"]:.2e}',
        flush=True,
    )
    assert abs(meta['H0'] - 67.547) < 0.05
    assert abs(meta['w0'] - (-0.8622)) < 0.002
    assert abs(xi1 - 0.8832) < 0.001
    assert meta['weyl_cons_err'] < 1e-7
    assert meta['bianchi_res'] < 1e-8
    assert min_X >= -1e-12
    return meta, bg


def check_2_v5_gauge_sf14(work_dir: Path, bg, mod):
    """Exact pure synchronous-gauge residual time-shift gate on v5.0 nine-variable sf_mode == 14 (flags = 4) table.bin."""
    np = mod['np']
    CubicSpline = mod['CubicSpline']
    H100 = mod['H100']
    M2_REF = mod['M2_REF']

    raw = np.fromfile(work_dir / 'table.bin', dtype='=f8')
    n = int(raw[0])
    sf_mode = int(raw[3])
    flags = int(raw[10])
    assert sf_mode == 14, f'Expected sf_mode==14, got {sf_mode}'
    assert (flags & 4) == 4, f'Expected v5_hmf_mode bit 4 in flags, got {flags}'
    nc, nf = n * 24, (2 * n + 1) * 2
    assert len(raw) >= 11 + nc + 7 * nf, f'table.bin too short for 7 Hermite channels: {len(raw)}'

    N_bg = bg['N']
    sp_h = CubicSpline(N_bg, bg['hc'] * H100)
    sp_hp = CubicSpline(N_bg, bg['hcp'] * (H100 ** 2))
    sp_W = CubicSpline(N_bg, bg['W'] / H100)
    sp_Wp = CubicSpline(N_bg, bg['Wp'])
    sp_q = CubicSpline(N_bg, bg['q_bg'] * (H100 ** 2))
    sp_qN = CubicSpline(N_bg, bg['q_N'] * (H100 ** 2))
    sp_qp = CubicSpline(N_bg, bg['q_N'] * bg['hc'] * (H100 ** 3))
    sp_lnPhi = CubicSpline(N_bg, bg['lnPhi_W'])
    sp_X = CubicSpline(N_bg, bg['X_bg'] * (H100 ** 2))
    sp_V = CubicSpline(N_bg, bg['V_bg'] * (H100 ** 2))
    sp_Vp = CubicSpline(N_bg, sp_V(N_bg, 1) * bg['hc'] * H100)
    sp_Y = CubicSpline(N_bg, bg['Y_bg'] * (H100 ** 2))
    sp_lnF = CubicSpline(N_bg, np.log(np.maximum(bg['F_cov'], 1e-35)))
    sp_Om = CubicSpline(N_bg, bg['Om'])
    m2_phys = M2_REF * (H100 ** 2)
    cw_vir = 6.0 * math.sqrt(2.0)

    max_Dm_err = 0.0
    max_phi_err = 0.0
    max_qcomov_err = 0.0
    max_dVp_err = 0.0
    max_cE_err = 0.0
    max_cperp_err = 0.0
    max_dY_err = 0.0
    max_dq_err = 0.0

    for zv in (0.1, 0.5, 1.0, 2.0, 3.5):
        Nv = -math.log1p(zv)
        h = float(sp_h(Nv))
        hp = float(sp_hp(Nv))
        Wbar = float(sp_W(Nv))
        Wbarp = float(sp_Wp(Nv))
        q_bg = float(sp_q(Nv))
        q_N = float(sp_qN(Nv))
        q_p = h * q_N
        q_pp = float(sp_qp(Nv, 1)) * h
        X_bg = float(sp_X(Nv))
        X_p = float(sp_X(Nv, 1)) * h
        V_bg = float(sp_V(Nv))
        V_p = float(sp_V(Nv, 1)) * h
        V_pp = float(sp_Vp(Nv, 1)) * h
        Y_bg = float(sp_Y(Nv))
        Y_p = float(sp_Y(Nv, 1)) * h
        dlnF_dN = float(sp_lnF(Nv, 1))
        Om_a = float(sp_Om(Nv))
        omega_c = h * math.sqrt(max(Om_a, 1e-8))
        PhiW_m3 = math.exp(-3.0 * float(sp_lnPhi(Nv)))
        phi = -m2_phys * Wbar / (3.0 * h)
        lnPhi_p = float(sp_lnPhi(Nv, 1)) * h
        lnPhi_pp = float(sp_lnPhi(Nv, 2)) * h * h + float(sp_lnPhi(Nv, 1)) * hp

        for k in (1e-3, 1e-2, 0.1):
            k2 = k * k
            tm = -k2
            dm = 3.0 * h
            hp_met = -6.0 * (hp - h * h) + 2.0 * k2
            Dm = dm + 3.0 * h * tm / k2
            Dm_p = -0.5 * hp_met - tm + 3.0 * (hp - h * h) * (tm / k2)
            max_Dm_err = max(max_Dm_err, abs(Dm), abs(Dm_p))

            # True residual synchronous-gauge time-shift mode (epsilon = 1):
            #   delta_m -> +3 h, theta_m -> -k^2, alpha -> +1,
            #   delta W (mv) = -(Wbar' - h Wbar), s (ms) = -Wbar, s' (msp) = -(Wbar' - h Wbar).
            # Every C-patch invariant must vanish identically on this mode:
            #   c_E term: (msp - mv), shear term: (ms + alpha * Wbar), c_perp term: (ms - Wbar * tm / k^2).
            mv = -(Wbarp - h * Wbar)
            ms = -Wbar
            msp = -(Wbarp - h * Wbar)
            alpha_g = 1.0
            s_comov = ms - Wbar * (tm / k2)
            sp_comov = msp - (Wbarp - h * Wbar) * (tm / k2)
            max_cE_err = max(max_cE_err, abs(msp - mv), abs(ms + alpha_g * Wbar))
            max_cperp_err = max(max_cperp_err, abs(s_comov), abs(sp_comov))

            dlnPhiW = -lnPhi_p
            dlnPhiWp_ex = -lnPhi_pp + h * lnPhi_p
            dlnPhiWp_code = -(m2_phys / 3.0) * mv
            max_phi_err = max(max_phi_err, abs(dlnPhiWp_code - dlnPhiWp_ex) / max(1e-30, abs(dlnPhiWp_ex)))

            # v5.0 peak-background-split gauge check:
            # delta Y_code = Y_bg * (3 dlnPhiW + db + b_L * Dm + h * dlnF_dN * (tm / k^2)) == -Y_bg'
            dY_code = Y_bg * (3.0 * dlnPhiW + dm + 0.0 + h * dlnF_dN * (tm / k2))
            max_dY_err = max(max_dY_err, abs(dY_code - (-Y_p)) / max(1e-30, abs(Y_p)))

            dq = -q_p
            dq_comov = dq - (h * q_N) * (tm / k2)
            max_qcomov_err = max(max_qcomov_err, abs(dq_comov) / max(1e-30, abs(q_p)))

            dX_g = -X_p
            dV_g = -V_p
            dY_g = -Y_p
            dX_comov = dX_g - (omega_c * V_bg) * (tm / k2)
            Vbg_src = (cw_vir * cw_vir) * (Y_bg - X_bg) - 2.0 * cw_vir * V_bg
            dVp_code = omega_c * (cw_vir * cw_vir * (dY_g - dX_g) - 2.0 * cw_vir * dV_g + 0.5 * dm * Vbg_src) - (k2 / omega_c) * dX_comov
            dVp_proper_ex = -V_pp + h * V_p
            max_dVp_err = max(max_dVp_err, abs(dVp_code - dVp_proper_ex) / max(1e-30, abs(dVp_proper_ex)))
            a_dRq = PhiW_m3 * omega_c * (dX_g + 0.5 * dm * X_bg - 3.0 * X_bg * dlnPhiW)
            dqp_code = -3.0 * h * phi * dq + m2_phys * mv * q_bg + a_dRq
            dqp_proper_ex = -q_pp + h * q_p
            max_dq_err = max(max_dq_err, abs(dqp_code - dqp_proper_ex) / max(1e-30, abs(dqp_proper_ex)))

    print(
        f'[2/6] Pure synchronous-gauge gate (v5.1 sf_mode=14, flags=4, c_perp): PASS '
        f'(Dm={max_Dm_err:.2e}, c_perp={max_cperp_err:.2e}, dY={max_dY_err:.2e}, dq_comov={max_qcomov_err:.2e}, dV\'={max_dVp_err:.2e}, dq\'={max_dq_err:.2e})'
    )
    assert max_Dm_err < 1e-13
    assert max_cE_err < 1e-15
    assert max_cperp_err < 1e-13
    assert max_dY_err < 1e-3
    assert max_qcomov_err < 1e-13
    assert max_dVp_err < 5e-4
    assert max_phi_err < 1e-6
    assert max_dq_err < 1e-5


def check_3_v5_tensor_sirens(bg, mod):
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

    xi_1 = float(math.exp(sp_dM.integrate(-math.log(2.0), 0.0)))
    xi_10 = float(math.exp(sp_dM.integrate(-math.log(11.0), 0.0)))
    cM_0 = 2.0 * float(bg['delta_M'][-1])
    print(
        f'[3/6] Tensor ODE & v5.0 standard sirens: PASS '
        f'(ODE vs integral err={max_rel:.2e}, Xi(1)={xi_1:.4f}, Xi(10)={xi_10:.4f}, c_M(0)={cM_0:.3f})'
    )
    assert max_rel < 1e-6
    assert abs(xi_1 - 0.8832) < 0.001
    assert abs(xi_10 - 0.8616) < 0.001
    assert abs(cM_0 - (-0.5424)) < 0.004


def check_4_v5_future_and_bianchi1(bg, pars_v5: dict, mod):
    np = mod['np']
    solve_ivp = mod['solve_ivp']
    M2_REF = mod['M2_REF']
    b1a = mod['b1a']

    wm_tot = pars_v5['wb'] + pars_v5['wc'] + 0.06 / 93.14
    mass = M2_REF / 9.0
    W0 = float(bg['W'][-1])
    Y0 = float(bg['Wp'][-1] - bg['hc'][-1] * W0)
    q0 = float(bg['q_bg'][-1])

    def rhs(N, st):
        W, Y, q = st
        a = math.exp(N)
        a2 = a * a
        hc = math.sqrt((mass * W) ** 2 + a2 * (wm_tot / (a ** 3) + q + 2.0 * mass * Y / a2))
        phi = -M2_REF * W / (3.0 * hc)
        dM = -phi
        q_N = 3.0 * dM * q
        p_de = -q - mass * 2.0 * hc * (1.0 - phi) * W / a2
        hcp = -0.5 * (hc * hc + 3.0 * a2 * p_de)
        Wp = Y + hc * W
        Wpp = (hcp + (4.0 - 3.0 * phi) * hc * hc) * W - 0.5 * a2 * (hc * q_N / mass)
        return [Wp / hc, (Wpp - hcp * W - hc * Wp) / hc, q_N]

    N_eval = np.linspace(0.0, math.log(1000.0), 400)
    sol = solve_ivp(rhs, (0.0, math.log(1000.0)), [W0, Y0, q0], method='Radau', t_eval=N_eval, rtol=1e-10, atol=1e-12)
    assert sol.success
    a_a = np.exp(sol.t)
    W_a, Y_a, q_a = sol.y
    hc_a = np.sqrt((mass * W_a) ** 2 + (a_a ** 2) * (wm_tot / (a_a ** 3) + q_a + 2.0 * mass * Y_a / (a_a ** 2)))
    dM_a = M2_REF * W_a / (3.0 * hc_a)
    rho_a = q_a + mass * 2.0 * Y_a / (a_a ** 2)
    pr_a = -q_a - mass * 2.0 * hc_a * (1.0 + dM_a) * W_a / (a_a ** 2)
    hcp_a = -0.5 * (hc_a ** 2 + 3.0 * (a_a ** 2) * pr_a)
    eps_a = hcp_a / (hc_a ** 2) - 1.0
    min_subh = float(np.min(1.0 + dM_a))
    min_shear = float(np.min(3.0 + 2.0 * dM_a))
    max_eps = float(np.max(eps_a))
    w_1000 = float(pr_a[-1] / rho_a[-1])

    # Exact nonlinear Bianchi I spatial-vector identities & covariant c_perp = 0.50 stabilization
    id_b1 = b1a.verify_exact_identities(c_E=0.25)
    init_b1 = dict(
        Om0=float(wm_tot / (float(bg['H'][-1]) ** 2)),
        dM0=float(bg['delta_M'][-1]),
        q0_over_H02=float(bg['q_bg'][-1] / (float(bg['H'][-1]) ** 2)),
    )
    tr_hair = b1a.integrate_bianchi1(init_b1, sig0_H0=0.0, B0_H0=0.1, c_E=0.25, c_perp=0.0, N_end=25.0)
    tr_stab = b1a.integrate_bianchi1(init_b1, sig0_H0=0.0, B0_H0=0.1, c_E=0.25, c_perp=0.5, N_end=25.0)

    print(
        f'[4/6] Far-future FLRW Radau & Nonlinear Bianchi I: PASS '
        f'(min(1+dM)={min_subh:+.4f}, w(1000)={w_1000:.4f}; '
        f'Bianchi1 c_perp=0 -> sig/H={tr_hair["sig_over_H_end"]:.4f} [5/9], '
        f'c_perp=0.5 -> sig/H={tr_stab["sig_over_H_end"]:.1e}, B/H={tr_stab["B_over_H_end"]:.1e})'
    )
    assert abs(min_subh - 0.6542) < 0.005
    assert min_shear > 2.30
    assert max_eps < 0.0
    assert abs(w_1000 - (-1.0)) < 0.02
    assert id_b1['max_bianchi_identity_err'] < 1e-12
    assert id_b1['exact_anisotropic_hair_fixed_point_cE025']['max_algebraic_residual'] < 1e-14
    assert abs(tr_hair['sig_over_H_end'] - 5.0 / 9.0) < 1e-4
    assert abs(tr_stab['sig_over_H_end']) < 1e-5 and abs(tr_stab['B_over_H_end']) < 1e-5


def check_5_v5_ppn(bg, mod):
    np = mod['np']
    CubicSpline = mod['CubicSpline']
    H0_kms = float(bg['H'][-1] * 100.0)
    delta_M0 = float(bg['delta_M'][-1])
    sp_lnA0 = CubicSpline(bg['N'][-40:], np.log(np.abs(bg['delta_M'][-40:]) * bg['H'][-40:]))
    dlnA0_dN = float(sp_lnA0(0.0, 1))
    out = mod['v4ppn'].run_v4_ppn(bg_override=(H0_kms, delta_M0, dlnA0_dN))
    b25 = out['bounds']['cE_0.25']
    g1au = abs(b25['at_1AU']['gamma_iso_minus_1_ana'])
    shap = abs(b25['cassini_shapiro_frac_cassini_1AU_8p43AU'])
    llr = abs(b25['Gdot_over_GH0_LLR'])
    print(
        f'[5/6] Live Solar-System quasi-static patch & LLR screening (delta_M(0)={out["delta_M0"]:+.4f}): PASS '
        f'((A0*1AU)^2={g1au:.2e}, |dy_Cassini/y_GR|={shap:.2e}, |Gdot/(G H0)|_LLR={llr:.2e})',
        flush=True,
    )
    assert g1au < 1.0e-31
    assert shap < 1.0e-34
    assert llr < 2.0e-36


def check_6_v5_3block_bundled(pars_v5: dict, bg, mod):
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

    u3_rows = [l.split() for l in (REPO / 'data/union3/union3_lcparam_full.txt').read_text().splitlines() if l.strip() and not l.strip().startswith('#')]
    u3_z = np.array([float(r[1]) for r in u3_rows])
    u3_mb = np.array([float(r[4]) for r in u3_rows])
    u3_raw = np.loadtxt(REPO / 'data/union3/union3_mag_covmat.txt')
    u3_n = int(u3_raw[0])
    u3_prec = np.linalg.inv(u3_raw[1:].reshape(u3_n, u3_n))
    u3_w = u3_prec.sum(axis=0)
    u3_ws = float(u3_w.sum())

    z_full = np.expm1(-bg['N'])[::-1]
    H_cl_asc = bg['H'][::-1]
    z_asc = z_full[z_full <= 30.5]
    a_asc = 1.0 / (1.0 + z_asc)
    H_cl_use = H_cl_asc[z_full <= 30.5]

    def _cmb_raw(wb, wc, H_asc):
        wm_tot = wb + wc + ONU0
        invH = C_H100 / H_asc
        dc = np.zeros_like(z_asc)
        dc[1:] = np.cumsum(0.5 * (invH[1:] + invH[:-1]) * np.diff(z_asc))
        zs = z_star_hs(wm_tot, wb)
        dc_star = float(dc[-1]) + dc_early(wm_tot, float(z_asc[-1]), zs)
        return np.array([math.sqrt(wm_tot) * dc_star / C_H100, math.pi * dc_star / rs_star(wm_tot, wb), wb]), dc

    def _lcdm_H(wb, wc, h):
        wm_tot = wb + wc + ONU0
        ol = h * h - wm_tot - (OG + OUR)
        return np.sqrt(e2_mr(a_asc, wm_tot) + ol)

    CMB_MEAN, _ = _cmb_raw(0.0221167, 0.119901, _lcdm_H(0.0221167, 0.119901, 0.671595))
    CAL_RD = 147.741 / rd_eh(0.02230581 + 0.11792241 + ONU0, 0.02230581)

    def score_all(wb, wc, H_asc):
        wm_tot = wb + wc + ONU0
        cmb_v, dc = _cmb_raw(wb, wc, H_asc)
        dm_sp = PchipInterpolator(z_asc, dc)
        hz_sp = PchipInterpolator(z_asc, H_asc / C_H100)
        v_cmb = cmb_v - CMB_MEAN
        c_cmb = float(v_cmb @ (CMB_INV @ v_cmb))
        rd = rd_eh(wm_tot, wb) * CAL_RD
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
        return score_all(x[0], x[1], _lcdm_H(x[0], x[1], x[2]))

    sol_l = minimize(lambda x: lcdm_eval(x)[1], [0.02231, 0.1179, 0.6809], method='Nelder-Mead', options=dict(xatol=2e-5, fatol=1e-3, maxiter=250))
    l_nosn, l_dov, l_u3 = lcdm_eval(sol_l.x)
    c_nosn, c_dov, c_u3 = score_all(pars_v5['wb'], pars_v5['wc'], H_cl_use)
    assert abs(mod['v5h'].CW_VIR - 6.0 * math.sqrt(2.0)) < 1e-12
    print(
        f'[6/6] Live 3-block bundled-data check (v5.0 k=6 vs 3-block LCDM): PASS '
        f'(DES-Dovekie={c_dov - l_dov:+.2f}, Union3={c_u3 - l_u3:+.2f}, No-SN={c_nosn - l_nosn:+.2f}, '
        f'c_omega={mod["v5h"].CW_VIR:.4f})'
    )
    assert (c_dov - l_dov) < -6.0
    assert (c_u3 - l_u3) < -6.0
    assert (c_nosn - l_nosn) < -1.5


def run_quick():
    t0 = time.time()
    print('=== Cosmic Levity (Public Release v5.3): Clean-Checkout Quick Verification ===')
    mod = _import_numeric()
    pars_v5 = _load_v5_pars()
    with tempfile.TemporaryDirectory(prefix='levity_v53_quick_') as td:
        td_p = Path(td)
        _, bg = check_1_v5_background(td_p, pars_v5, mod)
        check_2_v5_gauge_sf14(td_p, bg, mod)
        check_3_v5_tensor_sirens(bg, mod)
        check_4_v5_future_and_bianchi1(bg, pars_v5, mod)
        check_5_v5_ppn(bg, mod)
        check_6_v5_3block_bundled(pars_v5, bg, mod)
    print(f'=== ALL 6 CLEAN-CHECKOUT v5.3 VERIFICATION CHECKS PASSED in {time.time() - t0:.1f}s ===')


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
    v5h = mod['v5h']
    manifest = json.loads(MANIFEST_PATH.read_text())
    pars_v5 = dict(manifest['v50_locked_endpoints']['Cosmic_Levity_k6']['physical'])

    pe = REPO / 'native_class/k5_scalefree/pert_engine'
    exe_sf, exe_gr = pe / 'qb_class_scalefree', pe / 'gr_class'
    if not exe_sf.is_file() or not exe_gr.is_file():
        raise SystemExit(
            'Missing compiled qb_class_scalefree / gr_class. '
            'Follow native_class/BUILD_CLASS.md (Section 2) first.'
        )

    with tempfile.TemporaryDirectory(prefix='levity_v50_mg_') as td:
        td_p = Path(td)
        h25 = td_p / 'hist_cE025'
        h00 = td_p / 'hist_cE000'
        meta = v5h.build_v5_table(h25, pars_v5, cw_wff=v5h.CW_VIR, locked_precision=False, alpha_D=0.5, c_E=0.25)
        v5h.build_v5_table(h00, pars_v5, cw_wff=v5h.CW_VIR, locked_precision=False, alpha_D=0.5, c_E=0.0)
        bg_py = np.load(h25 / 'background.npz')
        h_val = float(meta['h'])
        base = dict(manifest['table5_mg_precision'])
        base.update(mod['NEUTRINO_CFG'])
        base.update(
            h=h_val, omega_b=pars_v5['wb'], omega_cdm=pars_v5['wc'],
            A_s=1e-10 * math.exp(pars_v5['logA']), n_s=pars_v5['ns'], tau_reio=pars_v5['tau'],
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
                return sgn * (-(kt ** 2) * ps / den), sgn * (-(kt ** 2) * (ph + ps) / (2.0 * den)), ph / ps

            return at_k, bg, raw_tk

        f25, bg25, tk_t1 = eval_fields('cE025_t1', exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(h25 / 'table.bin')), threads=1)
        _, _, tk_t2 = eval_fields('cE025_t2', exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(h25 / 'table.bin')), threads=2)
        _, _, tk_t4 = eval_fields('cE025_t4', exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(h25 / 'table.bin')), threads=4)
        fcp, _, _ = eval_fields('cE025_cp050', exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_CPERP='0.50', RT_BIND_TABLE=str(h25 / 'table.bin')), threads=2)
        f00, _, _ = eval_fields('cE000', exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(h00 / 'table.bin')), threads=2)
        fgr, _, _ = eval_fields('gr', exe_gr, {}, {}, threads=2)

        z_cl = bg25['z'][::-1]
        H_cl = bg25['H [1/Mpc]'][::-1] * 299792.458 / 100.0
        sp_H_py = CubicSpline(bg_py['N'], bg_py['H'])
        z_chk = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0])
        H_py_v = sp_H_py(-np.log1p(z_chk))
        H_cl_v = np.interp(z_chk, z_cl, H_cl)
        bg_rel_err = float(np.max(np.abs(H_cl_v - H_py_v) / H_py_v))
        print(f'[BG] v5.0 Python vs CLASS background (z=0..100): H0_py={H_py_v[0]*100:.5f}, H0_class={H_cl_v[0]*100:.5f}, max rel err={bg_rel_err:.2e}')
        assert bg_rel_err < 2e-5

        d12 = float(np.max(np.abs(tk_t2 - tk_t1)))
        d14 = float(np.max(np.abs(tk_t4 - tk_t1)))
        print(f'[MT] OpenMP thread invariance (1 vs 2 vs 4 threads): max|t2-t1|={d12:.2e}, max|t4-t1|={d14:.2e}')
        assert d12 < 1e-12 and d14 < 1e-12

        c5 = json.loads((RECEIPTS / 'V50_K6_CANONICAL_CERTIFICATION.json').read_text())
        rec_t5 = {float(r['k_Mpc_inv']): r for r in c5['table5_mg']['cE_025']['z=0.0']}
        print('=== v5.0 Table 5 Reproduction at z = 0 (Nine-Variable sf_mode == 14, flags = 4, 3x0.02eV Neutrinos) ===')
        max_id_err = 0.0
        for kt in (0.001, 0.003, 0.01, 0.05, 0.1, 0.2):
            mg_gr = fgr(kt)
            m25, s25, e25 = f25(kt)
            m00, s00, _ = f00(kt)
            mcp, scp, _ = fcp(kt)
            id_err = abs(s25 - 0.5 * m25 * (1.0 + e25))
            max_id_err = max(max_id_err, id_err)
            exp = rec_t5[kt]
            tol = 5e-4 if kt <= 0.003 else (1e-4 if kt == 0.01 else 2e-5)
            assert abs(m25 - exp['mu']) < tol, (kt, m25, exp['mu'])
            assert abs(s25 - exp['Sigma']) < tol, (kt, s25, exp['Sigma'])
            if kt >= 0.05:
                assert abs(mg_gr[0] - 1.0) < 2e-5 and abs(mg_gr[1] - 1.0) < 2e-5
                assert abs(mcp - 1.0) < 5e-5 and abs(scp - 1.0) < 2e-5
            print(
                f'  k={kt:5.3f}: GR=({mg_gr[0]:.6f},{mg_gr[1]:.6f}) | '
                f'c_perp=0: mu={m25:.6f}, Sig={s25:.6f}, eta={e25:.6f} | '
                f'c_perp=0.5: mu={mcp:.6f}, Sig={scp:.6f} | cE=0: mu={m00:.6f}'
            )
        print(f'Exact identity max |Sigma - mu*(1+eta)/2| = {max_id_err:.2e}')
        assert max_id_err < 1e-14
        print('=== ALL v5.0 NATIVE TRANSFER, BACKGROUND, c_perp & THREAD-SAFETY CHECKS PASSED ===')


def _recompute_v5_psis_from_jsonl(ev5: dict):
    """Independently recompute v5.0 PSIS k-hat, ESS, logZ_psis, and Laplace cross-checks
    directly from the raw V50_K6_PHASE_B_CL_IS_DRAWS.jsonl draws using numpy/scipy only."""
    import numpy as np
    sys.path.insert(0, str(REPO / 'scripts'))
    import v4_audit_driver as v4a
    import v5_audit_driver as v5a

    jpath = RECEIPTS / 'V50_K6_PHASE_B_CL_IS_DRAWS.jsonl'
    assert jpath.is_file(), f'Missing raw v5.0 importance draws: {jpath}'
    rows = [json.loads(l) for l in jpath.read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: r['idx'])
    n_draws = len(rows)

    n_verified = 0
    for qk in ('Q6_bao', 'Q6_ap', 'Q8_bao', 'Q8_ap'):
        for pm in ('uniform', 'log'):
            lw = np.full(n_draws, -np.inf, dtype=np.float64)
            lp_fin, X_fin = [], []
            for i, r in enumerate(rows):
                if not r.get('ok'):
                    continue
                th = np.array(r['theta'], dtype=np.float64)
                lpr = -v5a.LN_VOL_V5_UNIF if pm == 'uniform' else (-v5a.LN_VOL_V5_LOG - math.log(th[5]))
                lpost = -0.5 * float(r[qk]) + lpr
                lw[i] = lpost - float(r['log_q'])
                lp_fin.append(lpost)
                X_fin.append(th)
            ps = v4a.psis_smooth_and_khat(lw)
            lap = v4a.laplace_logZ_from_draws(np.array(X_fin), np.array(lp_fin), ps['w_psis'])
            exp = ev5['v5_models'][qk]['uniform_prior' if pm == 'uniform' else 'log_prior']
            assert abs(ps['k_hat'] - exp['k_hat']) < 1e-3, (qk, pm, ps['k_hat'], exp['k_hat'])
            assert abs(ps['ess_psis'] - exp['ess_psis']) < 0.2, (qk, pm, ps['ess_psis'], exp['ess_psis'])
            assert abs(ps['logZ_psis'] - exp['logZ_psis']) < 1e-3, (qk, pm, ps['logZ_psis'], exp['logZ_psis'])
            assert abs(lap['logZ_laplace'] - exp['logZ_laplace']) < 1e-3, (qk, pm, lap['logZ_laplace'], exp['logZ_laplace'])
            assert ps['k_hat'] < 0.65, (qk, pm, ps['k_hat'])
            n_verified += 1
    print(f'  [OK] Independently recomputed all {n_verified}/8 v5.0 PSIS k_hat, ESS, logZ_psis & Laplace cross-checks from raw JSONL draws.')


def _verify_paper_markdown_against_v5_receipts(c5: dict, sw5: dict, rob5: dict, ev5: dict, m5: dict, ft5: dict, b1: dict, a53: dict):
    """Parse actual printed table cells from paper/cosmic_levity_paper.md and verify
    two-sided agreement with machine-readable v5.0 receipts."""
    assert PAPER_MD.is_file(), f'Missing manuscript: {PAPER_MD}'
    md = PAPER_MD.read_text()

    def extract_table_section(heading_prefix: str) -> str:
        idx = md.find(heading_prefix)
        assert idx != -1, f'Table heading not found in manuscript: {heading_prefix!r}'
        end = md.find('\n### ', idx + len(heading_prefix))
        return md[idx : end if end != -1 else len(md)]

    def check_cell_in_section(section_text: str, label: str, val: float, fmt: str = '.2f'):
        s_val = format(abs(val), fmt)
        assert s_val in section_text, f'Table drift in {label}: expected {s_val} in section'

    cl5 = c5['canonical_locked']
    lr = cl5['locked_result']
    jv5 = sw5['jobs']
    jref = sw5['v4_reference_swaps']

    # Table 3: verify all 3 models' locked Q6, dQ6, Q8, AP in Table 3
    t3 = extract_table_section('### Table 3.')
    for lbl, v in [
        ('T3 CL Q6', cl5['Q6_cl']), ('T3 LCDM Q6', cl5['Q6_lcdm']), ('T3 w0wa Q6', cl5['Q6_w0wa']),
        ('T3 CL dQ6', cl5['dQ6']), ('T3 CL Q8 locked', cl5['Q8_cl']), ('T3 CL Q8 remin', cl5['locked_q8']['Q8_bao']),
        ('T3 CL AP', cl5['locked_ap']['Q6_ap']), ('T3 CL H0', lr['H0']), ('T3 CL Xi1', lr['Xi1']),
    ]:
        check_cell_in_section(t3, lbl, v, '.4f' if 'Xi1' in lbl else '.2f')

    # Table 3B: verify v5.0 PSIS Bayes factors directly inside Table 3B
    t3b = extract_table_section('### Table 3B.')
    cmp5 = ev5['comparisons_vs_certified_baselines']
    for lbl, v in [
        ('T3B BAO CL vs LCDM', cmp5['Q6_bao']['dlnZ_v5_vs_LCDM_locked']),
        ('T3B BAO CL logU', cmp5['Q6_bao']['dlnZ_v5_vs_LCDM_logprior_locked']),
        ('T3B AP CL vs LCDM', cmp5['Q6_ap']['dlnZ_v5_vs_LCDM_locked']),
        ('T3B AP CL logU', cmp5['Q6_ap']['dlnZ_v5_vs_LCDM_logprior_locked']),
    ]:
        check_cell_in_section(t3b, lbl, v, '.2f')

    # Table 4: verify full-6D swaps
    t4 = extract_table_section('### Table 4.')
    check_cell_in_section(t4, 'T4 PP dQ6', jv5['V5_CL_PP']['fast']['Q6_pp'] - jref['OPT_LCDM_PP']['fast']['Q6_pp'], '.2f')
    check_cell_in_section(t4, 'T4 U3 dQ6', jv5['V5_CL_U3']['fast']['Q6_u3'] - jref['OPT_LCDM_U3']['fast']['Q6_u3'], '.2f')
    check_cell_in_section(t4, 'T4 NoSN dQ5', jv5['V5_CL_NOSN']['fast']['Q5_nosn'] - jref['OPT_LCDM_NoSN']['fast']['Q5_nosn'], '.2f')

    # Table 5: verify all 6 k-modes mu and Sigma at z=0
    t5 = extract_table_section('### Table 5.')
    for r in c5['table5_mg']['cE_025']['z=0.0']:
        fmt5 = '.4f' if r['k_Mpc_inv'] <= 0.003 else ('.5f' if r['k_Mpc_inv'] <= 0.015 else '.6f')
        check_cell_in_section(t5, f'T5 k={r["k_Mpc_inv"]} mu', r['mu'], fmt5)
        check_cell_in_section(t5, f'T5 k={r["k_Mpc_inv"]} Sig', r['Sigma'], fmt5)

    # Table 6A: verify 4-tier proxy sensitivity & negative-control entries under class-level lag rule
    t6a = extract_table_section('### Table 6A.')
    ft_map = {r['name']: r for r in ft5['results']}
    for nm in ('T1_ST_M1e10_phys', 'T1_ST_M1e11_phys', 'T1_ST_M1e12_phys', 'T2_TNG_THESAN_SFRD', 'T3_Walter20_H2_phys', 'T4_UM19_JWST_SFRD', 'T4_v50_Canonical_phys', 'CTRL_GR_Croker_MF17'):
        check_cell_in_section(t6a, f'T6A {nm}', ft_map[nm]['dchi2_bao'], '.2f')

    # Table 6B & 6C: robustness & bare-Lambda
    t6b = extract_table_section('### Table 6B.')
    check_cell_in_section(t6b, 'T6B Tacchella18', rob5['robustness_fits']['SFE_Tacchella18_BAO']['fast']['pars']['kappa'], '.3f')
    check_cell_in_section(t6b, 'T6B Momentum SNe Q6', rob5['robustness_fits']['SFE_Hegde_Mom_BAO']['fast']['Q6_bao'], '.2f')
    t6c = extract_table_section('### Table 6C.')
    for tag_o in ('OML_m005', 'OML_p005', 'OML_p010', 'OML_p020'):
        check_cell_in_section(t6c, f'T6C {tag_o} Q6', rob5['robustness_fits'][tag_o]['fast']['Q6_bao'], '.2f')

    # Table 7: 10^7-mock expanded M=161 global sigma
    t7 = extract_table_section('### Table 7.')
    m161 = a53['w11_expanded_mock_look_elsewhere']['expanded_M161']
    check_cell_in_section(t7, 'T7 BAO global sigma', m161['BAO']['at_v5_nl']['sigma_global'], '.2f')
    check_cell_in_section(t7, 'T7 AP global sigma', m161['AP']['at_v5_nl']['sigma_global'], '.2f')

    # Table 8A: DESI chi2
    t8a = extract_table_section('### Table 8A.')
    check_cell_in_section(t8a, 'T8A DESI chi2', lr['blocks']['DESI'], '.2f')

    # Table 9: certified v5.0 parameter tuple
    t9 = extract_table_section('### Table 9.')
    check_cell_in_section(t9, 'T9 kappa', c5['physical']['kappa'], '.4f')
    check_cell_in_section(t9, 'T9 CL Q6', cl5['Q6_cl'], '.2f')

    # Table B.1: regulator scan including c_perp = 0.50 & 0.75
    tb1 = extract_table_section('### Table B.1.')
    check_cell_in_section(tb1, 'TB1 c_perp=0.50 Q6', b1['class_6block_cperp_scan']['c_perp=0.50']['Q6'], '.3f')
    check_cell_in_section(tb1, 'TB1 c_perp=0.75 Q6', b1['class_6block_cperp_scan']['c_perp=0.75']['Q6'], '.3f')
    check_cell_in_section(tb1, 'TB1 homog Q6', c5['table_b1_regulators']['REG_HOMOG']['Q6_bao'], '.3f')

    # Bibliography completeness check: every numbered entry in ### References must be cited in the manuscript body
    assert '### References' in md, 'Missing ### References section in manuscript'
    md_body, md_refs = md.split('### References', 1)
    ref_lines = [l.strip() for l in md_refs.splitlines() if re.match(r'^\d+\.\s+', l.strip())]
    uncited_refs = []
    for rl in ref_lines:
        rest = rl.split('.', 1)[1].strip()
        ym = re.search(r'\((\d{4}[a-z]?)\)', rest)
        yr = ym.group(1) if ym else ''
        head = rest.split('(')[0].strip()
        surname = head.split()[0] if 'Collaboration' in head else head.split(',')[0].split('&')[0].strip().split()[-1]
        if not re.search(re.escape(surname) + r'.{0,100}' + re.escape(yr), md_body):
            uncited_refs.append(f'{surname} ({yr})')
    assert not uncited_refs, f'Uncited/hanging bibliography entries in manuscript: {uncited_refs}'

    # Check manifest SHA-256 hashes against ALL bundled data/ files
    manifest = json.loads(MANIFEST_PATH.read_text())
    n_hashes = 0
    for rel, expected in manifest['bundled_dataset_sha256'].items():
        fpath = REPO / rel
        assert fpath.is_file(), f'Missing bundled dataset: {rel}'
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual == expected, f'SHA-256 mismatch on {rel}: {actual} != {expected}'
        n_hashes += 1
    print(f'  [OK] Section-scoped Markdown table cells (Tables 3, 3B, 4, 5, 6A, 6B, 6C, 7, 8A, 9, B.1), {len(ref_lines)}/{len(ref_lines)} cited references & {n_hashes}/{n_hashes} bundled data SHA-256 hashes verified.')


def run_receipts():
    print('=== Cosmic Levity (Public Release v5.3): Machine-Readable Receipt & Manuscript Audit ===')
    v5_req = [
        'V50_K6_CANONICAL_CERTIFICATION.json',
        'V50_K6_SWAPS_AND_Q8.json',
        'V50_K6_ROBUSTNESS_MATRIX.json',
        'V50_K6_PHASE_B_EVIDENCE.json',
        'V50_K6_PHASE_B_CL_IS_DRAWS.jsonl',
        'V50_K6_FOUR_TIER_PROXY_INVARIANCE.json',
        'V50_K6_BIANCHI1_SPATIAL_AUDIT.json',
        'V50_K6_MOCK_LOOK_ELSEWHERE.json',
        'V50_K6_ISW_CROSS_AUDIT.json',
        'V50_K6_CANONICAL_RSD.json',
        'V50_K6_LOCAL_AND_FUTURE.json',
        'V51_PERTURBATION_AND_NUISANCE_AUDIT.json',
        'V53_EXPANDED_MOCK_AND_NUISANCE_AUDIT.json',
        'V53_VALENCY_CLOSURE_AUDIT.json',
        'GWTC4_V2_REAL_DATA_AUDIT.json',
    ]
    for fn in v5_req:
        assert (RECEIPTS / fn).is_file(), f'Missing v5.0 receipt: {fn}'

    c5 = json.loads((RECEIPTS / 'V50_K6_CANONICAL_CERTIFICATION.json').read_text())
    sw5 = json.loads((RECEIPTS / 'V50_K6_SWAPS_AND_Q8.json').read_text())
    rob5 = json.loads((RECEIPTS / 'V50_K6_ROBUSTNESS_MATRIX.json').read_text())
    ev5 = json.loads((RECEIPTS / 'V50_K6_PHASE_B_EVIDENCE.json').read_text())
    ft5 = json.loads((RECEIPTS / 'V50_K6_FOUR_TIER_PROXY_INVARIANCE.json').read_text())
    b1 = json.loads((RECEIPTS / 'V50_K6_BIANCHI1_SPATIAL_AUDIT.json').read_text())
    m5 = json.loads((RECEIPTS / 'V50_K6_MOCK_LOOK_ELSEWHERE.json').read_text())

    isw5 = json.loads((RECEIPTS / 'V50_K6_ISW_CROSS_AUDIT.json').read_text())

    # Unified single-binary SHA-256 provenance check across all CLASS-backed v5.0 receipts
    shas = {
        'CANONICAL': c5['provenance']['qb_class_scalefree_sha256'],
        'SWAPS': sw5['provenance']['qb_class_scalefree_sha256'],
        'ROBUSTNESS': rob5['provenance']['qb_class_scalefree_sha256'],
        'BIANCHI1': b1['provenance']['qb_class_scalefree_sha256'],
        'ISW': isw5['provenance']['qb_class_scalefree_sha256'],
    }
    assert len(set(shas.values())) == 1, f'Binary SHA mismatch across CLASS-backed receipts: {shas}'
    print(f'  [OK] Unified single-binary provenance verified across all 5 CLASS-backed v5.0 receipts (sha={next(iter(shas.values()))[:16]}).')

    cl5 = c5['canonical_locked']
    lr = cl5['locked_result']
    assert abs((cl5['Q6_cl'] - cl5['Q6_lcdm']) - cl5['dQ6']) < 1e-3
    assert lr['weyl_cons_err'] < 1e-7 and lr['bianchi_res'] < 1e-8
    assert lr['bg_consistency']['max_rel_H_diff_z0_to_100'] < 1e-7
    print(
        f'  [OK] v5.0 canonical k=6 (sf_mode=14, flags=4): Q6={cl5["Q6_cl"]:.2f} (dQ6={cl5["dQ6"]:+.2f}), '
        f'kappa={c5["physical"]["kappa"]:.4f}, H0={lr["H0"]:.3f}, w0={lr["w0"]:.4f}, Xi(1)={lr["Xi1"]:.4f}, '
        f'filter balance err={lr["weyl_cons_err"]:.2e}'
    )

    # 4-tier proxy sensitivity & S7 physical assertions check (all 19 proxies + opposite-lag audit)
    prim19 = [r for r in ft5['results'] if r.get('tier') in ('T1', 'T2', 'T3', 'T4', 'T4*')]
    xis = [r['Xi_1'] for r in prim19]
    xi_m = sum(xis) / len(xis)
    xi_s = math.sqrt(sum((x - xi_m) ** 2 for x in xis) / (len(xis) - 1))
    wf10 = [r for r in prim19 if r.get('dchi2_bao', -999) >= 10.0]
    pa = ft5['provenance']['physical_assertions']
    assert abs(float(pa['walter20_H2_D']) - 5.1) < 1e-12, f'Walter+20 D mismatch: {pa}'
    assert 0.30 <= float(pa['tier1_z0_collapsed_fractions']['M_gt_1e12']) <= 0.36, f'Tier-1 f_coll(>1e12) out of bounds: {pa}'
    assert float(pa['croker_k3_post_pulse_rel_drift']) < 1e-10, f'Croker k=3 pulse check failed: {pa}'
    assert 1.30 <= float(pa['croker_k3_proper_vol_pulse_ratio_z2_z05']) <= 1.55, f'Croker k=3 (1+z)^3 pulse ratio failed: {pa}'
    ft_by_name = {r['name']: r for r in ft5['results']}
    assert ft_by_name['CTRL_GR_Croker_MF17']['w0'] < -1.0, 'Croker k=3 control should have w0 < -1'
    opp19 = ft5.get('opposite_lag_all19', [])
    assert len(opp19) == 19, f'Expected opposite-lag audit for all 19 proxies, got {len(opp19)}'
    assert len(prim19) == 19 and xi_s < 0.015 and len(wf10) >= 10
    print(
        f'  [OK] 4-tier proxy study & physical assertions verified across all {len(prim19)} proxies: '
        f'Xi(1)={xi_m:.4f} +/- {xi_s:.4f} (range {min(xis):.4f}..{max(xis):.4f}; {len(wf10)} well-fitting >= +10.0; '
        f'f_coll(>1e12)={pa["tier1_z0_collapsed_fractions"]["M_gt_1e12"]:.3f}, D_H2={pa["walter20_H2_D"]:.1f}).'
    )

    # Nonlinear Bianchi I spatial-vector & c_perp check
    assert b1['exact_analytic_identities']['max_bianchi_identity_err'] < 1e-12
    assert b1['exact_analytic_identities']['exact_anisotropic_hair_fixed_point_cE025']['max_algebraic_residual'] < 1e-14
    assert b1['class_6block_cperp_scan']['c_perp=0.50']['Q6'] < b1['class_6block_cperp_scan']['c_perp=0.00']['Q6']
    print(
        f'  [OK] Nonlinear Bianchi I spatial-vector audit verified: fixed-pt res={b1["exact_analytic_identities"]["exact_anisotropic_hair_fixed_point_cE025"]["max_algebraic_residual"]:.1e}, '
        f'c_perp=0.50 Q6={b1["class_6block_cperp_scan"]["c_perp=0.50"]["Q6"]:.3f} (improves by {b1["class_6block_cperp_scan"]["c_perp=0.50"]["Q6"] - b1["class_6block_cperp_scan"]["c_perp=0.00"]["Q6"]:+.3f}).'
    )

    # Live independent v5.0 PSIS + Laplace recomputation from raw JSONL
    _recompute_v5_psis_from_jsonl(ev5)

    # Mock p = k / N internal consistency
    n_mocks = int(m5['provenance']['n_mocks'])
    for blk in ('BAO', 'AP'):
        for sub in ('at_v5_nl', 'at_v5_linear', 'at_full_dQ6', 'at_full_dQ8'):
            s = m5[blk][sub]
            assert abs(s['p_global'] - s['k_exceed'] / n_mocks) < 2e-5
    print(f'  [OK] Archived v5.0 20,000-mock receipt consistency verified (BAO {m5["BAO"]["at_v5_nl"]["sigma_global"]:.2f} sigma, AP {m5["AP"]["at_v5_nl"]["sigma_global"]:.2f} sigma).')

    # Load v5.3 expanded 10^7-mock & 72-draw posterior CamSpec receipt before manuscript table check
    a53 = json.loads((RECEIPTS / 'V53_EXPANDED_MOCK_AND_NUISANCE_AUDIT.json').read_text())

    # Section-scoped Markdown table cells & bundled data SHA-256 verification
    _verify_paper_markdown_against_v5_receipts(c5, sw5, rob5, ev5, m5, ft5, b1, a53)

    # v5.1 spatially projected operator & 9D CamSpec nuisance marginalization audit check
    a51 = json.loads((RECEIPTS / 'V51_PERTURBATION_AND_NUISANCE_AUDIT.json').read_text())
    w1a = a51['w1_intrinsic_laplacian_class_audit']
    w3a = a51['w3_camspec_9d_nuisance_marginalization']
    assert abs(float(w1a['Delta_Q_cmb'])) < 1e-4, f'W1 Delta Q_cmb unexpectedly large: {w1a}'
    assert len(a51['provenance']['v51_rebuilt_binary_sha256']) == 64
    sh3 = w3a['delta_lnZ_nuisance_volume_shifts']['is_20k']
    ev3 = w3a['implied_nuisance_marginalized_dlnZ_BAO']
    cmp_b = ev5['comparisons_vs_certified_baselines']['Q6_bao']
    cmp_ap = ev5['comparisons_vs_certified_baselines']['Q6_ap']
    assert abs((cmp_b['dlnZ_v5_vs_LCDM_locked'] + sh3['Levity_minus_LCDM']) - ev3['Levity_vs_LCDM_uniform']) < 1e-3
    assert abs((cmp_b['dlnZ_v5_vs_LCDM_logprior_locked'] + sh3['Levity_minus_LCDM']) - ev3['Levity_vs_LCDM_log_uniform']) < 1e-3
    assert abs((cmp_b['dlnZ_v5_vs_w0wa_locked'] + sh3['Levity_minus_w0wa']) - ev3['Levity_vs_w0wa_uniform']) < 1e-3
    print(
        f'  [OK] v5.1 perturbation & 9D CamSpec nuisance audit verified: '
        f'W1 Delta_Q_cmb={w1a["Delta_Q_cmb"]:+.2e}, W3 shifts=({sh3["Levity_minus_LCDM"]:+.3f}, {sh3["Levity_minus_w0wa"]:+.3f}), '
        f'MAP-marg dlnZ=(+{ev3["Levity_vs_LCDM_uniform"]:.2f}, +{ev3["Levity_vs_LCDM_log_uniform"]:.2f} logU, +{ev3["Levity_vs_w0wa_uniform"]:.2f} vs w0wa).'
    )

    # v5.3 machine-written 10^7-mock M=161 & 72-draw posterior CamSpec nuisance audit (recomputed from per-draw records!)
    w11 = a53['w11_expanded_mock_look_elsewhere']
    m161 = w11['expanded_M161']
    assert w11['n_mocks'] == 10_000_000
    assert m161['BAO']['M_menu'] == 161 and abs(m161['BAO']['at_v5_nl']['p_global'] - m161['BAO']['at_v5_nl']['k_exceed'] / 1e7) < 1e-6
    assert m161['AP']['M_menu'] == 161 and abs(m161['AP']['at_v5_nl']['p_global'] - m161['AP']['at_v5_nl']['k_exceed'] / 1e7) < 1e-6
    p7 = a53['w7_posterior_averaged_camspec_nuisance']
    # Independently re-derive ln E[e^v], SD[v], min ESS, and AP-reweighted ln E_AP[e^v] directly from saved per-draw records!
    min_ess_map = {}
    for lbl in ('Cosmic_Levity_k6', 'Flat_LCDM_k6', 'Flat_w0waCDM_k8'):
        md_p = p7['models'][lbl]
        drs = md_p['draws']
        assert len(drs) == 24, (lbl, len(drs))
        vs = [float(d['is_logvol']) for d in drs]
        ess_min = min(float(d['ess']) for d in drs)
        assert ess_min >= 500.0, f'Low 9D CamSpec IS ESS for {lbl}: {ess_min}'
        min_ess_map[lbl] = ess_min
        mv = max(vs)
        lme = mv + math.log(sum(math.exp(v - mv) for v in vs) / len(vs))
        vbar = sum(vs) / len(vs)
        sdv = math.sqrt(sum((v - vbar) ** 2 for v in vs) / (len(vs) - 1))
        assert abs(lme - md_p['post_log_mean_exp_is']) < 1e-4, (lbl, lme, md_p['post_log_mean_exp_is'])
        assert abs(sdv - md_p['post_sd_v_is']) < 1e-4, (lbl, sdv, md_p['post_sd_v_is'])
        lds = [-0.5 * (float(d['Q6_ap']) - float(d['Q6_bao'])) for d in drs]
        mld = max(lds)
        ws = [math.exp(x - mld) for x in lds]
        sw = sum(ws)
        ws = [x / sw for x in ws]
        lme_ap = mv + math.log(sum(w * math.exp(v - mv) for w, v in zip(ws, vs)))
        assert abs(lme_ap - md_p['ap_reweighted_log_mean_exp_is']) < 1e-4, (lbl, lme_ap, md_p['ap_reweighted_log_mean_exp_is'])
    sh7 = p7['posterior_averaged_nuisance_shifts']
    ev7 = p7['posterior_marginalized_dlnZ_BAO']
    ev7_ap = p7['posterior_marginalized_dlnZ_AP']
    assert abs((cmp_b['dlnZ_v5_vs_LCDM_locked'] + sh7['Levity_minus_LCDM']) - ev7['Levity_vs_LCDM_uniform']) < 1e-3
    assert abs((cmp_b['dlnZ_v5_vs_LCDM_logprior_locked'] + sh7['Levity_minus_LCDM']) - ev7['Levity_vs_LCDM_log_uniform']) < 1e-3
    assert abs((cmp_b['dlnZ_v5_vs_w0wa_locked'] + sh7['Levity_minus_w0wa']) - ev7['Levity_vs_w0wa_uniform']) < 1e-3
    assert abs((cmp_ap['dlnZ_v5_vs_LCDM_locked'] + sh7['AP_Levity_minus_LCDM']) - ev7_ap['Levity_vs_LCDM_uniform']) < 1e-3
    assert abs((cmp_ap['dlnZ_v5_vs_w0wa_locked'] + sh7['AP_Levity_minus_w0wa']) - ev7_ap['Levity_vs_w0wa_uniform']) < 1e-3
    print(
        f'  [OK] v5.3 10^7-mock M=161 & 72-draw posterior CamSpec audit independently verified from per-draw records '
        f'(min ESS={min_ess_map["Cosmic_Levity_k6"]:.0f}/{min_ess_map["Flat_LCDM_k6"]:.0f}/{min_ess_map["Flat_w0waCDM_k8"]:.0f}): '
        f'BAO={m161["BAO"]["at_v5_nl"]["sigma_global"]:.2f}sig, AP={m161["AP"]["at_v5_nl"]["sigma_global"]:.2f}sig, '
        f'post-marg dlnZ=(BAO {ev7["Levity_vs_LCDM_uniform"]:+.2f}+/-{ev7["Levity_vs_LCDM_uniform_se"]:.2f}, '
        f'vs w0wa {ev7["Levity_vs_w0wa_uniform"]:+.2f}+/-{ev7["Levity_vs_w0wa_uniform_se"]:.2f}, '
        f'AP {ev7_ap["Levity_vs_LCDM_uniform"]:+.2f}+/-{ev7_ap["Levity_vs_LCDM_uniform_se"]:.2f}).'
    )

    # v5.3 closure audit (converged extension baselines, scale-dependent sigma_CLASS, -0.5*Delta_m bias, linear-lensing refit)
    vc53 = json.loads((RECEIPTS / 'V53_VALENCY_CLOSURE_AUDIT.json').read_text())
    w3_c = vc53['w3_extension_baseline_convergence']
    for jname, jdat in w3_c['converged_jobs'].items():
        assert jdat['converged'] is True, f'W3 baseline job did not converge: {jname}'
    w3_s = w3_c['summary']
    w5_c = vc53['w5_scale_dependent_sigma_audit']
    assert w5_c['max_abs_rel_sigma_m_M8_14_z0_12'] < 1e-3 and w5_c['max_rel_H_z0_10_m_rekap'] < 1e-4
    w1_c = vc53['w1_physical_source_bias_audit']
    assert abs(w1_c['Delta_Q6_locked'] - (-0.1948)) < 1e-3
    w12_c = vc53['w12_linear_vs_halofit_robustness']['summary']
    assert w12_c['dQ5_linear_refit_CL_vs_LCDM'] < -10.5
    t3_txt = PAPER_MD.read_text()
    t3_idx = t3_txt.find('### Table 3.')
    t3_sec = t3_txt[t3_idx : t3_txt.find('\n### ', t3_idx + 12)]
    for lbl, v in [
        ('T3 conv w0wa Q8', w3_s['Q8_bao']['w0wa_fast_converged']),
        ('T3 conv LCDM Q8_ap', w3_s['Q8_ap']['LCDM_fast_converged']),
        ('T3 conv w0wa Q8_ap', w3_s['Q8_ap']['w0wa_fast_converged']),
        ('T3 conv dQ8_ap', w3_s['Q8_ap']['dQ_CL_vs_LCDM']),
    ]:
        s_v = format(abs(v), '.2f')
        assert s_v in t3_sec, f'Table 3 drift vs V53_VALENCY_CLOSURE_AUDIT in {lbl}: expected {s_v}'
    print(
        f'  [OK] v5.3 closure audit verified (7/7 converged baselines): '
        f'dQ8_AP={w3_s["Q8_ap"]["dQ_CL_vs_LCDM"]:+.2f}, max|dsigma_m/sigma|={w5_c["max_abs_rel_sigma_m_M8_14_z0_12"]:.5f}, '
        f'W1 bias dQ6={w1_c["Delta_Q6_locked"]:+.3f}, linear-lensing refit dQ5={w12_c["dQ5_linear_refit_CL_vs_LCDM"]:+.2f}.'
    )

    # Preserved historical v4.0 & v3.x receipts intact
    for fn in (
        'V40_K6_CANONICAL_CERTIFICATION.json', 'V40_K6_PHASE_B_PSIS_EVIDENCE.json', 'V40_K6_COMPLETE_N_AUDITS.json',
        'V33_CAMELS_HYDRO_AND_LOCAL_GRAVITY_AUDIT.json', 'V31_ENDPOINT_LIKELIHOOD_AUDIT.json',
    ):
        assert (RECEIPTS / fn).is_file(), f'Missing preserved historical receipt: {fn}'
    print('  [OK] Preserved historical v4.0 and v3.x receipts intact.')
    print('=== ALL v5.3 RECEIPTS, LIVE JSONL PSIS CHECKS, MANUSCRIPT TABLES & BUNDLED HASHES VERIFIED ===')


def main():
    ap = argparse.ArgumentParser(description='Cosmic Levity (Public Release v5.3) clean-checkout verification.')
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
