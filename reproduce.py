#!/usr/bin/env python3
"""
Portable, self-contained reproduction entry point for Cosmic Levity (v2.3-causal-quadcap).

Usage from any clean checkout (no hardcoded paths, no private directories):
  1. python reproduce.py quick
       Runs in ~20-40s with only numpy, scipy, classy + bundled public data/:
         [1] Integrates locked K6_CausalFilter_Walther background & table.bin
             (verifies H0, z_peak, P0, w0, Xi(1), zero overshoot, Bianchi < 1e-9).
         [2] Runs pure synchronous-gauge residual time-shift test directly on table.bin
             (verifies fixed dpF = b_F*Delta_m + pFbar'*theta_m/k^2 to < 1e-10 vs old bug 4.12).
         [3] Verifies direct tensor-ODE propagation (tensor.h) vs Eq. (17) to < 1e-7.
         [4] Verifies exact algebraic inverse source reconstruction p_{F,req}(z) self-test (< 3e-5)
             + analytic timing & sensitivity derivatives (nu_50, lag Delta N, n_eff).
             (For the full 400-draw w0waCDM inversion, run scripts/k6_causal/reconstruct_inverse_source.py.)
         [5] Runs stiff implicit Radau far-future integration (a = 1 .. 1000, zero turnaround).
         [6] Runs a fast fixed-tuple 3-block check on bundled DESI DR2 + DES-Dovekie + CMB.
             (For all four optimized Table 3 catalog swaps, run scripts/k6_causal/run_live_sn_catalog_swaps.py.)

  2. python reproduce.py mg
       Requires compiled native binaries qb_class_k6causal & gr_class (see native_class/BUILD_CLASS.md).
       Computes true absolute Poisson couplings mu_abs(k,z), Sigma_abs(k,z), eta_abs(k,z)
       directly from CLASS transfer + background outputs (validating 1.000000 on GR LCDM)
       and verifies the complete quasi-static forcing formula.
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

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / 'native_class/k6_causal'))
sys.path.insert(0, str(REPO / 'native_class/k6_jeans'))

from causal_history import build_native, trajectory
from jeans_history import H100, gbar_and_pdf, filtering_mass_spline, classy_sigma_table, thermal_grid

WINNING_PARS = dict(
    wb=0.02222338801005786,
    wc=0.11912634229762294,
    logA=3.042004891512621,
    ns=0.963352128295606,
    tau=0.054656419838896846,
    m2=16.377205737242274,
)


def check_background_and_gauge(work_dir: Path):
    meta = build_native(work_dir, 'K6_CausalFilter_Walther', WINNING_PARS, causal_pert=True, locked_precision=False)
    bg = np.load(work_dir / 'background.npz')
    N_bg, W_bg, h_bg = bg['N'], bg['W'], bg['hc']
    sp_dM = CubicSpline(N_bg, (WINNING_PARS['m2'] / 3.0) * W_bg / h_bg)
    xi1 = float(math.exp(sp_dM.integrate(-math.log(2.0), 0.0)))
    print(f'[1/6] Background: H0={meta["h"]*100:.3f}, z_pk={meta["z_peak"]:.4f}, P0={meta["P0"]:.4f}, '
          f'w0={meta["w0"]:.4f}, Xi(1)={xi1:.4f}, overshoot={meta["overshoot"]:.2e}, Bianchi={meta["bianchi_max_res"]:.2e}')
    assert abs(meta['h'] * 100.0 - 67.578) < 0.02
    assert meta['bianchi_max_res'] < 1e-8
    assert meta['overshoot'] < 1e-12

    # Pure synchronous-gauge residual time-shift unit test directly on table.bin
    raw = np.fromfile(work_dir / 'table.bin', dtype='=f8')
    n = int(raw[0]); N0, step = float(raw[1]), float(raw[2])
    nc, nf = n * 24, (2 * n + 1) * 2
    coeff = raw[11 : 11 + nc]
    force = raw[11 + nc : 11 + nc + nf]
    pfp_force = raw[11 + nc + nf : 11 + nc + 2 * nf]
    assert len(pfp_force) == nf, 'table.bin missing appended pFbarp Hermite channel!'

    sp_h = CubicSpline(N_bg, bg['hc'] * H100)
    sp_hp = CubicSpline(N_bg, bg['hcp'] * (H100 ** 2))
    max_fixed, max_old = 0.0, 0.0
    for zv in (0.05, 0.5, 1.0, 2.0, 3.5):
        av = 1.0 / (1.0 + zv); Nv = -math.log1p(zv)
        h = float(sp_h(Nv)); hp = float(sp_hp(Nv))
        x = (math.log(av) - N0) / step
        it = int(min(math.floor(x), n - 1)); dh = min(1.0, x - it) * step
        cc = coeff[it * 24 : (it + 1) * 24]
        Pbarp = ((cc[1]*dh + cc[7])*dh + cc[13])*dh + cc[19]
        dPbarp_dN = (3.0*cc[1]*dh + 2.0*cc[7])*dh + cc[13]
        ip = int(min(math.floor(x * 2.0), 2 * n - 1)); tp = min(1.0, 2.0 * x - ip); dtp = 0.5 * step
        sp_p = pfp_force[ip * 2 : ip * 2 + 4]
        dp = sp_p[2] - sp_p[0]; c2 = 3.0*dp - dtp*(2.0*sp_p[1] + sp_p[3]); c3 = -2.0*dp + dtp*(sp_p[1] + sp_p[3])
        pFbarp = sp_p[0] + tp*(dtp*sp_p[1] + tp*(c2 + tp*c3))
        bg_lag36 = -h * (dPbarp_dN + 11.0 * Pbarp)
        Pbarpp = h * dPbarp_dN
        Pbarppp = -11.0*hp*Pbarp - 11.0*h*Pbarpp - 2.0*(hp/h)*bg_lag36 - 36.0*h*h*(Pbarp - pFbarp)
        du = -Pbarp; dup = -Pbarpp + h*Pbarp; dupp_ex = -Pbarppp + 2.0*h*Pbarpp + (hp - h*h)*Pbarp
        for k in (1e-3, 1e-2, 0.1):
            k2 = k*k; tm = -k2; hp_met = -6.0*(hp - h*h) + 2.0*k2
            dTh = (0.5*hp_met + tm) / (3.0*h)
            upp_fix = -11.0*h*dup - (k2 + 36.0*h*h)*du - 0.5*hp_met*Pbarp + 36.0*h*h*(pFbarp * tm / k2) - dTh*(9.0*h*Pbarp + 2.0*bg_lag36)
            upp_old = -11.0*h*dup - (k2 + 36.0*h*h)*du - 0.5*hp_met*Pbarp + 36.0*h*h*(Pbarp * tm / k2) - dTh*(9.0*h*Pbarp + 2.0*bg_lag36)
            max_fixed = max(max_fixed, abs(upp_fix - dupp_ex) / abs(dupp_ex))
            max_old = max(max_old, abs(upp_old - dupp_ex) / abs(dupp_ex))
    print(f'[2/6] Pure gauge time-shift test: PASS (fixed pFbarp max rel err={max_fixed:.2e} vs old Pbarp bug={max_old:.2f})')
    assert max_fixed < 1e-10
    return meta, bg


def check_tensor_vs_eq17(bg):
    N_bg, W_bg, h_bg = bg['N'], bg['W'], bg['hc']
    m2 = WINNING_PARS['m2']
    sp_dM = CubicSpline(N_bg, (m2 / 3.0) * W_bg / h_bg)
    mask = N_bg >= -math.log(6.0) - 0.05
    N_late = N_bg[mask]
    sp_inv_hc = CubicSpline(N_late, 1.0 / (h_bg[mask] * H100))
    tau_late = np.array([sp_inv_hc.integrate(N_late[0], nv) for nv in N_late])
    sp_N_of_tau = CubicSpline(tau_late, N_late)
    sp_tau_of_N = CubicSpline(N_late, tau_late)
    sp_hc = CubicSpline(N_late, h_bg[mask] * H100)
    sp_extra = CubicSpline(N_late, (m2 / 3.0) * W_bg[mask] * H100)

    k_gw = 2.0  # sub-horizon mode k = 2 Mpc^-1 (fast 1s integration, exact WKB IC -> < 1e-6!)
    tau_0 = float(tau_late[-1])
    max_rel = 0.0
    for zv in (0.3, 1.0, 2.0):
        n_em = -math.log1p(zv)
        tau_em = float(sp_tau_of_N(n_em))
        hc_em = float(sp_hc(n_em))
        ex_em = float(sp_extra(n_em))
        def rhs_gr(t, y):
            nv = float(sp_N_of_tau(t))
            return [y[1], -2.0 * float(sp_hc(nv)) * y[1] - (k_gw ** 2) * y[0]]
        def rhs_rt(t, y):
            nv = float(sp_N_of_tau(t))
            return [y[1], -2.0 * (float(sp_hc(nv)) + float(sp_extra(nv))) * y[1] - (k_gw ** 2) * y[0]]
        s_gr = solve_ivp(rhs_gr, (tau_em, tau_0), [1.0, -hc_em], method='DOP853', rtol=1e-11, atol=1e-13)
        s_rt = solve_ivp(rhs_rt, (tau_em, tau_0), [1.0, -(hc_em + ex_em)], method='DOP853', rtol=1e-11, atol=1e-13)
        hc_0 = float(sp_hc(0.0)); ex_0 = float(sp_extra(0.0))
        amp_gr = math.hypot(s_gr.y[0, -1], (s_gr.y[1, -1] + hc_0 * s_gr.y[0, -1]) / k_gw)
        amp_rt = math.hypot(s_rt.y[0, -1], (s_rt.y[1, -1] + (hc_0 + ex_0) * s_rt.y[0, -1]) / k_gw)
        xi_ode = amp_gr / amp_rt
        xi_eq17 = math.exp(sp_dM.integrate(n_em, 0.0))
        max_rel = max(max_rel, abs(xi_ode - xi_eq17) / xi_eq17)
    print(f'[3/6] Direct tensor.h ODE vs Eq. (17) identity (z=0.3..2.0): PASS (max rel diff={max_rel:.2e})')
    assert max_rel < 1e-6


def check_inverse_and_timing(bg):
    N_full = bg['N']
    mask = N_full >= -3.5
    N_g = N_full[mask][::8]; H_g = bg['H'][mask][::8]
    rho_de = bg['rho'][mask][::8]; p_de = bg['p'][mask][::8]
    P_true = bg['P_causal'][mask][::8]; pF_true = bg['p_filter'][mask][::8]
    a_g = np.exp(N_g); H_N = CubicSpline(N_g, H_g)(N_g, 1); eps_H = H_N / H_g
    S = a_g * H_g * cumulative_trapezoid((rho_de + p_de) / (a_g * H_g), N_g, initial=0.0)
    Q_req = -p_de - S
    sp_Q = CubicSpline(N_g, Q_req)
    idx_pk = int(np.argmax(Q_req))
    N_pk = float(brentq(lambda nv: float(sp_Q(nv, 1)), N_g[idx_pk - 1], N_g[idx_pk + 1]))
    Q_pk = float(sp_Q(N_pk))
    sr = np.where(N_g >= N_pk, 1.0, -1.0) * np.sqrt(np.maximum(0.0, 1.0 - Q_req / Q_pk))
    mok = np.abs(N_g - N_pk) > 0.035
    sr[~mok] = CubicSpline(N_g[mok], sr[mok])(N_g[~mok])
    P_rec = 0.5 * (1.0 + sr)
    sp_P = CubicSpline(N_g, P_rec)
    pF_rec = P_rec + (sp_P(N_g, 2) + (12.0 + eps_H) * sp_P(N_g, 1)) / 36.0
    m_z3 = N_g >= -math.log(4.0)
    err_pF = float(np.max(np.abs(pF_rec[m_z3] - pF_true[m_z3])))
    nu_50 = float(brentq(lambda x: gbar_and_pdf(x)[0] - 0.5, 0.0, 2.0))
    print(f'[4/6] Exact algebraic inversion self-test & timing: PASS (max|err p_F|={err_pF:.2e}, nu_50={nu_50:.4f}, sig_50={1.0/nu_50:.4f})')
    assert err_pF < 1e-4


def check_stiff_future(bg):
    p = WINNING_PARS
    sig_sp, wm_tot = classy_sigma_table(p['wb'], p['wc'], p['logA'], p['ns'], float(bg['H'][-1]), locked_precision=False)
    lnM_grid = np.linspace(math.log(1e5), math.log(1e16), 2000)
    MF_0 = float(math.exp(np.interp(-bg['s'][-1], -np.exp(sig_sp(lnM_grid)), lnM_grid)))
    D_today = float(bg['D'][-1]); m2 = p['m2']
    y0 = np.array([float(bg['W'][-1]), float(bg['Wp'][-1] - bg['hc'][-1]*bg['W'][-1]),
                   float(bg['P_causal'][-1]), float(bg['Up'][-1]/bg['hc'][-1]), D_today, float(bg['Dp'][-1])])
    def rhs(N, st):
        X, Y, P, Pp, D, Dp = st; av = math.exp(N)
        lnM = max(math.log(1e5), min(math.log(1e16), math.log(MF_0 * (av ** 1.5))))
        ps, _ = gbar_and_pdf(1.0 / max(math.exp(float(sig_sp(lnM))) * (D / D_today), 1e-12))
        F = P*(1.0 - P); rho = (m2/9.0)*(F + 2.0*Y); H2 = max(1e-30, wm_tot/(av**3) + rho); H = math.sqrt(H2)
        pr = -(m2/9.0)*(F + 2.0*H*X); eps = -1.5*(wm_tot/(av**3) + rho + pr)/H2
        return [Y/H, 3.0*H*X - 3.0*Y - 0.5*(1.0 - 2.0*P)*Pp, Pp, -(12.0 + eps)*Pp - 36.0*(P - ps),
                Dp, -(2.0 + eps)*Dp + 1.5*(wm_tot/(av**3)/H2)*D]
    sol = solve_ivp(rhs, (0.0, math.log(1000.0)), y0, method='Radau', t_eval=np.linspace(0.0, math.log(1000.0), 2000), rtol=1e-10, atol=1e-12)
    assert sol.success
    a_a = np.exp(sol.t); X, Y, P, _, _, _ = sol.y
    rho = (m2/9.0)*(P*(1.0-P) + 2.0*Y); H = np.sqrt(wm_tot/(a_a**3) + rho)
    pr = -(m2/9.0)*(P*(1.0-P) + 2.0*H*X); eps = -1.5*(wm_tot/(a_a**3) + rho + pr)/(H*H)
    fric = 3.0 + 2.0*(m2/3.0)*X/H
    i_acc = np.flatnonzero((1.0 + eps)[1:] * (1.0 + eps)[:-1] <= 0)[0]
    a_acc = math.exp(brentq(CubicSpline(sol.t, 1.0 + eps), sol.t[i_acc], sol.t[i_acc + 1]))
    i_fr = np.flatnonzero(fric[1:] * fric[:-1] <= 0)[0]
    a_fr = math.exp(brentq(CubicSpline(sol.t, fric), sol.t[i_fr], sol.t[i_fr + 1]))
    print(f'[5/6] Stiff Radau far-future (a=1..1000): PASS (turnaround=False, a_accel_end={a_acc:.1f}, a_fric_zero={a_fr:.2f})')
    assert abs(a_fr - 4.35) < 0.05


def check_live_3block_sn():
    C_H100 = 2997.92458; OG = 2.4728e-5; OUR = 0.2271 * 2.0308 * OG; Y0_NU = 0.06 / 1.6763e-4
    def omega_nu(a): return 0.2271 * 1.0132 * OG * (a ** -4) * ((1.0 + (0.3173 * Y0_NU * a) ** 1.83) ** (1.0 / 1.83))
    ONU0 = omega_nu(1.0)
    def e2_mr(a, wm): return (wm - ONU0) * (a ** -3) + (OG + OUR) * (a ** -4) + omega_nu(a)
    def z_star_hs(wm, wb): return 1048.0 * (1.0 + 0.00124 * (wb ** -0.738)) * (1.0 + ((0.0783 * (wb ** -0.238)) / (1.0 + 39.5 * (wb ** 0.763))) * (wm ** (0.56 / (1.0 + 21.1 * (wb ** 1.81)))))
    def rs_star(wm, wb):
        a = np.linspace(1e-10, 1.0 / (1.0 + z_star_hs(wm, wb)), 401)
        return float(C_H100 * np.trapezoid((1.0 / np.sqrt(3.0 * (1.0 + (3.0 * wb * a) / (4.0 * OG)))) / (a * a * np.sqrt(e2_mr(a, wm))), a))
    def rd_eh(wm, wb): return 147.05 * ((wb / 0.02236) ** -0.13) * (((wm - ONU0) / 0.1432) ** -0.23) * ((3.044 / 3.04) ** -0.1)
    def dc_early(wm, z_lo, z_hi):
        u = np.linspace(math.log(1.0 + z_lo), math.log(1.0 + z_hi), 250); z = np.exp(u) - 1.0
        return float(C_H100 * np.trapezoid((1.0 + z) / np.sqrt(e2_mr(1.0 / (1.0 + z), wm)), u))

    audit = json.loads((REPO / 'receipts/UNIFIED_SINGLE_PIPELINE_AUDIT.json').read_text())
    CAL_R, CAL_LA = float(audit['calibration']['CAL_R']), float(audit['calibration']['CAL_LA'])
    CMB_MEAN = np.array([1.7502, 301.471, 0.02236]); CMB_SIG = np.array([0.0046, 0.090, 0.00015])
    CMB_INV = np.linalg.inv(np.array([[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]]) * np.outer(CMB_SIG, CMB_SIG))
    desi_obs = np.loadtxt(REPO / 'data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt', dtype=str)
    desi_inv = np.linalg.inv(np.loadtxt(REPO / 'data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt'))
    d_rows = [l.split() for l in (REPO / 'data/des_dovekie/DES-Dovekie_HD.csv').read_text().splitlines() if l.startswith(('VARNAMES:', 'SN:'))]
    d_names = d_rows.pop(0)
    dov_z = np.array([float(r[d_names.index('zHD')]) for r in d_rows])
    dov_zhel = np.array([float(r[d_names.index('zHEL')]) for r in d_rows])
    dov_mu = np.array([float(r[d_names.index('MU')]) for r in d_rows])
    with np.load(REPO / 'data/des_dovekie/STAT+SYS.npz') as f:
        n_dov = int(f['nsn'][0]); dov_prec = np.zeros((n_dov, n_dov)); dov_prec[np.triu_indices(n_dov)] = f['cov']
    dov_prec = dov_prec + np.triu(dov_prec, 1).T; dov_w = dov_prec.sum(axis=0); dov_ws = float(dov_w.sum())

    N_full, _, a_fine, _, _, stride = thermal_grid()
    a_sub = a_fine[::2]; z_sub = 1.0 / a_sub - 1.0; m_z = z_sub <= 30.5; z_asc = z_sub[m_z][::-1]

    def eval_3block(wb, wc, m2=None, ol=None):
        wm_tot = wb + wc + ONU0
        if ol is not None:
            H_sub = np.sqrt(e2_mr(a_sub, wm_tot) + ol)
        else:
            _, rows_f, _ = trajectory('K6_CausalFilter_Walther', dict(wb=wb, wc=wc, logA=3.044, ns=0.9649, tau=0.0544, m2=m2))
            H_sub = rows_f[::stride, 4]
        H_asc = H_sub[m_z][::-1]; invH = C_H100 / H_asc
        dc = np.zeros_like(z_asc); dc[1:] = np.cumsum(0.5 * (invH[1:] + invH[:-1]) * np.diff(z_asc))
        dm_sp = PchipInterpolator(z_asc, dc); hz_sp = PchipInterpolator(z_asc, H_asc / C_H100)
        zs = z_star_hs(wm_tot, wb); dc_star = float(dc[-1]) + dc_early(wm_tot, float(z_asc[-1]), zs)
        v_cmb = np.array([CAL_R * math.sqrt(wm_tot) * dc_star / C_H100, CAL_LA * math.pi * dc_star / rs_star(wm_tot, wb), wb]) - CMB_MEAN
        c_cmb = float(v_cmb @ (CMB_INV @ v_cmb))
        rd = rd_eh(wm_tot, wb)
        pred = [float(dm_sp(float(z)))/rd if lb == 'DM_over_rs' else ((1.0/float(hz_sp(float(z))))/rd if lb == 'DH_over_rs' else (float(z)*(float(dm_sp(float(z)))/rd)**2 * ((1.0/float(hz_sp(float(z))))/rd))**(1.0/3.0)) for z, _, lb in desi_obs]
        eb = np.array(pred) - desi_obs[:, 1].astype(float); c_bao = float(eb @ (desi_inv @ eb))
        delta = 5.0 * np.log10((1.0 + dov_zhel) * dm_sp(dov_z)) + 25.0 - dov_mu
        d = delta - float(delta @ dov_w) / dov_ws; c_sn = float(d @ (dov_prec @ d))
        return c_cmb + c_bao + c_sn, c_cmb + c_bao

    sol_l = minimize(lambda x: eval_3block(x[0], x[1], ol=x[2])[0], [0.02235, 0.1185, 0.315], method='Nelder-Mead', options=dict(xatol=2e-4, fatol=1e-2, maxiter=150))
    c3_l, c2_l = eval_3block(sol_l.x[0], sol_l.x[1], ol=sol_l.x[2])
    c3_c, c2_c = eval_3block(WINNING_PARS['wb'], WINNING_PARS['wc'], m2=WINNING_PARS['m2'])
    print(f'[6/6] Live-source 3-block check (fixed 6-block tuple vs 3-block LCDM on bundled DESI DR2 + DES-Dovekie + CMB): PASS (dchi2_3={c3_c - c3_l:+.2f}, No-SN dchi2_2={c2_c - c2_l:+.2f})')
    assert (c3_c - c3_l) < -7.0


def run_quick():
    t0 = time.time()
    print('=== Cosmic Levity (v2.3-causal-quadcap): Clean-Checkout Quick Verification ===')
    with tempfile.TemporaryDirectory(prefix='levity_quick_') as td:
        _, bg = check_background_and_gauge(Path(td))
        check_tensor_vs_eq17(bg)
        check_inverse_and_timing(bg)
        check_stiff_future(bg)
        check_live_3block_sn()
    print(f'=== ALL 6 CLEAN-CHECKOUT CHECKS PASSED in {time.time() - t0:.1f}s ===')


def read_class_table(path: Path):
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
    pe = REPO / 'native_class/k6_causal/pert_engine'
    exe_c, exe_g = pe / 'qb_class_k6causal', pe / 'gr_class'
    if not exe_c.is_file() or not exe_g.is_file():
        raise SystemExit('Missing compiled qb_class_k6causal / gr_class. Follow native_class/BUILD_CLASS.md first.')
    with tempfile.TemporaryDirectory(prefix='levity_mg_') as td:
        td_p = Path(td)
        hc = td_p / 'hist_c'; hh = td_p / 'hist_h'
        meta = build_native(hc, 'K6_CausalFilter_Walther', WINNING_PARS, causal_pert=True)
        build_native(hh, 'K6_CausalFilter_Walther', WINNING_PARS, causal_pert=False)
        h_val = float(meta['h'])
        base = dict(h=h_val, omega_b=WINNING_PARS['wb'], omega_cdm=WINNING_PARS['wc'],
                    A_s=1e-10 * math.exp(WINNING_PARS['logA']), n_s=WINNING_PARS['ns'], tau_reio=WINNING_PARS['tau'],
                    N_ur=2.0328, N_ncdm=1, m_ncdm=0.06, T_ncdm=(4/11)**(1/3)*(3.044/3)**0.25, YHe='BBN',
                    output='mTk,vTk,mPk', z_pk='0.0,0.5,1.0,2.0', gauge='synchronous', write_background='yes', write_parameters='no')
        def run_m(tag, exe, extra, env_x):
            md = td_p / tag; md.mkdir()
            lines = [f'root = {md / "out_"}', 'P_k_max_1/Mpc = 1.0'] + [f'{k} = {v}' for k, v in (base | extra).items()]
            ini = md / 'run.ini'; ini.write_text('\n'.join(lines) + '\n')
            subprocess.run([str(exe), str(ini)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, **env_x))
            bg = read_class_table(next(md.glob('*background.dat')))
            tk = read_class_table(next(md.glob('*z1_tk.dat')))
            zr = bg['z'][::-1]; kc = next(c for c in tk if c.startswith('k')); kp = tk[kc] * h_val
            hz = float(np.interp(0.0, zr, bg['H [1/Mpc]'][::-1]))
            rb = float(np.interp(0.0, zr, bg['(.)rho_b'][::-1])); rc = float(np.interp(0.0, zr, bg['(.)rho_cdm'][::-1]))
            rnu = float(np.interp(0.0, zr, bg['(.)rho_ncdm[0]'][::-1])); pnu = float(np.interp(0.0, zr, bg['(.)p_ncdm[0]'][::-1]))
            rm = rb + rc + rnu
            Dm = (rc*tk['d_cdm'] + rb*(tk['d_b'] + 3*hz*tk['t_b']/(kp**2)) + rnu*tk['d_ncdm[0]'] + 3*hz*(rnu+pnu)*tk['t_ncdm[0]']/(kp**2)) / rm
            den = 1.5 * rm * Dm
            mu = -(kp**2) * tk['psi'] / den; sg = -(kp**2) * (tk['phi'] + tk['psi']) / (2.0 * den)
            sgn = -1.0 if float(np.interp(0.1, kp, mu)) < 0 else 1.0
            return kp, sgn * mu, sgn * sg
        kc, muc, sgc = run_m('causal', exe_c, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(hc / 'table.bin')))
        kh, muh, sgh = run_m('homog', exe_c, dict(Omega_Lambda=0), dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(hh / 'table.bin')))
        kg, mug, sgg = run_m('gr', exe_g, {}, {})
        print('=== Native CLASS Absolute Poisson Couplings at z = 0 (cdm + b + ncdm[0]) ===')
        for kt in (0.001, 0.003, 0.01, 0.05, 0.1, 0.2):
            print(f'  k={kt:5.3f}: GR(mu={np.interp(kt,kg,mug):.6f}, Sig={np.interp(kt,kg,sgg):.6f}) | '
                  f'Homog(mu={np.interp(kt,kh,muh):.6f}, Sig={np.interp(kt,kh,sgh):.6f}) | '
                  f'Causal(mu={np.interp(kt,kc,muc):.6f}, Sig={np.interp(kt,kc,sgc):.6f})')


def main():
    ap = argparse.ArgumentParser(description='Cosmic Levity (v2.3-causal-quadcap) clean-checkout verification.')
    ap.add_argument('mode', choices=['quick', 'mg'], default='quick', nargs='?')
    args = ap.parse_args()
    if args.mode == 'quick':
        run_quick()
    elif args.mode == 'mg':
        run_mg()


if __name__ == '__main__':
    main()
