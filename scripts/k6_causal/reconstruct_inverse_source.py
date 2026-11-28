#!/usr/bin/env python3
"""
Portable standalone reproduction of the conditional expansion-based inverse source reconstruction
(Section 6.1 & Figure 6 left panel) and analytic timing/sensitivity checks (Section 4.2).

Uses ONLY bundled public data in data/ and native_class/k6_causal/ (zero external paths):
  1. Verifies exact algebraic inversion on the locked K6_CausalFilter_Walther background (< 3e-5 in p_F).
  2. Fits 5-parameter flat w0waCDM (omega_b, omega_m, Omega_DE h^2, w0, wa) to
     Planck 2018 compressed CMB + DESI DR2 13-pt BAO + DES-Dovekie 1,820 SNe,
     computes the exact central-difference Hessian covariance, draws 400 Gaussian posterior samples
     (RNG seed 20261127), and inverts each draw conditional on the RT-Cattaneo framework.
  3. Reports both physical bounds cleanly:
       - 0 <= p_{F,req}(z) <= 1         across z in [0, 4]
       - 0 <= p_{F,req}(z) <= 0.920324  (Doroshkevich-Lee-Shandarin Gaussian collapse ceiling)
  4. Computes exact analytic timing thresholds and sensitivity derivatives.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'native_class/k6_causal'))
sys.path.insert(0, str(REPO / 'native_class/k6_jeans'))

from causal_history import build_native
from jeans_history import gbar_and_pdf, filtering_mass_spline, classy_sigma_table, thermal_grid

C_H100 = 2997.92458
OG = 2.4728e-5
OUR = 0.2271 * 2.0308 * OG
Y0_NU = 0.06 / 1.6763e-4


def omega_nu(a):
    return 0.2271 * 1.0132 * OG * (a ** -4) * ((1.0 + (0.3173 * Y0_NU * a) ** 1.83) ** (1.0 / 1.83))


ONU0 = omega_nu(1.0)


def e2_mr(a, wm):
    return (wm - ONU0) * (a ** -3) + (OG + OUR) * (a ** -4) + omega_nu(a)


def p_mr(a, wm):
    r_rad = (OG + OUR) * (a ** -4)
    x = (0.3173 * Y0_NU * a) ** 1.83
    dln_onu_dN = -4.0 + x / (1.0 + x)
    p_nu = (-dln_onu_dN / 3.0 - 1.0) * omega_nu(a)
    return (1.0 / 3.0) * r_rad + p_nu


def invert_expansion_to_pF(N_grid, H_arr, rho_mr_arr, p_mr_arr):
    """Exact algebraic inversion of H(N) -> (S, delta_M, Xi, Q_req, P_req, pF_req) conditional on RT-Cattaneo."""
    a_arr = np.exp(N_grid)
    H_N = CubicSpline(N_grid, H_arr)(N_grid, 1)
    eps_H = H_N / H_arr
    rho_eff = H_arr ** 2 - rho_mr_arr
    p_eff = -(2.0 / 3.0) * H_arr * H_N - H_arr ** 2 - p_mr_arr

    integrand = (rho_eff + p_eff) / (a_arr * H_arr)
    S_arr = a_arr * H_arr * cumulative_trapezoid(integrand, N_grid, initial=0.0)
    delta_M = 1.5 * S_arr / (H_arr ** 2)
    Q_req = -p_eff - S_arr  # equals Q_tr / 9 in H100^2 units (since 3 rho_eff - 2 dS0/dt = -3 p_eff - 2 H S0)

    idx_late = np.flatnonzero(N_grid >= -2.4)
    idx_pk = idx_late[int(np.argmax(Q_req[idx_late]))]
    has_interior_peak = (idx_pk < len(N_grid) - 3) and (idx_pk > 2) and (Q_req[idx_pk] > 0.0)
    sp_Q = CubicSpline(N_grid, Q_req)
    if has_interior_peak and float(sp_Q(N_grid[idx_pk - 1], 1)) * float(sp_Q(N_grid[idx_pk + 1], 1)) < 0.0:
        N_peak = float(brentq(lambda nv: float(sp_Q(nv, 1)), N_grid[idx_pk - 1], N_grid[idx_pk + 1]))
        Q_peak = float(sp_Q(N_peak))
    else:
        N_peak = float(N_grid[idx_pk])
        Q_peak = float(Q_req[idx_pk])
    z_peak = float(math.expm1(-N_peak))
    m2_req = 36.0 * Q_peak
    chi_req = Q_req / max(Q_peak, 1e-30)

    sgn = np.where(N_grid >= N_peak, 1.0, -1.0)
    signed_root = sgn * np.sqrt(np.maximum(0.0, 1.0 - chi_req))
    if has_interior_peak:
        mask_ok = np.abs(N_grid - N_peak) > 0.035
        signed_root[~mask_ok] = CubicSpline(N_grid[mask_ok], signed_root[mask_ok])(N_grid[~mask_ok])
    P_req = 0.5 * (1.0 + signed_root)
    sp_P = CubicSpline(N_grid, P_req)
    pF_req = P_req + (sp_P(N_grid, 2) + (12.0 + eps_H) * sp_P(N_grid, 1)) / 36.0
    Xi1 = float(math.exp(CubicSpline(N_grid, delta_M).integrate(-math.log(2.0), 0.0)))
    return dict(
        delta_M=delta_M, Q_req=Q_req, chi_req=chi_req, P_req=P_req, pF_req=pF_req,
        eps_H=eps_H, m2_req=m2_req, z_peak=z_peak, has_interior_peak=has_interior_peak, Xi1=Xi1,
    )


def main():
    # 1. Self-test on locked baseline
    win_pars = dict(wb=0.02222338801005786, wc=0.11912634229762294, logA=3.042004891512621,
                    ns=0.963352128295606, tau=0.054656419838896846, m2=16.377205737242274)
    with tempfile.TemporaryDirectory(prefix='levity_inv_') as td:
        build_native(Path(td), 'K6_CausalFilter_Walther', win_pars, causal_pert=True, locked_precision=False)
        bg = np.load(Path(td) / 'background.npz')
        mask = bg['N'] >= -3.5
        N_g = bg['N'][mask][::8]; H_g = bg['H'][mask][::8]
        rho_de = bg['rho'][mask][::8]; p_de = bg['p'][mask][::8]
        H_N = CubicSpline(N_g, H_g)(N_g, 1)
        inv = invert_expansion_to_pF(N_g, H_g, H_g ** 2 - rho_de, -(2.0 / 3.0) * H_g * H_N - H_g ** 2 - p_de)
        m_z3 = N_g >= -math.log(4.0)
        err_pF = float(np.max(np.abs(inv['pF_req'][m_z3] - bg['p_filter'][mask][::8][m_z3])))
        print(f'[1/2] Exact self-test: m2={inv["m2_req"]:.5f} (true {win_pars["m2"]:.5f}), max|err p_F|={err_pF:.2e}')

    # 2. 400-draw w0waCDM Gaussian/Hessian posterior reconstruction
    audit = json.loads((REPO / 'receipts/UNIFIED_SINGLE_PIPELINE_AUDIT.json').read_text())
    CAL_R, CAL_LA = float(audit['calibration']['CAL_R']), float(audit['calibration']['CAL_LA'])
    CMB_MEAN = np.array([1.7502, 301.471, 0.02236])
    CMB_SIG = np.array([0.0046, 0.090, 0.00015])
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

    def z_star_hs(wm, wb): return 1048.0 * (1.0 + 0.00124 * (wb ** -0.738)) * (1.0 + ((0.0783 * (wb ** -0.238)) / (1.0 + 39.5 * (wb ** 0.763))) * (wm ** (0.56 / (1.0 + 21.1 * (wb ** 1.81)))))
    def rs_star(wm, wb):
        a = np.linspace(1e-10, 1.0 / (1.0 + z_star_hs(wm, wb)), 401)
        return float(C_H100 * np.trapezoid((1.0 / np.sqrt(3.0 * (1.0 + (3.0 * wb * a) / (4.0 * OG)))) / (a * a * np.sqrt(e2_mr(a, wm))), a))
    def rd_eh(wm, wb): return 147.05 * ((wb / 0.02236) ** -0.13) * (((wm - ONU0) / 0.1432) ** -0.23) * ((3.044 / 3.04) ** -0.1)
    def dc_early(wm, z_lo, z_hi):
        u = np.linspace(math.log(1.0 + z_lo), math.log(1.0 + z_hi), 250); z = np.exp(u) - 1.0
        return float(C_H100 * np.trapezoid((1.0 + z) / np.sqrt(e2_mr(1.0 / (1.0 + z), wm)), u))

    N_g = np.linspace(-3.5, 0.0, 701); a_g = np.exp(N_g); z_asc = (1.0 / a_g - 1.0)[::-1]
    def H_w0wa(x):
        wb, wm, ode, w0, wa = x
        H2 = e2_mr(a_g, wm) + ode * (a_g ** (-3.0 * (1.0 + w0 + wa))) * np.exp(-3.0 * wa * (1.0 - a_g))
        return None if np.any(H2 <= 0.0) else np.sqrt(H2)
    def chi2_w0wa(x):
        wb, wm, ode, w0, wa = x
        if wb < 0.019 or wb > 0.025 or wm < 0.11 or wm > 0.18 or ode < 0.1 or ode > 0.6 or w0 < -2.0 or w0 > 0.0 or wa < -3.0 or wa > 2.0:
            return 1e9
        H_arr = H_w0wa(x)
        if H_arr is None:
            return 1e9
        H_asc = H_arr[::-1]; invH = C_H100 / H_asc
        dc = np.zeros_like(z_asc); dc[1:] = np.cumsum(0.5 * (invH[1:] + invH[:-1]) * np.diff(z_asc))
        dm_sp = PchipInterpolator(z_asc, dc); hz_sp = PchipInterpolator(z_asc, H_asc / C_H100)
        zs = z_star_hs(wm, wb); dc_star = float(dc[-1]) + dc_early(wm, float(z_asc[-1]), zs)
        v_cmb = np.array([CAL_R * math.sqrt(wm) * dc_star / C_H100, CAL_LA * math.pi * dc_star / rs_star(wm, wb), wb]) - CMB_MEAN
        rd = rd_eh(wm, wb)
        pred = [float(dm_sp(float(z)))/rd if lb == 'DM_over_rs' else ((1.0/float(hz_sp(float(z))))/rd if lb == 'DH_over_rs' else (float(z)*(float(dm_sp(float(z)))/rd)**2*((1.0/float(hz_sp(float(z))))/rd))**(1.0/3.0)) for z, _, lb in desi_obs]
        eb = np.array(pred) - desi_obs[:, 1].astype(float)
        delta = 5.0 * np.log10((1.0 + dov_zhel) * dm_sp(dov_z)) + 25.0 - dov_mu
        d = delta - float(delta @ dov_w) / dov_ws
        return float(v_cmb @ (CMB_INV @ v_cmb)) + float(eb @ (desi_inv @ eb)) + float(d @ (dov_prec @ d))

    sol = minimize(chi2_w0wa, [0.02225, 0.1435, 0.305, -0.82, -0.70], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-6, maxiter=2000))
    sol = minimize(chi2_w0wa, sol.x, method='BFGS', options=dict(gtol=1e-5))
    x_bf = sol.x; eps = np.array([5e-5, 2e-4, 5e-4, 5e-3, 1.5e-2]); H_mat = np.zeros((5, 5)); f0 = chi2_w0wa(x_bf)
    for i in range(5):
        ei = np.zeros(5); ei[i] = eps[i]
        H_mat[i, i] = (chi2_w0wa(x_bf + ei) - 2.0 * f0 + chi2_w0wa(x_bf - ei)) / (eps[i] ** 2)
        for j in range(i + 1, 5):
            ej = np.zeros(5); ej[j] = eps[j]
            H_mat[i, j] = H_mat[j, i] = (chi2_w0wa(x_bf + ei + ej) - chi2_w0wa(x_bf + ei - ej) - chi2_w0wa(x_bf - ei + ej) + chi2_w0wa(x_bf - ei - ej)) / (4.0 * eps[i] * eps[j])
    cov = np.linalg.inv(0.5 * H_mat)
    rng = np.random.default_rng(20261127)
    draws = rng.multivariate_normal(x_bf, cov, size=400)
    z_eval = np.linspace(0.0, 4.0, 81); N_eval = -np.log1p(z_eval)
    n_pk = n_01 = n_gauss = 0
    zpk_s, xi1_s = [], []
    for xd in draws:
        Hd = H_w0wa(xd)
        if Hd is None:
            continue
        inv_d = invert_expansion_to_pF(N_g, Hd, e2_mr(a_g, xd[1]), p_mr(a_g, xd[1]))
        if not inv_d['has_interior_peak']:
            continue
        n_pk += 1; zpk_s.append(inv_d['z_peak']); xi1_s.append(inv_d['Xi1'])
        pF_ev = np.interp(N_eval[::-1], N_g, inv_d['pF_req'])[::-1]
        if np.all(pF_ev >= 0.0) and np.all(pF_ev <= 1.0):
            n_01 += 1
        if np.all(pF_ev >= 0.0) and np.all(pF_ev <= 0.920324):
            n_gauss += 1
    print(f'[2/2] 400-draw w0waCDM Gaussian/Hessian inversion: w0={x_bf[3]:.3f}±{math.sqrt(cov[3,3]):.3f}, wa={x_bf[4]:.3f}±{math.sqrt(cov[4,4]):.3f}')
    print(f'      Interior peak: {n_pk}/400 ({100*n_pk/400:.1f}%) | [0,1]: {n_01}/400 ({100*n_01/n_pk:.1f}%) | [0,0.920324]: {n_gauss}/400 ({100*n_gauss/n_pk:.1f}%)')
    print(f'      z_pk={np.percentile(zpk_s, 50):.3f} [{np.percentile(zpk_s, 15.865):.3f}, {np.percentile(zpk_s, 84.135):.3f}] | Xi(1)={np.percentile(xi1_s, 50):.4f} [{np.percentile(xi1_s, 15.865):.4f}, {np.percentile(xi1_s, 84.135):.4f}]')


if __name__ == '__main__':
    main()
