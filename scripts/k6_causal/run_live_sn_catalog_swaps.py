#!/usr/bin/env python3
"""
Portable standalone reproduction of Table 3:
Truly live-source equal-parameter (k = 6) 3-block optimizations across all four dataset combinations:
  1. Planck 2018 compressed CMB + DESI DR2 13-pt BAO + DES-Dovekie (1,820 SNe)
  2. Planck 2018 compressed CMB + DESI DR2 13-pt BAO + Pantheon+ (z > 0.01, 1,590 SNe)
  3. Planck 2018 compressed CMB + DESI DR2 13-pt BAO + Union3 (22 nodes)
  4. Planck 2018 compressed CMB + DESI DR2 13-pt BAO + No Supernovae

At EVERY trial cosmology, live classy sigma(M_F) and coupled growth D(a) are recomputed from scratch
using Planck-2018 primordial parameters (ln 10^10 A_s = 3.044, n_s = 0.9649) with zero SN-trained template.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'native_class/k6_causal'))
sys.path.insert(0, str(REPO / 'native_class/k6_quadcap'))
sys.path.insert(0, str(REPO / 'native_class/k6_jeans'))

from causal_history import trajectory as bare_trajectory
from quadcap_history import trajectory as quadcap_trajectory
from jeans_history import thermal_grid

C_H100 = 2997.92458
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
        1.0 + ((0.0783 * (wb ** -0.238)) / (1.0 + 39.5 * (wb ** 0.763))) * (wm ** (0.56 / (1.0 + 21.1 * (wb ** 1.81))))
    )


def rs_star(wm, wb):
    a = np.linspace(1e-10, 1.0 / (1.0 + z_star_hs(wm, wb)), 401)
    return float(C_H100 * np.trapezoid((1.0 / np.sqrt(3.0 * (1.0 + (3.0 * wb * a) / (4.0 * OG)))) / (a * a * np.sqrt(e2_mr(a, wm))), a))


def rd_eh(wm, wb):
    return 147.05 * ((wb / 0.02236) ** -0.13) * (((wm - ONU0) / 0.1432) ** -0.23) * ((3.044 / 3.04) ** -0.1)


def dc_early(wm, z_lo, z_hi):
    u = np.linspace(math.log(1.0 + z_lo), math.log(1.0 + z_hi), 250)
    z = np.exp(u) - 1.0
    return float(C_H100 * np.trapezoid((1.0 + z) / np.sqrt(e2_mr(1.0 / (1.0 + z), wm)), u))


def load_sn_catalogs():
    # 1. DES-Dovekie (STAT+SYS.npz stores inverse covariance)
    d_rows = [l.split() for l in (REPO / 'data/des_dovekie/DES-Dovekie_HD.csv').read_text().splitlines() if l.startswith(('VARNAMES:', 'SN:'))]
    d_names = d_rows.pop(0)
    dov_z = np.array([float(r[d_names.index('zHD')]) for r in d_rows])
    dov_zhel = np.array([float(r[d_names.index('zHEL')]) for r in d_rows])
    dov_mu = np.array([float(r[d_names.index('MU')]) for r in d_rows])
    with np.load(REPO / 'data/des_dovekie/STAT+SYS.npz') as f:
        n_dov = int(f['nsn'][0]); dov_prec = np.zeros((n_dov, n_dov)); dov_prec[np.triu_indices(n_dov)] = f['cov']
    dov_prec = dov_prec + np.triu(dov_prec, 1).T

    # 2. Pantheon+ (zHD > 0.01)
    p_lines = (REPO / 'data/pantheon_plus/Pantheon+SH0ES.dat').read_text().splitlines()
    p_hdr = p_lines[0].split()
    p_rows = [l.split() for l in p_lines[1:] if l.strip()]
    p_z = np.array([float(r[p_hdr.index('zHD')]) for r in p_rows])
    p_zhel = np.array([float(r[p_hdr.index('zHEL')]) for r in p_rows])
    p_mu = np.array([float(r[p_hdr.index('m_b_corr')]) for r in p_rows])
    c_lines = (REPO / 'data/pantheon_plus/Pantheon+SH0ES_STAT+SYS.cov').read_text().split()
    n_p = int(c_lines[0])
    p_cov = np.array(c_lines[1:], dtype=float).reshape((n_p, n_p))
    m_p = p_z > 0.01
    p_prec = np.linalg.inv(p_cov[np.ix_(m_p, m_p)])

    # 3. Union3 (22 nodes)
    u_rows = [l.split() for l in (REPO / 'data/union3/union3_lcparam_full.txt').read_text().splitlines() if l.strip() and not l.startswith('#')]
    u_z = np.array([float(r[1]) for r in u_rows])
    u_mu = np.array([float(r[4]) for r in u_rows])
    u_vals = (REPO / 'data/union3/union3_mag_covmat.txt').read_text().split()
    n_u = int(u_vals[0])
    u_prec = np.linalg.inv(np.array(u_vals[1:], dtype=float).reshape((n_u, n_u)))

    def pack(z, zhel, mu, prec):
        w = prec.sum(axis=0)
        return dict(z=z, zhel=zhel, mu=mu, prec=prec, w=w, ws=float(w.sum()))

    return dict(
        DES_Dovekie=pack(dov_z, dov_zhel, dov_mu, dov_prec),
        PantheonPlus=pack(p_z[m_p], p_zhel[m_p], p_mu[m_p], p_prec),
        Union3=pack(u_z, u_z, u_mu, u_prec),
        No_SN=None,
    )


def main():
    ap = argparse.ArgumentParser(description='Live-source equal-parameter (k=6) 3-block SN-catalog swaps.')
    ap.add_argument('--model', choices=['bare', 'quadcap', 'all'], default='all')
    ap.add_argument('--catalogs', nargs='+', choices=['DES_Dovekie', 'PantheonPlus', 'Union3', 'No_SN'], default=None)
    args = ap.parse_args()

    audit = json.loads((REPO / 'receipts/UNIFIED_SINGLE_PIPELINE_AUDIT.json').read_text())
    CAL_R, CAL_LA = float(audit['calibration']['CAL_R']), float(audit['calibration']['CAL_LA'])
    CMB_MEAN = np.array([1.7502, 301.471, 0.02236])
    CMB_SIG = np.array([0.0046, 0.090, 0.00015])
    CMB_INV = np.linalg.inv(np.array([[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]]) * np.outer(CMB_SIG, CMB_SIG))
    desi_obs = np.loadtxt(REPO / 'data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt', dtype=str)
    desi_inv = np.linalg.inv(np.loadtxt(REPO / 'data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt'))
    catalogs = load_sn_catalogs()
    if args.catalogs:
        catalogs = {k: catalogs[k] for k in args.catalogs}

    N_full, _, a_fine, _, _, stride = thermal_grid()
    N_sub = N_full[::stride]
    a_sub = a_fine[::2]; z_sub = 1.0 / a_sub - 1.0; m_z = z_sub <= 30.5; z_asc = z_sub[m_z][::-1]

    def score_H(wb, wm_tot, H_sub, sn_cat):
        H_asc = H_sub[m_z][::-1]; invH = C_H100 / H_asc
        dc = np.zeros_like(z_asc); dc[1:] = np.cumsum(0.5 * (invH[1:] + invH[:-1]) * np.diff(z_asc))
        dm_sp = PchipInterpolator(z_asc, dc); hz_sp = PchipInterpolator(z_asc, H_asc / C_H100)
        zs = z_star_hs(wm_tot, wb); dc_star = float(dc[-1]) + dc_early(wm_tot, float(z_asc[-1]), zs)
        v_cmb = np.array([CAL_R * math.sqrt(wm_tot) * dc_star / C_H100, CAL_LA * math.pi * dc_star / rs_star(wm_tot, wb), wb]) - CMB_MEAN
        c_cmb = float(v_cmb @ (CMB_INV @ v_cmb))
        rd = rd_eh(wm_tot, wb)
        pred = [float(dm_sp(float(z)))/rd if lb == 'DM_over_rs' else ((1.0/float(hz_sp(float(z))))/rd if lb == 'DH_over_rs' else (float(z)*(float(dm_sp(float(z)))/rd)**2*((1.0/float(hz_sp(float(z))))/rd))**(1.0/3.0)) for z, _, lb in desi_obs]
        eb = np.array(pred) - desi_obs[:, 1].astype(float)
        c_bao = float(eb @ (desi_inv @ eb))
        c_sn = 0.0
        if sn_cat is not None:
            delta = 5.0 * np.log10((1.0 + sn_cat['zhel']) * dm_sp(sn_cat['z'])) + 25.0 - sn_cat['mu']
            d = delta - float(delta @ sn_cat['w']) / sn_cat['ws']
            c_sn = float(d @ (sn_cat['prec'] @ d))
        return c_cmb + c_bao + c_sn

    models_to_run = []
    if args.model in ('bare', 'all'):
        models_to_run.append(('Bare RT (K6_CausalFilter_Walther)', bare_trajectory, 'K6_CausalFilter_Walther', [0.02238, 0.1196, 16.36]))
    if args.model in ('quadcap', 'all'):
        models_to_run.append(('QuadCap_RT (K6_QuadCap_Walther, |dM,cap|=1)', quadcap_trajectory, 'K6_QuadCap_Walther', [0.02238, 0.1196, 15.75]))

    lcdm_best = {}
    for cname, sn_cat in catalogs.items():
        def obj_l(x):
            wb, wc, ol = x
            if wb < 0.019 or wb > 0.025 or wc < 0.10 or wc > 0.14 or ol < 0.15 or ol > 0.55:
                return 1e9
            return score_H(wb, wb + wc + ONU0, np.sqrt(e2_mr(a_sub, wb + wc + ONU0) + ol), sn_cat)
        lcdm_best[cname] = minimize(obj_l, [0.0224, 0.1185, 0.315], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-3, maxiter=300))

    for title, traj_fn, mname, x0 in models_to_run:
        print(f'=== Live-Source Equal-Parameter (k = 6) 3-Block Swaps: {title} ===', flush=True)
        for cname, sn_cat in catalogs.items():
            sl = lcdm_best[cname]
            def obj_c(x):
                wb, wc, m2 = x
                if wb < 0.019 or wb > 0.025 or wc < 0.10 or wc > 0.14 or m2 < 10.0 or m2 > 24.0:
                    return 1e9
                try:
                    _, rows_f, _ = traj_fn(mname, dict(wb=wb, wc=wc, logA=3.044, ns=0.9649, tau=0.0544, m2=m2))
                    return score_H(wb, wb + wc + ONU0, rows_f[::stride, 4], sn_cat)
                except Exception:
                    return 1e9

            dx = np.array([0.00015, 0.0010, 0.25])
            simplex = np.vstack([x0, np.array(x0) + np.diag(dx)])
            sc = minimize(obj_c, x0, method='Nelder-Mead', options=dict(initial_simplex=simplex, xatol=1e-4, fatol=5e-3, maxiter=70))
            wb, wc, m2 = sc.x
            _, rows_f, _ = traj_fn(mname, dict(wb=wb, wc=wc, logA=3.044, ns=0.9649, tau=0.0544, m2=m2))
            H0 = float(rows_f[-1, 4] * 100.0)
            sp_dM = CubicSpline(N_sub, (m2 / 3.0) * rows_f[::stride, 0] / rows_f[::stride, 5])
            Xi1 = float(math.exp(sp_dM.integrate(-math.log(2.0), 0.0)))
            print(f'  [{cname:12s}] dchi2_3={sc.fun - sl.fun:+6.2f} (model={sc.fun:7.2f}, LCDM={sl.fun:7.2f}) | H0={H0:.2f} | Xi(1)={Xi1:.4f} | m2={m2:.3f}', flush=True)


if __name__ == '__main__':
    main()
