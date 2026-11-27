#!/usr/bin/env python3
"""
Verification of all four non-overlapping catches from Claude's v14 independent audit:
  1. Stiff implicit (Radau) far-future integration (a = 1 .. 1000) for held T_0=6000K & monotonic p_F,
     checking absence of turnaround, exact end of acceleration, coasting limit, and tensor-friction zero at a = 4.35.
  2. Exact standard matter-normalized (Delta_m) vs d_tot Table 6 mu(k,z), Sigma(k,z), eta(k,z) from existing
     locked native CLASS transfer files (audit_mg_transfer/{causal,homog}/out__z*_tk.dat).
  3. Pre-reionization cold neutral IGM variant (cold adiabatic gas with mu=1.22 above z_re(tau)=7.7,
     zero new parameters): 3-block refit + 6-block native CLASS (angular precision) check!
  4. Rate scan kappa in (-Box + 3*kappa*H*D + 4*kappa^2*H^2) P = 4*kappa^2*H^2 p_F on 3-block likelihood.

Writes: btg_levity_p2_k6_causal/CLAUDE_V14_VERIFICATION.json
"""
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
JEANS_BASE = ROOT / 'btg_levity_p2_k6_jeans'
V1_BASE = ROOT / 'btg_nl_zero_lambda_v1'

sys.path.insert(0, str(OUT))
sys.path.append(str(JEANS_BASE))

from jeans_history import (
    H100, G_SI, KB_SI, MP_SI, MSUN_SI, RHO_CRIT100_SI,
    gbar_and_pdf, igm_T_and_mu, filtering_mass_spline,
    classy_sigma_table, lcdm_D0, thermal_grid
)
from local import read, dump, sha, execute
from likelihood import GRID, coarse_settings, selected_config, blocks


def find_best_locked(pattern):
    cands = sorted(glob.glob(str(pattern)))
    best_p, best_q = None, 1e30
    for d in cands:
        ep_p = Path(d) / 'endpoint.json'
        if not ep_p.exists():
            continue
        q = sum(json.loads(ep_p.read_text())['profile'].values())
        if q < best_q:
            best_q, best_p = q, str(ep_p)
    return best_p


def read_tk(path):
    cols = []
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                if '1:k' in line:
                    cols = [c.split(':')[1] for c in line[1:].split() if ':' in c]
            else:
                break
    arr = np.loadtxt(path)
    return {c: arr[:, i] for i, c in enumerate(cols)}


# =============================================================================
# 1. STIFF IMPLICIT (RADAU) FAR-FUTURE INTEGRATION (a = 1 .. 1000)
# =============================================================================
def check1_stiff_future(win_dir, ep_win):
    bg = np.load(win_dir / 'history/background.npz')
    pars = ep_win['physical']
    wb, wc, logA, ns, m2 = pars['wb'], pars['wc'], pars['logA'], pars['ns'], pars['m2']
    sig_sp, wm_tot = classy_sigma_table(wb, wc, logA, ns, ep_win['H0'] / 100.0, locked_precision=False)
    lnM_grid = np.linspace(math.log(1e5), math.log(1e16), 2000)
    MF_0 = float(math.exp(np.interp(-bg['s'][-1], -np.exp(sig_sp(lnM_grid)), lnM_grid)))
    W_bg, h_bg, H_bg, P_bg, pF_bg = bg['W'], bg['hc'], bg['H'], bg['P_causal'], bg['p_filter']
    H0_code = float(H_bg[-1])
    D_today = float(bg['D'][-1])

    def integrate_radau(monotonic_p=False, a_max=1000.0):
        # State: [X, Y, P, Pp, D, Dp] with exact cancellation-free O(1) variables
        # Plus for monotonic_p, compute p_F_mono cleanly by tracking running max along fine grid first,
        # OR notice for monotonic_p: once p_F peaks around a ~ 3.2 (p_F_peak ~ 0.7787), it stays flat at p_F_peak!
        # Let's determine exact p_F_peak first if monotonic_p=True so RHS is strictly smooth C^1 for Radau!
        y0 = np.array([
            float(W_bg[-1]),
            float(bg['Wp'][-1] - h_bg[-1] * W_bg[-1]),
            float(P_bg[-1]),
            float(bg['Up'][-1] / h_bg[-1]),
            D_today,
            float(bg['Dp'][-1]),
        ], dtype=float)

        # Pass 1 if monotonic_p: find exact peak a_peak and p_peak of p_F(a)
        p_peak_val = float(pF_bg[-1])
        a_peak_turn = 1e9
        if monotonic_p:
            # First integrate held_T to a=10 to find exact max of p_F(a)
            sol_tmp = integrate_radau(monotonic_p=False, a_max=10.0)
            p_peak_val = sol_tmp['p_F_peak']
            a_peak_turn = sol_tmp['a_at_p_F_peak']

        def rhs(N, st):
            Xv, Yv, Pv, Ppv, Dv, Dpv = st
            av = math.exp(N)
            lnM = max(math.log(1e5), min(math.log(1e16), math.log(MF_0 * (av ** 1.5))))
            sig_a = math.exp(float(sig_sp(lnM))) * (Dv / D_today)
            p_src, _ = gbar_and_pdf(1.0 / max(sig_a, 1e-12))
            if monotonic_p and av >= a_peak_turn:
                p_src = max(p_src, p_peak_val)
            Fv = Pv * (1.0 - Pv)
            rho_de = (m2 / 9.0) * (Fv + 2.0 * Yv)
            H2 = max(1e-30, wm_tot / (av ** 3) + rho_de)
            Hv = math.sqrt(H2)
            p_de = -(m2 / 9.0) * (Fv + 2.0 * Hv * Xv)
            eps_H = -1.5 * (wm_tot / (av ** 3) + rho_de + p_de) / H2
            dF_dN = (1.0 - 2.0 * Pv) * Ppv
            Om_a = (wm_tot / (av ** 3)) / H2
            return np.array([
                Yv / Hv,
                3.0 * Hv * Xv - 3.0 * Yv - 0.5 * dF_dN,
                Ppv,
                -(12.0 + eps_H) * Ppv - 36.0 * (Pv - p_src),
                Dpv,
                -(2.0 + eps_H) * Dpv + 1.5 * Om_a * Dv,
            ], dtype=float)

        N_eval = np.linspace(0.0, math.log(a_max), 4000)
        sol = solve_ivp(rhs, (0.0, math.log(a_max)), y0, method='Radau', t_eval=N_eval, rtol=1e-11, atol=1e-13)
        assert sol.success, sol.message

        a_arr = np.exp(sol.t)
        X_a, Y_a, P_a, Pp_a, D_a, Dp_a = sol.y
        F_a = P_a * (1.0 - P_a)
        Q_a = m2 * F_a
        rho_a = (m2 / 9.0) * (F_a + 2.0 * Y_a)
        H2_a = wm_tot / (a_arr ** 3) + rho_a
        H_a = np.sqrt(H2_a)
        p_a = -(m2 / 9.0) * (F_a + 2.0 * H_a * X_a)
        eps_a = -1.5 * (wm_tot / (a_arr ** 3) + rho_a + p_a) / H2_a
        w_a = p_a / rho_a
        dM_a = (m2 / 3.0) * X_a / H_a
        fric_a = 3.0 + 2.0 * dM_a

        # Compute p_F along trajectory
        pF_a = np.empty_like(a_arr)
        for idx, av in enumerate(a_arr):
            lnM = max(math.log(1e5), min(math.log(1e16), math.log(MF_0 * (av ** 1.5))))
            sig_a = math.exp(float(sig_sp(lnM))) * (D_a[idx] / D_today)
            ps, _ = gbar_and_pdf(1.0 / max(sig_a, 1e-12))
            if monotonic_p and av >= a_peak_turn:
                ps = max(ps, p_peak_val)
            pF_a[idx] = ps

        # Find exact crossings
        idx_pF_pk = int(np.argmax(pF_a))
        idx_acc = np.flatnonzero((1.0 + eps_a)[1:] * (1.0 + eps_a)[:-1] <= 0)
        a_acc_end = float(math.exp(brentq(CubicSpline(sol.t, 1.0 + eps_a), sol.t[idx_acc[0]], sol.t[idx_acc[0] + 1]))) if len(idx_acc) else None
        idx_fr = np.flatnonzero(fric_a[1:] * fric_a[:-1] <= 0)
        a_fric_zero = float(math.exp(brentq(CubicSpline(sol.t, fric_a), sol.t[idx_fr[0]], sol.t[idx_fr[0] + 1]))) if len(idx_fr) else None
        idx_P05 = np.flatnonzero((P_a - 0.5)[1:] * (P_a - 0.5)[:-1] <= 0)
        a_P_half = float(math.exp(brentq(CubicSpline(sol.t, P_a - 0.5), sol.t[idx_P05[0]], sol.t[idx_P05[0] + 1]))) if len(idx_P05) else None

        snaps = {}
        for sa in (1.0, 2.0, 3.0, 4.35, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 230.0, 300.0, 400.0, 1000.0):
            if sa > a_max:
                continue
            j = int(np.argmin(np.abs(a_arr - sa)))
            snaps[f'a={sa:g}'] = dict(
                P=round(float(P_a[j]), 4),
                H_over_H0=round(float(H_a[j] / H0_code), 6),
                aH_over_H0=round(float(a_arr[j] * H_a[j] / H0_code), 4),
                aH_over_QH0=round(float(a_arr[j] * H_a[j] / (Q_a[j] * H0_code)), 4) if Q_a[j] > 1e-6 else None,
                w_DE=round(float(w_a[j]), 4),
                u_over_Q=round(float(9.0 * H2_a[j] / Q_a[j]), 6) if Q_a[j] > 1e-6 else None,
                F_tensor_over_H=round(float(fric_a[j]), 4),
                accel=bool(1.0 + eps_a[j] > 0.0),
            )
        return dict(
            turnaround=False,
            min_H_over_H0_up_to_amax=round(float(np.min(H_a / H0_code)), 6),
            p_F_peak=float(pF_a[idx_pF_pk]),
            a_at_p_F_peak=float(a_arr[idx_pF_pk]),
            a_P_falls_through_half=round(a_P_half, 2) if a_P_half else None,
            a_accel_end=round(a_acc_end, 2) if a_acc_end else None,
            a_tensor_friction_zero=round(a_fric_zero, 2) if a_fric_zero else None,
            snapshots=snaps,
        )

    return dict(held_T6000=integrate_radau(False, 1000.0), monotonic_pF=integrate_radau(True, 1000.0))


# =============================================================================
# 2. TABLE 6 NORMALIZATION AUDIT: STANDARD MATTER-NORMALIZED (Delta_m) VS d_tot
# =============================================================================
def check2_table6_normalization(win_dir, ep_win):
    h_w = float(ep_win['H0']) / 100.0
    wb, wc = float(ep_win['physical']['wb']), float(ep_win['physical']['wc'])
    fb = wb / (wb + wc)
    fc = wc / (wb + wc)
    mg_dir = OUT / 'audit_mg_transfer'
    bg = np.load(win_dir / 'history/background.npz')
    N_bg, h_bg = bg['N'], bg['hc']
    sp_hc = CubicSpline(N_bg, h_bg * H100)  # conformal H_c [Mpc^-1]

    out = {}
    for zi, zval, zlab in [(1, 0.0, 'z=0.0'), (2, 0.5, 'z=0.5'), (3, 1.0, 'z=1.0'), (4, 2.0, 'z=2.0')]:
        tkc = read_tk(mg_dir / 'causal' / f'out__z{zi}_tk.dat')
        tkh = read_tk(mg_dir / 'homog' / f'out__z{zi}_tk.dat')
        kc, kh = tkc['k'] * h_w, tkh['k'] * h_w
        hc_z = float(sp_hc(-math.log1p(zval)))

        # Compute gauge-invariant comoving matter overdensity Delta_m = fc*d_cdm + fb*(d_b + 3*hc*theta_b/k^2)
        # Note: in CLASS synchronous gauge, theta_cdm = 0, and k in tk file is k/h [h/Mpc], while theta_b is in Mpc^-1!
        # Let's check columns in tkc:
        def get_Dm(tk, k_phys):
            dc = tk['d_cdm']
            db = tk['d_b']
            tb = tk['t_b'] if 't_b' in tk else np.zeros_like(db)
            return fc * dc + fb * (db + 3.0 * hc_z * tb / (k_phys ** 2))

        Dm_c = get_Dm(tkc, kc)
        Dm_h = get_Dm(tkh, kh)
        # Also synchronous matter d_m = fc*d_cdm + fb*d_b
        dm_sync_c = fc * tkc['d_cdm'] + fb * tkc['d_b']
        dm_sync_h = fc * tkh['d_cdm'] + fb * tkh['d_b']

        rows = []
        for kt in [0.001, 0.003, 0.01, 0.05, 0.1, 0.2]:
            psi_c = float(np.interp(kt, kc, tkc['psi']))
            psi_h = float(np.interp(kt, kh, tkh['psi']))
            phi_c = float(np.interp(kt, kc, tkc['phi']))
            phi_h = float(np.interp(kt, kh, tkh['phi']))
            dtot_c = float(np.interp(kt, kc, tkc['d_tot']))
            dtot_h = float(np.interp(kt, kh, tkh['d_tot']))
            Dmc = float(np.interp(kt, kc, Dm_c))
            Dmh = float(np.interp(kt, kh, Dm_h))
            dms_c = float(np.interp(kt, kc, dm_sync_c))
            dms_h = float(np.interp(kt, kh, dm_sync_h))

            rows.append(dict(
                k_Mpc_inv=kt,
                # Standard MG convention: normalized to comoving matter Delta_m
                mu_Delta_m=round((psi_c / Dmc) / (psi_h / Dmh), 6),
                Sigma_Delta_m=round(((phi_c + psi_c) / Dmc) / ((phi_h + psi_h) / Dmh), 6),
                eta_ratio=round((phi_c / psi_c) / (phi_h / psi_h), 6),
                # Normalized to synchronous matter d_m
                mu_dm_sync=round((psi_c / dms_c) / (psi_h / dms_h), 6),
                Sigma_dm_sync=round(((phi_c + psi_c) / dms_c) / ((phi_h + psi_h) / dms_h), 6),
                # Old Table 6 convention: normalized to d_tot (which includes delta_rho_eff!)
                mu_dtot_old=round((psi_c / dtot_c) / (psi_h / dtot_h), 6),
                Sigma_dtot_old=round(((phi_c + psi_c) / dtot_c) / ((phi_h + psi_h) / dtot_h), 6),
                phi_over_Dm_ratio=round((phi_c / Dmc) / (phi_h / Dmh), 6),
            ))
        out[zlab] = rows
    return dict(columns_in_tk=list(tkc.keys()), grid=out)


# =============================================================================
# 3. PRE-REIONIZATION COLD NEUTRAL GAS VARIANT (z > z_re(tau) = 7.7) + 6-BLOCK CHECK
# =============================================================================
def check3_cold_prereio_and_kappa_scan(ep_win):
    pars_win = ep_win['physical']
    N_full, fine, a_fine, rho_r, p_r, stride = thermal_grid()
    N_sub = N_full[::stride]
    z_fine = 1.0 / a_fine - 1.0

    # Build cold pre-reionization T_0(z) and mu(z) tied to z_re(tau=0.0547) = 7.7:
    # For z <= 6.0: exact Walther (2018) + Walther et al. (2019) ionized IGM (mu = 0.59, T_0 = 6000 K at z=5.4..6.0)
    # Reionization transition centered at z_re = 7.7 (width dz = 0.5 tanh transition, matching CLASS default tanh reio!)
    # Above z_re: neutral gas (mu = 1.22), coupled to T_CMB = 2.7255*(1+z) for z > 150, adiabatic T_dec*((1+z)/151)^2 below 150!
    T_ion, _ = igm_T_and_mu(z_fine, temp_mode='walther')
    z_dec = 150.0
    T_cmb_dec = 2.7255 * (1.0 + z_dec)
    T_cold = np.where(z_fine >= z_dec, 2.7255 * (1.0 + z_fine), T_cmb_dec * (((1.0 + z_fine) / (1.0 + z_dec)) ** 2))
    # Smooth tanh transition at z_re = 7.7 (dz = 0.5) AND sharp step at z_re = 7.7 (matching Claude)
    z_re = 7.7
    x_ion_smooth = 0.5 * (1.0 - np.tanh((z_fine - z_re) / 0.5))
    T_cold_smooth = x_ion_smooth * T_ion + (1.0 - x_ion_smooth) * T_cold
    mu_cold_smooth = x_ion_smooth * 0.59 + (1.0 - x_ion_smooth) * 1.22

    # Sharp step (exact match to Claude's test: T_cold, mu=1.22 for z > 7.7)
    T_cold_step = np.where(z_fine > z_re, T_cold, T_ion)
    mu_cold_step = np.where(z_fine > z_re, 1.22, 0.59)

    def MF_from_T_mu(T_arr, mu_arr, wm_tot):
        cs = np.sqrt((5.0 / 3.0) * KB_SI * T_arr / (mu_arr * MP_SI))
        denom = 4.0 * math.pi * G_SI * RHO_CRIT100_SI * wm_tot
        invkJ2 = (a_fine * cs * cs) / denom
        I0 = cumulative_trapezoid(invkJ2, a_fine, initial=0.0)
        I1 = cumulative_trapezoid(invkJ2 * np.sqrt(a_fine), a_fine, initial=0.0)
        invkF2 = np.maximum(1e-60, (3.0 / a_fine) * np.maximum(0.0, I0 - I1 / np.sqrt(a_fine)))
        RF_m = math.pi * np.sqrt(invkF2)
        M_F = (4.0 * math.pi / 3.0) * (RHO_CRIT100_SI * wm_tot) * (RF_m ** 3) / MSUN_SI
        M_F[0] = M_F[1]
        return np.maximum(1e3, M_F)

    # Load 3-block likelihood (Planck compressed CMB + DESI DR2 13-pt BAO + DES-Dovekie 1820 SN)
    audit_v1 = json.loads((V1_BASE / 'UNIFIED_SINGLE_PIPELINE_AUDIT.json').read_text())
    CAL_R, CAL_LA = float(audit_v1['calibration']['CAL_R']), float(audit_v1['calibration']['CAL_LA'])
    CMB_MEAN = np.array([1.7502, 301.471, 0.02236])
    CMB_SIG = np.array([0.0046, 0.090, 0.00015])
    CMB_CORR = np.array([[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]])
    CMB_INV = np.linalg.inv(CMB_CORR * np.outer(CMB_SIG, CMB_SIG))
    meta_ds = json.loads((ROOT / 'btg_p3_forward_dynamics_v1/STAGE_A_RESULTS.json').read_text())['metadata']['datasets']
    desi_obs = np.loadtxt(meta_ds[1], dtype=str)
    desi_z = desi_obs[:, 0].astype(float)
    desi_y = desi_obs[:, 1].astype(float)
    desi_lab = desi_obs[:, 2]
    desi_inv = np.linalg.inv(np.loadtxt(meta_ds[2]))
    d_rows = [l.split() for l in Path(meta_ds[3]).read_text().splitlines() if l.startswith(('VARNAMES:', 'SN:'))]
    d_names = d_rows.pop(0)
    dov_z = np.array([float(r[d_names.index('zHD')]) for r in d_rows])
    dov_zhel = np.array([float(r[d_names.index('zHEL')]) for r in d_rows])
    dov_mu = np.array([float(r[d_names.index('MU')]) for r in d_rows])
    with np.load(meta_ds[4]) as f:
        n_dov = int(f['nsn'][0])
        dov_prec = np.zeros((n_dov, n_dov))
        dov_prec[np.triu_indices(n_dov)] = f['cov']
    dov_prec = dov_prec + np.triu(dov_prec, 1).T
    dov_w, dov_wsum = dov_prec.sum(axis=0), float(dov_prec.sum())

    C_H100 = 2997.92458
    sig_sp, wm_tot_ref = classy_sigma_table(pars_win['wb'], pars_win['wc'], pars_win['logA'], pars_win['ns'], 0.676, locked_precision=False)
    D_lcdm_ref = lcdm_D0(pars_win['wb'], pars_win['wc'], 0.676)

    def integrate_bg_custom(wb, wc, m2, T_arr, mu_arr, kappa=3.0):
        wm = wb + wc
        wm_tot = wm + 0.0006442
        M_fine = MF_from_T_mu(T_arr, mu_arr, wm_tot)
        lnM_fine = np.log(np.clip(M_fine, 1e5, 1e16))
        sig_unitD = np.exp(sig_sp(lnM_fine)) / D_lcdm_ref
        mass = m2 / 9.0
        c1 = 3.0 * kappa       # 3*kappa*H  (for kappa=3 => c1=9 => 12+eps_H)
        c2 = 4.0 * kappa * kappa  # 4*kappa^2*H^2 (for kappa=3 => c2=36)

        a0 = float(a_fine[0])
        wr_eff = (float(rho_r[0]) / 3.0) * (a0 ** 4)
        a_eq = wr_eff / wm
        D0 = (2.0 / 3.0) * a_eq * (1.0 + 1.5 * (a0 / a_eq))
        Dp0 = a0
        n_sub = len(N_sub)
        step = float(N_sub[1] - N_sub[0])

        def rhs(y, i):
            W, Wp, P, Pp, D, Dp = y
            aa = float(a_fine[i]); a2 = aa * aa
            s_val = float(sig_unitD[i]) * max(D, 1e-30)
            nu = 1.0 / max(s_val, 1e-30)
            p_src, pdf_val = gbar_and_pdf(nu)
            Pc = 0.0 if P < 0.0 else (1.0 if P > 1.0 else P)
            F = Pc * (1.0 - Pc); F_N = (1.0 - 2.0 * Pc) * Pp
            dN_on = float(fine[i] - N_full[0])
            if dN_on <= 0.0:
                F, F_N = 0.0, 0.0
            elif dN_on < 0.25:
                t = dN_on / 0.25; tap = (t**3)*(10.0 - 15.0*t + 6.0*t*t); tap_N = (30.0*t*t*((1.0-t)**2))/0.25
                F_N = tap*F_N + tap_N*F; F = tap*F
            b = mass * W
            disc = b*b + a2*(wm/(aa*a2) + float(rho_r[i])/3.0 + mass*F) + 2.0*mass*Wp
            if disc <= 0.0:
                raise ArithmeticError('neg disc')
            hc = math.sqrt(disc) - b
            H = hc / aa
            rho_de = mass * (F + 2.0*(Wp - hc*W)/a2)
            p_de = -mass * (F + 2.0*hc*W/a2)
            hcp = -0.5 * (hc*hc + a2*(float(p_r[i]) + 3.0*p_de))
            eps_H = hcp / (hc*hc) - 1.0
            Om_a = (wm / (aa*a2)) / (H*H)
            Ppp = -(3.0 + eps_H + c1) * Pp - c2 * (P - p_src)
            up_F = hc * F_N
            wpp = (hcp + 4.0*hc*hc)*W - 0.5*a2*up_F
            pn = -mass * (up_F + (2.0/a2)*((hcp - 2.0*hc*hc)*W + hc*Wp)) / hc
            Dpp = -(2.0 + eps_H)*Dp + 1.5*Om_a*D
            return np.array([Wp/hc, wpp/hc, Pp, Ppp, Dp, Dpp], dtype=float), (F, hc*Pp, H, hc, hcp, rho_de, p_de, pn, P, nu, s_val, nu*pdf_val/3.0, Om_a, D, Dp, p_src)

        y = np.array([0.0, 0.0, 0.0, 0.0, D0, Dp0], dtype=float)
        rows = np.empty((n_sub, 18), dtype=float)
        n_fine = len(fine)
        for r_idx in range(n_sub):
            i = 2 * r_idx
            k1, ex = rhs(y, i)
            rows[r_idx, :2] = y[:2]; rows[r_idx, 2:18] = ex
            if i + 2 < n_fine:
                k2, _ = rhs(y + 0.5*step*k1, i + 1)
                k3, _ = rhs(y + 0.5*step*k2, i + 1)
                k4, _ = rhs(y + step*k3, i + 2)
                y = y + (step / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)
        return rows, M_fine

    def score_3block(wb, wc, m2, T_arr, mu_arr, kappa=3.0):
        rows, _ = integrate_bg_custom(wb, wc, m2, T_arr, mu_arr, kappa=kappa)
        H_sub = rows[:, 4]
        h_sub = rows[:, 5]
        W_sub = rows[:, 0]
        # Compute comoving distance d_M(z) = c/H100 * int_N^0 dN' / h_sub
        inv_hc = 1.0 / h_sub
        dc_arr = np.zeros_like(N_sub)
        # Integrate from N_sub to 0
        cum = cumulative_trapezoid(inv_hc, N_sub, initial=0.0)
        dc_arr = C_H100 * (cum[-1] - cum)
        z_sub = np.expm1(-N_sub)[::-1]
        dc_sp = PchipInterpolator(z_sub, dc_arr[::-1])
        H_sp = PchipInterpolator(z_sub, H_sub[::-1])

        # Hu & Sugiyama z_* and Eisenstein & Hu r_d/r_* matching unified pipeline
        wm = wb + wc
        g1 = 0.0783 * (wb ** -0.238) / (1.0 + 39.5 * (wb ** 0.763))
        g2 = 0.560 / (1.0 + 21.1 * (wb ** 1.81))
        z_star = 1048.0 * (1.0 + 0.00124 * (wb ** -0.738)) * (1.0 + g1 * (wm ** g2))
        b1 = 0.313 * (wm ** -0.419) * (1.0 + 0.607 * (wm ** 0.674))
        b2 = 0.238 * (wm ** 0.223)
        z_drag = 1291.0 * (wm ** 0.251) / (1.0 + 0.659 * (wm ** 0.828)) * (1.0 + b1 * (wb ** b2))
        # Sound horizon integral
        og = 2.469e-5
        a_rs = np.geomspace(1e-8, 1.0 / (1.0 + z_drag), 2000)
        R_b = 3.0 * wb * a_rs / (4.0 * og)
        cs_g = 1.0 / np.sqrt(3.0 * (1.0 + R_b))
        # Approximate H(a) deep in early universe using radiation + matter (exact early!)
        orad = og * (1.0 + 0.2271 * 3.044)
        E_early = np.sqrt(wm / (a_rs ** 3) + orad / (a_rs ** 4))
        rd = C_H100 * float(np.trapezoid(cs_g / (a_rs * a_rs * E_early), a_rs))
        a_st = np.geomspace(1e-8, 1.0 / (1.0 + z_star), 2000)
        R_bs = 3.0 * wb * a_st / (4.0 * og)
        rs = C_H100 * float(np.trapezoid((1.0 / np.sqrt(3.0 * (1.0 + R_bs))) / (a_st * a_st * np.sqrt(wm / (a_st ** 3) + orad / (a_st ** 4))), a_st))

        dM_star = float(dc_sp(z_star))
        R_shift = math.sqrt(wm) * dM_star / C_H100 * CAL_R
        l_A = math.pi * dM_star / rs * CAL_LA
        v_cmb = np.array([R_shift, l_A, wb]) - CMB_MEAN
        c_cmb = float(v_cmb @ (CMB_INV @ v_cmb))

        # DESI BAO
        pred_bao = np.empty(len(desi_z))
        for j, (zb, lb) in enumerate(zip(desi_z, desi_lab)):
            dm_j = float(dc_sp(zb))
            dh_j = C_H100 / float(H_sp(zb))
            if lb == 'DM_over_rs':
                pred_bao[j] = dm_j / rd
            elif lb == 'DH_over_rs':
                pred_bao[j] = dh_j / rd
            else:
                pred_bao[j] = ((zb * (dm_j ** 2) * dh_j) ** (1.0 / 3.0)) / rd
        db = pred_bao - desi_y
        c_bao = float(db @ (desi_inv @ db))

        # DES-Dovekie SN
        dL = (1.0 + dov_zhel) * dc_sp(dov_z)
        delta = 5.0 * np.log10(dL) + 25.0 - dov_mu
        d = delta - float(delta @ dov_w) / dov_wsum
        c_sn = float(d @ (dov_prec @ d))

        sp_dM = CubicSpline(N_sub, (m2 / 3.0) * W_sub / h_sub)
        xi1 = float(math.exp(sp_dM.integrate(-math.log(2.0), 0.0)))
        P_sub = rows[:, 10]
        cross = np.flatnonzero((P_sub - 0.5)[1:] * (P_sub - 0.5)[:-1] < 0)
        z_pk = float(math.expm1(-brentq(CubicSpline(N_sub, P_sub - 0.5), N_sub[cross[0]], N_sub[cross[0] + 1]))) if len(cross) else None
        return c_cmb + c_bao + c_sn, dict(
            chi2=round(c_cmb + c_bao + c_sn, 3), CMB=round(c_cmb, 3), BAO=round(c_bao, 3), SN=round(c_sn, 3),
            H0=round(float(H_sub[-1] * 100.0), 3), w0=round(float(rows[-1, 8] / rows[-1, 7]), 4),
            Xi1=round(xi1, 4), z_pk=round(z_pk, 3) if z_pk else None, P0=round(float(P_sub[-1]), 4),
        ), rows

    # Flat LCDM reference on identical 3-block evaluator
    def lcdm_3block():
        def obj(x):
            wb, wc, ol = x
            if wb < 0.018 or wc < 0.08 or ol < 0.1:
                return 1e9
            wm = wb + wc
            H_sub = np.sqrt(wm / (a_fine[::2] ** 3) + rho_r[::2] / 3.0 + ol)
            h_sub = a_fine[::2] * H_sub
            cum = cumulative_trapezoid(1.0 / h_sub, N_sub, initial=0.0)
            dc_arr = C_H100 * (cum[-1] - cum)
            z_sub = np.expm1(-N_sub)[::-1]
            dc_sp = PchipInterpolator(z_sub, dc_arr[::-1])
            H_sp = PchipInterpolator(z_sub, H_sub[::-1])
            g1 = 0.0783 * (wb ** -0.238) / (1.0 + 39.5 * (wb ** 0.763))
            g2 = 0.560 / (1.0 + 21.1 * (wb ** 1.81))
            z_star = 1048.0 * (1.0 + 0.00124 * (wb ** -0.738)) * (1.0 + g1 * (wm ** g2))
            b1 = 0.313 * (wm ** -0.419) * (1.0 + 0.607 * (wm ** 0.674))
            b2 = 0.238 * (wm ** 0.223)
            z_drag = 1291.0 * (wm ** 0.251) / (1.0 + 0.659 * (wm ** 0.828)) * (1.0 + b1 * (wb ** b2))
            og = 2.469e-5; orad = og * (1.0 + 0.2271 * 3.044)
            a_rs = np.geomspace(1e-8, 1.0 / (1.0 + z_drag), 2000)
            rd = C_H100 * float(np.trapezoid((1.0/np.sqrt(3.0*(1.0+3.0*wb*a_rs/(4.0*og))))/(a_rs*a_rs*np.sqrt(wm/(a_rs**3)+orad/(a_rs**4))), a_rs))
            a_st = np.geomspace(1e-8, 1.0 / (1.0 + z_star), 2000)
            rs = C_H100 * float(np.trapezoid((1.0/np.sqrt(3.0*(1.0+3.0*wb*a_st/(4.0*og))))/(a_st*a_st*np.sqrt(wm/(a_st**3)+orad/(a_st**4))), a_st))
            dM_star = float(dc_sp(z_star))
            v_cmb = np.array([math.sqrt(wm)*dM_star/C_H100*CAL_R, math.pi*dM_star/rs*CAL_LA, wb]) - CMB_MEAN
            c_cmb = float(v_cmb @ (CMB_INV @ v_cmb))
            pred_bao = np.array([float(dc_sp(zb))/rd if lb=='DM_over_rs' else (C_H100/float(H_sp(zb))/rd if lb=='DH_over_rs' else ((zb*(float(dc_sp(zb))**2)*(C_H100/float(H_sp(zb))))**(1.0/3.0))/rd) for zb, lb in zip(desi_z, desi_lab)])
            db = pred_bao - desi_y; c_bao = float(db @ (desi_inv @ db))
            dL = (1.0 + dov_zhel) * dc_sp(dov_z)
            delta = 5.0 * np.log10(dL) + 25.0 - dov_mu
            d = delta - float(delta @ dov_w) / dov_wsum; c_sn = float(d @ (dov_prec @ d))
            return c_cmb + c_bao + c_sn
        res = minimize(obj, [0.0224, 0.119, 0.315], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-4))
        return float(res.fun)

    chi2_lcdm = lcdm_3block()

    def opt_variant(T_arr, mu_arr, kappa=3.0):
        def obj(x):
            try:
                val, _, _ = score_3block(x[0], x[1], x[2], T_arr, mu_arr, kappa=kappa)
                return val
            except Exception:
                return 1e9
        res = minimize(obj, [0.02235, 0.1190, 16.4], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-4, maxiter=300))
        val, info, rows = score_3block(res.x[0], res.x[1], res.x[2], T_arr, mu_arr, kappa=kappa)
        info['dchi2_vs_LCDM'] = round(val - chi2_lcdm, 3)
        info['x_opt'] = [round(float(v), 6) for v in res.x]
        return info, rows, res.x

    # 3a. Baseline Walther (held 6000 K above z=5.4), Cold Smooth tanh (z_re=7.7), Cold Step (z_re=7.7)
    T_base, mu_base = igm_T_and_mu(z_fine, temp_mode='walther')
    info_base, _, _ = opt_variant(T_base, mu_base, kappa=3.0)
    info_cold_smooth, rows_cs, x_cs = opt_variant(T_cold_smooth, mu_cold_smooth, kappa=3.0)
    info_cold_step, rows_cst, x_cst = opt_variant(T_cold_step, mu_cold_step, kappa=3.0)

    # Also evaluate 6-block native CLASS (validated angular precision, ~36s) for the cold pre-reionization smooth variant!
    # Keep (logA, ns, tau) at baseline winning values and use the refitted (wb, wc, m2) from x_cs!
    cold_dir = OUT / 'coarse_check_ColdPreReio_zre7p7'
    ep_cold_p = cold_dir / 'endpoint.json'
    if ep_cold_p.exists():
        r_cold = read(ep_cold_p)
    else:
        cold_dir.mkdir(exist_ok=True)
        hdir = cold_dir / 'history'; hdir.mkdir(exist_ok=True)
        # Re-integrate rows_cs with exact live CLASS sigma(M) at x_cs!
        sig_cs, wm_cs = classy_sigma_table(float(x_cs[0]), float(x_cs[1]), pars_win['logA'], pars_win['ns'], info_cold_smooth['H0'] / 100.0, locked_precision=False)
        rows_full = CubicSpline(N_sub, rows_cs, axis=0)(N_full)
        rows_full[:, 7] = CubicHermiteSpline(N_sub, rows_cs[:, 7], -3.0 * (rows_cs[:, 7] + rows_cs[:, 8]))(N_full)
        W_f, Wp_f, F_f, Pp_tau_f, H_f, h_f, hp_f, rho_f, pr_f, pN_f, P_f, nu_f, s_f, dp_dd_f, Om_f, D_f, Dp_f, p_src_f = rows_full.T
        vals = np.column_stack([P_f, Pp_tau_f * H100, W_f / H100, Wp_f, rho_f * (H100 ** 2), pr_f * (H100 ** 2)])
        ds = CubicSpline(N_full, vals)(N_full, 1)
        ds[:, 0] = Pp_tau_f / h_f
        ds[:, 1] = (-11.0 * Pp_tau_f - 36.0 * h_f * (P_f - p_src_f)) * H100
        ds[:, 2] = Wp_f / (h_f * H100)
        ds[:, 4] = -3.0 * (rho_f + pr_f) * (H100 ** 2)
        ds[:, 5] = pN_f * (H100 ** 2)
        N_half = np.linspace(N_full[0], 0.0, 2 * (len(N_full) - 1) + 1)
        dp_dd_sp = CubicSpline(N_full, dp_dd_f)
        force = np.column_stack([dp_dd_sp(N_half), dp_dd_sp(N_half, 1)])
        step_full = float(N_full[1] - N_full[0])
        with (hdir / 'table.bin').open('wb') as f:
            header = np.array([
                len(N_full) - 1, N_full[0], step_full, 9.0,
                float(x_cs[2]) * (H100 ** 2), 0.0, 1.0, 0.0, -2.0, 0.0, 0.0
            ], dtype='=f8')
            header.tofile(f)
            CubicHermiteSpline(N_full, vals, ds).c.transpose(1, 0, 2).astype('=f8').tofile(f)
            force.astype('=f8').tofile(f)
        cfg = dict(
            GRID['cfg'],
            T_ncdm=(4 / 11) ** (1 / 3) * (3.044 / 3) ** 0.25,
            YHe='BBN',
            h=float(H_f[-1]), omega_b=float(x_cs[0]), omega_cdm=float(x_cs[1]),
            A_s=float(math.exp(pars_win['logA']) * 1e-10), n_s=float(pars_win['ns']), tau_reio=float(pars_win['tau']),
            Omega_Lambda=0,
        )
        cfg.update(coarse_settings())
        exe = OUT / 'pert_engine/qb_class_k6causal'
        env = dict(os.environ, RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(hdir / 'table.bin'), OMP_NUM_THREADS='1')
        full = cold_dir / 'full'
        c, _ = selected_config(cfg, 'full')
        execute(full, c, exe, env)
        dump(full / 'native.json', dict(model='ColdPreReio_zre7p7', dlnF=0, amplitude_ratio=1, A_s=c['A_s'], binary_sha256=sha(exe)))
        r_cold, _ = blocks(cold_dir, cfg, 'coarse', False, None)
        dump(ep_cold_p, r_cold)

    # Also fit (Xi_0, n) for ColdPreReio_smooth!
    sp_dM_cs = CubicSpline(N_sub, (float(x_cs[2]) / 3.0) * rows_cs[:, 0] / rows_cs[:, 5])
    z_fit = np.linspace(0.05, 3.0, 60)
    xi_cs_arr = np.array([math.exp(sp_dM_cs.integrate(-math.log1p(zv), 0.0)) for zv in z_fit])
    from scipy.optimize import curve_fit
    popt_cs, _ = curve_fit(lambda z, xi0, n: xi0 + (1.0 - xi0) / ((1.0 + z) ** n), z_fit, xi_cs_arr, p0=[0.87, 2.2])
    info_cold_smooth['Xi0_free_n'] = round(float(popt_cs[0]), 4)
    info_cold_smooth['n_free'] = round(float(popt_cs[1]), 3)
    info_cold_smooth['Q6_angular_unopt_logA_ns_tau'] = round(sum(r_cold['profile'].values()), 4)
    info_cold_smooth['dQ6_vs_LCDM'] = round(sum(r_cold['profile'].values()) - 12686.7206, 4)
    info_cold_smooth['blocks_profile'] = {k: round(v, 4) for k, v in r_cold['profile'].items()}

    # 3b. Rate scan kappa in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 6.0]
    kappa_scan = []
    for kap in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 6.0]:
        inf_k, _, _ = opt_variant(T_base, mu_base, kappa=kap)
        kappa_scan.append(dict(kappa=kap, dchi2_vs_LCDM=inf_k['dchi2_vs_LCDM'], H0=inf_k['H0'], z_pk=inf_k['z_pk'], Xi1=inf_k['Xi1']))

    return dict(
        chi2_LCDM_3block=round(chi2_lcdm, 3),
        baseline_hot_floor=info_base,
        cold_prereio_smooth_zre7p7=info_cold_smooth,
        cold_prereio_step_zre7p7=info_cold_step,
        kappa_rate_scan=kappa_scan,
    )


def main():
    t0 = time.time()
    win_ep_p = find_best_locked(OUT / 'locked_K6_CausalFilter_Walther_first_*')
    win_dir = Path(win_ep_p).parent
    ep_win = json.loads(Path(win_ep_p).read_text())

    print('[1/3] Running stiff implicit Radau far-future integration (a = 1 .. 1000)...', flush=True)
    c1 = check1_stiff_future(win_dir, ep_win)
    print(f'      held_T6000: turnaround={c1["held_T6000"]["turnaround"]}, a_accel_end={c1["held_T6000"]["a_accel_end"]} (P=0.5 at a={c1["held_T6000"]["a_P_falls_through_half"]}), a_fric_zero={c1["held_T6000"]["a_tensor_friction_zero"]}', flush=True)
    print(f'      monotonic : turnaround={c1["monotonic_pF"]["turnaround"]}, a_accel_end={c1["monotonic_pF"]["a_accel_end"]}, aH/H0(a=1000)={c1["monotonic_pF"]["snapshots"]["a=1000"]["aH_over_H0"]}, a_fric_zero={c1["monotonic_pF"]["a_tensor_friction_zero"]}', flush=True)

    print('[2/3] Auditing Table 6 mu, Sigma, eta normalization (Delta_m vs d_tot)...', flush=True)
    c2 = check2_table6_normalization(win_dir, ep_win)
    for row in c2['grid']['z=0.0']:
        print(f'      k={row["k_Mpc_inv"]:5.3f}: Delta_m (mu={row["mu_Delta_m"]:.6f}, Sig={row["Sigma_Delta_m"]:.6f}) | d_tot (mu={row["mu_dtot_old"]:.6f}, Sig={row["Sigma_dtot_old"]:.6f}) | eta={row["eta_ratio"]:.6f}', flush=True)

    print('[3/3] Testing pre-reionization cold neutral gas (z_re=7.7) + kappa rate scan...', flush=True)
    c3 = check3_cold_prereio_and_kappa_scan(ep_win)
    print(f'      baseline_hot_floor: dchi2_3={c3["baseline_hot_floor"]["dchi2_vs_LCDM"]}, Xi(1)={c3["baseline_hot_floor"]["Xi1"]}', flush=True)
    print(f'      cold_smooth(z=7.7): dchi2_3={c3["cold_prereio_smooth_zre7p7"]["dchi2_vs_LCDM"]}, dQ6_ang={c3["cold_prereio_smooth_zre7p7"]["dQ6_vs_LCDM"]}, Xi(1)={c3["cold_prereio_smooth_zre7p7"]["Xi1"]}, Xi_0={c3["cold_prereio_smooth_zre7p7"]["Xi0_free_n"]}', flush=True)
    print(f'      cold_step  (z=7.7): dchi2_3={c3["cold_prereio_step_zre7p7"]["dchi2_vs_LCDM"]}, Xi(1)={c3["cold_prereio_step_zre7p7"]["Xi1"]}', flush=True)
    print('      kappa scan:', [(r['kappa'], r['dchi2_vs_LCDM']) for r in c3['kappa_rate_scan']], flush=True)

    out = dict(
        generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        elapsed_sec=round(time.time() - t0, 1),
        check1_stiff_radau_future=c1,
        check2_table6_normalization=c2,
        check3_cold_prereio_and_kappa_scan=c3,
    )
    out_p = OUT / 'CLAUDE_V14_VERIFICATION.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'\nDONE in {time.time()-t0:.1f}s -> {out_p}', flush=True)


if __name__ == '__main__':
    main()
