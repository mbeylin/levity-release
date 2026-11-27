#!/usr/bin/env python3
"""Exact 3-block (matching Stage 1C to 0.001) + 6-block angular native CLASS check for:
  1. Pre-reionization cold neutral gas (z > z_re(tau) = 7.7, adiabatic cooling + mu = 1.22, zero extra params)
  2. Rate scan kappa in (-Box + 3*kappa*H*D + 4*kappa^2*H^2) P = 4*kappa^2*H^2 p_F (kappa = 1..6)
Writes: btg_levity_p2_k6_causal/COLD_PREREIO_AND_KAPPA_EXACT.json
"""
import glob, json, math, os, sys, time
from pathlib import Path
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
from scipy.optimize import brentq, curve_fit, minimize

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
JEANS_BASE = ROOT / 'btg_levity_p2_k6_jeans'
sys.path.insert(0, str(OUT))
sys.path.append(str(JEANS_BASE))

from jeans_history import (
    H100, G_SI, KB_SI, MP_SI, MSUN_SI, RHO_CRIT100_SI,
    gbar_and_pdf, igm_T_and_mu, filtering_mass_spline, classy_sigma_table, lcdm_D0, thermal_grid
)
from local import read, dump, sha, execute
from likelihood import GRID, coarse_settings, selected_config, blocks

# Reuse EXACT Stage 1C calibrated 3-block helpers
import stage1c_crit_cattaneo_and_perts as s1c

def MF_cold_prereio(a_arr, wm_tot, z_re=7.7, smooth_dz=0.5):
    z_arr = 1.0 / a_arr - 1.0
    T_ion, _ = igm_T_and_mu(z_arr, temp_mode='walther')
    z_dec = 150.0
    T_cold = np.where(z_arr >= z_dec, 2.7255 * (1.0 + z_arr), 2.7255 * (1.0 + z_dec) * (((1.0 + z_arr) / (1.0 + z_dec)) ** 2))
    if smooth_dz > 0:
        x_ion = 0.5 * (1.0 - np.tanh((z_arr - z_re) / smooth_dz))
        T_use = x_ion * T_ion + (1.0 - x_ion) * T_cold
        mu_use = x_ion * 0.59 + (1.0 - x_ion) * 1.22
    else:
        T_use = np.where(z_arr > z_re, T_cold, T_ion)
        mu_use = np.where(z_arr > z_re, 1.22, 0.59)
    cs = np.sqrt((5.0 / 3.0) * KB_SI * T_use / (mu_use * MP_SI))
    denom = 4.0 * math.pi * G_SI * RHO_CRIT100_SI * wm_tot
    invkJ2 = (a_arr * cs * cs) / denom
    I0 = cumulative_trapezoid(invkJ2, a_arr, initial=0.0)
    I1 = cumulative_trapezoid(invkJ2 * np.sqrt(a_arr), a_arr, initial=0.0)
    invkF2 = np.maximum(1e-60, (3.0 / a_arr) * np.maximum(0.0, I0 - I1 / np.sqrt(a_arr)))
    RF_m = math.pi * np.sqrt(invkF2)
    M_F = (4.0 * math.pi / 3.0) * (RHO_CRIT100_SI * wm_tot) * (RF_m ** 3) / MSUN_SI
    M_F[0] = M_F[1]
    return np.maximum(1e3, M_F)

def eval_cattaneo_3block(wb, wm, m2, p_src_arr, kappa=3.0, sn_key='DES_Dovekie'):
    c1 = 3.0 * kappa
    c2 = 4.0 * kappa * kappa
    N_g, a_g, dN = s1c.N_grid, s1c.a_grid, s1c.dN
    n = len(N_g)
    H_a = np.empty(n); h_a = np.empty(n); W_a = np.empty(n); P_a = np.empty(n)
    rho_a = np.empty(n); pr_a = np.empty(n)
    W, Wp, P, Pp = 0.0, 0.0, float(p_src_arr[0]), 0.0
    mass = m2 / 9.0
    for i in range(n):
        aa = a_g[i]; a2 = aa * aa
        Pc = max(0.0, min(1.0, P))
        F = Pc * (1.0 - Pc); FN = (1.0 - 2.0 * Pc) * Pp
        er = s1c.e2_mr(aa, wm)
        b = mass * W
        disc = b * b + a2 * (er + mass * F) + 2.0 * mass * Wp
        if disc <= 0.0:
            return 1e9, None
        hc = math.sqrt(disc) - b
        if hc <= 0.0:
            return 1e9, None
        H = hc / aa
        rde = mass * (F + 2.0 * (Wp - hc * W) / a2)
        pde = -mass * (F + 2.0 * hc * W / a2)
        pr_rad = (s1c.OG + s1c.OUR) * (aa ** -4) / 3.0
        hcp = -0.5 * (hc * hc + a2 * (3.0 * pr_rad + 3.0 * pde))
        epsH = hcp / (hc * hc) - 1.0
        H_a[i] = H; h_a[i] = hc; W_a[i] = W; P_a[i] = P; rho_a[i] = rde; pr_a[i] = pde
        if i + 1 < n:
            # RK2 midpoint step on 2001-node grid (matches Stage 1C!)
            def deriv(Wv, Wpv, Pv, Ppv, idx):
                a_i = a_g[idx]; a2_i = a_i * a_i
                Pc_i = max(0.0, min(1.0, Pv)); F_i = Pc_i * (1.0 - Pc_i); FN_i = (1.0 - 2.0 * Pc_i) * Ppv
                er_i = s1c.e2_mr(a_i, wm); b_i = mass * Wv
                d_i = b_i * b_i + a2_i * (er_i + mass * F_i) + 2.0 * mass * Wpv
                if d_i <= 0.0: raise ArithmeticError()
                hc_i = math.sqrt(d_i) - b_i
                pde_i = -mass * (F_i + 2.0 * hc_i * Wv / a2_i)
                pr_i = (s1c.OG + s1c.OUR) * (a_i ** -4) / 3.0
                hcp_i = -0.5 * (hc_i * hc_i + a2_i * (3.0 * pr_i + 3.0 * pde_i))
                eps_i = hcp_i / (hc_i * hc_i) - 1.0
                wpp_i = (hcp_i + 4.0 * hc_i * hc_i) * Wv - 0.5 * a2_i * hc_i * FN_i
                Ppp_i = -(3.0 + eps_i + c1) * Ppv - c2 * (Pv - float(p_src_arr[idx]))
                return Wpv / hc_i, wpp_i / hc_i, Ppv, Ppp_i
            k1 = deriv(W, Wp, P, Pp, i)
            k2 = deriv(W + 0.5*dN*k1[0], Wp + 0.5*dN*k1[1], P + 0.5*dN*k1[2], Pp + 0.5*dN*k1[3], i + 1)
            W += dN * k2[0]; Wp += dN * k2[1]; P += dN * k2[2]; Pp += dN * k2[3]

    # Exact Stage 1C distance observables
    cum = cumulative_trapezoid(1.0 / h_a, N_g, initial=0.0)
    dc_a = s1c.C_H100 * (cum[-1] - cum)
    z_a = np.expm1(-N_g)[::-1]
    dm_sp = PchipInterpolator(z_a, dc_a[::-1])
    H_sp = PchipInterpolator(z_a, H_a[::-1])

    z_st = s1c.z_star_hs(wm, wb)
    dM_st = float(dm_sp(1000.0)) + s1c.dc_early(wm, 1000.0, z_st)
    R_sh = math.sqrt(wm) * dM_st / s1c.C_H100 * s1c.CAL_R
    l_A = math.pi * dM_st / s1c.rs_star(wm, wb) * s1c.CAL_LA
    vc = np.array([R_sh, l_A, wb]) - s1c.CMB_MEAN
    c_cmb = float(vc @ (s1c.CMB_INV @ vc))

    rd = s1c.rd_eh(wm, wb)
    dz = s1c.desi_obs[:, 0].astype(float); dy = s1c.desi_obs[:, 1].astype(float); dl = s1c.desi_obs[:, 2]
    pb = np.array([float(dm_sp(zb))/rd if lb=='DM_over_rs' else (s1c.C_H100/float(H_sp(zb))/rd if lb=='DH_over_rs' else ((zb*(float(dm_sp(zb))**2)*(s1c.C_H100/float(H_sp(zb))))**(1.0/3.0))/rd) for zb, lb in zip(dz, dl)])
    db = pb - dy; c_bao = float(db @ (s1c.desi_inv @ db))
    c_sn = s1c.sn_chi2(dm_sp, sn_key)

    sp_dM = CubicSpline(N_g, (m2 / 3.0) * W_a / h_a)
    xi1 = float(math.exp(sp_dM.integrate(-math.log(2.0), 0.0)))
    cross = np.flatnonzero((P_a - 0.5)[1:] * (P_a - 0.5)[:-1] < 0)
    z_pk = float(math.expm1(-brentq(CubicSpline(N_g, P_a - 0.5), N_g[cross[0]], N_g[cross[0] + 1]))) if len(cross) else None
    return c_cmb + c_bao + c_sn, dict(
        chi2=round(c_cmb + c_bao + c_sn, 3), CMB=round(c_cmb, 3), BAO=round(c_bao, 3), SN=round(c_sn, 3),
        H0=round(float(H_a[-1] * 100.0), 3), w0=round(float(pr_a[-1] / rho_a[-1]), 4),
        Xi1=round(xi1, 4), z_pk=round(z_pk, 3) if z_pk else None, P0=round(float(P_a[-1]), 4),
        wb=round(wb, 6), wm=round(wm, 6), m2=round(m2, 5),
    )

def main():
    t0 = time.time()
    # Reference flat LCDM chi2 on DES-Dovekie from Stage 1C
    s1c_data = json.loads((OUT / 'STAGE1C_CRIT_CATTANEO.json').read_text())
    chi2_lcdm = s1c_data['sn_swaps']['DES_Dovekie']['chi2'] - s1c_data['sn_swaps']['DES_Dovekie']['dchi2']
    print(f'LCDM 3-block chi2 (DES-Dovekie) = {chi2_lcdm:.3f}', flush=True)

    # Build p_src arrays on Stage 1C N_grid
    def p_src_from_MF(M_arr):
        lnM = np.log(np.clip(M_arr, 1e5, 1e16))
        sig_a = np.exp(s1c.sig_sp(lnM)) * s1c.D_grid
        return np.array([gbar_and_pdf(1.0 / max(sv, 1e-12))[0] for sv in sig_a])

    p_hot = p_src_from_MF(filtering_mass_spline(s1c.a_grid, s1c.wm_fid, temp_mode='walther', mass_mult=1.0))
    p_cold_sm = p_src_from_MF(MF_cold_prereio(s1c.a_grid, s1c.wm_fid, z_re=7.7, smooth_dz=0.5))
    p_cold_st = p_src_from_MF(MF_cold_prereio(s1c.a_grid, s1c.wm_fid, z_re=7.7, smooth_dz=0.0))

    def fit3(p_arr, kappa=3.0, sn_key='DES_Dovekie'):
        def obj(x):
            if x[0] < 0.019 or x[1] < 0.10 or x[2] < 5.0: return 1e9
            v, _ = eval_cattaneo_3block(x[0], x[1], x[2], p_arr, kappa=kappa, sn_key=sn_key)
            return v
        res = minimize(obj, [0.02235, 0.1424, 16.4], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-4, maxiter=400))
        v, info = eval_cattaneo_3block(res.x[0], res.x[1], res.x[2], p_arr, kappa=kappa, sn_key=sn_key)
        info['dchi2_vs_LCDM'] = round(v - chi2_lcdm, 3)
        return info, res.x

    inf_hot, x_hot = fit3(p_hot, kappa=3.0)
    inf_csm, x_csm = fit3(p_cold_sm, kappa=3.0)
    inf_cst, x_cst = fit3(p_cold_st, kappa=3.0)
    print(f'Baseline (hot > 5.4): dchi2={inf_hot["dchi2_vs_LCDM"]:+.3f}, H0={inf_hot["H0"]}, Xi(1)={inf_hot["Xi1"]}, z_pk={inf_hot["z_pk"]}', flush=True)
    print(f'Cold smooth (z_re=7.7): dchi2={inf_csm["dchi2_vs_LCDM"]:+.3f}, H0={inf_csm["H0"]}, Xi(1)={inf_csm["Xi1"]}, z_pk={inf_csm["z_pk"]}', flush=True)
    print(f'Cold step   (z_re=7.7): dchi2={inf_cst["dchi2_vs_LCDM"]:+.3f}, H0={inf_cst["H0"]}, Xi(1)={inf_cst["Xi1"]}, z_pk={inf_cst["z_pk"]}', flush=True)

    # Rate scan kappa in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 6.0]
    k_rows = []
    for kap in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 6.0]:
        ik, _ = fit3(p_hot, kappa=kap)
        k_rows.append(dict(kappa=kap, dchi2_vs_LCDM=ik['dchi2_vs_LCDM'], H0=ik['H0'], z_pk=ik['z_pk'], Xi1=ik['Xi1']))
    print('Kappa scan:', [(r['kappa'], r['dchi2_vs_LCDM']) for r in k_rows], flush=True)

    # Now evaluate 6-block native CLASS (angular precision, ~36s) for Cold smooth (z_re=7.7) at exact refitted (wb, wc, m2)!
    win_ep = json.loads(Path(sorted(glob.glob(str(OUT / 'locked_K6_CausalFilter_Walther_first_*/endpoint.json')))[-1]).read_text())
    pw = win_ep['physical']
    wb_c = float(x_csm[0]); wc_c = float(x_csm[1] - x_csm[0] - s1c.ONU0); m2_c = float(x_csm[2])
    N_full, fine, a_fine, rho_r, p_r, stride = thermal_grid()
    N_sub = N_full[::stride]
    sig_sp_c, wm_tot_c = classy_sigma_table(wb_c, wc_c, pw['logA'], pw['ns'], inf_csm['H0'] / 100.0, locked_precision=False)
    D_lcdm_c = lcdm_D0(wb_c, wc_c, inf_csm['H0'] / 100.0)
    M_fine_c = MF_cold_prereio(a_fine, wm_tot_c, z_re=7.7, smooth_dz=0.5)
    sig_unitD = np.exp(sig_sp_c(np.log(np.clip(M_fine_c, 1e5, 1e16)))) / D_lcdm_c

    wm_c = wb_c + wc_c; mass_c = m2_c / 9.0
    a0 = float(a_fine[0]); a_eq = (float(rho_r[0]) / 3.0) * (a0 ** 4) / wm_c
    D0 = (2.0 / 3.0) * a_eq * (1.0 + 1.5 * (a0 / a_eq)); Dp0 = a0
    step = float(N_sub[1] - N_sub[0]); step_full = float(N_full[1] - N_full[0])

    def rhs_c(y, i):
        W, Wp, P, Pp, D, Dp = y
        aa = float(a_fine[i]); a2 = aa * aa
        sv = float(sig_unitD[i]) * max(D, 1e-30); nu = 1.0 / max(sv, 1e-30)
        ps, pdf = gbar_and_pdf(nu)
        Pc = max(0.0, min(1.0, P)); F = Pc * (1.0 - Pc); FN = (1.0 - 2.0 * Pc) * Pp
        dN_on = float(fine[i] - N_full[0])
        if dN_on <= 0.0: F, FN = 0.0, 0.0
        elif dN_on < 0.25:
            t = dN_on / 0.25; tap = (t**3)*(10.0-15.0*t+6.0*t*t); tapN = (30.0*t*t*((1.0-t)**2))/0.25
            FN = tap*FN + tapN*F; F = tap*F
        b = mass_c * W
        hc = math.sqrt(b*b + a2*(wm_c/(aa*a2) + float(rho_r[i])/3.0 + mass_c*F) + 2.0*mass_c*Wp) - b
        H = hc / aa; rde = mass_c*(F + 2.0*(Wp - hc*W)/a2); pde = -mass_c*(F + 2.0*hc*W/a2)
        hcp = -0.5*(hc*hc + a2*(float(p_r[i]) + 3.0*pde)); epsH = hcp/(hc*hc) - 1.0
        Oma = (wm_c/(aa*a2))/(H*H)
        Ppp = -(12.0 + epsH)*Pp - 36.0*(P - ps)
        wpp = (hcp + 4.0*hc*hc)*W - 0.5*a2*hc*FN
        pn = -mass_c*(hc*FN + (2.0/a2)*((hcp - 2.0*hc*hc)*W + hc*Wp))/hc
        Dpp = -(2.0 + epsH)*Dp + 1.5*Oma*D
        return np.array([Wp/hc, wpp/hc, Pp, Ppp, Dp, Dpp]), (F, hc*Pp, H, hc, hcp, rde, pde, pn, P, nu, sv, nu*pdf/3.0, Oma, D, Dp, ps)

    y = np.array([0.0, 0.0, 0.0, 0.0, D0, Dp0], dtype=float)
    rows_c = np.empty((len(N_sub), 18), dtype=float)
    for r_idx in range(len(N_sub)):
        i = 2 * r_idx
        k1, ex = rhs_c(y, i)
        rows_c[r_idx, :2] = y[:2]; rows_c[r_idx, 2:18] = ex
        if i + 2 < len(fine):
            k2, _ = rhs_c(y + 0.5*step*k1, i + 1)
            k3, _ = rhs_c(y + 0.5*step*k2, i + 1)
            k4, _ = rhs_c(y + step*k3, i + 2)
            y = y + (step / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)

    sp_dM_c = CubicSpline(N_sub, (m2_c / 3.0) * rows_c[:, 0] / rows_c[:, 5])
    xi1_c6 = float(math.exp(sp_dM_c.integrate(-math.log(2.0), 0.0)))
    z_fit = np.linspace(0.05, 3.0, 60)
    xi_arr = np.array([math.exp(sp_dM_c.integrate(-math.log1p(zv), 0.0)) for zv in z_fit])
    popt_c, _ = curve_fit(lambda z, xi0, n: xi0 + (1.0 - xi0)/((1.0 + z)**n), z_fit, xi_arr, p0=[0.87, 2.2])

    cold_dir = OUT / 'coarse_check_ColdPreReio_exact'
    cold_dir.mkdir(exist_ok=True); hdir = cold_dir / 'history'; hdir.mkdir(exist_ok=True)
    rows_full = CubicSpline(N_sub, rows_c, axis=0)(N_full)
    rows_full[:, 7] = CubicHermiteSpline(N_sub, rows_c[:, 7], -3.0 * (rows_c[:, 7] + rows_c[:, 8]))(N_full)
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
    with (hdir / 'table.bin').open('wb') as f:
        header = np.array([len(N_full)-1, N_full[0], step_full, 9.0, m2_c*(H100**2), 0.0, 1.0, 0.0, -2.0, 0.0, 0.0], dtype='=f8')
        header.tofile(f)
        CubicHermiteSpline(N_full, vals, ds).c.transpose(1, 0, 2).astype('=f8').tofile(f)
        force.astype('=f8').tofile(f)
    cfg = dict(
        GRID['cfg'], T_ncdm=(4/11)**(1/3)*(3.044/3)**0.25, YHe='BBN',
        h=float(H_f[-1]), omega_b=wb_c, omega_cdm=wc_c,
        A_s=float(math.exp(pw['logA'])*1e-10), n_s=float(pw['ns']), tau_reio=float(pw['tau']), Omega_Lambda=0,
    )
    cfg.update(coarse_settings())
    exe = OUT / 'pert_engine/qb_class_k6causal'
    env = dict(os.environ, RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(hdir / 'table.bin'), OMP_NUM_THREADS='1')
    full = cold_dir / 'full'
    c, _ = selected_config(cfg, 'full')
    execute(full, c, exe, env)
    dump(full / 'native.json', dict(model='ColdPreReio_exact', dlnF=0, amplitude_ratio=1, A_s=c['A_s'], binary_sha256=sha(exe)))
    r_c6, _ = blocks(cold_dir, cfg, 'coarse', False, None)
    q6_c = sum(r_c6['profile'].values())
    print(f'Cold smooth 6-block (angular, fixed logA/ns/tau): Q6={q6_c:.4f} (dQ6 vs LCDM = {q6_c - 12686.7206:+.4f}, Xi(1)={xi1_c6:.4f}, Xi_0={popt_c[0]:.4f}, n={popt_c[1]:.2f})', flush=True)

    out = dict(
        chi2_LCDM_3block=round(chi2_lcdm, 3),
        baseline_hot_floor=inf_hot,
        cold_prereio_smooth_zre7p7=dict(**inf_csm, Q6_angular=round(q6_c, 4), dQ6_vs_LCDM=round(q6_c - 12686.7206, 4), Xi1_exact=round(xi1_c6, 4), Xi0_free_n=round(float(popt_c[0]), 4), n_free=round(float(popt_c[1]), 3), blocks_profile={k: round(v, 4) for k, v in r_c6['profile'].items()}),
        cold_prereio_step_zre7p7=inf_cst,
        kappa_rate_scan=k_rows,
    )
    (OUT / 'COLD_PREREIO_AND_KAPPA_EXACT.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f'DONE in {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
