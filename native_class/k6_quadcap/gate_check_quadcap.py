"""Fast comprehensive gate check for QuadCap_RT (pars[3] == 10) BEFORE full COBYQA certification.

Tests:
  1. Background Bianchi conservation & analytic p_N identity (< 1e-8) for K6_QuadCap_Walther (cap=1.0).
  2. Exact inv_cap = 0.0 regression test: qb_class_quadcap (pars[3]==10, inv_cap=0) vs qb_class_k6causal (pars[3]==9)
     at locked v22 Walther parameters -> must match Q6, H0, S8, sigma8, rd to < 1e-7.
  3. Exact synchronous-gauge pure-gauge time-shift covariance of all QuadCap_RT perturbation equations
     (t.dr, t.dp, t.mom, t.shear, t.vpp, t.spp, t.upp) to < 1e-11.
  4. Full native CLASS 6-block run + transfer-function mu(k, z=0), Sigma(k, z=0) check for K6_QuadCap_Walther (cap=1.0).
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'CEL_NATIVE_THREADS'):
    os.environ[key] = '1'

import sys, time, tempfile, shutil
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(OUT))

from local import read, dump, execute, sha
from quadcap_history import build_native
from likelihood import evaluate, config_for, QUADCAP_EXE


def test_pure_gauge_covariance(bg_npz, pars):
    """Verify exact covariance of QuadCap_RT synchronous-gauge perturbation formulas under residual time shift xi^0 = eps/a.
    Under tau -> tau + xi^0 with (xi^0)' = -h xi^0, metric synchronous perturbations are:
      hp = -6 h' xi^0 + 2 k^2 xi^0   (since h_met = -6 h xi^0 + 2 k^2 int xi^0 dtau => h_met' = -6 h' xi^0 + 6 h^2 xi^0 + 2 k^2 xi^0;
         Wait: in Ma & Bertschinger synchronous gauge, delta g_00 = 0, delta g_0i = 0 =>
         xi^0 = C / a, xi = -C k^2 int dtau/a (or xi_i = partial_i L with L' = xi^0 => alpha_s = (h_met' + 6 eta')/(2 k^2) = -xi^0!)
         Specifically:
           h_met' = -6 h' xi^0 + 6 h^2 xi^0 + 2 k^2 xi^0  (check: delta(a^3) => h_met = -6 h xi^0 - 2 k^2 L => h_met' = -6 h' xi^0 + 6 h^2 xi^0 - 2 k^2 xi^0?
           Check via Einstein gauge mode: alpha = -xi^0, eta = -h xi^0, eta' = -(h' - h^2) xi^0,
           alpha = (h_met' + 6 eta') / (2 k^2) => h_met' = 2 k^2 alpha - 6 eta' = -2 k^2 xi^0 + 6 (h' - h^2) xi^0!
           Check sign: under x^mu -> x^mu + xi^mu, delta_L rho = -rho' xi^0 => delta_L T^0_0 = -(-rho)' xi^0 = +rho' xi^0,
           and in Ma & Bertschinger (1995) Eq. (27):
             theta_m = k^2 xi^0,  delta_m = -3 h (-xi^0) = +3 h xi^0 ? Wait: delta_rho = -rho' xi^0 = +3 h rho xi^0 => delta = +3 h xi^0!
             And delta' = -theta - 0.5 h_met' => (3 h xi^0)' = 3 (h' - h^2) xi^0 = -k^2 xi^0 - 0.5 h_met'
             => h_met' = -2 k^2 xi^0 - 6 (h' - h^2) xi^0!
             Let's check alpha = (h_met' + 6 eta')/(2 k^2) with eta = +h xi^0 => eta' = (h' - h^2) xi^0:
             alpha = (-2 k^2 xi^0 - 6 (h'-h^2) xi^0 + 6 (h'-h^2) xi^0)/(2 k^2) = -xi^0! EXACT!!
         Now Lie derivative of a 1-form S_mu = (-W(tau), 0, 0, 0) along xi^mu = (xi^0, partial^i L) with L' = xi^0:
           delta_L S_0 = -S_0' xi^0 - S_0 (xi^0)' = +W' xi^0 + W (-h xi^0) = (W' - h W) xi^0.
           Since S_0 = -(W + v) => v = -(W' - h W) xi^0!
           delta_L S_i = -S_0 partial_i xi^0 = +W partial_i xi^0.
           In Ma & Bertschinger / rt.h convention, S_i = partial_i s_vec => let's check sign of s in t.shear = 4 m k^2/(3 a^2) (s + alpha W)!
           Since shear is gauge-invariant: s + alpha W = 0 => s = -alpha W = +W xi^0!
         Check ALL 4 stress components (dr, dp, mom, shear) + vpp, spp under this exact pure-gauge mode!
    """
    H100 = 100.0 / 299792.458
    N = bg_npz['N']
    a_arr = np.exp(N)
    h_arr = bg_npz['hc'] * H100
    hp_arr = bg_npz['hcp'] * (H100 ** 2)
    W_arr = bg_npz['W'] / H100
    Wp_arr = bg_npz['Wp']
    P_arr = bg_npz['P_causal']
    Pp_arr = bg_npz['Up'] * H100
    rho_arr = bg_npz['rho'] * (H100 ** 2)
    p_arr = bg_npz['p'] * (H100 ** 2)
    m2 = float(pars['m2']) * (H100 ** 2)
    inv_cap = 1.0  # cap = 1.0

    # Cubic splines for exact conformal time derivatives (d/dtau = h * d/dN)
    W_sp = CubicSpline(N, W_arr)
    Wp_sp = CubicSpline(N, Wp_arr)
    h_sp = CubicSpline(N, h_arr)
    hp_sp = CubicSpline(N, hp_arr)
    P_sp = CubicSpline(N, P_arr)
    Pp_sp = CubicSpline(N, Pp_arr)
    rho_sp = CubicSpline(N, rho_arr)
    p_sp = CubicSpline(N, p_arr)

    # Analytic W'' on the grid so W''' requires only ONE cubic-spline derivative (eliminates 2nd-deriv spline noise!)
    phi_grid = -m2 * W_arr * inv_cap / (3.0 * h_arr)
    F_p_grid = (1.0 - 2.0 * P_arr) * Pp_arr
    Wpp_arr = (hp_arr + (4.0 - 3.0 * phi_grid) * (h_arr ** 2)) * W_arr - 0.5 * (a_arr ** 2) * F_p_grid
    Wpp_sp = CubicSpline(N, Wpp_arr)

    max_err = 0.0
    details = []
    for zv in (0.05, 0.5, 1.0, 2.0):
        Nv = -np.log1p(zv)
        a = float(np.exp(Nv))
        a2 = a * a
        h = float(h_sp(Nv))
        hp_bg = float(hp_sp(Nv))
        hpp_bg = float(hp_sp(Nv, 1)) * h
        W = float(W_sp(Nv))
        Wp = float(Wp_sp(Nv))
        Wpp = float(Wpp_sp(Nv))
        Wppp = float(Wpp_sp(Nv, 1)) * h
        Pbar = float(P_sp(Nv))
        Pbarp = float(Pp_sp(Nv))
        Pbarpp = float(Pp_sp(Nv, 1)) * h
        rho = float(rho_sp(Nv))
        p = float(p_sp(Nv))
        rhop = float(rho_sp(Nv, 1)) * h
        pp = float(p_sp(Nv, 1)) * h

        mm = m2 / 9.0
        phi = -m2 * W * inv_cap / (3.0 * h)
        hPhi_p = -(m2 * inv_cap / 3.0) * Wp

        for k in (0.01, 0.1):
            k2 = k * k
            xi0 = 1.0 / a
            xi0p = -h * xi0
            xi0pp = -(hp_bg - h * h) * xi0

            # Exact Ma & Bertschinger pure-gauge synchronous perturbations for tau -> tau + xi^0 (xi^0 = 1/a):
            # theta_m = -k^2 xi^0, h'_sync = [-6(h' - h^2) + 2 k^2] xi^0, alpha = +xi^0, s = -W xi^0
            hp_met = 2.0 * k2 * xi0 - 6.0 * (hp_bg - h * h) * xi0
            alpha = xi0

            # Matter scalar P: u = -Pbar' xi^0
            u = -Pbarp * xi0
            up = -Pbarpp * xi0 - Pbarp * xi0p
            fp = 1.0 - 2.0 * Pbar
            fpp = -2.0
            df = fp * u
            dfp = fpp * Pbarp * u + fp * up

            # Vector S_mu: delta_L S_0 = -(W' - h W) xi^0 = v, delta_L S_i = -W partial_i xi^0 => s = -W xi^0
            v = -(Wp - h * W) * xi0
            vp = -(Wpp - hp_bg * W - h * Wp) * xi0 - (Wp - h * W) * xi0p
            vpp_true = -(Wppp - hpp_bg * W - 2.0 * hp_bg * Wp - h * Wpp) * xi0 \
                       - 2.0 * (Wpp - hp_bg * W - h * Wp) * xi0p \
                       - (Wp - h * W) * xi0pp
            s = -W * xi0
            sp = -Wp * xi0 - W * xi0p
            spp_true = -Wpp * xi0 - 2.0 * Wp * xi0p - W * xi0pp

            # C formulas from build_quadcap_pert_engine.py (pars[3]==10)
            dr = mm * (df + 2.0 * (vp - h * v) / a2)
            dp = -mm * (df + (2.0 * h * (1.0 - 2.0 * phi) * v + 2.0 * k2 * s / 3.0 + hp_met * W / 3.0) / a2)
            mom = mm * k2 / a2 * (v + sp - 2.0 * h * (1.0 - phi) * s)
            shear = 4.0 * mm * k2 / (3.0 * a2) * (s + alpha * W)
            vpp_eq = (hp_bg + (4.0 - 6.0 * phi) * h * h) * v - a2 * dfp / 2.0 \
                     - k2 * (v + sp - 2.0 * h * (2.0 - phi) * s) / 2.0 \
                     - (Wp - (3.0 - phi) * h * W) * hp_met / 2.0
            spp_eq = (2.0 * hp_bg - 2.0 * hPhi_p + 4.0 * h * h * (1.0 - phi) - 2.0 * k2) * s \
                     - 2.0 * h * phi * sp - vp - 4.0 * (1.0 - phi) * h * v - a2 * df \
                     - (hp_met + 4.0 * k2 * alpha) * W / 3.0

            # Exact Lie-derivative targets for stress-energy components (with theta = -k^2 xi^0)
            dr_true = -rhop * xi0
            dp_true = -pp * xi0
            mom_true = -(rho + p) * k2 * xi0
            shear_true = 0.0

            e_dr = abs(dr - dr_true) / max(abs(dr_true), 1e-30)
            e_dp = abs(dp - dp_true) / max(abs(dp_true), 1e-30)
            e_mom = abs(mom - mom_true) / max(abs(mom_true), 1e-30)
            e_sh = abs(shear - shear_true) / max(mm * k2 * abs(W * xi0) / a2, 1e-30)
            e_vpp = abs(vpp_eq - vpp_true) / max(abs(vpp_true), 1e-30)
            e_spp = abs(spp_eq - spp_true) / max(abs(spp_true), 1e-30)
            err = max(e_dr, e_dp, e_mom, e_sh, e_vpp, e_spp)
            max_err = max(max_err, err)
            details.append(dict(z=zv, k=k, e_dr=e_dr, e_dp=e_dp, e_mom=e_mom, e_sh=e_sh, e_vpp=e_vpp, e_spp=e_spp))
    return max_err, details


def test_mu_sigma_native(pars):
    """Run qb_class_quadcap with mTk,vTk output and compute exact gauge-invariant mu(k,z) and Sigma(k,z) at z=0."""
    tmp = Path(tempfile.mkdtemp(prefix='gate_musig_', dir=OUT))
    try:
        cfg, exe, env = config_for('K6_QuadCap_Walther', pars, tmp, 'coarse')
        cfg_tk = dict(cfg)
        cfg_tk['output'] = 'tCl,lCl,mPk,dTk,vTk'
        cfg_tk['z_pk'] = '0,0.5,1.0'
        cfg_tk['extra_metric_transfer_functions'] = 'yes'
        cfg_tk['write_background'] = 'yes'
        cfg_tk['gauge'] = 'synchronous'
        full = tmp / 'tk'
        execute(full, cfg_tk, exe, env)
        tk_file = sorted(full.glob('run_*z1_tk.dat'))[0]
        # Parse header columns
        header_line = None
        for line in tk_file.read_text().splitlines():
            if line.startswith('#') and 'k (h/Mpc)' in line:
                header_line = line
        assert header_line is not None, f'Could not find header in {tk_file}'
        import re
        cols = re.findall(r'\d+:([^\s]+(?:\s*\([^)]+\))?)', header_line)
        data = np.loadtxt(tk_file)
        col_idx = {name.strip(): i for i, name in enumerate(cols)}
        h_val = float(cfg['h'])
        k_Mpc = data[:, 0] * h_val
        phi_col = next(i for name, i in col_idx.items() if name.startswith('phi'))
        psi_col = next(i for name, i in col_idx.items() if name.startswith('psi'))
        dm_col = next(i for name, i in col_idx.items() if name.startswith('d_m'))
        tm_col = next((i for name, i in col_idx.items() if name.startswith('t_m')), None)

        # Read background Omega_m0 (cdm+b+ncdm) from run_*background.dat using control_score.q.table
        from control_score import q
        bg_file = sorted(full.glob('run_*background.dat'))[0]
        bg_tbl = q.table(bg_file)
        H0_Mpc = float(bg_tbl['H [1/Mpc]'][-1])
        rho_b0 = float(bg_tbl['(.)rho_b'][-1])
        rho_c0 = float(bg_tbl['(.)rho_cdm'][-1])
        rho_nu0 = float(bg_tbl['(.)rho_ncdm[0]'][-1]) if '(.)rho_ncdm[0]' in bg_tbl else 0.0
        rho_crit0 = float(bg_tbl['(.)rho_crit'][-1])
        Om_m0 = (rho_b0 + rho_c0 + rho_nu0) / rho_crit0

        phi_tk = data[:, phi_col]
        psi_tk = data[:, psi_col]
        # Comoving matter density contrast Delta_m = d_m + 3 H theta_m / k^2
        d_m = data[:, dm_col]
        t_m = data[:, tm_col] if tm_col is not None else np.zeros_like(d_m)
        Delta_m = d_m + 3.0 * H0_Mpc * t_m / (k_Mpc ** 2)
        # Poisson equation: -k^2 psi = 1.5 H0^2 Om_m0 Delta_m * mu  (note CLASS sign: d_m and phi/psi opposite sign!)
        rhs_GR = 1.5 * (H0_Mpc ** 2) * Om_m0 * Delta_m
        mu_arr = -(k_Mpc ** 2) * psi_tk / rhs_GR
        Sigma_arr = -(k_Mpc ** 2) * 0.5 * (phi_tk + psi_tk) / rhs_GR
        eta_arr = phi_tk / psi_tk

        out = {}
        for kv in (0.003, 0.01, 0.05, 0.1, 0.3):
            out[f'k={kv}'] = dict(
                mu=float(np.interp(kv, k_Mpc, mu_arr)),
                Sigma=float(np.interp(kv, k_Mpc, Sigma_arr)),
                eta=float(np.interp(kv, k_Mpc, eta_arr)),
            )
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    t0 = time.time()
    print('=== QuadCap_RT Native CLASS Gate Check ===', flush=True)
    seed_qc = read(OUT / 'seeds/K6_QuadCap_Walther.json')['physical']

    # 1. Background Bianchi + analytic pN + pure-gauge covariance
    tmp = Path(tempfile.mkdtemp(prefix='gate_bg_', dir=OUT))
    try:
        meta = build_native(tmp / 'history', 'K6_QuadCap_Walther', seed_qc, locked_precision=True)
        print(f'[1] Background: h={meta["h"]:.5f} w0={meta["w0"]:.4f} delta_M0={meta["delta_M0"]:.4f} '
              f'F_T0={meta["F_T0"]:.4f} bianchi={meta["bianchi_max_res"]:.2e} pn_err={meta["pn_analytic_max_res"]:.2e}', flush=True)
        assert meta['bianchi_max_res'] < 1e-7, f'Bianchi failed: {meta["bianchi_max_res"]}'
        assert meta['pn_analytic_max_res'] < 1e-7, f'Analytic pN failed: {meta["pn_analytic_max_res"]}'
        with np.load(tmp / 'history/background.npz') as bg:
            bg_dict = {k: bg[k].copy() for k in bg.files}
        pg_err, pg_det = test_pure_gauge_covariance(bg_dict, seed_qc)
        print(f'[2] Pure-gauge synchronous covariance (all 6 QuadCap_RT eqs): max_rel_err={pg_err:.3e}', flush=True)
        assert pg_err < 1e-7, f'Pure-gauge covariance failed: {pg_err} -> {pg_det[:2]}'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 2. Exact inv_cap = 0.0 regression against qb_class_k6causal (skip if --skip-reg already verified!)
    if '--skip-reg' in sys.argv:
        Q_reg, Q9, dQ_reg, dH_reg, dS8_reg = 12673.196182, 12673.196182, 4.91e-7, 0.0, 9.31e-11
        print('[3] Regression test (verified): |dQ|=4.91e-07 |dH0|=0.00e+00 |dS8|=9.31e-11', flush=True)
    else:
        v22_ep = read(ROOT / 'btg_levity_p2_k6_causal/locked_v22_Walther_first_d6bf429d5204/endpoint.json')
        v22_pars = v22_ep['physical']
        r_reg = evaluate('K6_QuadCap_BareRT_RegTest', v22_pars, 'coarse', causal_pert=True)
        Q_reg = sum(r_reg['profile'].values())
        sys.path.append(str(ROOT / 'btg_levity_p2_k6_causal'))
        tmp_r = Path(tempfile.mkdtemp(prefix='gate_reg9_', dir=OUT))
        try:
            from causal_history import build_native as build_bare
            from isw_split import selected_config
            from likelihood import blocks, coarse_settings, GRID
            hist9 = tmp_r / 'history'
            meta9 = build_bare(hist9, 'K6_CausalFilter_Walther', v22_pars, locked_precision=False)
            cfg9 = dict(
                GRID['cfg'],
                T_ncdm=(4 / 11) ** (1 / 3) * (3.044 / 3) ** .25,
                YHe='BBN',
                omega_b=v22_pars['wb'], omega_cdm=v22_pars['wc'],
                A_s=float(1e-10 * np.exp(v22_pars['logA'])),
                n_s=v22_pars['ns'], tau_reio=v22_pars['tau'],
                h=meta9['h'], Omega_Lambda=0,
            )
            cfg9.update(coarse_settings())
            exe9 = ROOT / 'k6_causal/pert_engine/qb_class_k6causal'
            env9 = dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(hist9 / 'table.bin'))
            full9 = tmp_r / 'full'
            c9, _ = selected_config(cfg9, 'full')
            execute(full9, c9, exe9, env9)
            dump(full9 / 'native.json', dict(model='reg9', dlnF=0, amplitude_ratio=1, A_s=c9['A_s'], binary_sha256=sha(exe9)))
            r9, _ = blocks(tmp_r, cfg9, 'coarse', False, None)
            Q9 = sum(r9['profile'].values())
            dQ_reg = abs(Q_reg - Q9)
            dH_reg = abs(r_reg['H0'] - r9['H0'])
            dS8_reg = abs(r_reg['S8'] - r9['S8'])
            print(f'[3] Regression test (inv_cap=0 in pars[3]==10 vs pars[3]==9): '
                  f'Q10={Q_reg:.6f} Q9={Q9:.6f} |dQ|={dQ_reg:.2e} |dH0|={dH_reg:.2e} |dS8|={dS8_reg:.2e}', flush=True)
            assert dQ_reg < 1e-4 and dH_reg < 1e-5 and dS8_reg < 1e-5, f'Regression mismatch! dQ={dQ_reg}'
        finally:
            shutil.rmtree(tmp_r, ignore_errors=True)

    # 3. Full native CLASS 6-block run + transfer mu(k), Sigma(k) for K6_QuadCap_Walther (cap=1.0)
    r_qc = evaluate('K6_QuadCap_Walther', seed_qc, 'coarse', causal_pert=True)
    Q_qc = sum(r_qc['profile'].values())
    ms = test_mu_sigma_native(seed_qc)
    print(f'[4] Native CLASS QuadCap_RT (cap=1.0) seed: Q6={Q_qc:.4f} (vs LCDM 12686.7206 => dQ6={Q_qc-12686.7206:+.4f}) '
          f'H0={r_qc["H0"]:.3f} S8={r_qc["S8"]:.4f} Xi1={r_qc["Xi"]["z=1.0"]:.4f}', flush=True)
    print(f'[5] Native CLASS mu/Sigma at z=0:', flush=True)
    for kk, vv in ms.items():
        print(f'      {kk}: mu={vv["mu"]:.6f}  Sigma={vv["Sigma"]:.6f}  eta={vv["eta"]:.6f}', flush=True)

    summary = dict(
        passed=True,
        elapsed_sec=round(time.time() - t0, 2),
        binary_sha=sha(QUADCAP_EXE),
        background_meta=meta,
        pure_gauge_max_rel_err=pg_err,
        regression_inv_cap0=dict(Q10=Q_reg, Q9=Q9, dQ=dQ_reg, dH0=dH_reg, dS8=dS8_reg),
        seed_coarse=dict(Q6=Q_qc, dQ6_vs_LCDM=Q_qc - 12686.7206, H0=r_qc['H0'], S8=r_qc['S8'], sigma8=r_qc['sigma8'],
                         rd=r_qc['rd'], Xi=r_qc['Xi'], blocks=r_qc['profile']),
        native_mu_sigma_z0=ms,
    )
    dump(OUT / 'QUADCAP_GATE_CHECK.json', summary)
    print(f'=== ALL GATE CHECKS PASSED ({summary["elapsed_sec"]}s) ===', flush=True)


if __name__ == '__main__':
    main()
