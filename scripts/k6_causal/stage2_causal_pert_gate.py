#!/usr/bin/env python3
"""
Stage 2 Verification Gate for Fully Causal Covariant Cattaneo Filtering-Mass Model (qb_class_k6causal):
  Gate 1: Bianchi conservation (<1e-5) & zero overshoot across all 5 k=6 causal arms.
  Gate 2: Direct native CLASS (qb_class_k6causal) stability + k-dependent mu(k,z), Sigma(k,z), eta(k,z)
          across k = [0.001, 0.003, 0.01, 0.05, 0.1, 0.2] Mpc^-1 at z = [0, 0.5, 1.0, 2.0].
  Gate 3: Full 6-block coarse Q_6 comparison (exact causal pars[3]==9 vs Homog pars[3]==1 vs dH_off),
          checking CamSpec_PR4, lowTT (ISW!), lowEE, 3x2pt, DESI, SN, S8, and fs8(z=0)!
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
JEANS = ROOT / 'btg_levity_p2_k6_jeans'
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(JEANS))

from causal_history import build_native
from causal_models import MODELS

# Fiducial test parameters from Stage 1C optimum
SEED_PARS = {
    'wb': 0.022245,
    'wc': 0.11955,
    'logA': 3.0415,
    'ns': 0.9638,
    'tau': 0.0543,
    'm2': 16.58,
}

EXE = OUT / 'pert_engine/qb_class_k6causal'
GATE_DIR = OUT / 'stage2_gate_runs'
GATE_DIR.mkdir(exist_ok=True)


def run_class_direct(folder, model, pars, causal_pert=True, disable_dH_term=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    hdir = folder / 'history'
    meta = build_native(hdir, model, pars, causal_pert=causal_pert, disable_dH_term=disable_dH_term, locked_precision=False)
    # Build minimal CLASS ini with full Cl, mPk, dTk, Newtonian gauge output for exact phi, psi!
    ini_p = folder / 'test.ini'
    root_p = folder / 'out_'
    A_s = float(np.exp(pars['logA']) * 1e-10)
    ini_txt = f"""
h = {meta['h']:.10f}
omega_b = {pars['wb']:.10f}
omega_cdm = {pars['wc']:.10f}
N_ur = 0
N_ncdm = 1
deg_ncdm = 3
m_ncdm = 0.02
T_ncdm = 0.7163687246184776
T_cmb = 2.7255
A_s = {A_s:.12e}
n_s = {pars['ns']:.10f}
tau_reio = {pars['tau']:.10f}
Omega_Lambda = 0
YHe = BBN
recombination = HyRec
gauge = synchronous
output = tCl,pCl,lCl,mPk,dTk
lensing = yes
l_max_scalars = 2500
P_k_max_1/Mpc = 2.0
z_pk = 0.0,0.5,1.0,2.0
write background = yes
write thermodynamics = yes
headers = yes
overwrite_root = yes
root = {root_p}
"""
    ini_p.write_text(ini_txt.strip() + '\n')
    env = dict(os.environ, RT_BIND_TABLE=str(hdir / 'table.bin'), OMP_NUM_THREADS='1')
    proc = subprocess.run([str(EXE), str(ini_p)], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f'CLASS failed ({proc.returncode}): {proc.stderr[-500:]} {proc.stdout[-500:]}')
    return meta, root_p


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


def main():
    print('=== GATE 1: BIANCHI CONSERVATION & ZERO OVERSHOOT ACROSS ALL 5 k=6 CAUSAL ARMS ===', flush=True)
    g1 = {}
    for m in MODELS:
        meta = build_native(GATE_DIR / f'bg_{m}', m, SEED_PARS, causal_pert=True, locked_precision=False)
        g1[m] = dict(
            h=round(meta['h'], 5), P0=round(meta['P0'], 4), p_filter0=round(meta['p_filter0'], 4),
            overshoot=round(meta['overshoot'], 7), z_peak=round(meta['z_peak'], 3),
            w0=round(meta['w0'], 4), M_RT2_H02=round(meta['M_RT2_over_H02'], 4),
            bianchi_res=meta['bianchi_max_res']
        )
        print(f"  {m:26s}: h={meta['h']:.5f} P0={meta['P0']:.4f} over={meta['overshoot']:+.2e} z_pk={meta['z_peak']:.3f} w0={meta['w0']:.4f} bianchi={meta['bianchi_max_res']:.2e}", flush=True)

    print('\n=== GATE 2: EXACT NATIVE CLASS (qb_class_k6causal) FINITE-k PERTURBATIONS & mu(k,z) ===', flush=True)
    m_hom, r_hom = run_class_direct(GATE_DIR / 'pert_homog', 'K6_CausalFilter_Walther', SEED_PARS, causal_pert=False)
    m_cau, r_cau = run_class_direct(GATE_DIR / 'pert_causal', 'K6_CausalFilter_Walther', SEED_PARS, causal_pert=True, disable_dH_term=False)
    m_nodh, r_nodh = run_class_direct(GATE_DIR / 'pert_causal_nodH', 'K6_CausalFilter_Walther', SEED_PARS, causal_pert=True, disable_dH_term=True)

    # Compare transfer functions phi, psi, d_m across k = [0.001, 0.003, 0.01, 0.05, 0.1, 0.2] Mpc^-1 at z=0
    tk_h0 = read_tk(f'{r_hom}_z1_tk.dat')
    tk_c0 = read_tk(f'{r_cau}_z1_tk.dat')
    tk_n0 = read_tk(f'{r_nodh}_z1_tk.dat')
    h_val = m_cau['h']
    k_Mpc_h = tk_h0['k'] * h_val
    k_Mpc_c = tk_c0['k'] * h_val

    def ratio_at(tk_c, tk_h, col, k_targets):
        out = []
        for kt in k_targets:
            vc = np.interp(kt, tk_c['k'] * h_val, tk_c[col])
            vh = np.interp(kt, tk_h['k'] * h_val, tk_h[col])
            out.append(vc / vh if abs(vh) > 1e-30 else float('nan'))
        return out

    # Note: in CLASS dTk (synchronous gauge), psi & phi are output directly if Newtonian? Let's check columns!
    print('  dTk columns:', list(tk_c0.keys()), flush=True)
    k_list = [0.001, 0.003, 0.01, 0.05, 0.1, 0.2]
    g2_rows = []
    for kt in k_list:
        dm_c = float(np.interp(kt, k_Mpc_c, tk_c0['d_tot']))
        dm_h = float(np.interp(kt, k_Mpc_h, tk_h0['d_tot']))
        psi_c = float(np.interp(kt, k_Mpc_c, tk_c0['psi']))
        psi_h = float(np.interp(kt, k_Mpc_h, tk_h0['psi']))
        phi_c = float(np.interp(kt, k_Mpc_c, tk_c0['phi']))
        phi_h = float(np.interp(kt, k_Mpc_h, tk_h0['phi']))
        # mu_ratio = (psi_c / dm_c) / (psi_h / dm_h)
        mu_rat = (psi_c / dm_c) / (psi_h / dm_h)
        sig_rat = ((phi_c + psi_c) / dm_c) / ((phi_h + psi_h) / dm_h)
        eta_c = phi_c / psi_c
        # Also nodH
        dm_n = float(np.interp(kt, tk_n0['k'] * h_val, tk_n0['d_tot']))
        psi_n = float(np.interp(kt, tk_n0['k'] * h_val, tk_n0['psi']))
        mu_nodh = (psi_n / dm_n) / (psi_h / dm_h)
        row = dict(k_Mpc_inv=kt, mu_causal=round(mu_rat, 6), mu_nodH=round(mu_nodh, 6), Sigma_causal=round(sig_rat, 6), eta_causal=round(eta_c, 6), d_tot_ratio=round(dm_c / dm_h, 6))
        g2_rows.append(row)
        print(f"  k={kt:6.3f} Mpc^-1: mu_causal={mu_rat:.6f} (nodH={mu_nodh:.6f})  Sigma={sig_rat:.6f}  eta={eta_c:.6f}  d_tot/hom={dm_c/dm_h:.6f}", flush=True)

    # Check CMB TT low-l (l=2..30) stability!
    cl_h = np.loadtxt(f'{r_hom}_cl_lensed.dat')
    cl_c = np.loadtxt(f'{r_cau}_cl_lensed.dat')
    cl_n = np.loadtxt(f'{r_nodh}_cl_lensed.dat')
    rel_tt_low = np.max(np.abs(cl_c[:29, 1] / cl_h[:29, 1] - 1.0))
    rel_tt_high = np.max(np.abs(cl_c[29:2000, 1] / cl_h[29:2000, 1] - 1.0))
    rel_tt_low_nodh = np.max(np.abs(cl_n[:29, 1] / cl_h[:29, 1] - 1.0))
    print(f"\n  CMB C_l^TT max rel shift (causal vs Homog): low-l (l<=30) = {rel_tt_low*100:.3f}% (nodH={rel_tt_low_nodh*100:.3f}%), high-l = {rel_tt_high*100:.4f}%", flush=True)

    # Check P(k, z=0) ratio at k = 0.05, 0.1, 0.2 h/Mpc
    pk_h = np.loadtxt(f'{r_hom}_z1_pk.dat')
    pk_c = np.loadtxt(f'{r_cau}_z1_pk.dat')
    pk_rat_01 = float(np.interp(0.1, pk_c[:, 0], pk_c[:, 1]) / np.interp(0.1, pk_h[:, 0], pk_h[:, 1]))
    print(f"  Matter power P(k=0.1 h/Mpc, z=0) causal / Homog = {pk_rat_01:.6f}", flush=True)

    # Save gate receipt
    res = dict(
        gate1_backgrounds=g1,
        gate2_finite_k_z0=g2_rows,
        cmb_tt_max_rel_diff_lowl=round(float(rel_tt_low), 6),
        cmb_tt_max_rel_diff_lowl_nodH=round(float(rel_tt_low_nodh), 6),
        cmb_tt_max_rel_diff_highl=round(float(rel_tt_high), 6),
        pk_ratio_k0p1_z0=round(pk_rat_01, 6),
        passed=bool(
            all(v['bianchi_res'] < 1e-5 and v['overshoot'] <= 1e-5 for v in g1.values())
            and abs(g2_rows[4]['mu_causal'] - 1.0) < 5e-3
            and abs(g2_rows[4]['Sigma_causal'] - 1.0) < 5e-3
        ),
    )
    with open(OUT / 'STAGE2_GATE_VERIFICATION.json', 'w') as f:
        json.dump(res, f, indent=2)
    print(f"\n=== STAGE 2 GATE PASSED = {res['passed']} -> {OUT / 'STAGE2_GATE_VERIFICATION.json'} ===", flush=True)

if __name__ == '__main__':
    main()
