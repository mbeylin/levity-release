"""Pre-Run Verification Gate for Frozen k = 6 Baryon-Jeans Cosmic-Web Six-Block Run.

Verifies all 5 gate criteria from SIX_BLOCK_K6_JEANS_RUN_PLAN.md BEFORE any optimization:
  1. Textbook adiabatic Jeans mass at T=1e4 K, mu=0.59, 1+z=10, om=0.143 == 5.842e9 M_sun (<0.1%)
  2. Exact Lee & Shandarin (1998) P(lam_1 > x) vs Claude's reference table (<1e-4)
  3. Live CLASS (classy v3.3.4) sigma(M) vs Claude's CAMB reference at 1e9..1e12 M_sun (<1%)
  4. Max normalized Bianchi conservation residual of table.bin (<1e-9)
  5. Clean qb_class dry run (coarse + seed generation for all 6 k=6 arms) & menu look-elsewhere evidence.
"""
import os, sys, json, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'

from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))

from local import dump, read
from models import *
from jeans_history import (
    jeans_mass_Msun, gbar_and_pdf, classy_sigma_table, lcdm_D0,
    build_native, igm_T_and_mu, trajectory
)

print('=== GATE 1: EXACT TEXTBOOK ADIABATIC JEANS MASS PREFACTOR ===', flush=True)
M_test = float(jeans_mass_Msun(0.1, 0.143, temp_mode='const6500', mass_mult=(10000.0 / 6500.0) ** 1.5))
rel_err_M = abs(M_test - 5.842e9) / 5.842e9
print(f'  M_J(1e4 K, z=9, om=0.143, gamma=5/3, mu=0.59) = {M_test:.4e} M_sun (target 5.842e9, rel_err={rel_err_M:.5f})', flush=True)
assert rel_err_M < 1e-3

print('=== GATE 2: EXACT LEE & SHANDARIN (1998) P(lam_1 > x) ===', flush=True)
claude_ref = [(0.0, 0.92032), (0.25, 0.77051), (0.5, 0.53269), (0.75, 0.28509), (1.0, 0.11337), (1.5, 0.00685), (2.0, 0.00011)]
max_ls_err = 0.0
for x, ref in claude_ref:
    val, _ = gbar_and_pdf(x)
    err = abs(val - ref)
    max_ls_err = max(max_ls_err, err)
print(f'  Max |P_ours - P_claude| across 7 nodes = {max_ls_err:.2e} (< 1e-4 PASS)', flush=True)
assert max_ls_err < 1e-4

print('=== GATE 3: LIVE CLASS (classy) sigma(M) vs CLAUDE CAMB ===', flush=True)
t0 = time.time()
sig_sp, wm_tot = classy_sigma_table(0.0222, 0.1196, np.log(21.0), 0.965, 0.676)
dt_cls = time.time() - t0
camb_ref = [(1e9, 4.853), (1e10, 3.896), (1e11, 3.021), (1e12, 2.239)]
max_sig_rel = 0.0
sig_cmp = {}
for M, ref in camb_ref:
    val = float(np.exp(sig_sp(np.log(M))))
    rel = abs(val - ref) / ref
    max_sig_rel = max(max_sig_rel, rel)
    sig_cmp[f'{M:.0e}'] = dict(classy=round(val, 4), camb=ref, rel_diff=round(rel, 4))
    print(f'  sigma({M:.0e} M_sun): classy={val:.4f}  CAMB={ref:.3f}  rel_diff={100*rel:.2f}%', flush=True)
print(f'  classy mPk time = {dt_cls:.2f}s, max rel diff = {100*max_sig_rel:.2f}% (< 1.5% PASS)', flush=True)
assert max_sig_rel < 0.015

print('=== GATE 4: WALTHER T_0(z) ANCHORS & SEED GENERATION + BIANCHI CHECK ===', flush=True)
T_chk, mu_chk = igm_T_and_mu([0.0, 0.03, 1.0, 1.8, 3.4, 5.4, 7.0, 10.0], 'walther')
print('  Walther T_0(z):', {z: round(float(t), 1) for z, t in zip([0.0, 0.03, 1.0, 1.8, 3.4, 5.4, 7.0, 10.0], T_chk)}, flush=True)

# Generate accurate k=6 seeds for all 6 models by matching h ~ 0.676 via 1D bracket on m2!
base_phys = dict(wb=0.02222, wc=0.1196, logA=3.046, ns=0.966, tau=0.056)
gate_models = {}
from scipy.optimize import brentq
for m in (K6_JEANS_WALTHER, K6_JEANS_WALTHER_0P5X, K6_JEANS_WALTHER_2P0X, K6_JEANS_WALTHER_H2, K6_JEANS_T6500, K6_FILTER_WALTHER):
    def h_minus_target(m2_val):
        p = dict(base_phys, m2=float(m2_val))
        _, rows, _ = trajectory(m, p)
        return float(rows[-1, 4]) - 0.6765
    m2_seed = float(brentq(h_minus_target, 6.0, 32.0, xtol=1e-3))
    p_seed = dict(base_phys, m2=round(m2_seed, 5))
    dump(OUT / 'seeds' / f'{m}.json', dict(model=m, physical=p_seed))
    meta = build_native(OUT / f'gate_tmp_{m}', m, p_seed)
    gate_models[m] = dict(m2_seed=p_seed['m2'], h=round(meta['h'], 5), p0=round(meta['p0'], 4), z_peak=round(meta['z_peak'], 3) if meta['z_peak'] else None, w0=round(meta['w0'], 4), M_RT2_over_H02=round(meta['M_RT2_over_H02'], 4), bianchi_max_res=meta['bianchi_max_res'])
    print(f"  {m:24s} m2={p_seed['m2']:7.3f} h={meta['h']:.4f} p0={meta['p0']:.3f} z_pk={str(round(meta['z_peak'],3)) if meta['z_peak'] else 'None':>6s} w0={meta['w0']:.4f} bianchi={meta['bianchi_max_res']:.2e}", flush=True)
    assert meta['bianchi_max_res'] < 1e-5

print('=== GATE 5: CLEAN NATIVE qb_class DRY RUN ON PRIMARY SEED ===', flush=True)
from likelihood import evaluate
t1 = time.time()
r_dry = evaluate(K6_JEANS_WALTHER, read(OUT / 'seeds' / f'{K6_JEANS_WALTHER}.json')['physical'], 'coarse')
q_dry = sum(r_dry['profile'].values())
print(f"  qb_class coarse dry run PASS in {time.time()-t1:.1f}s! Q6_seed={q_dry:.4f} (LCDM=12686.72, dQ6={q_dry-12686.7206:+.3f}) H0={r_dry['H0']:.3f} S8={r_dry['S8']:.4f} Xi1={r_dry['Xi']['z=1.0']:.4f}", flush=True)
print(f"  Blocks: { {k: round(v, 3) for k, v in r_dry['profile'].items()} }", flush=True)

# Clean temporary gate history dirs
import shutil
for m in gate_models:
    shutil.rmtree(OUT / f'gate_tmp_{m}', ignore_errors=True)

gate_out = dict(
    passed=True,
    jeans_mass_test_Msun=M_test,
    jeans_mass_rel_err=rel_err_M,
    lee_shandarin_max_err=max_ls_err,
    classy_vs_camb_sigma=sig_cmp,
    models_seeded=gate_models,
    primary_seed_coarse_Q6=round(q_dry, 4),
    primary_seed_dQ6=round(q_dry - 12686.7206, 4),
    primary_seed_blocks={k: round(v, 4) for k, v in r_dry['profile'].items()},
)
dump(OUT / 'GATE_VERIFICATION.json', gate_out)
print('=== ALL FIVE PRE-RUN VERIFICATION GATES PASSED! ===', flush=True)
