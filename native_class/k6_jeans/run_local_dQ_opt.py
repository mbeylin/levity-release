"""Re-optimize & lock the local peak-background-split closure (Claude Sec 3.4 #3) using qb_class_k6pert.

Warm-starts from K6_Jeans_Walther's converged homogeneous optimum so we obtain the exact
re-optimized six-block locked score (not overstated by evaluating at the homogeneous point!).
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'CEL_NATIVE_THREADS'):
    os.environ[key] = '1'
os.nice(12)

import sys, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from local import read, dump
from fitting import names, encode, decode, steps, AXES
from likelihood import evaluate
from run_k6_jeans_q6 import run_locked_point

model = 'K6_Jeans_Walther'
pb = OUT / 'pert_engine/qb_class_k6pert'
dst = OUT / 'fits/K6_Jeans_Walther_localdQ_Q6_first'
dst.mkdir(parents=True, exist_ok=True)

warm = read(OUT / 'fits/K6_Jeans_Walther_Q6_first/optimizer.json')['best']['physical']
ns = names(model)
scale = steps(model)
x0 = encode(model, warm)
lower, upper = np.array([AXES[k][1:] for k in ns]).T

t0 = time.time()
best = None
def obj(u):
    global best
    p = decode(model, x0 + u * scale)
    try:
        r = evaluate(model, p, 'coarse', pert_binary=pb)
    except ArithmeticError as exc:
        return 1e12
    val = sum(r['profile'].values())
    if best is None or val < best['Q']:
        best = dict(Q=val, physical=p, point_key=r['key'])
    with (dst / 'evaluations.jsonl').open('a') as log:
        print(json.dumps(dict(value=val, point=r['key'])), file=log)
    return val

sol = minimize(
    obj, np.zeros(len(ns)), method='COBYQA',
    bounds=np.c_[(lower - x0) / scale, (upper - x0) / scale],
    options=dict(maxfev=120, maxiter=2000, initial_tr_radius=0.18, final_tr_radius=0.008),
)
res = dict(model=model, closure='local_dQ', converged=bool(sol.status == 0 and sol.success and best and sol.fun < 1e12),
           nfev=int(sol.nfev), best=best, elapsed_min=round((time.time() - t0) / 60.0, 2))
dump(dst / 'optimizer.json', res)
print(f'[local_dQ fit] DONE ({res["elapsed_min"]:.1f}m) conv={res["converged"]} Q_coarse={best["Q"]:.4f}', flush=True)

# Immediately lock the re-optimized local_dQ endpoint with full precision + 4-replica marginalization!
ep = run_locked_point('K6_Jeans_Walther_localdQ_opt', model, best['physical'], pert_binary=pb, extra_meta=dict(closure='local_dQ_reopt'))
q6 = sum(ep['profile'].values())
qm = sum(ep['marginal'].values())
print(f'[local_dQ LOCKED] Q6={q6:.4f} (marg={qm:.4f}) dQ6={q6-12686.7206:+.4f} H0={ep["H0"]:.3f} S8={ep["S8"]:.4f} Xi1={ep["Xi"]["z=1.0"]:.4f}', flush=True)
print('  blocks:', {k: round(v, 4) for k, v in ep['profile'].items()}, flush=True)
