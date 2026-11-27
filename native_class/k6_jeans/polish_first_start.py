from pathlib import Path
#!/usr/bin/env python3
"""
Quick dedicated warm polish of K6_Jeans_Walther 'first' start (uncontended CPU)
to close the two-start locked Q6 spread below the strict 0.05 Q publication threshold,
and update K6_JEANS_Q6_CERTIFICATION_SUMMARY.json with both the polished spread and
the locked re-optimized local-dQ row (K6_Jeans_Walther_localdQ_opt).
"""
import glob
import json
import os
import sys
import time
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "native_class/k6_jeans"))
os.environ["LEVITY_WORKER"] = "polish_Walther_first"

from local import OUT, read, dump
from fitting import names, encode, decode, steps, AXES
from likelihood import evaluate
from run_k6_jeans_q6 import run_locked_point, summarize_all


def main():
    t0 = time.time()
    model = "K6_Jeans_Walther"
    opt_p = OUT / "fits" / f"{model}_Q6_first" / "optimizer.json"
    prev = read(opt_p)
    warm = prev["best"]["physical"]
    print(f"[polish] Starting warm polish of {model} first from Q={prev['best']['Q']:.4f}", flush=True)

    ns = names(model)
    scale = steps(model)
    x0 = encode(model, warm)
    lower, upper = np.array([AXES[k][1:] for k in ns]).T
    best = dict(prev["best"])
    dst = OUT / "fits" / f"{model}_Q6_first"

    def objective(u):
        nonlocal best
        p = decode(model, x0 + u * scale)
        try:
            r = evaluate(model, p, "coarse")
        except ArithmeticError as exc:
            return 1e12
        val = sum(r["profile"].values())
        if val < best["Q"]:
            best = dict(Q=val, physical=p, point_key=r["key"])
        with (dst / "evaluations_polish.jsonl").open("a") as log:
            print(json.dumps(dict(value=val, point=r["key"])), file=log)
        return val

    sol = minimize(
        objective,
        np.zeros(len(ns)),
        method="COBYQA",
        bounds=np.c_[(lower - x0) / scale, (upper - x0) / scale],
        options=dict(maxfev=90, maxiter=1500, initial_tr_radius=0.18, final_tr_radius=0.0025),
    )
    print(f"[polish] COBYQA done ({(time.time()-t0)/60:.1f}m): status={sol.status} nfev={sol.nfev} best_Q={best['Q']:.4f}", flush=True)
    prev["polish"] = dict(status=int(sol.status), message=str(sol.message), calls=int(sol.nfev), best=best)
    if best["Q"] < prev["best"]["Q"]:
        prev["best_pre_polish"] = prev["best"]
        prev["best"] = best
    dump(opt_p, prev)

    # Lock the polished first endpoint
    t1 = time.time()
    r_first = run_locked_point("K6_Jeans_Walther_first", model, prev["best"]["physical"])
    q_first = sum(r_first["profile"].values())
    print(f"[polish] Locked polished first ({(time.time()-t1)/60:.1f}m): Q6={q_first:.4f} H0={r_first['H0']:.3f} S8={r_first['S8']:.4f}", flush=True)

    # Re-run summarize_all and append K6_Jeans_Walther_localdQ_opt row if not already present
    summarize_all()
    sum_p = OUT / "K6_JEANS_Q6_CERTIFICATION_SUMMARY.json"
    summary = read(sum_p)
    lcdm_q = summary["rows"][0]["Q6"]
    loc_eps = sorted(glob.glob(str(OUT / "locked_K6_Jeans_Walther_localdQ_opt_*" / "endpoint.json")))
    if loc_eps and not any(r["label"] == "K6_Jeans_Walther_localdQ_opt" for r in summary["rows"]):
        ep = read(loc_eps[-1])
        q6 = sum(ep["profile"].values())
        q6m = sum(ep["marginal"].values())
        h = ep["history"]
        summary["rows"].append(dict(
            label="K6_Jeans_Walther_localdQ_opt",
            k=6,
            Q6=round(q6, 4),
            Q6_marginal=round(q6m, 4),
            dQ6=round(q6 - lcdm_q, 4),
            dBIC6=round(q6 - lcdm_q, 4),
            locked_spread=None,
            H0=round(ep["H0"], 3),
            S8=round(ep["S8"], 4),
            sigma8=round(ep["sigma8"], 4),
            rd=round(ep["rd"], 3),
            w0=round(h["w0"], 4),
            Xi1=round(ep["Xi"]["z=1.0"], 4),
            p0=round(h["p0"], 4),
            z_peak=round(h["z_peak"], 3),
            M_RT2_over_H02=round(h["M_RT2_over_H02"], 4),
            blocks_profile={k: round(v, 4) for k, v in ep["profile"].items()},
            physical=ep["physical"],
        ))
        dump(sum_p, summary)
    for r in summary["rows"]:
        if r["label"] == "K6_Jeans_Walther":
            print(f"[polish] FINAL K6_Jeans_Walther Q6={r['Q6']:.4f} locked_spread={r['locked_spread']}", flush=True)


if __name__ == "__main__":
    main()
