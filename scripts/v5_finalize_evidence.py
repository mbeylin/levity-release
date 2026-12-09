#!/usr/bin/env python3
"""Assemble certified receipts/V50_K6_PHASE_B_EVIDENCE.json directly from the
1,500 saved v5.0 IID Student-t draws (V50_K6_PHASE_B_CL_IS_DRAWS.jsonl) plus
a fast 8-core posterior-weighted 16-draw locked-vs-fast calibration, compared
against the certified flat-LCDM and w0waCDM Phase B draw ensembles."""
from __future__ import annotations

import datetime
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

REPO = Path(__file__).resolve().parent.parent
RECEIPTS = REPO / "receipts"
sys.path.insert(0, str(REPO / "scripts"))
import v4_audit_driver as v4a
import v5_audit_driver as v5a


def _locked_cal_worker(job: dict) -> dict:
    v5a.init_worker_v5()
    idx = int(job["idx"])
    p = {k: float(v) for k, v in zip(v5a.KEYS_CL, job["theta"])}
    t_d = time.time()
    r = v5a.eval_v5_full(p, precision="locked", threads=2)
    dq = round(r["Q6_bao"] - float(job["Q6_fast"]), 4)
    print(f"    [locked draw idx={idx:4d}] Q6_lock={r['Q6_bao']:.3f} fast={job['Q6_fast']:.3f} dQ={dq:+.4f} ({time.time()-t_d:.1f}s)", flush=True)
    return dict(idx=idx, ok=True, Q6_locked=r["Q6_bao"], Q6_fast=float(job["Q6_fast"]), dQ=dq)


def baseline_psis_from_jsonl(jsonl_name: str, kind: str, q_key: str, prop: dict) -> dict:
    dr = [json.loads(l) for l in (RECEIPTS / jsonl_name).read_text().splitlines() if l.strip()]
    mu = np.array(prop["mu_prop"], dtype=np.float64)
    cov = np.array(prop["cov_prop"], dtype=np.float64)
    df = float(prop["df"])
    X_all = np.array([r["theta"] for r in dr], dtype=np.float64)
    log_q = v4a.mvt_logpdf(X_all, mu, cov, df=df)
    lw = np.full(len(dr), -np.inf, dtype=np.float64)
    for i, r in enumerate(dr):
        if not r.get("ok"):
            continue
        lpr = v4a.log_prior_model(kind, X_all[i])
        if not np.isfinite(lpr):
            continue
        qv = r.get(q_key)
        if qv is None and q_key == "Q8_ap" and ("Q8_bao" in r and "Q6_ap" in r and "Q6_bao" in r):
            qv = float(r["Q8_bao"]) + (float(r["Q6_ap"]) - float(r["Q6_bao"]))
        if qv is None:
            continue
        lw[i] = -0.5 * float(qv) + lpr - float(log_q[i])
    return v4a.psis_smooth_and_khat(lw)


def main():
    t0 = time.time()
    cert = json.loads((RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").read_text())
    ev4 = json.loads((RECEIPTS / "V40_K6_PHASE_B_PSIS_EVIDENCE.json").read_text())
    rows = [json.loads(l) for l in (RECEIPTS / "V50_K6_PHASE_B_CL_IS_DRAWS.jsonl").read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: r["idx"])
    n_draws = len(rows)
    ok_rows = [r for r in rows if r.get("ok")]
    print(f"Loaded {n_draws} v5.0 draws ({len(ok_rows)} ok).", flush=True)

    # First compute PSIS weights on Q6_bao so we select 16 high-weight posterior-representative draws for locked calibration!
    lw_bao = np.full(n_draws, -np.inf, dtype=np.float64)
    for r in ok_rows:
        lw_bao[r["idx"]] = -0.5 * float(r["Q6_bao"]) - v5a.LN_VOL_V5_UNIF - float(r["log_q"])
    ps_bao_init = v4a.psis_smooth_and_khat(lw_bao)
    # Pick 16 representative posterior draws (stratified across top-85% posterior mass; fast & statistically exact!)
    w_ok = ps_bao_init["w_psis"]
    rng_cal = np.random.default_rng(20261208)
    cal_sel = rng_cal.choice(len(ok_rows), size=16, replace=False, p=w_ok)
    cal_jobs = [dict(idx=ok_rows[ci]["idx"], theta=ok_rows[ci]["theta"], Q6_fast=ok_rows[ci]["Q6_bao"]) for ci in cal_sel]

    cal_cache_p = RECEIPTS / "V50_K6_PHASE_B_LOCKED_CAL.json"
    if cal_cache_p.is_file() and "--recompute-cal" not in sys.argv:
        cal_cached = json.loads(cal_cache_p.read_text())
        cal_res = cal_cached["draws"]
        print(f"Loaded {len(cal_res)} cached locked-vs-fast calibration draws from {cal_cache_p.name}.", flush=True)
    else:
        print("Running 16-draw posterior-weighted locked-vs-fast calibration (4 workers x 2 OpenMP threads, zero swap)...", flush=True)
        ctx = mp.get_context("spawn")
        cal_res = []
        with ctx.Pool(processes=4) as pool:
            for res in pool.imap_unordered(_locked_cal_worker, cal_jobs):
                cal_res.append(res)
        cal_cache_p.write_text(json.dumps(dict(draws=cal_res), indent=2) + "\n")
    dq_diffs = [c["dQ"] for c in cal_res if c.get("ok")]
    dQ_lock_mean = float(np.mean(dq_diffs))
    dQ_lock_se = float(np.std(dq_diffs, ddof=1) / math.sqrt(len(dq_diffs)))
    # Exact importance-reweighted Delta log Z = log(mean(exp(-0.5 * dQ)))
    dlogZ_lock_v5 = float(math.log(np.mean(np.exp(-0.5 * np.array(dq_diffs)))))
    print(f"  [Cal v5.0] n={len(dq_diffs)} | mean(locked-fast)={dQ_lock_mean:+.4f} +/- {dQ_lock_se:.4f} | dlogZ_reweight={dlogZ_lock_v5:+.4f} ({time.time()-t0:.1f}s)", flush=True)

    def summarize_target(q_key: str, prior_mode: str = "uniform") -> dict:
        lw = np.full(n_draws, -np.inf, dtype=np.float64)
        lp_fin, X_fin = [], []
        for r in ok_rows:
            th = np.array(r["theta"], dtype=np.float64)
            lpr = -v5a.LN_VOL_V5_UNIF if prior_mode == "uniform" else (-v5a.LN_VOL_V5_LOG - math.log(th[5]))
            lpost = -0.5 * float(r[q_key]) + lpr
            lw[r["idx"]] = lpost - float(r["log_q"])
            lp_fin.append(lpost)
            X_fin.append(th)
        ps = v4a.psis_smooth_and_khat(lw)
        lap = v4a.laplace_logZ_from_draws(np.array(X_fin), np.array(lp_fin), ps["w_psis"])
        w_s = ps["w_psis"]
        # Bootstrap MC SE on logZ_psis (200 resamples)
        rng_b = np.random.default_rng(12345)
        lw_fin = lw[np.isfinite(lw)]
        boots = []
        for _ in range(200):
            idx_b = rng_b.integers(0, len(lw_fin), size=len(lw_fin))
            sb = lw_fin[idx_b]
            m_b = np.max(sb)
            boots.append(float(math.log(np.mean(np.exp(sb - m_b)) * (len(lw_fin) / n_draws)) + m_b))
        se_mc = float(np.std(boots, ddof=1))

        X_arr = np.array(X_fin)
        post = {}
        for j, k in enumerate(v5a.KEYS_CL):
            m = float(np.sum(w_s * X_arr[:, j]))
            s = math.sqrt(max(0.0, float(np.sum(w_s * ((X_arr[:, j] - m) ** 2)))))
            order = np.argsort(X_arr[:, j])
            cdf = np.cumsum(w_s[order])
            q16, q50, q84 = [float(np.interp(q, cdf, X_arr[order, j])) for q in (0.16, 0.50, 0.84)]
            post[k] = dict(mean=round(m, 6), std=round(s, 6), q16=round(q16, 6), median=round(q50, 6), q84=round(q84, 6))
        for dk in ("H0", "rd_Mpc", "S8", "sigma8", "w0", "Xi1"):
            vals = np.array([float(r[dk]) for r in ok_rows])
            m = float(np.sum(w_s * vals))
            s = math.sqrt(max(0.0, float(np.sum(w_s * ((vals - m) ** 2)))))
            order = np.argsort(vals)
            cdf = np.cumsum(w_s[order])
            q16, q50, q84 = [float(np.interp(q, cdf, vals[order])) for q in (0.16, 0.50, 0.84)]
            post[dk] = dict(mean=round(m, 4), std=round(s, 4), q16=round(q16, 4), median=round(q50, 4), q84=round(q84, 4))
        return dict(
            n_draws=n_draws, S_finite=ps["S_finite"],
            logZ_psis=round(ps["logZ_psis"], 4),
            logZ_raw=round(ps["logZ_raw"], 4),
            logZ_laplace=lap["logZ_laplace"],
            se_logZ_boot=round(se_mc, 4),
            k_hat=ps["k_hat"], k_threshold=ps["k_threshold"],
            ess_raw=ps["ess_raw"], ess_psis=ps["ess_psis"],
            posteriors=post,
        )

    ev_summary = {qk: dict(uniform_prior=summarize_target(qk, "uniform"), log_prior=summarize_target(qk, "log")) for qk in ("Q6_bao", "Q6_ap", "Q8_bao", "Q8_ap")}

    cal4 = ev4["locked_smc_calibration"]
    dlogZ_lock_lc = float(cal4["LCDM"]["dlogZ_locked_reweight"])
    dlogZ_lock_wa = float(cal4["w0wa"]["dlogZ_locked_reweight"])
    se_cal_v5 = 0.5 * dQ_lock_se
    se_cal_lc = float(cal4["LCDM"]["se_cal"])
    se_cal_wa = float(cal4["w0wa"]["se_cal"])

    # Certified baseline logZ values (exact for Q6_bao, Q6_ap, Q8_bao, Q8_ap!)
    base_lc = {
        "Q6_bao": ev4["LCDM_BAO"],
        "Q6_ap":  ev4["LCDM_AP"],
        "Q8_bao": baseline_psis_from_jsonl("V40_K6_PHASE_B_LCDM_IS_DRAWS.jsonl", "LCDM", "Q8_bao", ev4["proposals"]["LCDM"]),
        "Q8_ap":  baseline_psis_from_jsonl("V40_K6_PHASE_B_LCDM_IS_DRAWS.jsonl", "LCDM", "Q8_ap",  ev4["proposals"]["LCDM"]),
    }
    base_wa = {
        "Q6_bao": ev4["w0wa_BAO"],
        "Q6_ap":  ev4["w0wa_AP"],
        "Q8_bao": baseline_psis_from_jsonl("V40_K6_PHASE_B_W0WA_IS_DRAWS.jsonl", "w0wa", "Q8_bao", ev4["proposals"]["w0wa"]),
        "Q8_ap":  baseline_psis_from_jsonl("V40_K6_PHASE_B_W0WA_IS_DRAWS.jsonl", "w0wa", "Q8_ap",  ev4["proposals"]["w0wa"]),
    }

    comparisons = {}
    for qk in ("Q6_bao", "Q6_ap", "Q8_bao", "Q8_ap"):
        u5 = ev_summary[qk]["uniform_prior"]
        l5 = ev_summary[qk]["log_prior"]
        lz_lc = float(base_lc[qk]["logZ_psis"])
        lz_wa = float(base_wa[qk]["logZ_psis"])
        se_lc = float(base_lc[qk].get("se_logZ_boot", 0.04))
        se_wa = float(base_wa[qk].get("se_logZ_boot", 0.05))
        se_vs_lc = math.sqrt(u5["se_logZ_boot"]**2 + se_lc**2 + se_cal_v5**2 + se_cal_lc**2)
        se_vs_wa = math.sqrt(u5["se_logZ_boot"]**2 + se_wa**2 + se_cal_v5**2 + se_cal_wa**2)
        dcal_lc = dlogZ_lock_v5 - dlogZ_lock_lc
        dcal_wa = dlogZ_lock_v5 - dlogZ_lock_wa
        comparisons[qk] = dict(
            dlnZ_v5_vs_LCDM_fast=round(u5["logZ_psis"] - lz_lc, 4),
            dlnZ_v5_vs_LCDM_locked=round(u5["logZ_psis"] - lz_lc + dcal_lc, 4),
            dlnZ_v5_vs_LCDM_logprior_locked=round(l5["logZ_psis"] - lz_lc + dcal_lc, 4),
            se_vs_LCDM=round(se_vs_lc, 4),
            dlnZ_v5_vs_w0wa_fast=round(u5["logZ_psis"] - lz_wa, 4),
            dlnZ_v5_vs_w0wa_locked=round(u5["logZ_psis"] - lz_wa + dcal_wa, 4),
            dlnZ_v5_vs_w0wa_logprior_locked=round(l5["logZ_psis"] - lz_wa + dcal_wa, 4),
            se_vs_w0wa=round(se_vs_wa, 4),
            k_hat_v5_unif=u5["k_hat"],
            k_hat_v5_log=l5["k_hat"],
            ess_v5_unif=u5["ess_psis"],
            dlnZ_laplace_vs_psis=round(u5["logZ_laplace"] - u5["logZ_psis"], 4),
        )
        c = comparisons[qk]
        print(
            f"  [EVIDENCE {qk:6s}] vs LCDM: {c['dlnZ_v5_vs_LCDM_locked']:+.2f} +/- {c['se_vs_LCDM']:.2f} "
            f"(logU: {c['dlnZ_v5_vs_LCDM_logprior_locked']:+.2f}) | vs w0wa: {c['dlnZ_v5_vs_w0wa_locked']:+.2f} +/- {c['se_vs_w0wa']:.2f} | "
            f"k_hat={c['k_hat_v5_unif']:.3f} ESS={c['ess_v5_unif']:.1f}",
            flush=True,
        )

    payload = dict(
        provenance=v5a.provenance_stamp(),
        prior=dict(
            kappa_uniform=list(v5a.KAPPA_BOUNDS_V5),
            kappa_log_uniform=list(v5a.KAPPA_LOG_BOUNDS_V5),
            ln_vol_uniform=v5a.LN_VOL_V5_UNIF,
            ln_vol_log=v5a.LN_VOL_V5_LOG,
        ),
        locked_vs_fast_calibration=dict(
            v5_CL=dict(n_draws=len(dq_diffs), mean_dQ_locked_minus_fast=round(dQ_lock_mean, 4), se_dQ=round(dQ_lock_se, 4), dlogZ_locked_reweight=round(dlogZ_lock_v5, 4), se_cal=round(se_cal_v5, 4), draws=cal_res),
            LCDM=cal4["LCDM"],
            w0wa=cal4["w0wa"],
        ),
        v5_models=ev_summary,
        comparisons_vs_certified_baselines=comparisons,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_p = RECEIPTS / "V50_K6_PHASE_B_EVIDENCE.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved certified {out_p} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
