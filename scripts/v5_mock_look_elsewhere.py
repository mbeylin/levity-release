#!/usr/bin/env python3
"""Portable 20,000-Mock Global Look-Elsewhere Calibration for Cosmic Levity v5.0 (k = 6).

Reuses the exact 4-block Planck PR4 + ACT/Planck Schur-complement compression (zero CL draws)
and exact 28-observable DESI DR2 + DES-Dovekie pipeline from v4_mock_look_elsewhere.py,
evaluating a comprehensive M_menu = 123 correlated deformation menu:
  - 12 physical Cosmic Levity v5.0 galaxy-formation variants (canonical Hegde/Furlanetto energy SNe,
    c_omega in [4, 6, 12, 24], beta_hi = 0.6, momentum SNe, z-evolving SFE, Tacchella+18,
    Moster+18 instantaneous, z_cut = 6, instantaneous canonical)
  - 1 historical v4.0 analytic collapse proxy
  - 110 smooth (w0, wa) trajectories

Writes: receipts/V50_K6_MOCK_LOOK_ELSEWHERE.json
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm

REPO = Path(__file__).resolve().parent.parent
RECEIPTS = REPO / "receipts"
SF_DIR = REPO / "native_class/k5_scalefree"

for _p in (str(REPO / "scripts"), str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v4_mock_look_elsewhere as vle
import v5_history as v5h
import v4_history as v4h


def main():
    ap = argparse.ArgumentParser(description="Portable Cosmic Levity v5.0 20,000-Mock Look-Elsewhere Calibration.")
    ap.add_argument("--n-mocks", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    t0 = time.time()
    print(f"=== Portable {args.n_mocks:,}-Mock Global Look-Elsewhere Calibration (v5.0, k = 6, PR4+ACT 4-block compression) ===", flush=True)
    data = vle.load_data_blocks()
    c5 = json.loads((RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").read_text())
    sw5 = json.loads((RECEIPTS / "V50_K6_SWAPS_AND_Q8.json").read_text())
    c4 = json.loads((RECEIPTS / "V40_K6_CANONICAL_CERTIFICATION.json").read_text())
    pars_v5 = dict(c5["physical"])
    pars_v4 = dict(c4["physical"])

    obs_dQ6_bao = abs(float(c5["canonical_locked"]["dQ6"]))
    obs_dQ8_bao = abs(float(c5["canonical_locked"]["dQ8"]))
    # AP deltas vs certified LCDM AP from V40_K6_COMPLETE_N_AUDITS.json
    naud = json.loads((RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").read_text())
    pj = naud.get("jobs", {})
    q6_lc_ap = float(pj["OPT_LCDM_AP"]["fast"]["Q6_ap"])
    q8_lc_ap = float(pj["OPT_LCDM_Q8_AP"]["fast"]["Q8_ap"])
    obs_dQ6_ap = abs(float(sw5["jobs"]["V5_CL_AP"]["fast"]["Q6_ap"]) - q6_lc_ap)
    obs_dQ8_ap = abs(float(sw5["jobs"]["V5_CL_Q8_AP"]["fast"]["Q8_ap"]) - q8_lc_ap)

    z_grid = np.expm1(-np.linspace(-4.6, 0.0, 600))[::-1]
    wb0, wc0, h0 = 0.02230625, 0.11791388, 0.68097737
    _, _, _, rd0_hs, _, _ = vle.observables_from_H(z_grid, vle.lcdm_H(z_grid, wb0, wc0, h0), wb0, wc0)
    cal_rd = 147.7383 / rd0_hs
    pr4act = vle.fit_pr4_act_4block_prior(z_grid, data)

    desi_val_ap = data["desi_val"].copy()
    desi_cov_ap = data["desi_cov"].copy()
    idx_dm = next(i for i, (z, q) in enumerate(zip(data["desi_z"], data["desi_qty"])) if abs(z - 2.33) < 0.02 and q == "DM_over_rs")
    idx_dh = next(i for i, (z, q) in enumerate(zip(data["desi_z"], data["desi_qty"])) if abs(z - 2.33) < 0.02 and q == "DH_over_rs")
    desi_val_ap[idx_dm], desi_val_ap[idx_dh] = 39.32, 8.600
    desi_cov_ap[idx_dm, :] = desi_cov_ap[:, idx_dm] = 0.0
    desi_cov_ap[idx_dh, :] = desi_cov_ap[:, idx_dh] = 0.0
    desi_cov_ap[idx_dm, idx_dm] = 0.33 ** 2
    desi_cov_ap[idx_dh, idx_dh] = 0.066 ** 2
    desi_cov_ap[idx_dm, idx_dh] = desi_cov_ap[idx_dh, idx_dm] = 0.225 * 0.33 * 0.066

    y0_lcdm = vle.predict_vec(z_grid, vle.lcdm_H(z_grid, wb0, wc0, h0), wb0, wc0, data, cal_rd=cal_rd)
    eps = [1e-5, 1e-4, 1e-4]
    J_lcdm = np.zeros((28, 3))
    for j, (dwb, dwc, dh) in enumerate([(eps[0], 0, 0), (0, eps[1], 0), (0, 0, eps[2])]):
        yp = vle.predict_vec(z_grid, vle.lcdm_H(z_grid, wb0 + dwb, wc0 + dwc, h0 + dh), wb0 + dwb, wc0 + dwc, data, cal_rd=cal_rd)
        ym = vle.predict_vec(z_grid, vle.lcdm_H(z_grid, wb0 - dwb, wc0 - dwc, h0 - dh), wb0 - dwb, wc0 - dwc, data, cal_rd=cal_rd)
        J_lcdm[:, j] = (yp - ym) / (2.0 * eps[j])

    # Build 12 v5.0 physical galaxy-formation templates (h_Mil = 0.73) + v4.0 historical + 110 CPL trajectories
    sk = 73.0 / 70.0
    v5_grid = [
        ("v5_canon_HegdeE",   pars_v5, dict(cw_wff=v5h.CW_VIR)),
        ("v5_cw4",            pars_v5, dict(cw_wff=4.0)),
        ("v5_cw6",            pars_v5, dict(cw_wff=6.0)),
        ("v5_cw12",           pars_v5, dict(cw_wff=12.0)),
        ("v5_cw24",           pars_v5, dict(cw_wff=24.0)),
        ("v5_beta06",         dict(pars_v5, kappa=1.53 * sk), dict(beta_hi=0.6)),
        ("v5_MomSNe",         dict(pars_v5, kappa=0.47 * sk), dict(alpha_lo=1.0/3.0, beta_hi=0.6)),
        ("v5_ZevSNe",         dict(pars_v5, kappa=0.80 * sk), dict(beta_hi=0.6, z_evol_gamma=1.0)),
        ("v5_Tacchella18",    dict(pars_v5, kappa=0.76 * sk), dict(M_peak=7.1e10, alpha_lo=1.09, beta_hi=0.16)),
        ("v5_Moster18_inst",  dict(pars_v5, kappa=2.20 * sk), dict(M_peak=1.0e12, alpha_lo=1.0, beta_hi=0.6, instantaneous=True)),
        ("v5_zcut6",          dict(pars_v5, kappa=2.08 * sk), dict(z_cut=6.0)),
        ("v5_instantaneous",  dict(pars_v5, kappa=1.45 * sk), dict(instantaneous=True)),
    ]
    templates = []
    for nm, pp, kw in v5_grid:
        Nb, rb, _ = v5h.integrate_v5_bg(pp, locked_precision=False, **kw)
        Hi = np.interp(z_grid, np.expm1(-Nb)[::-1], rb[:, 4][::-1])
        yv = vle.predict_vec(z_grid, Hi, pp["wb"], pp["wc"], data, cal_rd=cal_rd)
        templates.append((nm, yv - y0_lcdm))
    # Also include v4.0 historical proxy template
    Nb4, rb4, _ = v4h.integrate_v4_bg(pars_v4, locked_precision=False)
    yv4 = vle.predict_vec(z_grid, np.interp(z_grid, np.expm1(-Nb4)[::-1], rb4[:, 4][::-1]), pars_v4["wb"], pars_v4["wc"], data, cal_rd=cal_rd)
    templates.append(("v4_historical_proxy", yv4 - y0_lcdm))

    for w0_v in np.linspace(-1.15, -0.55, 11):
        for wa_v in np.linspace(-1.4, 0.6, 10):
            if abs(w0_v + 1.0) < 0.03 and abs(wa_v) < 0.05:
                continue
            yw = vle.predict_vec(z_grid, vle.cpl_H(z_grid, wb0, wc0, h0, w0_v, wa_v), wb0, wc0, data, cal_rd=cal_rd)
            templates.append((f"shape_w0_{w0_v:.2f}_wa_{wa_v:.2f}", yw - y0_lcdm))

    M_menu = len(templates)
    print(f"Built exact M_menu = {M_menu} correlated deformation templates (12 v5.0 + v4.0 + {M_menu - 13} CPL).", flush=True)

    N_MOCKS = int(args.n_mocks)
    rng = np.random.default_rng(int(args.seed))
    Z_std = rng.standard_normal((28, N_MOCKS))

    def run_variant(tag, dval, dcov, obs_dQ6, obs_dQ8):
        y_obs = np.concatenate([pr4act["mean"], dval, data["sn_mu_bin"]])
        P = np.zeros((28, 28))
        P[0:3, 0:3] = pr4act["prec"]
        P[3:16, 3:16] = np.linalg.inv(dcov)
        P[16:28, 16:28] = data["sn_P_bin"]
        C = np.zeros((28, 28))
        C[0:3, 0:3] = pr4act["cov"]
        C[3:16, 3:16] = dcov
        C[16:28, 16:28] = data["sn_C_bin"]
        L_cov = np.linalg.cholesky(C)
        M_lcdm = P - P @ J_lcdm @ np.linalg.inv(J_lcdm.T @ P @ J_lcdm) @ J_lcdm.T @ P

        names, unit_vecs = [], []
        for nm, t in templates:
            denom = float(t @ M_lcdm @ t)
            if denom > 1e-18:
                names.append(nm)
                unit_vecs.append(M_lcdm @ t / math.sqrt(denom))
        U = np.vstack(unit_vecs)

        def chi2_lc(x):
            r = vle.predict_vec(z_grid, vle.lcdm_H(z_grid, *x), x[0], x[1], data, cal_rd=cal_rd) - y_obs
            return float(r @ P @ r)
        sol_l = minimize(chi2_lc, [wb0, wc0, h0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=500))
        y_lfit = vle.predict_vec(z_grid, vle.lcdm_H(z_grid, *sol_l.x), sol_l.x[0], sol_l.x[1], data, cal_rd=cal_rd)
        e_obs = y_obs - y_lfit

        # Nonlinear v5.0 3-block refit
        def chi2_v5_nl(x):
            p = dict(pars_v5, wb=float(x[0]), wc=float(x[1]), kappa=float(x[2]))
            Nb, rb, _ = v5h.integrate_v5_bg(p, locked_precision=False)
            yv = vle.predict_vec(z_grid, np.interp(z_grid, np.expm1(-Nb)[::-1], rb[:, 4][::-1]), x[0], x[1], data, cal_rd=cal_rd)
            r = yv - y_obs
            return float(r @ P @ r)
        x_v5_0 = np.array([pars_v5["wb"], pars_v5["wc"], pars_v5["kappa"]], dtype=float)
        sc_v5 = np.array([1e-4, 5e-4, 0.04], dtype=float)
        sol_v5 = minimize(lambda u: chi2_v5_nl(x_v5_0 + u * sc_v5), np.zeros(3), method="COBYQA", bounds=[(-10, 10)]*3, options=dict(initial_tr_radius=0.5, final_tr_radius=1e-3, maxfev=65))
        dchi2_nl = float(sol_l.fun - sol_v5.fun)

        T_obs_all = (U @ e_obs) ** 2
        T_v5_lin = float(T_obs_all[0])
        T_obs_max = float(np.max(T_obs_all))
        best_idx = int(np.argmax(T_obs_all))

        # 20,000 correlated flat-LCDM mocks
        UL = U @ L_cov
        T_mock_max = np.zeros(N_MOCKS)
        for s0 in range(0, N_MOCKS, 2000):
            s1 = min(N_MOCKS, s0 + 2000)
            scores = UL @ Z_std[:, s0:s1]
            T_mock_max[s0:s1] = np.max(scores * scores, axis=0)

        def p_and_sig(thresh: float) -> dict:
            k_ex = int(np.sum(T_mock_max >= thresh))
            p_raw = k_ex / N_MOCKS
            p_ub = (k_ex + 1) / (N_MOCKS + 1)
            sig = float(norm.isf(0.5 * p_raw)) if p_raw > 0 else float(norm.isf(0.5 * p_ub))
            p_loc = float(chi2_dist.sf(thresh, df=1))
            sig_loc = math.sqrt(max(thresh, 0.0))
            return dict(
                threshold=round(thresh, 3), k_exceed=k_ex, p_local=p_loc, sigma_local=round(sig_loc, 2),
                p_global=p_raw, p_global_plus1=p_ub, sigma_global=round(sig, 2),
                N_eff_trials=round(p_raw / max(p_loc, 1e-12), 2),
            )

        out = dict(
            tag=tag, M_menu=len(names), N_mocks=N_MOCKS,
            chi2_lcdm=round(float(sol_l.fun), 3),
            dchi2_v5_nl=round(dchi2_nl, 3),
            T_v5_linear=round(T_v5_lin, 3),
            T_menu_max=round(T_obs_max, 3),
            best_menu_template=names[best_idx],
            at_v5_nl=p_and_sig(dchi2_nl),
            at_v5_linear=p_and_sig(T_v5_lin),
            at_full_dQ6=p_and_sig(obs_dQ6),
            at_full_dQ8=p_and_sig(obs_dQ8),
        )
        print(
            f"  [{tag:14s}] dchi2_NL={dchi2_nl:.2f} ({out['at_v5_nl']['sigma_global']:.2f}sig global, N_eff={out['at_v5_nl']['N_eff_trials']:.2f}) | "
            f"T_lin={T_v5_lin:.2f} ({out['at_v5_linear']['sigma_global']:.2f}sig) | full dQ6={obs_dQ6:.2f} ({out['at_full_dQ6']['sigma_global']:.2f}sig)",
            flush=True,
        )
        return out

    res_bao = run_variant("PR4ACT_BAO", data["desi_val"], data["desi_cov"], obs_dQ6_bao, obs_dQ8_bao)
    res_ap = run_variant("PR4ACT_AP", desi_val_ap, desi_cov_ap, obs_dQ6_ap, obs_dQ8_ap)

    payload = dict(
        provenance=dict(
            generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            seed=int(args.seed), n_mocks=N_MOCKS,
        ),
        pr4act_compression=pr4act["meta"],
        BAO=res_bao,
        AP=res_ap,
        elapsed_s=round(time.time() - t0, 1),
    )
    out_p = RECEIPTS / "V50_K6_MOCK_LOOK_ELSEWHERE.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {out_p} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
