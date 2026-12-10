#!/usr/bin/env python3
"""Reproducible Generator for receipts/V53_EXPANDED_MOCK_AND_NUISANCE_AUDIT.json.

Performs two targeted statistical audits for Cosmic Levity v5.3:
  1. Expanded Look-Elsewhere Mock Calibration (F2 / W11):
     Extends the PR4+ACT + DESI + DES-Dovekie look-elsewhere calibration from the baseline
     M_menu = 123 template menu to M_menu = 161 by adding all 19 four-tier structure-formation
     proxies (class-level lag) and all 19 opposite-lag variants, evaluated in memory-bounded
     chunks across N_mocks = 10,000,000 synthetic flat-LCDM realizations (seed = 20261208).
  2. Posterior-Averaged 9D CamSpec Nuisance Marginalization (F3 / W7 / S2 / R2-S3):
     Evaluates the 9D CamSpec foreground/calibration nuisance log-volume
     v(theta) = ln [ int dphi pi(phi) L(theta, phi) / L_prof(theta) ]
     using a heavy-tailed 9D Student-t (df = 8, 16,000 draws) importance sampler
     across K = 24 systematic posterior-weighted cosmological draws per model
     (Cosmic Levity k=6, flat LCDM k=6, flat w0waCDM k=8; 72 CLASS + 9D CamSpec
     integrations total), directly estimating both:
       - the BAO posterior-averaged shift Delta ln Z_nuis = ln E_{BAO}[exp(v(theta))], and
       - the Ly-alpha AP importance-reweighted shift using w_AP propto exp(-0.5*(Q6_ap - Q6_bao)),
     alongside per-draw records, posterior scatter SD[v], and bootstrap Monte Carlo uncertainties.

Usage:
  COBAYA_PACKAGES_PATH=/path/to/cobaya CAMSPEC_PATH=/path/to/CamSpec \
    python scripts/v53_expanded_mock_and_posterior_nuisance_audit.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.interpolate import CubicSpline
from scipy.linalg.blas import dsymm
from scipy.optimize import minimize
from scipy.special import gammaln, roots_chebyt
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm

REPO = Path(__file__).resolve().parent.parent
SF_DIR = REPO / "native_class/k5_scalefree"
RECEIPTS = REPO / "receipts"

for _p in (str(REPO / "scripts"), str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import six_block_endpoint as sbe
import v4_audit_driver as v4a
import v4_history as v4h
import v4_mock_look_elsewhere as vle
import v5_audit_driver as v5a
import v5_four_tier_proxy_bakeoff as ftb
import v5_history as v5h

NAMES_9D = [
    "A_planck", "calTE", "calEE",
    "amp_143", "amp_217", "amp_143x217",
    "n_143", "n_217", "n_143x217",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mvt_logpdf(X: np.ndarray, mu: np.ndarray, cov: np.ndarray, df: float) -> np.ndarray:
    """Exact multivariate Student-t log-PDF matching v4_audit_driver."""
    d = len(mu)
    sign, logdet = np.linalg.slogdet(cov)
    assert sign > 0
    inv_cov = np.linalg.inv(cov)
    diff = X - mu[None, :]
    m2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    c = gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * math.log(df * math.pi) - 0.5 * logdet
    return c - 0.5 * (df + d) * np.log1p(m2 / df)


def run_expanded_mocks(n_mocks: int = 10_000_000, chunk_size: int = 200_000, seed: int = 20261208) -> dict:
    t0 = time.time()
    print(f"=== Part 1 (F2/W11): Expanded M=161 {n_mocks:,}-Mock Look-Elsewhere Audit (chunk={chunk_size:,}) ===", flush=True)
    data = vle.load_data_blocks()
    c5 = json.loads((RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").read_text())
    c4 = json.loads((RECEIPTS / "V40_K6_CANONICAL_CERTIFICATION.json").read_text())
    ft5 = json.loads((RECEIPTS / "V50_K6_FOUR_TIER_PROXY_INVARIANCE.json").read_text())
    m5_ref = json.loads((RECEIPTS / "V50_K6_MOCK_LOOK_ELSEWHERE.json").read_text())
    pars_v5 = dict(c5["physical"])
    pars_v4 = dict(c4["physical"])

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

    # Baseline 123 templates (exact match to v5_mock_look_elsewhere.py)
    sk = 73.0 / 70.0
    v5_grid = [
        ("v5_canon_HegdeE",   pars_v5, dict(cw_wff=v5h.CW_VIR)),
        ("v5_cw4",            pars_v5, dict(cw_wff=4.0)),
        ("v5_cw6",            pars_v5, dict(cw_wff=6.0)),
        ("v5_cw12",           pars_v5, dict(cw_wff=12.0)),
        ("v5_cw24",           pars_v5, dict(cw_wff=24.0)),
        ("v5_beta06",         dict(pars_v5, kappa=1.53 * sk), dict(beta_hi=0.6)),
        ("v5_MomSNe",         dict(pars_v5, kappa=0.47 * sk), dict(alpha_lo=1.0 / 3.0, beta_hi=0.6)),
        ("v5_ZevSNe",         dict(pars_v5, kappa=0.80 * sk), dict(beta_hi=0.6, z_evol_gamma=1.0)),
        ("v5_Tacchella18",    dict(pars_v5, kappa=0.76 * sk), dict(M_peak=7.1e10, alpha_lo=1.09, beta_hi=0.16)),
        ("v5_Moster18_inst",  dict(pars_v5, kappa=2.20 * sk), dict(M_peak=1.0e12, alpha_lo=1.0, beta_hi=0.6, instantaneous=True)),
        ("v5_zcut6",          dict(pars_v5, kappa=2.08 * sk), dict(z_cut=6.0)),
        ("v5_instantaneous",  dict(pars_v5, kappa=1.45 * sk), dict(instantaneous=True)),
    ]
    base_templates = []
    for nm, pp, kw in v5_grid:
        Nb, rb, _ = v5h.integrate_v5_bg(pp, locked_precision=False, **kw)
        Hi = np.interp(z_grid, np.expm1(-Nb)[::-1], rb[:, 4][::-1])
        yv = vle.predict_vec(z_grid, Hi, pp["wb"], pp["wc"], data, cal_rd=cal_rd)
        base_templates.append((nm, yv - y0_lcdm))

    Nb4, rb4, _ = v4h.integrate_v4_bg(pars_v4, locked_precision=False)
    yv4 = vle.predict_vec(z_grid, np.interp(z_grid, np.expm1(-Nb4)[::-1], rb4[:, 4][::-1]), pars_v4["wb"], pars_v4["wc"], data, cal_rd=cal_rd)
    base_templates.append(("v4_historical_proxy", yv4 - y0_lcdm))

    for w0_v in np.linspace(-1.15, -0.55, 11):
        for wa_v in np.linspace(-1.4, 0.6, 10):
            if abs(w0_v + 1.0) < 0.03 and abs(wa_v) < 0.05:
                continue
            yw = vle.predict_vec(z_grid, vle.cpl_H(z_grid, wb0, wc0, h0, w0_v, wa_v), wb0, wc0, data, cal_rd=cal_rd)
            base_templates.append((f"shape_w0_{w0_v:.2f}_wa_{wa_v:.2f}", yw - y0_lcdm))
    assert len(base_templates) == 123

    # Add all 19 four-tier proxies (class-level lag) + all 19 opposite-lag variants (+38 -> 161 total)
    proxies, _, _, _, _ = ftb.build_proxy_catalog(pars_v5)
    prim_k = {r["name"]: float(r["kappa_bao"]) for r in ft5["results"] if r.get("tier") in ("T1", "T2", "T3", "T4", "T4*")}
    opp_list = ft5.get("opposite_lag_all19") or ft5.get("opposite_lag_all21")
    opp_k = {r["name"].removeprefix("OPP_"): float(r["kappa_bao"]) for r in opp_list}
    extra_templates = []
    for pr in proxies:
        nm = pr["name"]
        bg_c = ftb.integrate_weyl3_given_R(pars_v5["wb"], pars_v5["wc"], prim_k[nm], pr["z"], pr["R"], instantaneous=not bool(pr["lag"]))
        Hc = np.interp(z_grid, bg_c["z"][::-1], bg_c["H"][::-1])
        yc = vle.predict_vec(z_grid, Hc, pars_v5["wb"], pars_v5["wc"], data, cal_rd=cal_rd)
        extra_templates.append((f"ft19_class_{nm}", yc - y0_lcdm))

        bg_o = ftb.integrate_weyl3_given_R(pars_v5["wb"], pars_v5["wc"], opp_k[nm], pr["z"], pr["R"], instantaneous=bool(pr["lag"]))
        Ho = np.interp(z_grid, bg_o["z"][::-1], bg_o["H"][::-1])
        yo = vle.predict_vec(z_grid, Ho, pars_v5["wb"], pars_v5["wc"], data, cal_rd=cal_rd)
        extra_templates.append((f"ft19_opplag_{nm}", yo - y0_lcdm))

    n_base = len(base_templates)
    all_templates = base_templates + extra_templates
    n_exp = len(all_templates)
    assert n_exp == 161, f"Expected 161 templates (123 + 19 + 19), got {n_exp}"
    print(f"  Built M_menu = {n_exp} templates ({n_base} baseline + {len(proxies)} four-tier class-lag + {len(proxies)} opposite-lag).", flush=True)

    def eval_pair(tag: str, dval: np.ndarray, dcov: np.ndarray, dchi2_nl: float) -> tuple[dict, dict, dict]:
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
        for nm, t in all_templates:
            denom = float(t @ M_lcdm @ t)
            if denom > 1e-18:
                names.append(nm)
                unit_vecs.append(M_lcdm @ t / math.sqrt(denom))
        U_all = np.vstack(unit_vecs)
        assert len(names) == n_exp

        def chi2_lc(x):
            r = vle.predict_vec(z_grid, vle.lcdm_H(z_grid, *x), x[0], x[1], data, cal_rd=cal_rd) - y_obs
            return float(r @ P @ r)
        sol_l = minimize(chi2_lc, [wb0, wc0, h0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=500))
        y_lfit = vle.predict_vec(z_grid, vle.lcdm_H(z_grid, *sol_l.x), sol_l.x[0], sol_l.x[1], data, cal_rd=cal_rd)
        e_obs = y_obs - y_lfit

        T_obs_all = (U_all @ e_obs) ** 2
        T_v5_lin = float(T_obs_all[0])
        T_base_max = float(np.max(T_obs_all[:n_base]))
        best_base_idx = int(np.argmax(T_obs_all[:n_base]))
        T_exp_max = float(np.max(T_obs_all))
        best_exp_idx = int(np.argmax(T_obs_all))

        # Geometry: max angle of extra templates to nearest baseline template in M_lcdm inner product
        UL_all = (U_all @ L_cov).astype(np.float32)
        UL_base = UL_all[:n_base]
        UL_ext = UL_all[n_base:]
        cos_mat = np.abs(UL_ext @ UL_base.T)
        max_cos = np.clip(np.max(cos_mat, axis=1), 0.0, 1.0)
        max_angle_deg = float(np.max(np.degrees(np.arccos(max_cos))))

        # Chunked 10,000,000-mock streaming pass (same Z_std seed for exact paired comparison!)
        rng = np.random.default_rng(int(seed))
        k_base_nl = k_base_lin = k_base_max = 0
        k_exp_nl = k_exp_lin = k_exp_max = 0
        k_extra_wins = 0
        done = 0
        while done < n_mocks:
            m_c = min(chunk_size, n_mocks - done)
            Z = rng.standard_normal((28, m_c), dtype=np.float32)
            s_base = UL_base @ Z
            m_base = np.max(s_base * s_base, axis=0)
            s_ext = UL_ext @ Z
            m_ext = np.max(s_ext * s_ext, axis=0)
            m_exp = np.maximum(m_base, m_ext)

            k_extra_wins += int(np.sum(m_ext > m_base))
            k_base_nl  += int(np.sum(m_base >= dchi2_nl))
            k_base_lin += int(np.sum(m_base >= T_v5_lin))
            k_base_max += int(np.sum(m_base >= T_base_max))
            k_exp_nl   += int(np.sum(m_exp  >= dchi2_nl))
            k_exp_lin  += int(np.sum(m_exp  >= T_v5_lin))
            k_exp_max  += int(np.sum(m_exp  >= T_exp_max))
            done += m_c

        def stats_dict(thresh: float, k_ex: int) -> dict:
            p_raw = k_ex / n_mocks
            p_se = math.sqrt(p_raw * (1.0 - p_raw) / n_mocks)
            sig = float(norm.isf(0.5 * p_raw)) if p_raw > 0 else float(norm.isf(0.5 / (n_mocks + 1)))
            p_loc = float(chi2_dist.sf(thresh, df=1))
            return dict(
                threshold=round(thresh, 3), k_exceed=k_ex, p_local=p_loc,
                p_global=round(p_raw, 7), p_mc_se=round(p_se, 7),
                sigma_global=round(sig, 3),
                N_eff_trials=round(p_raw / max(p_loc, 1e-12), 3),
            )

        out_base = dict(
            tag=f"M123_{tag}", M_menu=n_base, N_mocks=n_mocks,
            dchi2_v5_nl=round(dchi2_nl, 3), T_v5_linear=round(T_v5_lin, 3),
            T_menu_max=round(T_base_max, 3), best_menu_template=names[best_base_idx],
            at_v5_nl=stats_dict(dchi2_nl, k_base_nl),
            at_v5_linear=stats_dict(T_v5_lin, k_base_lin),
            at_menu_max=stats_dict(T_base_max, k_base_max),
        )
        out_exp = dict(
            tag=f"M161_{tag}", M_menu=n_exp, N_mocks=n_mocks,
            dchi2_v5_nl=round(dchi2_nl, 3), T_v5_linear=round(T_v5_lin, 3),
            T_menu_max=round(T_exp_max, 3), best_menu_template=names[best_exp_idx],
            at_v5_nl=stats_dict(dchi2_nl, k_exp_nl),
            at_v5_linear=stats_dict(T_v5_lin, k_exp_lin),
            at_menu_max=stats_dict(T_exp_max, k_exp_max),
        )
        rel_p_inc_pct = 100.0 * (k_exp_nl - k_base_nl) / max(k_base_nl, 1)
        diag = dict(
            frac_mocks_extra_best=round(k_extra_wins / n_mocks, 4),
            rel_p_increase_pct_at_v5_nl=round(rel_p_inc_pct, 2),
            max_angle_to_base_deg=round(max_angle_deg, 2),
        )
        print(
            f"  [{tag:4s}] M=123: p={out_base['at_v5_nl']['p_global']:.6f}+/-{out_base['at_v5_nl']['p_mc_se']:.6f} "
            f"({out_base['at_v5_nl']['sigma_global']:.3f}sig, N_eff={out_base['at_v5_nl']['N_eff_trials']:.2f}) | "
            f"M=161: p={out_exp['at_v5_nl']['p_global']:.6f}+/-{out_exp['at_v5_nl']['p_mc_se']:.6f} "
            f"({out_exp['at_v5_nl']['sigma_global']:.3f}sig, N_eff={out_exp['at_v5_nl']['N_eff_trials']:.2f}) | "
            f"+{rel_p_inc_pct:.2f}% p-shift, extra wins {100*diag['frac_mocks_extra_best']:.1f}%, max_ang={max_angle_deg:.1f}deg",
            flush=True,
        )
        return out_base, out_exp, diag

    dchi2_bao_ref = float(m5_ref["BAO"]["dchi2_v5_nl"])
    dchi2_ap_ref = float(m5_ref["AP"]["dchi2_v5_nl"])
    b_bao, e_bao, d_bao = eval_pair("BAO", data["desi_val"], data["desi_cov"], dchi2_bao_ref)
    b_ap, e_ap, d_ap = eval_pair("AP", desi_val_ap, desi_cov_ap, dchi2_ap_ref)

    res = dict(
        n_mocks=n_mocks,
        seed=int(seed),
        baseline_M123=dict(BAO=b_bao, AP=b_ap),
        expanded_M161=dict(BAO=e_bao, AP=e_ap),
        menu_comparison=dict(BAO=d_bao, AP=d_ap),
        elapsed_s=round(time.time() - t0, 1),
    )
    print(f"  Part 1 completed in {res['elapsed_s']:.1f}s.", flush=True)
    return res


def select_systematic_posterior_draws(label: str, n_select: int, ev4: dict, seed: int = 20261209) -> list[dict]:
    """Compute exact PSIS posterior weights from archived JSONL draws and draw K representative points
    via low-variance systematic resampling, retaining both Q6_bao and Q6_ap."""
    if label == "Cosmic_Levity_k6":
        rows = [json.loads(l) for l in (RECEIPTS / "V50_K6_PHASE_B_CL_IS_DRAWS.jsonl").read_text().splitlines() if l.strip()]
        rows = [r for r in rows if r.get("ok")]
        rows.sort(key=lambda r: r["idx"])
        lw = np.array([-0.5 * float(r["Q6_bao"]) - v5a.LN_VOL_V5_UNIF - float(r["log_q"]) for r in rows], dtype=float)
        ps = v4a.psis_smooth_and_khat(lw)
        w = ps["w_psis"] / np.sum(ps["w_psis"])
    elif label == "Flat_LCDM_k6":
        rows = [json.loads(l) for l in (RECEIPTS / "V40_K6_PHASE_B_LCDM_IS_DRAWS.jsonl").read_text().splitlines() if l.strip()]
        rows = [r for r in rows if r.get("ok")]
        prop = ev4["proposals"]["LCDM"]
        X = np.array([r["theta"] for r in rows], dtype=float)
        lq = mvt_logpdf(X, np.array(prop["mu_prop"], float), np.array(prop["cov_prop"], float), float(prop["df"]))
        lw = np.array([-0.5 * float(r["Q6_bao"]) + float(r["log_prior"]) - float(lq[i]) for i, r in enumerate(rows)], dtype=float)
        ps = v4a.psis_smooth_and_khat(lw)
        w = ps["w_psis"] / np.sum(ps["w_psis"])
    else:
        rows = [json.loads(l) for l in (RECEIPTS / "V40_K6_PHASE_B_W0WA_IS_DRAWS.jsonl").read_text().splitlines() if l.strip()]
        rows = [r for r in rows if r.get("ok")]
        prop = ev4["proposals"]["w0wa"]
        X = np.array([r["theta"] for r in rows], dtype=float)
        lq = mvt_logpdf(X, np.array(prop["mu_prop"], float), np.array(prop["cov_prop"], float), float(prop["df"]))
        lw = np.array([-0.5 * float(r["Q6_bao"]) + float(r["log_prior"]) - float(lq[i]) for i, r in enumerate(rows)], dtype=float)
        ps = v4a.psis_smooth_and_khat(lw)
        w = ps["w_psis"] / np.sum(ps["w_psis"])
    assert len(w) == len(rows)

    order = np.argsort([float(r.get("Q6_bao", 1e99)) for r in rows])
    cdf = np.cumsum(w[order])
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed)
    u0 = float(rng.uniform(0.0, 1.0 / n_select))
    us = u0 + np.arange(n_select) / n_select
    chosen_ord = np.searchsorted(cdf, us)
    selected = []
    for rank, io in enumerate(chosen_ord):
        idx_raw = int(order[min(io, len(order) - 1)])
        r = rows[idx_raw]
        selected.append(dict(
            rank=rank, raw_idx=idx_raw,
            Q6_bao=float(r["Q6_bao"]), Q6_ap=float(r["Q6_ap"]),
            theta=list(map(float, r["theta"])), w_psis=float(w[idx_raw]),
        ))
    return selected


def run_posterior_nuisance_audit(n_select: int = 24, n_is_nuis: int = 8000, workers: int = 3) -> dict:
    from cobaya.likelihoods.planck_NPIPE_highl_CamSpec.TTTEEE import TTTEEE
    from cobaya.likelihoods.planck_2018_lowl.TT import TT as LowTT
    from cobaya.likelihoods.planck_2018_lowl.EE import EE as LowEE

    t0 = time.time()
    print(f"=== Part 2 (F3/W7/S2): Posterior-Averaged 9D CamSpec Audit (K={n_select}/model, N_IS={n_is_nuis}, workers={workers}) ===", flush=True)
    cobaya_path = os.environ.get("COBAYA_PACKAGES_PATH")
    camspec_path = os.environ.get("CAMSPEC_PATH")
    if not cobaya_path or not camspec_path:
        raise SystemExit("Set COBAYA_PACKAGES_PATH and CAMSPEC_PATH.")

    primary = TTTEEE({"path": camspec_path})
    low_tt = LowTT({"packages_path": cobaya_path})
    low_ee = LowEE({"packages_path": cobaya_path})

    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    ev4 = json.loads((RECEIPTS / "V40_K6_PHASE_B_PSIS_EVIDENCE.json").read_text())
    ev5 = json.loads((RECEIPTS / "V50_K6_PHASE_B_EVIDENCE.json").read_text())
    a51 = json.loads((RECEIPTS / "V51_PERTURBATION_AND_NUISANCE_AUDIT.json").read_text())
    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"
    exe_gr = SF_DIR / "pert_engine/gr_class"

    # Precompute static CamSpec Chebyshev Gram block
    count = 26
    nodes = roots_chebyt(count)[0]
    design = chebvander(nodes, count - 1)
    size = len(primary.data_vector)
    basis = np.zeros((size, 1 + 3 * count), order="F")
    basis[:, 0] = primary.data_vector
    offset = 0
    for i, n in enumerate(primary.used_sizes):
        if not n:
            continue
        if i in (1, 2, 3):
            ell = np.asarray(primary.ell_ranges[i]) / 1500.0
            values = ell[None, :] ** (2.5 * (1.0 + nodes[:, None]))
            basis[offset : offset + n, 1 + (i - 1) * count : 1 + i * count] = np.linalg.solve(design, values).T
        offset += n
    inv = primary.covinv if np.isfortran(primary.covinv) else primary.covinv.T
    weighted = dsymm(1.0, inv, basis, lower=0)
    static = basis.T @ weighted

    spec_prior = primary.get_defaults()["params"]
    bounds_lo = np.array([spec_prior[k]["prior"].get("min", -np.inf) for k in NAMES_9D], float)
    bounds_hi = np.array([spec_prior[k]["prior"].get("max", np.inf) for k in NAMES_9D], float)
    eps = np.array([1e-4, 5e-4, 5e-4, 1e-2, 1e-2, 1e-2, 2e-3, 2e-3, 2e-3])

    def eval_nuis_volume(dt, dx, de, draw_seed: int) -> tuple[float, float, float, float]:
        cmb = sbe._profile_cmb(primary, low_tt, low_ee, dt, dx, de)
        q_cmb = float(sum(cmb["blocks"].values()))
        sky = np.zeros((size, 3), order="F")
        off = 0
        for i, n in enumerate(primary.used_sizes):
            if not n:
                continue
            j = max(0, i - 3)
            sky[off : off + n, j] = (dt, dx, de)[j][primary.ell_ranges[i]]
            off += n
        cross = weighted.T @ sky
        gram = np.block([[static, cross], [cross.T, sky.T @ dsymm(1.0, inv, sky, lower=0)]])

        def q_fast(x):
            a, te, ec = x[:3]
            tilts = chebvander(x[6:] / 2.5 - 1.0, count - 1)
            c = np.r_[1.0, (-x[3:6, None] * tilts / (a ** 2)).ravel(), -1.0 / (a * a * np.array([1.0, te, ec]))]
            pr = float(np.sum(((x[:3] - 1.0) / np.array([0.0025, 0.01, 0.01])) ** 2))
            return float(c @ (gram @ c) + pr - 2.0 * low_tt.log_likelihood(dt, float(a)))

        x0 = np.array([cmb["nuisance"][k] for k in NAMES_9D], float)
        f0 = q_fast(x0)
        H = np.zeros((9, 9))
        for i in range(9):
            ei = np.zeros(9)
            ei[i] = eps[i]
            H[i, i] = (q_fast(x0 + ei) - 2.0 * f0 + q_fast(x0 - ei)) / (eps[i] ** 2)
            for j in range(i + 1, 9):
                ej = np.zeros(9)
                ej[j] = eps[j]
                H[i, j] = H[j, i] = (
                    q_fast(x0 + ei + ej) - q_fast(x0 + ei - ej) - q_fast(x0 - ei + ej) + q_fast(x0 - ei - ej)
                ) / (4.0 * eps[i] * eps[j])
        _, logdet = np.linalg.slogdet(0.5 * H)
        lap_vol = float(-0.5 * logdet + 4.5 * math.log(2.0 * math.pi))
        cov = np.linalg.inv(0.5 * H)
        rng = np.random.default_rng(draw_seed)
        # Heavy-tailed 9D Student-t (df=8) proposal prevents low-ESS tail spikes on skewed foreground wings
        df_prop = 8.0
        cov_prop = 1.4 * cov
        z_norm = rng.multivariate_normal(np.zeros(9), cov_prop, size=n_is_nuis)
        u_chi2 = rng.chisquare(df_prop, size=n_is_nuis) / df_prop
        draws = x0[None, :] + z_norm / np.sqrt(u_chi2)[:, None]
        q0_full = f0 - 2.0 * low_ee.log_likelihood(de, float(x0[0]))

        in_mask = np.all((draws >= bounds_lo[None, :]) & (draws <= bounds_hi[None, :]), axis=1)
        D_in = draws[in_mask]
        a_v = D_in[:, 0]
        a_grid = np.linspace(float(np.min(a_v)) - 1e-5, float(np.max(a_v)) + 1e-5, 25)
        ltt_g = np.array([low_tt.log_likelihood(dt, float(av)) for av in a_grid])
        lee_g = np.array([low_ee.log_likelihood(de, float(av)) for av in a_grid])
        ltt_v = CubicSpline(a_grid, ltt_g)(a_v)
        lee_v = CubicSpline(a_grid, lee_g)(a_v)
        n_in = len(D_in)
        inv_a2 = 1.0 / (a_v * a_v)
        C_mat = np.empty((n_in, 1 + 3 * count + 3), dtype=float)
        C_mat[:, 0] = 1.0
        for k_fg in range(3):
            tv = chebvander(D_in[:, 6 + k_fg] / 2.5 - 1.0, count - 1)
            C_mat[:, 1 + k_fg * count : 1 + (k_fg + 1) * count] = (-D_in[:, 3 + k_fg] * inv_a2)[:, None] * tv
        C_mat[:, -3] = -inv_a2
        C_mat[:, -2] = -inv_a2 / D_in[:, 1]
        C_mat[:, -1] = -inv_a2 / D_in[:, 2]
        q_cs = np.einsum("ij,ij->i", C_mat, C_mat @ gram)
        pr_v = np.sum(((D_in[:, :3] - 1.0) / np.array([0.0025, 0.01, 0.01])[None, :]) ** 2, axis=1)
        q_ex_v = q_cs + pr_v - 2.0 * ltt_v - 2.0 * lee_v
        ln_qprop_v = mvt_logpdf(D_in, x0, cov_prop, df=df_prop)
        logw = np.full(n_is_nuis, -np.inf)
        logw[in_mask] = -0.5 * (q_ex_v - q0_full) - ln_qprop_v
        fin = np.isfinite(logw)
        m = float(np.max(logw[fin]))
        w = np.where(fin, np.exp(logw - m), 0.0)
        is_vol = float(m + math.log(np.mean(w)))
        ess = float((np.sum(w) ** 2) / np.sum(w ** 2))
        return q_cmb, lap_vol, is_vol, ess

    def run_class_theta(label: str, theta: list[float], wdir: Path, omp_threads: str = "2"):
        cfg = dict(manifest["locked_class_precision"])
        cfg.update(sbe.FAST_CLASS_PRECISION)
        cfg.update(sbe.NEUTRINO_CFG)
        wb, wc, logA, ns, tau = theta[:5]
        cfg.update(
            omega_b=wb, omega_cdm=wc, A_s=float(1e-10 * math.exp(logA)), n_s=ns, tau_reio=tau,
            root=str(wdir / "out_"),
        )
        env = dict(os.environ, OMP_NUM_THREADS=omp_threads)
        if label == "Cosmic_Levity_k6":
            phys = dict(wb=wb, wc=wc, logA=logA, ns=ns, tau=tau, kappa=theta[5])
            meta = v5h.build_v5_table(wdir / "hist", phys, locked_precision=False)
            cfg["h"] = meta["h"]
            cfg["Omega_Lambda"] = 0
            env["RT_BIND_TABLE"] = str(wdir / "hist/table.bin")
            env["RT_BIND_BIAS"] = "-1.0"
            env["RT_BIND_CPERP"] = "0.0"
            exe = exe_sf
        elif label == "Flat_LCDM_k6":
            cfg["h"] = theta[5]
            exe = exe_gr
        else:
            cfg["h"] = theta[5]
            cfg["Omega_Lambda"] = 0
            cfg["fluid_equation_of_state"] = "CLP"
            cfg["w0_fld"] = theta[6]
            cfg["wa_fld"] = theta[7]
            cfg["cs2_fld"] = 1.0
            cfg["use_ppf"] = "yes"
            exe = exe_gr
        ini = wdir / "run.ini"
        ini.write_text("\n".join(f"{k} = {v}" for k, v in cfg.items()) + "\n")
        subprocess.run([str(exe), str(ini)], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return sbe.dl_from_folder(wdir, "TT", lensed=True), sbe.dl_from_folder(wdir, "TE", lensed=True), sbe.dl_from_folder(wdir, "EE", lensed=True)

    models_out = {}
    with tempfile.TemporaryDirectory(prefix="v53_nuis_") as td_str:
        td = Path(td_str)
        for m_i, label in enumerate(("Cosmic_Levity_k6", "Flat_LCDM_k6", "Flat_w0waCDM_k8")):
            tm = time.time()
            sel = select_systematic_posterior_draws(label, n_select, ev4, seed=20261209 + m_i)
            uniq_draws = {}
            for d in sel:
                uniq_draws[d["raw_idx"]] = d

            # Run CLASS spectra in parallel (thread pool launching independent CLASS subprocesses!)
            spectra_cache = {}
            def _job(item):
                ridx, d = item
                wdir = td / f"{label}_{ridx}"
                wdir.mkdir(exist_ok=True)
                return ridx, run_class_theta(label, d["theta"], wdir, omp_threads="2" if workers > 1 else "4")

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                for k_done, (ridx, spec_tuple) in enumerate(ex.map(_job, uniq_draws.items()), start=1):
                    spectra_cache[ridx] = spec_tuple
                    if k_done % 8 == 0 or k_done == len(uniq_draws):
                        print(f"    {label} CLASS [{k_done}/{len(uniq_draws)}] elapsed={time.time()-tm:.1f}s", flush=True)

            # Evaluate exact 9D CamSpec nuisance volumes sequentially on main thread
            cache = {}
            for ridx, (dt, dx, de) in spectra_cache.items():
                cache[ridx] = eval_nuis_volume(dt, dx, de, draw_seed=50000 + m_i * 1000 + ridx)

            is_vals, lap_vals, ess_vals, q_bao_vals, q_ap_vals, draw_records = [], [], [], [], [], []
            for d in sel:
                ridx = d["raw_idx"]
                q_cmb, lap_v, is_v, ess_v = cache[ridx]
                is_vals.append(is_v)
                lap_vals.append(lap_v)
                ess_vals.append(ess_v)
                q_bao_vals.append(d["Q6_bao"])
                q_ap_vals.append(d["Q6_ap"])
                draw_records.append(dict(
                    rank=d["rank"], raw_idx=ridx,
                    Q6_bao=round(d["Q6_bao"], 4), Q6_ap=round(d["Q6_ap"], 4),
                    laplace_logvol=round(lap_v, 5), is_logvol=round(is_v, 5), ess=round(ess_v, 1),
                ))

            arr_is = np.array(is_vals, float)
            arr_lap = np.array(lap_vals, float)
            # BAO posterior average: ln E_BAO[exp(v)]
            m_is = float(np.max(arr_is))
            log_mean_exp_is = float(m_is + math.log(np.mean(np.exp(arr_is - m_is))))
            m_lap = float(np.max(arr_lap))
            log_mean_exp_lap = float(m_lap + math.log(np.mean(np.exp(arr_lap - m_lap))))

            # Exact Ly-alpha AP importance-reweighted average: w_ap_k propto exp(-0.5 * (Q6_ap - Q6_bao))
            ld_ap = -0.5 * (np.array(q_ap_vals, float) - np.array(q_bao_vals, float))
            ld_ap -= float(np.max(ld_ap))
            w_ap = np.exp(ld_ap)
            w_ap /= float(np.sum(w_ap))
            ap_ess = float(1.0 / np.sum(w_ap * w_ap))
            log_mean_exp_ap = float(m_is + math.log(np.sum(w_ap * np.exp(arr_is - m_is))))

            # Bootstrap SE over the K posterior draws for both BAO and AP
            brng = np.random.default_rng(777 + m_i)
            b_idx = brng.integers(0, n_select, size=(4000, n_select))
            b_vals = arr_is[b_idx]
            bm = np.max(b_vals, axis=1, keepdims=True)
            b_lme = bm[:, 0] + np.log(np.mean(np.exp(b_vals - bm), axis=1))
            se_boot = float(np.std(b_lme, ddof=1))

            b_wap = w_ap[b_idx]
            b_wap /= np.sum(b_wap, axis=1, keepdims=True)
            b_lme_ap = bm[:, 0] + np.log(np.sum(b_wap * np.exp(b_vals - bm), axis=1))
            se_boot_ap = float(np.std(b_lme_ap, ddof=1))

            map_is = float(a51["w3_camspec_9d_nuisance_marginalization"]["models"][label]["is_20k_logvol"])
            models_out[label] = dict(
                n_posterior_draws=n_select,
                n_unique_draws=len(cache),
                map_is_20k_logvol=round(map_is, 5),
                post_log_mean_exp_is=round(log_mean_exp_is, 5),
                post_log_mean_exp_se=round(se_boot, 5),
                post_log_mean_exp_laplace=round(log_mean_exp_lap, 5),
                post_mean_v_is=round(float(np.mean(arr_is)), 5),
                post_sd_v_is=round(float(np.std(arr_is, ddof=1)), 5),
                post_min_v_is=round(float(np.min(arr_is)), 5),
                post_max_v_is=round(float(np.max(arr_is)), 5),
                diff_post_minus_map=round(log_mean_exp_is - map_is, 5),
                ap_reweighted_log_mean_exp_is=round(log_mean_exp_ap, 5),
                ap_reweighted_log_mean_exp_se=round(se_boot_ap, 5),
                ap_reweight_ess=round(ap_ess, 2),
                min_is_ess=round(float(np.min(ess_vals)), 1),
                mean_is_ess=round(float(np.mean(ess_vals)), 1),
                elapsed_s=round(time.time() - tm, 1),
                draws=draw_records,
            )
            print(
                f"  [{label:18s}] K={n_select} ({len(cache)} uniq) in {time.time() - tm:.1f}s | "
                f"MAP={map_is:.4f} | BAO={log_mean_exp_is:.4f}+/-{se_boot:.4f} (SD={np.std(arr_is, ddof=1):.4f}) | "
                f"AP={log_mean_exp_ap:.4f}+/-{se_boot_ap:.4f} (ESS_AP={ap_ess:.1f})",
                flush=True,
            )

    cl = models_out["Cosmic_Levity_k6"]
    lc = models_out["Flat_LCDM_k6"]
    ww = models_out["Flat_w0waCDM_k8"]

    # BAO shifts
    d_cl_lc = cl["post_log_mean_exp_is"] - lc["post_log_mean_exp_is"]
    se_cl_lc = math.hypot(cl["post_log_mean_exp_se"], lc["post_log_mean_exp_se"])
    d_ww_lc = ww["post_log_mean_exp_is"] - lc["post_log_mean_exp_is"]
    se_ww_lc = math.hypot(ww["post_log_mean_exp_se"], lc["post_log_mean_exp_se"])
    d_cl_ww = cl["post_log_mean_exp_is"] - ww["post_log_mean_exp_is"]
    se_cl_ww = math.hypot(cl["post_log_mean_exp_se"], ww["post_log_mean_exp_se"])

    # Exact AP-reweighted shifts
    d_ap_cl_lc = cl["ap_reweighted_log_mean_exp_is"] - lc["ap_reweighted_log_mean_exp_is"]
    se_ap_cl_lc = math.hypot(cl["ap_reweighted_log_mean_exp_se"], lc["ap_reweighted_log_mean_exp_se"])
    d_ap_cl_ww = cl["ap_reweighted_log_mean_exp_is"] - ww["ap_reweighted_log_mean_exp_is"]
    se_ap_cl_ww = math.hypot(cl["ap_reweighted_log_mean_exp_se"], ww["ap_reweighted_log_mean_exp_se"])

    cmp_bao = ev5["comparisons_vs_certified_baselines"]["Q6_bao"]
    cmp_ap = ev5["comparisons_vs_certified_baselines"]["Q6_ap"]
    se_prof_cl_lc = float(cmp_bao["se_vs_LCDM"])
    se_prof_cl_ww = float(cmp_bao["se_vs_w0wa"])
    se_prof_ap_cl_lc = float(cmp_ap["se_vs_LCDM"])
    se_prof_ap_cl_ww = float(cmp_ap["se_vs_w0wa"])

    ev_cl_lc_u = float(cmp_bao["dlnZ_v5_vs_LCDM_locked"]) + d_cl_lc
    ev_cl_lc_l = float(cmp_bao["dlnZ_v5_vs_LCDM_logprior_locked"]) + d_cl_lc
    ev_cl_ww_u = float(cmp_bao["dlnZ_v5_vs_w0wa_locked"]) + d_cl_ww
    ev_ap_cl_lc = float(cmp_ap["dlnZ_v5_vs_LCDM_locked"]) + d_ap_cl_lc
    ev_ap_cl_ww = float(cmp_ap["dlnZ_v5_vs_w0wa_locked"]) + d_ap_cl_ww

    out = dict(
        method="Posterior-averaged 9D CamSpec nuisance marginalization ln E_{theta~p_prof}[Z_nuis(theta)/L_prof(theta)] estimated via K=24 systematic posterior-weighted draws per model (heavy-tailed 9D Student-t df=8 IS, 16,000 draws/point; BAO + Ly-alpha AP importance reweighting)",
        n_posterior_draws_per_model=n_select,
        n_is_nuis_per_draw=n_is_nuis,
        models=models_out,
        posterior_averaged_nuisance_shifts=dict(
            Levity_minus_LCDM=round(d_cl_lc, 5),
            Levity_minus_LCDM_se=round(se_cl_lc, 5),
            w0wa_minus_LCDM=round(d_ww_lc, 5),
            w0wa_minus_LCDM_se=round(se_ww_lc, 5),
            Levity_minus_w0wa=round(d_cl_ww, 5),
            Levity_minus_w0wa_se=round(se_cl_ww, 5),
            AP_Levity_minus_LCDM=round(d_ap_cl_lc, 5),
            AP_Levity_minus_LCDM_se=round(se_ap_cl_lc, 5),
            AP_Levity_minus_w0wa=round(d_ap_cl_ww, 5),
            AP_Levity_minus_w0wa_se=round(se_ap_cl_ww, 5),
        ),
        posterior_marginalized_dlnZ_BAO=dict(
            Levity_vs_LCDM_uniform=round(ev_cl_lc_u, 4),
            Levity_vs_LCDM_uniform_se=round(math.hypot(se_prof_cl_lc, se_cl_lc), 4),
            Levity_vs_LCDM_log_uniform=round(ev_cl_lc_l, 4),
            Levity_vs_LCDM_log_uniform_se=round(math.hypot(se_prof_cl_lc, se_cl_lc), 4),
            Levity_vs_w0wa_uniform=round(ev_cl_ww_u, 4),
            Levity_vs_w0wa_uniform_se=round(math.hypot(se_prof_cl_ww, se_cl_ww), 4),
        ),
        posterior_marginalized_dlnZ_AP=dict(
            Levity_vs_LCDM_uniform=round(ev_ap_cl_lc, 4),
            Levity_vs_LCDM_uniform_se=round(math.hypot(se_prof_ap_cl_lc, se_ap_cl_lc), 4),
            Levity_vs_w0wa_uniform=round(ev_ap_cl_ww, 4),
            Levity_vs_w0wa_uniform_se=round(math.hypot(se_prof_ap_cl_ww, se_ap_cl_ww), 4),
        ),
        elapsed_s=round(time.time() - t0, 1),
    )
    print(
        f"  Part 2 completed in {out['elapsed_s']:.1f}s | "
        f"BAO shifts: CL-LCDM={d_cl_lc:+.4f}+/-{se_cl_lc:.4f}, w0wa-LCDM={d_ww_lc:+.4f}+/-{se_ww_lc:.4f}, CL-w0wa={d_cl_ww:+.4f}+/-{se_cl_ww:.4f}",
        flush=True,
    )
    print(
        f"  AP shifts:  CL-LCDM={d_ap_cl_lc:+.4f}+/-{se_ap_cl_lc:.4f}, CL-w0wa={d_ap_cl_ww:+.4f}+/-{se_ap_cl_ww:.4f}",
        flush=True,
    )
    print(
        f"  Posterior-marginalized dlnZ: BAO unif={ev_cl_lc_u:+.3f}+/-{math.hypot(se_prof_cl_lc, se_cl_lc):.3f}, "
        f"logU={ev_cl_lc_l:+.3f}, vs_w0wa={ev_cl_ww_u:+.3f}+/-{math.hypot(se_prof_cl_ww, se_cl_ww):.3f} | "
        f"AP={ev_ap_cl_lc:+.3f}+/-{math.hypot(se_prof_ap_cl_lc, se_ap_cl_lc):.3f}",
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mocks", type=int, default=10_000_000)
    ap.add_argument("--chunk-size", type=int, default=200_000)
    ap.add_argument("--n-post-draws", type=int, default=24)
    ap.add_argument("--n-is-nuis", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    t_all = time.time()
    part1 = run_expanded_mocks(n_mocks=args.n_mocks, chunk_size=args.chunk_size)
    part2 = run_posterior_nuisance_audit(n_select=args.n_post_draws, n_is_nuis=args.n_is_nuis, workers=args.workers)

    receipt = dict(
        provenance=dict(
            generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            script="scripts/v53_expanded_mock_and_posterior_nuisance_audit.py",
            script_sha256=sha256_file(Path(__file__).resolve()),
            total_elapsed_s=round(time.time() - t_all, 1),
        ),
        w11_expanded_mock_look_elsewhere=part1,
        w7_posterior_averaged_camspec_nuisance=part2,
    )
    out_p = RECEIPTS / "V53_EXPANDED_MOCK_AND_NUISANCE_AUDIT.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Wrote {out_p} cleanly in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
