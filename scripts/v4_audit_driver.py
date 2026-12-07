#!/usr/bin/env python3
"""Portable, self-contained v4.0 Boltzmann Audit, Convergence & PSIS Evidence Driver.

Zero hardcoded host paths; reads public Planck/unWISE archives via standard env vars
(COBAYA_PACKAGES_PATH, CAMSPEC_PATH, UNWISE_LKLH_DIR, HEALPIX_DATA_PATH) and bundled data/.

Modes:
  --phase-b-all     Widened-proposal IID Student-t (nu=5, 1.85x cov) PSIS evidence + Laplace
                    cross-check for ALL THREE models (CL 1,500 draws, LCDM 1,000 draws,
                    w0waCDM 1,000 draws -> JSONL) + 16-draw locked-vs-fast & 4-replica SMC
                    lensing-nuisance calibration for all 3 models (F5, P1, P10).
  --phase-canon     Restart-converged 6D/8D canonical best fits + dispersed multi-starts for
                    CL, LCDM, and w0waCDM, Table 9 unification, locked Table 3, exact 9-var
                    Table 5, Table B.1 regulator scan, and bundled sigma(M) cache (F1, F9, P6).
  --phase-align     Single unified Definition A (align_only) theta_s-aligned slice across ALL
                    c_omega in [4.0..24.0] and ALL Table 6 ablation & hydro rows (F3).
  --phase-cmb       Warm-started, restart-converged pure Planck CMB-only kappa profile across
                    kappa in [0.60..0.95] + LCDM CMB-only + quadratic parabola fit (F2).
  --phase-variants  Restart-converged full 6D/8D refits for swaps (AP, PP, U3, No-SN), Q8,
                    fine Omega_Lambda grid (incl. -0.05, +0.05, +0.10), and BOTH BAO-targeted
                    and AP-targeted fits for every row of Table 6 (F1, F6).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, logsumexp

_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")

REPO = Path(__file__).resolve().parent.parent
SF_DIR = REPO / "native_class/k5_scalefree"
RECEIPTS = REPO / "receipts"
DATA = REPO / "data"

for _p in (str(REPO), str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

KEYS_CL = ["wb", "wc", "logA", "ns", "tau", "kappa"]
KEYS_LC = ["wb", "wc", "logA", "ns", "tau", "h"]
KEYS_WA = ["wb", "wc", "logA", "ns", "tau", "h", "w0", "wa"]
DES_Y6_S8, DES_Y6_SIG = 0.789, 0.012
KIDS_S8, KIDS_SIG = 0.815, 0.0185

# Exact priors shared across all three models (reported explicitly in paper Table 3C)
COMMON_BOUNDS = {
    "wb":   (0.0205, 0.0240),
    "wc":   (0.1050, 0.1350),
    "logA": (2.8500, 3.2500),
    "ns":   (0.9200, 1.0100),
    "tau":  (0.0200, 0.1000),
}
KAPPA_BOUNDS_UNIF = (0.20, 2.00)
H_BOUNDS = (0.55, 0.85)
W0_BOUNDS = (-3.0, 1.0)
WA_BOUNDS = (-3.0, 2.0)
W0WA_AREA = 15.44  # Exact area of [-3, 1] x [-3, 2] with w0 + wa < -0.02

LN_VOL_COMMON = sum(math.log(hi - lo) for lo, hi in COMMON_BOUNDS.values())
LN_VOL_CL_UNIF = LN_VOL_COMMON + math.log(KAPPA_BOUNDS_UNIF[1] - KAPPA_BOUNDS_UNIF[0])
LN_VOL_LCDM = LN_VOL_COMMON + math.log(H_BOUNDS[1] - H_BOUNDS[0])
LN_VOL_W0WA = LN_VOL_COMMON + math.log(H_BOUNDS[1] - H_BOUNDS[0]) + math.log(W0WA_AREA)

# Fixed CL Phase B widened Student-t (nu=5) proposal (independently verified against arviz & Laplace)
CL_MU_PROP = np.array([0.02223501, 0.11892247, 3.04159737, 0.96389650, 0.05427589, 0.77015747], dtype=np.float64)
CL_COV_PROP = np.array([
    [1.2543052561e-08, -2.0215396653e-08, 1.7741202017e-07, 1.2820741563e-07, 8.6363146940e-08, -1.2486011680e-07],
    [-2.0215396653e-08, 3.3679575721e-07, -1.1374201514e-06, -1.0389877586e-06, -8.5697915228e-07, -4.5433104478e-06],
    [1.7741202017e-07, -1.1374201514e-06, 1.2265758231e-04, 2.4465668714e-07, 6.3072151064e-05, -1.0603565312e-04],
    [1.2820741563e-07, -1.0389877586e-06, 2.4465668714e-07, 1.1853257674e-05, 1.0103126441e-06, -5.0256254541e-05],
    [8.6363146940e-08, -8.5697915228e-07, 6.3072151064e-05, 1.0103126441e-06, 3.7390028910e-05, -5.2447154032e-05],
    [-1.2486011680e-07, -4.5433104478e-06, -1.0603565312e-04, -5.0256254541e-05, -5.2447154032e-05, 7.3502903266e-04],
], dtype=np.float64) * 1.85


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance_stamp() -> dict:
    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"
    exe_gr = SF_DIR / "pert_engine/gr_class"
    try:
        git_head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True).strip())
    except Exception:
        git_head, git_dirty = "uncommitted", True
    return dict(
        generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_head=git_head,
        git_dirty=git_dirty,
        script_sha256=sha256_file(Path(__file__).resolve()),
        v4_history_sha256=sha256_file(SF_DIR / "v4_history.py"),
        sf_mode=14,
        pert_variables=9,
        qb_class_scalefree_sha256=sha256_file(exe_sf) if exe_sf.is_file() else None,
        gr_class_sha256=sha256_file(exe_gr) if exe_gr.is_file() else None,
    )


def ensure_spd(cov: np.ndarray, floor: float = 1e-14) -> np.ndarray:
    cov = 0.5 * (cov + cov.T)
    eigv, eigu = np.linalg.eigh(cov)
    return eigu @ np.diag(np.maximum(eigv, floor)) @ eigu.T


# ---------------------------------------------------------------------------
# P1: Vehtari et al. (2024) PSIS k-hat + smoothing + Laplace cross-check
# ---------------------------------------------------------------------------
def gpd_fit_zhang_stephens(y: np.ndarray) -> tuple[float, float]:
    """Zhang & Stephens (2009) empirical-Bayes GPD fit for positive tail excesses y > 0."""
    y = np.sort(np.asarray(y, dtype=np.float64))
    y = y[y > 0.0]
    n = len(y)
    if n < 10:
        return 0.0, 1.0
    ymax = float(y[-1])
    q25 = float(np.percentile(y, 25))
    m_grid = 20 + int(math.sqrt(n))
    j = np.arange(1, m_grid + 1, dtype=np.float64) - 0.5
    b_vals = 1.0 / ymax + (1.0 - np.sqrt(m_grid / j)) / (3.0 * max(q25, 1e-30))
    k_vals = np.mean(np.log1p(-np.outer(b_vals, y)), axis=1)
    sigma_vals = -k_vals / np.where(np.abs(b_vals) > 1e-30, b_vals, 1e-30)
    valid = np.isfinite(k_vals) & np.isfinite(sigma_vals) & (sigma_vals > 0.0) & (np.abs(k_vals) > 1e-12)
    b_vals, k_vals, sigma_vals = b_vals[valid], k_vals[valid], sigma_vals[valid]
    if len(b_vals) == 0:
        return 0.0, float(np.mean(y))
    log_lik = -n * (np.log(sigma_vals) + k_vals + 1.0)
    wb = np.exp(log_lik - np.max(log_lik))
    wb /= np.sum(wb)
    b_hat = float(np.sum(wb * b_vals))
    k_raw = float(np.mean(np.log1p(-b_hat * y)))
    k_hat = (n * k_raw + 5.0) / (n + 10.0)
    sigma_hat = float(-k_raw / b_hat) if abs(b_hat) > 1e-30 else float(np.mean(y))
    return float(k_hat), max(sigma_hat, 1e-30)


def psis_smooth_and_khat(log_w: np.ndarray) -> dict:
    """Vehtari et al. (2024) Pareto-Smoothed Importance Sampling (PSIS)."""
    lw = np.asarray(log_w, dtype=np.float64)
    fin = np.isfinite(lw)
    lws = lw[fin]
    S = len(lws)
    lw_shift = lws - np.max(lws)
    w_raw_unnorm = np.exp(lw_shift)
    w_raw = w_raw_unnorm / np.sum(w_raw_unnorm)
    ess_raw = float(1.0 / np.sum(w_raw ** 2))

    M = min(int(S // 5), int(round(3.0 * math.sqrt(S))))
    M = max(20, min(M, S - 2))
    order = np.argsort(w_raw_unnorm)
    w_sorted = w_raw_unnorm[order].copy()
    u = float(w_sorted[S - M - 1])
    y = w_sorted[S - M:] - u
    k_hat, sigma_hat = gpd_fit_zhang_stephens(y)

    w_smooth_sorted = w_sorted.copy()
    if k_hat > -0.5 and sigma_hat > 0.0:
        p = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
        if abs(k_hat) > 1e-6:
            q_tail = u + (sigma_hat / k_hat) * ((1.0 - p) ** (-k_hat) - 1.0)
        else:
            q_tail = u - sigma_hat * np.log1p(-p)
        w_smooth_sorted[S - M:] = np.minimum(q_tail, float(w_sorted[-1]))

    w_psis_unnorm = np.empty_like(w_raw_unnorm)
    w_psis_unnorm[order] = w_smooth_sorted
    w_psis = w_psis_unnorm / np.sum(w_psis_unnorm)
    ess_psis = float(1.0 / np.sum(w_psis ** 2))
    k_thresh = min(1.0 - 1.0 / max(math.log10(S), 1.0), 0.7)
    return dict(
        S_finite=int(S),
        M_tail=int(M),
        k_hat=round(k_hat, 4),
        k_threshold=round(k_thresh, 4),
        ess_raw=round(ess_raw, 1),
        ess_psis=round(ess_psis, 1),
        w_raw=w_raw,
        w_psis=w_psis,
        fin_mask=fin,
        logZ_raw=float(logsumexp(lws) - math.log(len(lw))),
        logZ_psis=float(math.log(np.mean(w_psis_unnorm) * (S / len(lw))) + np.max(lws)),
    )


def laplace_logZ_from_draws(X_fin: np.ndarray, log_post_fin: np.ndarray, w_psis: np.ndarray) -> dict:
    """Independent local quadratic Laplace evidence cross-check directly from importance draws."""
    d = X_fin.shape[1]
    mu = np.sum(w_psis[:, None] * X_fin, axis=0)
    dx = X_fin - mu[None, :]
    cov_post = ensure_spd((dx.T * w_psis) @ dx)
    L_c = np.linalg.cholesky(cov_post)
    u = np.linalg.solve(L_c, dx.T).T  # whitened coords ~ N(0, I)
    r2 = np.sum(u * u, axis=1)
    # Fit quadratic y = c + g^T u - 0.5 u^T H u to draws near peak (r2 < d + 10)
    mask = r2 < (d + 10.0)
    if np.sum(mask) < (d + 1) * (d + 2) // 2 + 20:
        mask = np.ones(len(r2), dtype=bool)
    um = u[mask]
    ym = log_post_fin[mask]
    wm = np.sqrt(np.maximum(w_psis[mask], 1e-12))
    cols = [np.ones(len(um))]
    for i in range(d):
        cols.append(um[:, i])
    for i in range(d):
        for j in range(i, d):
            cols.append(-0.5 * um[:, i] * um[:, j] * (1.0 if i == j else 2.0))
    A = np.column_stack(cols)
    coef, _, _, _ = np.linalg.lstsq(A * wm[:, None], ym * wm, rcond=None)
    c0 = float(coef[0])
    g = coef[1 : 1 + d]
    H = np.zeros((d, d), dtype=np.float64)
    idx = 1 + d
    for i in range(d):
        for j in range(i, d):
            H[i, j] = H[j, i] = coef[idx]
            idx += 1
    H = ensure_spd(H, floor=1e-4)
    u_star = np.linalg.solve(H, g)
    log_post_peak = float(c0 + 0.5 * float(g @ u_star))
    # Change of variables dx = L_c u => det(Sigma_theta) = det(cov_post) / det(H)
    sign_h, logdet_H = np.linalg.slogdet(H)
    _, logdet_cov = np.linalg.slogdet(cov_post)
    logZ_lap = log_post_peak + 0.5 * d * math.log(2.0 * math.pi) + 0.5 * (logdet_cov - logdet_H)
    return dict(
        logZ_laplace=round(float(logZ_lap), 4),
        log_post_peak_quad=round(log_post_peak, 4),
        n_fit_draws=int(np.sum(mask)),
    )


def verify_psis_estimator_synthetic() -> dict:
    """Self-test gpd_fit_zhang_stephens on synthetic GPD draws of known shape k_true."""
    rng = np.random.default_rng(20261205)
    report = {}
    for k_true in (-0.30, 0.00, 0.25, 0.50, 0.75):
        ests = []
        for _ in range(150):
            u = rng.uniform(1e-12, 1.0 - 1e-12, size=100)
            y = -np.log(1.0 - u) if abs(k_true) < 1e-9 else ((1.0 - u) ** (-k_true) - 1.0) / k_true
            kh, _ = gpd_fit_zhang_stephens(y)
            ests.append(kh)
        m = float(np.mean(ests))
        report[f"k_true={k_true:+.2f}"] = dict(mean_k_hat=round(m, 3), std_k_hat=round(float(np.std(ests)), 3))
        assert abs(m - k_true) < 0.16, f"PSIS sign/calibration failure: k_true={k_true}, got {m}"
    vals = [report[f"k_true={k:+.2f}"]["mean_k_hat"] for k in (-0.30, 0.00, 0.25, 0.50, 0.75)]
    assert vals == sorted(vals) and vals[0] < 0.0 and vals[-1] > 0.60, f"Monotonicity failure: {vals}"
    return report


def mvt_logpdf(X, mu, cov, df=5.0):
    X = np.atleast_2d(X)
    d = X.shape[1]
    L = np.linalg.cholesky(cov)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    sol = np.linalg.solve(L, (X - mu).T)
    maha = np.sum(sol * sol, axis=0)
    c = gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * math.log(df * math.pi) - 0.5 * logdet
    return c - 0.5 * (df + d) * np.log1p(maha / df)


def mvt_sample(rng, mu, cov, n, df=5.0):
    d = len(mu)
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal((n, d)) @ L.T
    u = rng.chisquare(df, size=(n, 1))
    return mu[None, :] + z / np.sqrt(u / df)


def log_prior_model(model_kind: str, theta: np.ndarray) -> float:
    for val, k in zip(theta[:5], KEYS_CL[:5]):
        lo, hi = COMMON_BOUNDS[k]
        if not (lo < val < hi):
            return -np.inf
    if model_kind == "CL":
        if not (KAPPA_BOUNDS_UNIF[0] < theta[5] < KAPPA_BOUNDS_UNIF[1]):
            return -np.inf
        return -LN_VOL_CL_UNIF
    if model_kind == "LCDM":
        if not (H_BOUNDS[0] < theta[5] < H_BOUNDS[1]):
            return -np.inf
        return -LN_VOL_LCDM
    if model_kind == "w0wa":
        h_v, w0_v, wa_v = float(theta[5]), float(theta[6]), float(theta[7])
        if not (H_BOUNDS[0] < h_v < H_BOUNDS[1]):
            return -np.inf
        if not (W0_BOUNDS[0] < w0_v < W0_BOUNDS[1] and WA_BOUNDS[0] < wa_v < WA_BOUNDS[1]):
            return -np.inf
        if (w0_v + wa_v) >= -0.02:
            return -np.inf
        return -LN_VOL_W0WA
    raise ValueError(model_kind)


# ---------------------------------------------------------------------------
# Multiprocessing worker state & portable hydrodynamic M_c(z) builder
# ---------------------------------------------------------------------------
_W = {}


def build_hydro_M_fine(suite: str, a_fine: np.ndarray, wm_tot: float, camels_data: dict) -> np.ndarray:
    """Build portable M_c(z) curve from bundled CAMELS summary or Okamoto+08 RT table,
    extended above z = 6 by virial atomic-cooling scaling (1+z)^{-3/2} and smoothly floored by M_atom."""
    from jeans_history import G_SI, KB_SI, MP_SI, MSUN_SI, RHO_CRIT100_SI

    z_f = 1.0 / a_fine - 1.0
    if suite == "Okamoto08":
        zs = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
        ms = np.array([9.3e9, 5.7e9, 3.5e9, 1.5e9, 7.0e8, 3.7e8, 1.0e8], dtype=np.float64)
    else:
        snaps = sorted(camels_data["highz_CV0_suites"][suite], key=lambda r: r["z"])
        zs = np.array([float(r["z"]) for r in snaps if float(r["z"]) <= 6.2], dtype=np.float64)
        ms = np.array([float(r["Mc_fit_Msun"]) for r in snaps if float(r["z"]) <= 6.2], dtype=np.float64)

    M_interp = np.exp(np.interp(np.log1p(z_f), np.log1p(zs), np.log(ms)))
    M_ext = np.where(z_f <= zs[-1], M_interp, ms[-1] * (((1.0 + z_f) / (1.0 + zs[-1])) ** -1.5))

    rho_m = RHO_CRIT100_SI * wm_tot * (a_fine ** -3)
    Delta_c = 18.0 * (math.pi ** 2)
    f_ion = 0.5 * (1.0 - np.tanh((z_f - 7.6) / 0.8))
    M_atom_n = ((2.0 * KB_SI * 1e4 / (1.22 * MP_SI * G_SI)) ** 1.5) / np.sqrt((4.0 * math.pi / 3.0) * Delta_c * rho_m) / MSUN_SI
    M_atom_i = ((2.0 * KB_SI * 1e4 / (0.59 * MP_SI * G_SI)) ** 1.5) / np.sqrt((4.0 * math.pi / 3.0) * Delta_c * rho_m) / MSUN_SI
    M_atom = np.exp(f_ion * np.log(M_atom_i) + (1.0 - f_ion) * np.log(M_atom_n))
    return (M_ext ** 4 + M_atom ** 4) ** 0.25


def init_worker():
    global _W
    if _W:
        return
    import v4_history as v4h
    import six_block_endpoint as sbe
    from jeans_history import thermal_grid

    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    paths = sbe.resolve_external_paths(SimpleNamespace(cobaya_path=None, camspec_path=None, unwise_dir=None, healpix_data=None))
    backends = sbe.load_likelihood_backends(paths)
    camels_data = json.loads((DATA / "camels_hydro_summary.json").read_text())

    desi_lines = [l.split() for l in (DATA / "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt").read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    desi_z = np.array([float(r[0]) for r in desi_lines])
    desi_val_bao = np.array([float(r[1]) for r in desi_lines])
    desi_qty = [r[2] for r in desi_lines]
    desi_cov_bao = np.loadtxt(DATA / "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt")
    idx_dm = next(i for i, (z, q) in enumerate(zip(desi_z, desi_qty)) if abs(z - 2.33) < 0.02 and q == "DM_over_rs")
    idx_dh = next(i for i, (z, q) in enumerate(zip(desi_z, desi_qty)) if abs(z - 2.33) < 0.02 and q == "DH_over_rs")
    desi_val_ap = desi_val_bao.copy()
    desi_val_ap[idx_dm], desi_val_ap[idx_dh] = 39.32, 8.600
    desi_cov_ap = desi_cov_bao.copy()
    desi_cov_ap[idx_dm, :] = desi_cov_ap[:, idx_dm] = 0.0
    desi_cov_ap[idx_dh, :] = desi_cov_ap[:, idx_dh] = 0.0
    desi_cov_ap[idx_dm, idx_dm] = 0.33 ** 2
    desi_cov_ap[idx_dh, idx_dh] = 0.066 ** 2
    desi_cov_ap[idx_dm, idx_dh] = desi_cov_ap[idx_dh, idx_dm] = 0.225 * 0.33 * 0.066
    desi_inv_ap = np.linalg.inv(desi_cov_ap)

    pp_lines = (DATA / "pantheon_plus/Pantheon+SH0ES.dat").read_text().splitlines()
    pp_hdr = pp_lines[0].split()
    pp_rows = [l.split() for l in pp_lines[1:] if l.strip()]
    izhd, izhel, imb = pp_hdr.index("zHD"), pp_hdr.index("zHEL"), pp_hdr.index("m_b_corr")
    pp_all_z = np.array([float(r[izhd]) for r in pp_rows])
    pp_all_zhel = np.array([float(r[izhel]) for r in pp_rows])
    pp_all_mb = np.array([float(r[imb]) for r in pp_rows])
    pp_mask = pp_all_z > 0.01
    pp_z, pp_zhel, pp_mb = pp_all_z[pp_mask], pp_all_zhel[pp_mask], pp_all_mb[pp_mask]
    pp_raw = np.loadtxt(DATA / "pantheon_plus/Pantheon+SH0ES_STAT+SYS.cov")
    pp_n = int(pp_raw[0])
    pp_prec = np.linalg.inv(pp_raw[1:].reshape(pp_n, pp_n)[np.ix_(pp_mask, pp_mask)])
    pp_w = pp_prec.sum(axis=0)
    pp_ws = float(pp_w.sum())

    u3_rows = [l.split() for l in (DATA / "union3/union3_lcparam_full.txt").read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    u3_z = np.array([float(r[1]) for r in u3_rows])
    u3_mb = np.array([float(r[4]) for r in u3_rows])
    u3_raw = np.loadtxt(DATA / "union3/union3_mag_covmat.txt")
    u3_n = int(u3_raw[0])
    u3_prec = np.linalg.inv(u3_raw[1:].reshape(u3_n, u3_n))
    u3_w = u3_prec.sum(axis=0)
    u3_ws = float(u3_w.sum())

    _, _, a_fine, _, _, _ = thermal_grid()
    # Empirical Cholesky factors for whitened optimization coordinates
    L_cl = np.linalg.cholesky(ensure_spd(CL_COV_PROP / 1.85))

    corr_lc = np.eye(6)
    corr_lc[1, 5] = corr_lc[5, 1] = -0.88
    corr_lc[2, 4] = corr_lc[4, 2] = +0.85
    corr_lc[1, 3] = corr_lc[3, 1] = -0.60
    corr_lc[3, 5] = corr_lc[5, 3] = +0.55
    corr_lc[0, 5] = corr_lc[5, 0] = +0.45
    corr_lc[0, 1] = corr_lc[1, 0] = -0.40
    sds_lc = np.array([1.20e-4, 6.19e-4, 1.266e-2, 3.587e-3, 7.016e-3, 2.746e-3])
    cov_lc = ensure_spd(np.outer(sds_lc, sds_lc) * corr_lc)
    L_lc = np.linalg.cholesky(cov_lc)

    corr_wa = np.eye(8)
    corr_wa[2, 4] = corr_wa[4, 2] = +0.85
    corr_wa[1, 3] = corr_wa[3, 1] = -0.55
    corr_wa[6, 7] = corr_wa[7, 6] = -0.90
    corr_wa[5, 6] = corr_wa[6, 5] = -0.45
    corr_wa[5, 7] = corr_wa[7, 5] = +0.25
    corr_wa[1, 5] = corr_wa[5, 1] = -0.35
    corr_wa[0, 1] = corr_wa[1, 0] = -0.35
    sds_wa = np.array([1.30e-4, 7.65e-4, 1.249e-2, 3.781e-3, 6.902e-3, 5.596e-3, 5.671e-2, 2.137e-1])
    cov_wa = ensure_spd(np.outer(sds_wa, sds_wa) * corr_wa)
    L_wa = np.linalg.cholesky(cov_wa)

    _W = dict(
        v4h=v4h, sbe=sbe, manifest=manifest, backends=backends, camels_data=camels_data, a_fine=a_fine,
        exe_sf=SF_DIR / "pert_engine/qb_class_scalefree", exe_gr=SF_DIR / "pert_engine/gr_class",
        desi_z=desi_z, desi_qty=desi_qty, desi_val_ap=desi_val_ap, desi_inv_ap=desi_inv_ap,
        idx_dm=idx_dm, idx_dh=idx_dh,
        pp_z=pp_z, pp_zhel=pp_zhel, pp_mb=pp_mb, pp_prec=pp_prec, pp_w=pp_w, pp_ws=pp_ws,
        u3_z=u3_z, u3_mb=u3_mb, u3_prec=u3_prec, u3_w=u3_w, u3_ws=u3_ws,
        L_cl=L_cl, L_lc=L_lc, L_wa=L_wa, cov_lc=cov_lc, cov_wa=cov_wa,
    )


def resolve_bg_kw(bg_kw_raw: dict | None, pars: dict) -> tuple[float, dict]:
    v4h = _W["v4h"]
    bg_kw = dict(bg_kw_raw or {})
    cw = float(bg_kw.pop("cw_wff", v4h.CW_VIR))
    if "OmL_bare" in bg_kw:
        oml = float(bg_kw.pop("OmL_bare"))
        bg_kw["rho_L_bare"] = oml * (0.672 ** 2)
    mf = bg_kw.get("M_fine_override")
    if isinstance(mf, str):
        if mf.startswith("const:"):
            bg_kw["M_fine_override"] = np.full_like(_W["a_fine"], float(mf.split(":")[1]))
        elif mf.startswith("hydro:"):
            suite = mf.split(":", 1)[1]
            wm_tot = float(pars["wb"]) + float(pars["wc"]) + 0.06 / 93.14
            bg_kw["M_fine_override"] = build_hydro_M_fine(suite, _W["a_fine"], wm_tot, _W["camels_data"])
    return cw, bg_kw


def eval_full_w(model_kind: str, pars: dict, precision: str = "fast", bg_kw: dict | None = None,
                c_E: float = 0.25, alpha_D: float = 0.5, homog_mode: bool = False,
                run_marginal: bool = False, threads: int = 1) -> dict:
    sbe = _W["sbe"]
    v4h = _W["v4h"]
    orig_bn = sbe.build_native
    last_meta = {}
    if model_kind == "CL":
        cw, kw_use = resolve_bg_kw(bg_kw, pars)

        def _bn(folder, model, phys, **kw):
            m = v4h.build_v4_table(
                Path(folder), phys, cw_wff=cw, locked_precision=kw.get("locked_precision", False),
                c_E=c_E, alpha_D=alpha_D, sf_mode=14, homog_mode=homog_mode, **kw_use,
            )
            last_meta.update(m)
            return m

        sbe.build_native = _bn
        spec = dict(model="v4_k6", k_params=6, alpha_D=alpha_D, c_E=c_E, physical=dict(pars))
    elif model_kind == "LCDM":
        spec = dict(model="LCDM", k_params=6, physical=dict(pars))
    elif model_kind == "w0wa":
        spec = dict(model="w0waCDM", k_params=8, physical=dict(pars))
    else:
        raise ValueError(model_kind)

    pert_fallback_homog = False
    try:
        with tempfile.TemporaryDirectory(prefix="v4aud_") as td:
            td_p = Path(td)
            try:
                res = sbe.evaluate_endpoint(
                    model_kind, spec, _W["manifest"], _W["backends"], _W["exe_sf"], _W["exe_gr"],
                    td_p, run_marginal=run_marginal, threads=threads, precision=precision,
                )
            except subprocess.CalledProcessError:
                if model_kind == "CL" and (not homog_mode) and bool(bg_kw):
                    # Discontinuous ablation (e.g. no_Matom reionization p' zero-crossing) stalled ndf15;
                    # retry with homogeneous perturbations and flag transparently in the receipt.
                    pert_fallback_homog = True
                    cw_fb, kw_fb = resolve_bg_kw(bg_kw, pars)
                    def _bn_fb(folder, model, phys, **kw):
                        m = v4h.build_v4_table(
                            Path(folder), phys, cw_wff=cw_fb, locked_precision=kw.get("locked_precision", False),
                            c_E=c_E, alpha_D=alpha_D, sf_mode=14, homog_mode=True, **kw_fb,
                        )
                        last_meta.update(m)
                        return m
                    sbe.build_native = _bn_fb
                    td_fb = td_p / "fb"
                    td_fb.mkdir(exist_ok=True)
                    res = sbe.evaluate_endpoint(
                        model_kind, spec, _W["manifest"], _W["backends"], _W["exe_sf"], _W["exe_gr"],
                        td_fb, run_marginal=run_marginal, threads=threads, precision=precision,
                    )
                    td_p = td_fb
                else:
                    raise
            bg = sbe.read_class_table(next(td_p.rglob("*background.dat")))
            z_asc = bg["z"][::-1]
            dm_asc = bg["comov. dist."][::-1]
            H_asc = bg["H [1/Mpc]"][::-1]
            dm_sp = PchipInterpolator(z_asc, dm_asc)
            dh_sp = PchipInterpolator(z_asc, 1.0 / H_asc)
            rd = float(res["rd_Mpc"])
            pred = np.array([
                float(dm_sp(zb)) / rd if qty == "DM_over_rs" else
                (float(dh_sp(zb)) / rd if qty == "DH_over_rs" else (zb * ((float(dm_sp(zb)) / rd) ** 2) * (float(dh_sp(zb)) / rd)) ** (1.0 / 3.0))
                for zb, qty in zip(_W["desi_z"], _W["desi_qty"])
            ])
            e_ap = pred - _W["desi_val_ap"]
            chi2_ap = float(e_ap @ _W["desi_inv_ap"] @ e_ap)
            dm233, dh233 = float(pred[_W["idx_dm"]]), float(pred[_W["idx_dh"]])

            d_pp = 5.0 * np.log10((1.0 + _W["pp_zhel"]) * dm_sp(_W["pp_z"])) + 25.0 - _W["pp_mb"]
            d_pp = d_pp - float(d_pp @ _W["pp_w"]) / _W["pp_ws"]
            chi2_pp = float(d_pp @ (_W["pp_prec"] @ d_pp))

            d_u3 = 5.0 * np.log10((1.0 + _W["u3_z"]) * dm_sp(_W["u3_z"])) + 25.0 - _W["u3_mb"]
            d_u3 = d_u3 - float(d_u3 @ _W["u3_w"]) / _W["u3_ws"]
            chi2_u3 = float(d_u3 @ (_W["u3_prec"] @ d_u3))
    finally:
        sbe.build_native = orig_bn

    Q6_bao = float(res["Q6"])
    Q6_ap = Q6_bao - float(res["blocks_profile"]["DESI"]) + chi2_ap
    Q5_nosn = Q6_bao - float(res["blocks_profile"]["SN"])
    Q6_pp = Q5_nosn + chi2_pp
    Q6_u3 = Q5_nosn + chi2_u3
    chi2_des_y6 = ((res["S8"] - DES_Y6_S8) / DES_Y6_SIG) ** 2
    chi2_kids = ((res["S8"] - KIDS_S8) / KIDS_SIG) ** 2
    Q8_bao = Q6_bao + chi2_des_y6 + chi2_kids
    Q8_ap = Q6_ap + chi2_des_y6 + chi2_kids
    Q_cmb = float(res["blocks_profile"]["CamSpec_PR4"] + res["blocks_profile"]["lowTT"] + res["blocks_profile"]["lowEE"])
    out = dict(
        Q6_bao=round(Q6_bao, 4), Q6_ap=round(Q6_ap, 4), Q8_bao=round(Q8_bao, 4), Q8_ap=round(Q8_ap, 4),
        Q6_pp=round(Q6_pp, 4), Q6_u3=round(Q6_u3, 4), Q5_nosn=round(Q5_nosn, 4), Q_cmb=round(Q_cmb, 4),
        chi2_desi_bao=round(float(res["blocks_profile"]["DESI"]), 4), chi2_desi_ap=round(chi2_ap, 4),
        chi2_pp=round(chi2_pp, 4), chi2_u3=round(chi2_u3, 4),
        chi2_des_y6=round(chi2_des_y6, 4), chi2_kids=round(chi2_kids, 4),
        blocks={k: round(float(v), 4) for k, v in res["blocks_profile"].items()},
        H0=round(float(res["H0"]), 3), rd_Mpc=round(float(res["rd_Mpc"]), 4),
        S8=round(float(res["S8"]), 4), sigma8=round(float(res["sigma8"]), 4),
        DM_233=round(dm233, 4), DH_233=round(dh233, 4), AP_233=round(dm233 / dh233, 4),
        w0=round(float(last_meta["w0"]), 4) if "w0" in last_meta else None,
        Xi1=round(float(last_meta["Xi1"]), 4) if "Xi1" in last_meta else None,
        weyl_cons_err=float(last_meta["weyl_cons_err"]) if "weyl_cons_err" in last_meta else None,
        bianchi_res=float(last_meta["bianchi_res"]) if "bianchi_res" in last_meta else None,
        bg_consistency=res.get("background_consistency"),
        pert_fallback_homog=pert_fallback_homog,
        pars={k: float(v) for k, v in pars.items()},
    )
    if run_marginal and "Q6_marginal" in res:
        out["Q6_marginal"] = round(float(res["Q6_marginal"]), 4)
        out["blocks_marginal"] = {k: round(float(v), 4) for k, v in res["blocks_marginal"].items()}
        out["unwise_smc_std"] = round(float(res.get("lensing_marginal_std", 0.0)), 4)
    return out


def eval_cmb_fast_w(model_kind: str, pars: dict) -> float:
    sbe = _W["sbe"]
    v4h = _W["v4h"]
    cfg = dict(_W["manifest"]["locked_class_precision"])
    cfg.update(sbe.FAST_CLASS_PRECISION)
    cfg.update(sbe.NEUTRINO_CFG)
    cfg["output"] = "tCl,pCl,lCl"
    cfg["non linear"] = "none"
    for k in ("z_pk", "P_k_max_1/Mpc", "k_per_decade_for_pk"):
        cfg.pop(k, None)
    cfg.update(omega_b=pars["wb"], omega_cdm=pars["wc"], A_s=float(1e-10 * math.exp(pars["logA"])), n_s=pars["ns"], tau_reio=pars["tau"])
    env = dict(os.environ, OMP_NUM_THREADS="1")
    try:
        with tempfile.TemporaryDirectory(prefix="cmbw_") as td:
            td_p = Path(td)
            full = td_p / "full"
            full.mkdir()
            cfg["root"] = str(full / "out_")
            if model_kind == "LCDM":
                cfg["h"] = pars["h"]
                exe = _W["exe_gr"]
            else:
                hist = td_p / "hist"
                meta = v4h.build_v4_table(hist, pars, cw_wff=v4h.CW_VIR, locked_precision=False, c_E=0.25, alpha_D=0.5, sf_mode=14)
                cfg["h"] = meta["h"]
                cfg["Omega_Lambda"] = 0
                exe = _W["exe_sf"]
                env["RT_BIND_BIAS"] = "-1.0"
                env["RT_BIND_TABLE"] = str(hist / "table.bin")
            (full / "run.ini").write_text("\n".join(f"{k} = {v}" for k, v in cfg.items()) + "\n")
            subprocess.run([str(exe), str(full / "run.ini")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            dt = sbe.dl_from_folder(full, "TT", lensed=True)
            dx = sbe.dl_from_folder(full, "TE", lensed=True)
            de = sbe.dl_from_folder(full, "EE", lensed=True)
            cmb = sbe._profile_cmb(_W["backends"]["primary"], _W["backends"]["low_tt"], _W["backends"]["low_ee"], dt, dx, de)
            return float(cmb["blocks"]["CamSpec_PR4"] + cmb["blocks"]["lowTT"] + cmb["blocks"]["lowEE"])
    except Exception:
        return 1e9


def theta_s_align_kappa(pars_base: dict, bg_kw_raw: dict) -> float:
    """Single canonical Definition A of 1-parameter theta_s-aligned kappa (F3, P7):
    fix (wb, wc, logA, ns, tau) at pars_base and solve D_M(z_*; kappa) = D_M(z_*; canon) via brentq."""
    v4h = _W["v4h"]

    def dm_zstar(p_dict, kw_raw):
        cw_v, kw_use = resolve_bg_kw(kw_raw, p_dict)
        N_g, rows_g, _ = v4h.integrate_v4_bg(p_dict, cw_wff=cw_v, locked_precision=False, **kw_use)
        z_g = np.expm1(-N_g)[::-1]
        H_g = rows_g[:, 4][::-1]
        u = np.linspace(0.0, math.log(1090.0), 800)
        zu = np.expm1(u)
        Hu = np.interp(zu, z_g, H_g)
        return float(_trapezoid((1.0 + zu) / Hu, u))

    dm_ref = dm_zstar(pars_base, {})

    def res_k(kv):
        return dm_zstar(dict(pars_base, kappa=float(kv)), bg_kw_raw) - dm_ref

    lo, hi = 0.05, 2.80
    if "OmL_bare" in bg_kw_raw and float(bg_kw_raw["OmL_bare"]) > 0.45:
        lo = 0.01
    if bg_kw_raw.get("use_rho_m", False):
        lo, hi = 0.02, 0.50
    if bg_kw_raw.get("beta_exp", 1.0) == 0.0:
        lo, hi = 0.05, 50.0
    if bg_kw_raw.get("beta_exp", 1.0) == 2.0:
        lo, hi = 0.05, 5.0
    return float(brentq(res_k, lo, hi, xtol=1e-4))


def make_simplex(d: int, scale: float) -> np.ndarray:
    S = np.zeros((d + 1, d), dtype=float)
    for i in range(d):
        S[i + 1, i] = scale
    return S


def run_restarted_opt(obj_fn, d: int, method: str = "COBYQA", max_rounds: int = 3,
                      fev_per_round: int = 45, gain_tol: float = 0.02, init_radius: float = 0.70) -> tuple[np.ndarray, list[dict], bool]:
    """Run multi-round optimization with explicit restart convergence gate (gain < gain_tol)
    and full scipy diagnostics (success, message, nit, nfev) per round (F1)."""
    u_cur = np.zeros(d, dtype=float)
    f_prev = float(obj_fn(u_cur))
    rounds = []
    converged = False
    rad = float(init_radius)
    for rd in range(1, max_rounds + 1):
        if method == "COBYQA":
            sol = minimize(
                obj_fn, u_cur, method="COBYQA",
                options=dict(initial_tr_radius=rad, final_tr_radius=0.025, maxfev=fev_per_round),
            )
            spr = None
        else:
            sol = minimize(
                obj_fn, u_cur, method="Nelder-Mead",
                options=dict(
                    initial_simplex=u_cur[None, :] + make_simplex(d, rad),
                    xatol=0.025, fatol=0.01, maxfev=fev_per_round,
                ),
            )
            spr = round(float(np.max(sol.final_simplex[1]) - np.min(sol.final_simplex[1])), 4)
        f_new = float(sol.fun)
        gain = float(f_prev - f_new)
        u_cur = np.asarray(sol.x, dtype=float)
        rec = dict(
            round=rd, method=method, init_radius=round(rad, 3),
            nfev=int(sol.nfev), nit=int(getattr(sol, "nit", 0)),
            success=bool(sol.success), message=str(sol.message),
            best_val=round(f_new, 4), gain=round(gain, 4),
        )
        if spr is not None:
            rec["final_simplex_spread"] = spr
        rounds.append(rec)
        f_prev = min(f_prev, f_new)
        # Converged if: (a) restart round >= 2 improved by < gain_tol, OR (b) COBYQA converged tightly on round 1 and verified on round 2
        if rd >= 2 and gain < gain_tol:
            converged = True
            break
        if method == "COBYQA" and bool(sol.success) and rd == 1:
            # One concise verification round at smaller radius to prove < gain_tol stability
            rad = max(0.15, 0.35 * rad)
            fev_per_round = max(25, int(0.6 * fev_per_round))
        else:
            rad = max(0.18, 0.50 * rad)
    return u_cur, rounds, converged


def run_job_worker(job: dict) -> dict:
    t0 = time.time()
    jid = job["id"]
    jtype = job["type"]
    P_CL = dict(job.get("base_pars") or _W["manifest"]["v40_locked_endpoints"]["Cosmic_Levity_k6"]["physical"])
    P_LC = dict(job.get("base_pars") or _W["manifest"]["v40_locked_endpoints"]["Flat_LCDM_k6"]["physical"])
    P_WA = dict(job.get("base_pars") or _W["manifest"]["v40_locked_endpoints"]["Flat_w0waCDM_k8"]["physical"])

    if jtype == "eval_single":
        mk = job["model"]
        pars = dict(job.get("pars") or (P_CL if mk == "CL" else (P_LC if mk == "LCDM" else P_WA)))
        res = eval_full_w(
            mk, pars, precision=job.get("precision", "locked"), bg_kw=job.get("bg_kw"),
            c_E=job.get("c_E", 0.25), alpha_D=job.get("alpha_D", 0.5),
            homog_mode=job.get("homog_mode", False), run_marginal=job.get("run_marginal", False), threads=1,
        )
        return dict(id=jid, type=jtype, model=mk, precision=job.get("precision", "locked"), elapsed=round(time.time() - t0, 1), res=res)

    if jtype == "align_only":
        bg_kw = dict(job.get("bg_kw") or {})
        p_al = dict(P_CL)
        p_al["kappa"] = theta_s_align_kappa(p_al, bg_kw)
        res = eval_full_w("CL", p_al, precision="fast", bg_kw=bg_kw)
        return dict(id=jid, type=jtype, bg_kw=bg_kw, elapsed=round(time.time() - t0, 1), res=res)

    if jtype == "opt_full":
        mk = job["model"]
        tkey = job["target_key"]
        bg_kw = dict(job.get("bg_kw") or {})
        keys = KEYS_CL if mk == "CL" else (KEYS_LC if mk == "LCDM" else KEYS_WA)
        L = _W["L_cl"] if mk == "CL" else (_W["L_lc"] if mk == "LCDM" else _W["L_wa"])
        p_base = dict(P_CL if mk == "CL" else (P_LC if mk == "LCDM" else P_WA))
        aligned_res = None
        if mk == "CL" and job.get("do_align", False):
            p_base["kappa"] = theta_s_align_kappa(p_base, bg_kw)
            aligned_res = eval_full_w("CL", p_base, precision="fast", bg_kw=bg_kw)
        u_shift = np.asarray(job.get("u_shift", [0.0] * len(keys)), dtype=float)
        x0 = np.array([p_base[k] for k in keys], dtype=float) + L @ u_shift
        p_start = {k: float(v) for k, v in zip(keys, x0)}
        init_eval = eval_full_w(mk, p_start, precision="fast", bg_kw=bg_kw)

        best_rec = {"val": float(init_eval[tkey]), "res": init_eval, "u": np.zeros(len(keys))}
        eval_cache = {}
        nfev = [1]

        def obj(u):
            u = np.asarray(u, dtype=float)
            key_u = tuple(np.round(u, 7))
            if key_u in eval_cache:
                return eval_cache[key_u]
            p = {k: float(v) for k, v in zip(keys, x0 + L @ u)}
            if not (0.0205 < p["wb"] < 0.0240 and 0.105 < p["wc"] < 0.135 and 0.02 < p["tau"] < 0.10):
                return 1e9
            if mk == "CL" and not (0.005 < p["kappa"] < 60.0):
                return 1e9
            if mk in ("LCDM", "w0wa") and not (0.55 < p["h"] < 0.85):
                return 1e9
            if mk == "w0wa" and (not (-3.0 < p["w0"] < 1.0 and -3.0 < p["wa"] < 2.0) or (p["w0"] + p["wa"]) >= -0.02):
                return 1e9
            nfev[0] += 1
            try:
                r = eval_full_w(mk, p, precision="fast", bg_kw=bg_kw)
                val = float(r[tkey])
                eval_cache[key_u] = val
                if val < best_rec["val"]:
                    best_rec["val"] = val
                    best_rec["res"] = r
                    best_rec["u"] = u.copy()
                return val
            except Exception:
                return 1e9

        method = job.get("optimizer", "COBYQA")
        max_rounds = int(job.get("max_rounds", 3))
        fev_per_round = int(job.get("fev_per_round", 48 if len(keys) == 6 else 64))
        init_radius = float(job.get("init_radius", 0.65))
        _, rounds, converged = run_restarted_opt(
            obj, len(keys), method=method, max_rounds=max_rounds,
            fev_per_round=fev_per_round, gain_tol=0.02, init_radius=init_radius,
        )
        return dict(
            id=jid, type=jtype, model=mk, target_key=tkey, bg_kw=bg_kw,
            optimizer=method, converged=bool(converged), rounds=rounds,
            start_u_shift=u_shift.tolist(), init_target=round(float(init_eval[tkey]), 4),
            best_target=round(best_rec["val"], 4), total_nfev=int(nfev[0]),
            aligned=aligned_res, fast=best_rec["res"],
            elapsed=round(time.time() - t0, 1),
        )

    raise ValueError(jtype)


def run_cmb_chain_worker(chain_spec: dict) -> list[dict]:
    """Warm-started, restart-converged sequential CMB-only chain (F2)."""
    mk = chain_spec["model"]
    kappas = chain_spec.get("kappas", [None])
    p_cur = dict(chain_spec["start_pars"])
    method = chain_spec.get("optimizer", "COBYQA")
    out_list = []

    for k_fix in kappas:
        t0 = time.time()
        if mk == "LCDM":
            keys = KEYS_LC
            L = _W["L_lc"]
            jid = "CMB_LCDM"
        else:
            keys = KEYS_CL[:5]
            L = _W["L_cl"][:5, :5]
            p_cur["kappa"] = float(k_fix)
            jid = f"CMB_CL_k{int(round(k_fix * 1000)):03d}"

        x0 = np.array([p_cur[k] for k in keys], dtype=float)
        best_p = dict(p_cur)
        best_v = [eval_cmb_fast_w(mk, p_cur)]
        nfev = [1]

        def obj(u):
            p = {k: float(v) for k, v in zip(keys, x0 + L @ u)}
            if mk == "CL":
                p["kappa"] = float(k_fix)
            if not (0.020 < p["wb"] < 0.025 and 0.10 < p["wc"] < 0.14 and 0.01 < p["tau"] < 0.12):
                return 1e9
            if mk == "LCDM" and not (0.58 < p["h"] < 0.78):
                return 1e9
            nfev[0] += 1
            v = eval_cmb_fast_w(mk, p)
            if v < best_v[0]:
                best_v[0] = v
                best_p.clear()
                best_p.update(p)
            return v

        _, rounds, converged = run_restarted_opt(
            obj, len(keys), method=method, max_rounds=3, fev_per_round=42, gain_tol=0.02, init_radius=0.65,
        )
        res = eval_full_w(mk, best_p, precision="fast")
        p_cur = dict(best_p)  # warm-start next kappa from converged neighbor!
        rec = dict(
            id=jid, type="cmb_only", model=mk, kappa=k_fix,
            optimizer=method, converged=bool(converged), rounds=rounds,
            total_nfev=int(nfev[0]), elapsed=round(time.time() - t0, 1), res=res,
        )
        out_list.append(rec)
        print(f"  [CMB DONE] {jid:14s} | Q_cmb={res['Q_cmb']:.2f} | Q6_bao={res['Q6_bao']:.2f} | conv={converged} | nfev={nfev[0]} | {rec['elapsed']}s", flush=True)
    return out_list


def eval_table5_exact(pars: dict) -> dict:
    """Recompute exact 9-variable Table 5 at z=0 (c_E=0.25, c_E=0.00, GR) + OpenMP 1 vs 4 check."""
    import v4_history as v4h
    from neutrino_config import NEUTRINO_CFG
    from reproduce import read_class_table

    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"
    exe_gr = SF_DIR / "pert_engine/gr_class"
    ks_target = (0.001, 0.003, 0.01, 0.05, 0.1, 0.2)

    with tempfile.TemporaryDirectory(prefix="t5_cert_") as td:
        td_p = Path(td)

        def run_one(tag, exe, ce, threads=1):
            base = dict(manifest["table5_mg_precision"])
            base.update(NEUTRINO_CFG)
            env = dict(os.environ, OMP_NUM_THREADS=str(threads))
            if exe == exe_sf:
                hd = td_p / f"h_{tag}"
                meta = v4h.build_v4_table(hd, pars, c_E=ce, alpha_D=0.5, sf_mode=14)
                h_val = float(meta["h"])
                base.update(Omega_Lambda=0)
                env["RT_BIND_BIAS"] = "-1.0"
                env["RT_BIND_TABLE"] = str(hd / "table.bin")
            else:
                h_val = float(manifest["v40_locked_endpoints"]["Flat_LCDM_k6"]["physical"]["h"])
            base.update(h=h_val, omega_b=pars["wb"], omega_cdm=pars["wc"],
                        A_s=1e-10 * math.exp(pars["logA"]), n_s=pars["ns"], tau_reio=pars["tau"])
            md = td_p / f"m_{tag}"
            md.mkdir()
            (md / "run.ini").write_text("\n".join([f"root = {md / 'out_'}"] + [f"{k} = {v}" for k, v in base.items()]) + "\n")
            subprocess.run([str(exe), str(md / "run.ini")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            bg = read_class_table(next(md.glob("*background.dat")), np)
            tk_path = next(md.glob("*z1_tk.dat"))
            tk = read_class_table(tk_path, np)
            raw_tk = np.loadtxt(tk_path)
            zr = bg["z"][::-1]
            kc = next(c for c in tk if c.startswith("k"))
            kp = tk[kc] * h_val
            hz = float(np.interp(0.0, zr, bg["H [1/Mpc]"][::-1]))
            rb = float(np.interp(0.0, zr, bg["(.)rho_b"][::-1]))
            rc = float(np.interp(0.0, zr, bg["(.)rho_cdm"][::-1]))
            rnu = float(np.interp(0.0, zr, bg["(.)rho_ncdm[0]"][::-1]))
            pnu = float(np.interp(0.0, zr, bg["(.)p_ncdm[0]"][::-1]))
            rm = rb + rc + rnu
            Dm = (rc * tk["d_cdm"] + rb * (tk["d_b"] + 3 * hz * tk["t_b"] / (kp ** 2))
                  + rnu * tk["d_ncdm[0]"] + 3 * hz * (rnu + pnu) * tk["t_ncdm[0]"] / (kp ** 2)) / rm
            lnk = np.log(kp)
            sp_phi = CubicSpline(lnk, tk["phi"])
            sp_psi = CubicSpline(lnk, tk["psi"])
            sp_Dm = CubicSpline(lnk, Dm)
            sgn = -1.0 if float(-(0.1 ** 2) * sp_psi(math.log(0.1)) / (1.5 * rm * sp_Dm(math.log(0.1)))) < 0 else 1.0
            rows = {}
            for kt in ks_target:
                lk = math.log(kt)
                ph, ps, dm = float(sp_phi(lk)), float(sp_psi(lk)), float(sp_Dm(lk))
                den = 1.5 * rm * dm
                rows[kt] = (sgn * (-(kt ** 2) * ps / den), sgn * (-(kt ** 2) * (ph + ps) / (2.0 * den)), ph / ps)
            return rows, raw_tk

        r25_t1, tk1 = run_one("cE025_t1", exe_sf, 0.25, threads=1)
        _, tk4 = run_one("cE025_t4", exe_sf, 0.25, threads=4)
        r00, _ = run_one("cE000", exe_sf, 0.00, threads=1)
        rgr, _ = run_one("gr", exe_gr, 0.00, threads=1)

    omp_diff = float(np.max(np.abs(tk4 - tk1)))
    max_id_err = 0.0
    grid_z0 = []
    for kt in ks_target:
        m25, s25, e25 = r25_t1[kt]
        m00, s00, e00 = r00[kt]
        mgr, sgr, _ = rgr[kt]
        max_id_err = max(max_id_err, abs(s25 - 0.5 * m25 * (1.0 + e25)))
        grid_z0.append(dict(
            k_Mpc_inv=kt,
            mu_abs_cE0p25=round(m25, 6), Sigma_abs_cE0p25=round(s25, 6), eta_abs_cE0p25=round(e25, 6),
            mu_abs_cE0p00=round(m00, 6), Sigma_abs_cE0p00=round(s00, 6), eta_abs_cE0p00=round(e00, 6),
            mu_abs_GR=round(mgr, 6), Sigma_abs_GR=round(sgr, 6),
        ))
    return dict(max_identity_err=max_id_err, omp_max_dTk=omp_diff, z0_grid=grid_z0)


# ---------------------------------------------------------------------------
# Phase B ALL-3-MODELS: Widened-Proposal PSIS + Laplace + 16-Draw Locked SMC Cal (F5)
# ---------------------------------------------------------------------------
def eval_is_draw_any(args_tuple):
    model_kind, theta = args_tuple
    theta = np.asarray(theta, dtype=np.float64)
    lp = log_prior_model(model_kind, theta)
    keys = KEYS_CL if model_kind == "CL" else (KEYS_LC if model_kind == "LCDM" else KEYS_WA)
    if not np.isfinite(lp):
        return dict(ok=False, model=model_kind, theta=theta.tolist(), log_prior=-np.inf, log_like_bao=-np.inf, log_like_ap=-np.inf)
    pars = {k: float(v) for k, v in zip(keys, theta)}
    try:
        r = eval_full_w(model_kind, pars, precision="fast")
        out = dict(
            ok=True, model=model_kind, theta=theta.tolist(), log_prior=float(lp),
            log_like_bao=-0.5 * float(r["Q6_bao"]), log_like_ap=-0.5 * float(r["Q6_ap"]),
            Q6_bao=r["Q6_bao"], Q6_ap=r["Q6_ap"], Q8_bao=r["Q8_bao"],
            H0=r["H0"], rd_Mpc=r["rd_Mpc"], S8=r["S8"], sigma8=r["sigma8"],
        )
        if model_kind == "CL":
            out["w0"] = r["w0"]
            out["Xi1"] = r["Xi1"]
        return out
    except Exception:
        return dict(ok=False, model=model_kind, theta=theta.tolist(), log_prior=float(lp), log_like_bao=-np.inf, log_like_ap=-np.inf)


def eval_cal_draw_worker(args_tuple):
    model_kind, theta = args_tuple
    keys = KEYS_CL if model_kind == "CL" else (KEYS_LC if model_kind == "LCDM" else KEYS_WA)
    pars = {k: float(v) for k, v in zip(keys, theta)}
    rf = eval_full_w(model_kind, pars, precision="fast", run_marginal=False, threads=2)
    rl = eval_full_w(model_kind, pars, precision="locked", run_marginal=True, threads=2)
    return dict(
        model=model_kind, theta=[float(v) for v in theta],
        Q6_fast=rf["Q6_bao"], Q6_locked=rl["Q6_bao"], Q6_locked_smc=rl["Q6_marginal"],
        dQ_locked_minus_fast=round(float(rl["Q6_bao"] - rf["Q6_bao"]), 4),
        dQ_smc_minus_locked=round(float(rl["Q6_marginal"] - rl["Q6_bao"]), 4),
        dQ_smc_minus_fast=round(float(rl["Q6_marginal"] - rf["Q6_bao"]), 4),
    )


def summarize_is_draws(model_kind: str, rows: list[dict], mu_prop: np.ndarray, cov_prop: np.ndarray,
                       df: float, lw_shift: np.ndarray | None, ll_key: str, label: str) -> dict:
    keys = KEYS_CL if model_kind == "CL" else (KEYS_LC if model_kind == "LCDM" else KEYS_WA)
    X = np.array([r["theta"] for r in rows], dtype=np.float64)
    ok = np.array([bool(r["ok"]) for r in rows])
    log_g = mvt_logpdf(X, mu_prop, cov_prop, df=df)
    log_post = np.array([(r[ll_key] + r["log_prior"]) if r["ok"] else -np.inf for r in rows], dtype=np.float64)
    lw = np.where(ok, log_post - log_g, -np.inf)
    if lw_shift is not None:
        lw = np.where(ok, lw + lw_shift, -np.inf)
        log_post = np.where(ok, log_post + lw_shift, -np.inf)

    ps = psis_smooth_and_khat(lw)
    fin = ps["fin_mask"]
    w = ps["w_psis"]
    lap = laplace_logZ_from_draws(X[fin], log_post[fin], w)

    rng_bt = np.random.default_rng(12345)
    bt_vals = []
    for _ in range(400):
        idx = rng_bt.integers(0, len(lw), size=len(lw))
        sub = lw[idx]
        f_sub = np.isfinite(sub)
        if np.any(f_sub):
            bt_vals.append(float(logsumexp(sub[f_sub]) - math.log(len(sub))))
    se_boot = float(np.std(bt_vals, ddof=1))

    def wstat(arr):
        arr = np.asarray(arr, dtype=np.float64)
        mu = float(np.sum(w * arr))
        sd = float(math.sqrt(max(0.0, np.sum(w * (arr - mu) ** 2))))
        idx = np.argsort(arr)
        cdf = np.cumsum(w[idx])
        return dict(
            mean=round(mu, 6), std=round(sd, 6),
            q16=round(float(np.interp(0.16, cdf, arr[idx])), 6),
            median=round(float(np.interp(0.50, cdf, arr[idx])), 6),
            q84=round(float(np.interp(0.84, cdf, arr[idx])), 6),
        )

    post = {k: wstat(X[fin, j]) for j, k in enumerate(keys)}
    derived_keys = ("H0", "rd_Mpc", "S8", "sigma8", "w0", "Xi1") if model_kind == "CL" else ("H0", "rd_Mpc", "S8", "sigma8")
    for dk in derived_keys:
        if dk in rows[int(np.where(fin)[0][0])]:
            post[dk] = wstat([rows[i][dk] for i in np.where(fin)[0]])

    print(
        f"  [{label:14s}] logZ_psis={ps['logZ_psis']:.3f} (Laplace={lap['logZ_laplace']:.3f}) +/- {se_boot:.3f} | "
        f"k_hat={ps['k_hat']:+.3f} (thr {ps['k_threshold']:.3f}) | ESS_psis={ps['ess_psis']:.1f}/{ps['S_finite']}",
        flush=True,
    )
    return dict(
        n_draws=int(len(rows)),
        S_finite=ps["S_finite"],
        logZ_psis=round(ps["logZ_psis"], 4),
        logZ_raw=round(ps["logZ_raw"], 4),
        logZ_laplace=lap["logZ_laplace"],
        se_logZ_boot=round(se_boot, 4),
        k_hat=ps["k_hat"],
        k_threshold=ps["k_threshold"],
        ess_raw=ps["ess_raw"],
        ess_psis=ps["ess_psis"],
        posteriors=post,
    )


def run_phase_b_all(workers: int, n_cl: int = 1500, n_lc: int = 1000, n_wa: int = 1000, n_cal: int = 16):
    t0 = time.time()
    stamp = provenance_stamp()
    print(f"=== PHASE B ALL-3-MODELS PSIS + LAPLACE + 16-DRAW LOCKED SMC CAL (F5) | workers={workers} ===", flush=True)
    syn = verify_psis_estimator_synthetic()
    print(f"  [PASS] Synthetic GPD self-test passed.", flush=True)

    ctx = mp.get_context("spawn")
    prop_meta = {}

    def sample_model(model_kind: str, n_draws: int, jsonl_path: Path, seed: int,
                     mu_init: np.ndarray, cov_init: np.ndarray, do_pilot: bool = False):
        # Check if proposal already frozen in sidecar or Phase B receipt
        pfile = RECEIPTS / f"V40_K6_PHASE_B_{model_kind}_PROPOSAL.json"
        if pfile.exists() and jsonl_path.exists():
            pm = json.loads(pfile.read_text())
            mu_p = np.array(pm["mu_prop"], dtype=np.float64)
            cov_p = np.array(pm["cov_prop"], dtype=np.float64)
        elif do_pilot and not jsonl_path.exists():
            print(f"  [{model_kind}] Running 140-draw pilot to measure empirical covariance...", flush=True)
            rng_pil = np.random.default_rng(seed + 999)
            pil_X = mvt_sample(rng_pil, mu_init, ensure_spd(cov_init * 1.6), 140, df=5.0)
            with ctx.Pool(processes=workers, initializer=init_worker) as pool:
                pil_rows = pool.map(eval_is_draw_any, [(model_kind, x) for x in pil_X])
            ok_idx = [i for i, r in enumerate(pil_rows) if r["ok"]]
            Xp = np.array([pil_rows[i]["theta"] for i in ok_idx], dtype=np.float64)
            lg_p = mvt_logpdf(Xp, mu_init, ensure_spd(cov_init * 1.6), df=5.0)
            lw_p = np.array([pil_rows[i]["log_like_bao"] + pil_rows[i]["log_prior"] - lg for i, lg in zip(ok_idx, lg_p)])
            w_p = np.exp(lw_p - np.max(lw_p))
            w_p /= np.sum(w_p)
            mu_p = np.sum(w_p[:, None] * Xp, axis=0)
            dx_p = Xp - mu_p[None, :]
            cov_emp = ensure_spd((dx_p.T * w_p) @ dx_p)
            # Blend 80% empirical + 20% prior diagonal floor for stability
            cov_p = ensure_spd((0.85 * cov_emp + 0.15 * np.diag(np.diag(cov_init))) * 1.85)
            pfile.write_text(json.dumps(dict(model=model_kind, df=5.0, inflation=1.85, mu_prop=mu_p.tolist(), cov_prop=cov_p.tolist()), indent=2) + "\n")
        else:
            mu_p = np.asarray(mu_init, dtype=np.float64)
            cov_p = ensure_spd(cov_init)
            if model_kind != "CL":
                pfile.write_text(json.dumps(dict(model=model_kind, df=5.0, inflation=1.85, mu_prop=mu_p.tolist(), cov_prop=cov_p.tolist()), indent=2) + "\n")

        rng = np.random.default_rng(seed)
        prop_all = mvt_sample(rng, mu_p, cov_p, n_draws, df=5.0)
        rows = []
        if jsonl_path.exists():
            rows = [json.loads(l) for l in jsonl_path.read_text().splitlines() if l.strip()]
        rem = prop_all[len(rows):]
        print(f"  [{model_kind}] {len(rows)}/{n_draws} draws present ({len(rem)} remaining) -> {jsonl_path.name}", flush=True)
        if len(rem) > 0:
            with ctx.Pool(processes=workers, initializer=init_worker) as pool:
                batch_sz = workers * 4
                for b0 in range(0, len(rem), batch_sz):
                    batch = rem[b0 : b0 + batch_sz]
                    res_b = pool.map(eval_is_draw_any, [(model_kind, x) for x in batch])
                    with jsonl_path.open("a") as f:
                        for r in res_b:
                            f.write(json.dumps(r) + "\n")
                            rows.append(r)
                    if len(rows) % 120 == 0 or len(rows) == n_draws:
                        print(f"    [{model_kind} IS {len(rows):4d}/{n_draws}] elapsed={time.time()-t0:.0f}s", flush=True)
        prop_meta[model_kind] = dict(df=5.0, mu_prop=mu_p.tolist(), cov_prop=cov_p.tolist(), jsonl=jsonl_path.name)
        return rows, mu_p, cov_p

    # 1. CL (reuses verified 1,500 draws in V40_K6_PHASE_B_IS_DRAWS.jsonl)
    rows_cl, mu_cl, cov_cl = sample_model("CL", n_cl, RECEIPTS / "V40_K6_PHASE_B_IS_DRAWS.jsonl", 20261205, CL_MU_PROP, CL_COV_PROP, do_pilot=False)

    # 2. LCDM (1,000 widened Student-t draws)
    mu_lc_0 = np.array([0.022305, 0.117928, 3.05364, 0.966726, 0.060138, 0.68089], dtype=np.float64)
    corr_lc = np.eye(6)
    corr_lc[1, 5] = corr_lc[5, 1] = -0.88
    corr_lc[2, 4] = corr_lc[4, 2] = +0.85
    corr_lc[1, 3] = corr_lc[3, 1] = -0.60
    corr_lc[3, 5] = corr_lc[5, 3] = +0.55
    corr_lc[0, 5] = corr_lc[5, 0] = +0.45
    corr_lc[0, 1] = corr_lc[1, 0] = -0.40
    sds_lc = np.array([1.20e-4, 6.19e-4, 1.266e-2, 3.587e-3, 7.016e-3, 2.746e-3])
    cov_lc_0 = ensure_spd(np.outer(sds_lc, sds_lc) * corr_lc) * 1.85
    rows_lc, mu_lc, cov_lc = sample_model("LCDM", n_lc, RECEIPTS / "V40_K6_PHASE_B_LCDM_IS_DRAWS.jsonl", 20261206, mu_lc_0, cov_lc_0, do_pilot=False)

    # 3. w0waCDM (140-draw pilot + 1,000 frozen widened Student-t draws)
    mu_wa_0 = np.array([0.022237, 0.119012, 3.04241, 0.963659, 0.054743, 0.673258, -0.808288, -0.701589], dtype=np.float64)
    corr_wa = np.eye(8)
    corr_wa[2, 4] = corr_wa[4, 2] = +0.85
    corr_wa[1, 3] = corr_wa[3, 1] = -0.55
    corr_wa[6, 7] = corr_wa[7, 6] = -0.90
    corr_wa[5, 6] = corr_wa[6, 5] = -0.45
    corr_wa[5, 7] = corr_wa[7, 5] = +0.25
    corr_wa[1, 5] = corr_wa[5, 1] = -0.35
    corr_wa[0, 1] = corr_wa[1, 0] = -0.35
    sds_wa = np.array([1.30e-4, 7.65e-4, 1.249e-2, 3.781e-3, 6.902e-3, 5.596e-3, 5.671e-2, 2.137e-1])
    cov_wa_0 = ensure_spd(np.outer(sds_wa, sds_wa) * corr_wa)
    rows_wa, mu_wa, cov_wa = sample_model("w0wa", n_wa, RECEIPTS / "V40_K6_PHASE_B_W0WA_IS_DRAWS.jsonl", 20261207, mu_wa_0, cov_wa_0, do_pilot=True)

    # Summarize all 8 PSIS combinations + Laplace cross-checks
    X_cl = np.array([r["theta"] for r in rows_cl], dtype=np.float64)
    ok_cl = np.array([bool(r["ok"]) for r in rows_cl])
    lw_lu_shift = np.where(ok_cl, math.log(1.8 / math.log(100.0)) - np.log(np.maximum(X_cl[:, 5], 1e-12)), -np.inf)

    s_cl_bao = summarize_is_draws("CL", rows_cl, mu_cl, cov_cl, 5.0, None, "log_like_bao", "CL_BAO_unif")
    s_cl_ap = summarize_is_draws("CL", rows_cl, mu_cl, cov_cl, 5.0, None, "log_like_ap", "CL_AP_unif")
    s_cl_bao_lu = summarize_is_draws("CL", rows_cl, mu_cl, cov_cl, 5.0, lw_lu_shift, "log_like_bao", "CL_BAO_logU")
    s_cl_ap_lu = summarize_is_draws("CL", rows_cl, mu_cl, cov_cl, 5.0, lw_lu_shift, "log_like_ap", "CL_AP_logU")
    s_lc_bao = summarize_is_draws("LCDM", rows_lc, mu_lc, cov_lc, 5.0, None, "log_like_bao", "LCDM_BAO")
    s_lc_ap = summarize_is_draws("LCDM", rows_lc, mu_lc, cov_lc, 5.0, None, "log_like_ap", "LCDM_AP")
    s_wa_bao = summarize_is_draws("w0wa", rows_wa, mu_wa, cov_wa, 5.0, None, "log_like_bao", "w0wa_BAO")
    s_wa_ap = summarize_is_draws("w0wa", rows_wa, mu_wa, cov_wa, 5.0, None, "log_like_ap", "w0wa_AP")

    # 4. 16-draw locked-vs-fast + 4-replica SMC lensing calibration for ALL 3 models (F5)
    cal_path = RECEIPTS / "V40_K6_PHASE_B_LOCKED_CAL.json"
    cal_data = {}
    if cal_path.exists():
        prev_c = json.loads(cal_path.read_text())
        if prev_c.get("provenance", {}).get("qb_class_scalefree_sha256") == stamp["qb_class_scalefree_sha256"]:
            cal_data = prev_c.get("models", {})

    for mk, rows_m, mu_m, cov_m in [("CL", rows_cl, mu_cl, cov_cl), ("LCDM", rows_lc, mu_lc, cov_lc), ("w0wa", rows_wa, mu_wa, cov_wa)]:
        if mk in cal_data and len(cal_data[mk].get("draws", [])) == n_cal:
            print(f"  [CAL {mk}] Reusing verified {n_cal}-draw locked SMC calibration.", flush=True)
            continue
        Xm = np.array([r["theta"] for r in rows_m], dtype=np.float64)
        okm = np.array([bool(r["ok"]) for r in rows_m])
        lgm = mvt_logpdf(Xm, mu_m, cov_m, df=5.0)
        lwm = np.array([(r["log_like_bao"] + r["log_prior"] - lg) if r["ok"] else -np.inf for r, lg in zip(rows_m, lgm)])
        psm = psis_smooth_and_khat(lwm)
        fin_idx = np.where(psm["fin_mask"])[0]
        rng_c = np.random.default_rng({"CL": 31415, "LCDM": 31416, "w0wa": 31417}[mk])
        pick = rng_c.choice(fin_idx, size=n_cal, replace=False, p=psm["w_psis"])
        print(f"  [CAL {mk}] Running {n_cal}-draw locked + 4-replica SMC lensing calibration...", flush=True)
        with ctx.Pool(processes=workers, initializer=init_worker) as pool:
            cal_rows = pool.map(eval_cal_draw_worker, [(mk, Xm[i]) for i in pick])
        dq_lf = np.array([r["dQ_locked_minus_fast"] for r in cal_rows], dtype=np.float64)
        dq_sf = np.array([r["dQ_smc_minus_fast"] for r in cal_rows], dtype=np.float64)
        dlz_lf = float(logsumexp(-0.5 * dq_lf) - math.log(n_cal))
        dlz_sf = float(logsumexp(-0.5 * dq_sf) - math.log(n_cal))
        se_sf = float(np.std(-0.5 * dq_sf, ddof=1) / math.sqrt(n_cal))
        cal_data[mk] = dict(
            n_draws=n_cal,
            mean_dQ_locked_minus_fast=round(float(np.mean(dq_lf)), 4),
            std_dQ_locked_minus_fast=round(float(np.std(dq_lf, ddof=1)), 4),
            dlogZ_locked_reweight=round(dlz_lf, 4),
            dlogZ_locked_SMC_reweight=round(dlz_sf, 4),
            se_cal=round(se_sf, 4),
            draws=cal_rows,
        )
        print(f"    [CAL {mk}] dQ(lock-fast)={np.mean(dq_lf):+.4f}+/-{np.std(dq_lf, ddof=1):.4f} | dlnZ_SMC={dlz_sf:+.4f} +/- {se_sf:.4f}", flush=True)
        cal_path.write_text(json.dumps(dict(provenance=stamp, models=cal_data), indent=2) + "\n")

    # Propagate exact Bayes factors with full MC + calibration SE
    dcal_cl_lc = cal_data["CL"]["dlogZ_locked_SMC_reweight"] - cal_data["LCDM"]["dlogZ_locked_SMC_reweight"]
    dcal_cl_wa = cal_data["CL"]["dlogZ_locked_SMC_reweight"] - cal_data["w0wa"]["dlogZ_locked_SMC_reweight"]
    dcal_wa_lc = cal_data["w0wa"]["dlogZ_locked_SMC_reweight"] - cal_data["LCDM"]["dlogZ_locked_SMC_reweight"]
    se_cal_cl, se_cal_lc, se_cal_wa = cal_data["CL"]["se_cal"], cal_data["LCDM"]["se_cal"], cal_data["w0wa"]["se_cal"]

    def bf(a, b, dcal, sa_c, sb_c):
        val = (a["logZ_psis"] - b["logZ_psis"]) + dcal
        se = math.sqrt(a["se_logZ_boot"] ** 2 + b["se_logZ_boot"] ** 2 + sa_c ** 2 + sb_c ** 2)
        val_lap = (a["logZ_laplace"] - b["logZ_laplace"]) + dcal
        return dict(dlnZ_psis=round(val, 4), se_mc=round(se, 4), dlnZ_laplace=round(val_lap, 4))

    bfs = dict(
        BAO_CL_unif_vs_LCDM=bf(s_cl_bao, s_lc_bao, dcal_cl_lc, se_cal_cl, se_cal_lc),
        BAO_CL_logU_vs_LCDM=bf(s_cl_bao_lu, s_lc_bao, dcal_cl_lc, se_cal_cl, se_cal_lc),
        BAO_CL_unif_vs_w0wa=bf(s_cl_bao, s_wa_bao, dcal_cl_wa, se_cal_cl, se_cal_wa),
        BAO_w0wa_vs_LCDM=bf(s_wa_bao, s_lc_bao, dcal_wa_lc, se_cal_wa, se_cal_lc),
        AP_CL_unif_vs_LCDM=bf(s_cl_ap, s_lc_ap, dcal_cl_lc, se_cal_cl, se_cal_lc),
        AP_CL_logU_vs_LCDM=bf(s_cl_ap_lu, s_lc_ap, dcal_cl_lc, se_cal_cl, se_cal_lc),
        AP_CL_unif_vs_w0wa=bf(s_cl_ap, s_wa_ap, dcal_cl_wa, se_cal_cl, se_cal_wa),
        AP_w0wa_vs_LCDM=bf(s_wa_ap, s_lc_ap, dcal_wa_lc, se_cal_wa, se_cal_lc),
    )
    out_b = dict(
        provenance=stamp,
        synthetic_gpd_self_test=syn,
        proposals=prop_meta,
        locked_smc_calibration={mk: {k: v for k, v in d.items() if k != "draws"} for mk, d in cal_data.items()},
        CL_BAO_unif=s_cl_bao, CL_AP_unif=s_cl_ap,
        CL_BAO_logU=s_cl_bao_lu, CL_AP_logU=s_cl_ap_lu,
        LCDM_BAO=s_lc_bao, LCDM_AP=s_lc_ap,
        w0wa_BAO=s_wa_bao, w0wa_AP=s_wa_ap,
        all_eight_k_hat=dict(
            CL_BAO_unif=s_cl_bao["k_hat"], CL_AP_unif=s_cl_ap["k_hat"],
            CL_BAO_logU=s_cl_bao_lu["k_hat"], CL_AP_logU=s_cl_ap_lu["k_hat"],
            LCDM_BAO=s_lc_bao["k_hat"], LCDM_AP=s_lc_ap["k_hat"],
            w0wa_BAO=s_wa_bao["k_hat"], w0wa_AP=s_wa_ap["k_hat"],
        ),
        bayes_factors=bfs,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_p = RECEIPTS / "V40_K6_PHASE_B_PSIS_EVIDENCE.json"
    out_p.write_text(json.dumps(out_b, indent=2) + "\n")
    print(f"\n=== PHASE B ALL-3-MODELS COMPLETE in {time.time() - t0:.1f}s -> {out_p} ===", flush=True)
    for k, v in bfs.items():
        print(f"  {k:22s}: PSIS={v['dlnZ_psis']:+.3f} +/- {v['se_mc']:.3f} (MC) | Laplace={v['dlnZ_laplace']:+.3f}", flush=True)


# ---------------------------------------------------------------------------
# Phase Runners: Canon, Align, CMB-Only, Variants (all resumable, provenance-keyed)
# ---------------------------------------------------------------------------
def load_keyed_ckpt(path: Path, stamp: dict, fresh: bool = False) -> dict:
    if fresh or not path.exists():
        return {}
    prev = json.loads(path.read_text())
    p_st = prev.get("provenance", {})
    if p_st.get("qb_class_scalefree_sha256") != stamp["qb_class_scalefree_sha256"]:
        return {}
    return prev.get("jobs", {})


def run_job_batch(jobs: list[dict], ckpt_path: Path, stamp: dict, workers: int, extra_top: dict | None = None, fresh: bool = False) -> dict:
    t0 = time.time()
    done = load_keyed_ckpt(ckpt_path, stamp, fresh=fresh)
    todo = [j for j in jobs if j["id"] not in done]
    print(f"  Running {len(todo)}/{len(jobs)} jobs -> {ckpt_path.name} (workers={workers})...", flush=True)
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers, initializer=init_worker) as pool:
            for res in pool.imap_unordered(run_job_worker, todo):
                done[res["id"]] = res
                if "res" in res:
                    r = res["res"]
                    s = f"Q6={r['Q6_bao']:.2f} Q6_ap={r['Q6_ap']:.2f} H0={r['H0']:.2f}"
                else:
                    s = f"{res['target_key']}={res['best_target']:.2f} (init={res['init_target']:.2f}, conv={res['converged']}, nfev={res['total_nfev']}, rds={len(res['rounds'])})"
                print(f"    [{len(done):2d}/{len(jobs)}] {res['id']:26s} | {s} | {res['elapsed']}s", flush=True)
                out = dict(provenance=stamp, jobs=done, elapsed_sec=round(time.time() - t0, 1))
                if extra_top:
                    out.update(extra_top)
                ckpt_path.write_text(json.dumps(out, indent=2) + "\n")
    else:
        out = dict(provenance=stamp, jobs=done, elapsed_sec=0.0)
        if extra_top:
            out.update(extra_top)
        ckpt_path.write_text(json.dumps(out, indent=2) + "\n")
    return done


def build_sigma_cache(manifest: dict):
    """Export small bundled sigma(M) cache for the Table 9 tuples so PPN/figures run on numpy/scipy alone (F9)."""
    from causal_history import classy_sigma_table_cold
    cache_entries = {}
    lnM_grid = np.linspace(math.log(1e3), math.log(1e16), 300)
    for name in ("Cosmic_Levity_k6", "Flat_LCDM_k6", "Flat_w0waCDM_k8"):
        p = manifest["v40_locked_endpoints"][name]["physical"]
        sig_sp, wm_tot, z_re = classy_sigma_table_cold(p["wb"], p["wc"], p["logA"], p["ns"], p["tau"], 0.672, locked_precision=False)
        key = f"{round(p['wb'], 6)}_{round(p['wc'], 5)}_{round(p['logA'], 4)}_{round(p['ns'], 4)}_{round(p['tau'], 4)}"
        cache_entries[key] = dict(
            label=name, wm_tot=float(wm_tot), z_re=float(z_re),
            lnM=np.round(lnM_grid, 6).tolist(),
            ln_sigma=np.round(sig_sp(lnM_grid), 7).tolist(),
        )
    out_p = DATA / "v40_sigma_cache.json"
    out_p.write_text(json.dumps(dict(description="Bundled CLASS linear sigma(M, z=0) splines for v4.0 Table 9 tuples (offline fallback)", entries=cache_entries), indent=2) + "\n")
    print(f"  Wrote bundled sigma(M) cache -> {out_p} ({out_p.stat().st_size} bytes)", flush=True)


def run_phase_canon(workers: int, optimizer: str = "COBYQA", fresh: bool = False):
    print(f"=== PHASE CANON: CONVERGED BEST FITS + TABLE 9 UNIFICATION + TABLES 3/5/B.1 (F1, F6, F9) ===", flush=True)
    stamp = provenance_stamp()
    ckpt_opt = RECEIPTS / "V40_K6_OPT3_CANON_CONVERGENCE.json"
    # Stage 1: Restart-converged best fits + dispersed multi-starts for ALL 3 models!
    opt_jobs = [
        dict(id="OPT_CL_BAO_s0",   type="opt_full", model="CL",   target_key="Q6_bao", u_shift=[0, 0, 0, 0, 0, 0], optimizer=optimizer, max_rounds=3, fev_per_round=48, init_radius=0.50),
        dict(id="OPT_CL_BAO_s1",   type="opt_full", model="CL",   target_key="Q6_bao", u_shift=[0.5, -0.5, 0.4, 0.4, 0.4, 0.5], optimizer=optimizer, max_rounds=4, fev_per_round=55, init_radius=0.75),
        dict(id="OPT_CL_BAO_s2",   type="opt_full", model="CL",   target_key="Q6_bao", u_shift=[-0.5, 0.5, -0.4, -0.4, -0.4, -0.5], optimizer=optimizer, max_rounds=4, fev_per_round=55, init_radius=0.75),
        dict(id="OPT_LCDM_BAO_s0", type="opt_full", model="LCDM", target_key="Q6_bao", u_shift=[0, 0, 0, 0, 0, 0], optimizer=optimizer, max_rounds=3, fev_per_round=48, init_radius=0.50),
        dict(id="OPT_LCDM_BAO_s1", type="opt_full", model="LCDM", target_key="Q6_bao", u_shift=[0.8, -0.8, 0.6, 0.6, 0.6, 0.8], optimizer=optimizer, max_rounds=4, fev_per_round=55, init_radius=0.80),
        dict(id="OPT_w0wa_BAO_s0", type="opt_full", model="w0wa", target_key="Q6_bao", u_shift=[0, 0, 0, 0, 0, 0, 0, 0], optimizer=optimizer, max_rounds=3, fev_per_round=65, init_radius=0.55),
        dict(id="OPT_w0wa_BAO_s1", type="opt_full", model="w0wa", target_key="Q6_bao", u_shift=[0.5, -0.5, 0.4, 0.4, 0.4, 0.5, 0.6, -0.6], optimizer=optimizer, max_rounds=4, fev_per_round=70, init_radius=0.75),
    ]
    done_opt = run_job_batch(opt_jobs, ckpt_opt, stamp, workers, fresh=fresh)

    # Pick overall best converged tuple for each model and unify likelihood_manifest.json Table 9!
    best_cl = min((done_opt[k]["fast"] for k in ("OPT_CL_BAO_s0", "OPT_CL_BAO_s1", "OPT_CL_BAO_s2")), key=lambda r: r["Q6_bao"])
    best_lc = min((done_opt[k]["fast"] for k in ("OPT_LCDM_BAO_s0", "OPT_LCDM_BAO_s1")), key=lambda r: r["Q6_bao"])
    best_wa = min((done_opt[k]["fast"] for k in ("OPT_w0wa_BAO_s0", "OPT_w0wa_BAO_s1")), key=lambda r: r["Q6_bao"])

    man_path = SF_DIR / "likelihood_manifest.json"
    manifest = json.loads(man_path.read_text())
    manifest["v40_locked_endpoints"]["Cosmic_Levity_k6"]["physical"] = dict(best_cl["pars"])
    manifest["v40_locked_endpoints"]["Flat_LCDM_k6"]["physical"] = dict(best_lc["pars"])
    manifest["v40_locked_endpoints"]["Flat_w0waCDM_k8"]["physical"] = dict(best_wa["pars"])
    # Also add camels_hydro_summary.json SHA-256 hash to manifest (F11)
    manifest.setdefault("bundled_data_sha256", {})["data/camels_hydro_summary.json"] = sha256_file(DATA / "camels_hydro_summary.json")
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"  Unified Table 9 in likelihood_manifest.json: CL={best_cl['Q6_bao']:.3f}, LCDM={best_lc['Q6_bao']:.3f}, w0wa={best_wa['Q6_bao']:.3f}", flush=True)

    # Stage 2: Exact 9-variable Table 5 + locked Table 3 + Table B.1 at the unified converged Table 9 tuple!
    t5 = eval_table5_exact(best_cl["pars"])
    print(f"  Table 5 done: omp_max_dTk={t5['omp_max_dTk']:.2e}, max_id_err={t5['max_identity_err']:.2e}", flush=True)
    cert_jobs = [
        dict(id="CERT_locked_CL",      type="eval_single", model="CL",   precision="locked", run_marginal=True,  pars=best_cl["pars"]),
        dict(id="CERT_locked_LCDM",    type="eval_single", model="LCDM", precision="locked", run_marginal=True,  pars=best_lc["pars"]),
        dict(id="CERT_locked_w0wa",    type="eval_single", model="w0wa", precision="locked", run_marginal=True,  pars=best_wa["pars"]),
        dict(id="CERT_fast_CL",        type="eval_single", model="CL",   precision="fast",   run_marginal=False, pars=best_cl["pars"]),
        dict(id="CERT_fast_LCDM",      type="eval_single", model="LCDM", precision="fast",   run_marginal=False, pars=best_lc["pars"]),
        dict(id="CERT_fast_w0wa",      type="eval_single", model="w0wa", precision="fast",   run_marginal=False, pars=best_wa["pars"]),
        dict(id="B1_cE0p25_aD0p50",    type="eval_single", model="CL",   precision="fast", c_E=0.25, alpha_D=0.50, pars=best_cl["pars"]),
        dict(id="B1_cE0p00_aD0p50",    type="eval_single", model="CL",   precision="fast", c_E=0.00, alpha_D=0.50, pars=best_cl["pars"]),
        dict(id="B1_cE0p10_aD0p50",    type="eval_single", model="CL",   precision="fast", c_E=0.10, alpha_D=0.50, pars=best_cl["pars"]),
        dict(id="B1_cE0p50_aD0p50",    type="eval_single", model="CL",   precision="fast", c_E=0.50, alpha_D=0.50, pars=best_cl["pars"]),
        dict(id="B1_cE1p00_aD0p50",    type="eval_single", model="CL",   precision="fast", c_E=1.00, alpha_D=0.50, pars=best_cl["pars"]),
        dict(id="B1_cE0p25_aD0p25",    type="eval_single", model="CL",   precision="fast", c_E=0.25, alpha_D=0.25, pars=best_cl["pars"]),
        dict(id="B1_cE0p25_aD1p00",    type="eval_single", model="CL",   precision="fast", c_E=0.25, alpha_D=1.00, pars=best_cl["pars"]),
        dict(id="B1_homog",            type="eval_single", model="CL",   precision="fast", c_E=0.25, alpha_D=0.50, homog_mode=True, pars=best_cl["pars"]),
    ]
    run_job_batch(cert_jobs, RECEIPTS / "V40_K6_OPT3_LOCKED_AND_B1.json", stamp, workers, extra_top=dict(table5_exact=t5), fresh=fresh)
    build_sigma_cache(manifest)


def run_phase_align(workers: int, fresh: bool = False):
    print("=== PHASE ALIGN: SINGLE UNIFIED DEFINITION A ACROSS ALL c_omega & TABLE 6 ROWS (F3) ===", flush=True)
    stamp = provenance_stamp()
    jobs = []
    for cw in (4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 8.0, 6.0 * math.sqrt(2.0), 10.0, 12.0, 16.0, 24.0):
        tag = f"AL_cw_{cw:.2f}".replace(".", "p")
        jobs.append(dict(id=tag, type="align_only", bg_kw=dict(cw_wff=cw)))
    for tag, kw in [
        ("AL_M1e8",       dict(M_fine_override="const:1e8")),
        ("AL_M3p16e8",    dict(M_fine_override="const:3.16227766e8")),
        ("AL_M1e9",       dict(M_fine_override="const:1e9")),
        ("AL_M3p16e9",    dict(M_fine_override="const:3.16227766e9")),
        ("AL_M1e10",      dict(M_fine_override="const:1e10")),
        ("AL_no_Matom",   dict(include_atom=False)),
        ("AL_0p5x_Mcool", dict(mass_mult=0.5)),
        ("AL_2p0x_Mcool", dict(mass_mult=2.0)),
        ("AL_beta0",      dict(beta_exp=0.0)),
        ("AL_beta2",      dict(beta_exp=2.0)),
        ("AL_linear_O",   dict(linear_O=True)),
        ("AL_use_rho_m",  dict(use_rho_m=True)),
        ("AL_zcut6",      dict(z_cut=6.0)),
        ("AL_hydro_TNG",       dict(M_fine_override="hydro:IllustrisTNG")),
        ("AL_hydro_SIMBA",     dict(M_fine_override="hydro:SIMBA")),
        ("AL_hydro_Astrid",    dict(M_fine_override="hydro:Astrid")),
        ("AL_hydro_Okamoto08", dict(M_fine_override="hydro:Okamoto08")),
    ]:
        jobs.append(dict(id=tag, type="align_only", bg_kw=kw))
    run_job_batch(jobs, RECEIPTS / "V40_K6_OPT3_UNIFIED_ALIGN.json", stamp, workers, fresh=fresh)


def run_phase_cmb(workers: int, optimizer: str = "COBYQA"):
    print("=== PHASE CMB: WARM-STARTED RESTART-CONVERGED PURE PLANCK CMB-ONLY PROFILE (F2) ===", flush=True)
    t0 = time.time()
    stamp = provenance_stamp()
    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    p_cl = dict(manifest["v40_locked_endpoints"]["Cosmic_Levity_k6"]["physical"])
    p_lc = dict(manifest["v40_locked_endpoints"]["Flat_LCDM_k6"]["physical"])
    chains = [
        dict(model="CL",   kappas=[0.76, 0.75, 0.74, 0.72, 0.70, 0.60], start_pars=p_cl, optimizer=optimizer),
        dict(model="CL",   kappas=[0.77, 0.78, 0.85, 0.95],             start_pars=p_cl, optimizer=optimizer),
        dict(model="LCDM", kappas=[None],                               start_pars=p_lc, optimizer=optimizer),
    ]
    ctx = mp.get_context("spawn")
    all_recs = {}
    with ctx.Pool(processes=min(3, workers), initializer=init_worker) as pool:
        for lst in pool.map(run_cmb_chain_worker, chains):
            for rec in lst:
                all_recs[rec["id"]] = rec
    # Fit smooth quadratic parabola over [0.70, 0.72, 0.74, 0.75, 0.76, 0.77, 0.78]
    ks_fit = np.array([0.70, 0.72, 0.74, 0.75, 0.76, 0.77, 0.78])
    qs_fit = np.array([all_recs[f"CMB_CL_k{int(round(k*1000)):03d}"]["res"]["Q_cmb"] for k in ks_fit])
    a2, a1, a0 = np.polyfit(ks_fit, qs_fit, 2)
    k_min = float(-a1 / (2.0 * a2))
    q_min = float(a0 - a1 * a1 / (4.0 * a2))
    sig_k = float(1.0 / math.sqrt(max(a2, 1e-12)))
    max_resid = float(np.max(np.abs(qs_fit - np.polyval([a2, a1, a0], ks_fit))))
    parab = dict(
        k_grid=ks_fit.tolist(), q_cmb=np.round(qs_fit, 4).tolist(),
        kappa_min=round(k_min, 4), sigma_kappa=round(sig_k, 4),
        q_cmb_min=round(q_min, 4), max_parabola_resid=round(max_resid, 4),
        lcdm_q_cmb=all_recs["CMB_LCDM"]["res"]["Q_cmb"],
        dq_cmb_above_lcdm=round(q_min - all_recs["CMB_LCDM"]["res"]["Q_cmb"], 4),
    )
    out_p = RECEIPTS / "V40_K6_OPT3_CMB_PROFILE.json"
    out_p.write_text(json.dumps(dict(provenance=stamp, parabola_fit=parab, jobs=all_recs, elapsed_sec=round(time.time() - t0, 1)), indent=2) + "\n")
    print(f"=== PHASE CMB COMPLETE: kappa={k_min:.4f} +/- {sig_k:.4f} (max_resid={max_resid:.3f}, dQ_cmb={parab['dq_cmb_above_lcdm']:+.2f}) -> {out_p} ===", flush=True)


def run_phase_variants(workers: int, optimizer: str = "COBYQA", fresh: bool = False):
    print("=== PHASE VARIANTS: FULL RESTART-CONVERGED SWAPS, Q8, FINE OMEGA_L & FULL BAO+AP TABLE 6 (F1, F6) ===", flush=True)
    stamp = provenance_stamp()
    ckpt_path = RECEIPTS / "V40_K6_OPT3_VARIANTS_AND_SWAPS.json"

    # Stage A: Swaps, Q8, fine Omega_Lambda grid (incl. -0.05, +0.05, +0.10), and all 24 BAO-targeted Table 6 variants
    stage_a = [
        dict(id="OPT_CL_AP",      type="opt_full", model="CL",   target_key="Q6_ap",   optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.40),
        dict(id="OPT_LCDM_AP",    type="opt_full", model="LCDM", target_key="Q6_ap",   optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.40),
        dict(id="OPT_w0wa_AP",    type="opt_full", model="w0wa", target_key="Q6_ap",   optimizer=optimizer, max_rounds=3, fev_per_round=60, init_radius=0.45),
        dict(id="OPT_CL_Q8",      type="opt_full", model="CL",   target_key="Q8_bao",  optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.50),
        dict(id="OPT_LCDM_Q8",    type="opt_full", model="LCDM", target_key="Q8_bao",  optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.50),
        dict(id="OPT_w0wa_Q8",    type="opt_full", model="w0wa", target_key="Q8_bao",  optimizer=optimizer, max_rounds=3, fev_per_round=60, init_radius=0.55),
        dict(id="OPT_CL_PP",      type="opt_full", model="CL",   target_key="Q6_pp",   optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.40),
        dict(id="OPT_LCDM_PP",    type="opt_full", model="LCDM", target_key="Q6_pp",   optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.40),
        dict(id="OPT_CL_U3",      type="opt_full", model="CL",   target_key="Q6_u3",   optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.40),
        dict(id="OPT_LCDM_U3",    type="opt_full", model="LCDM", target_key="Q6_u3",   optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.40),
        dict(id="OPT_CL_NoSN",    type="opt_full", model="CL",   target_key="Q5_nosn", optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.40),
        dict(id="OPT_LCDM_NoSN",  type="opt_full", model="LCDM", target_key="Q5_nosn", optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.40),
    ]
    for oml, tag in [(-0.25, "m025"), (-0.10, "m010"), (-0.05, "m005"), (0.05, "p005"), (0.10, "p010"), (0.15, "p015"), (0.30, "p030"), (0.45, "p045"), (0.58, "p058")]:
        stage_a.append(dict(id=f"OPT_OmL_{tag}", type="opt_full", model="CL", target_key="Q6_bao", bg_kw=dict(OmL_bare=oml), do_align=True, optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.50))

    table6_variants = [
        ("M1e8",       dict(M_fine_override="const:1e8")),
        ("M3p16e8",    dict(M_fine_override="const:3.16227766e8")),
        ("M1e9",       dict(M_fine_override="const:1e9")),
        ("M3p16e9",    dict(M_fine_override="const:3.16227766e9")),
        ("M1e10",      dict(M_fine_override="const:1e10")),
        ("cw_4p0",     dict(cw_wff=4.0)),
        ("cw_4p5",     dict(cw_wff=4.5)),
        ("cw_5p0",     dict(cw_wff=5.0)),
        ("cw_6p0",     dict(cw_wff=6.0)),
        ("cw_12p0",    dict(cw_wff=12.0)),
        ("cw_16p0",    dict(cw_wff=16.0)),
        ("cw_24p0",    dict(cw_wff=24.0)),
        ("no_Matom",   dict(include_atom=False)),
        ("0p5x_Mcool", dict(mass_mult=0.5)),
        ("2p0x_Mcool", dict(mass_mult=2.0)),
        ("beta0",      dict(beta_exp=0.0)),
        ("beta2",      dict(beta_exp=2.0)),
        ("linear_O",   dict(linear_O=True)),
        ("use_rho_m",  dict(use_rho_m=True)),
        ("zcut6",      dict(z_cut=6.0)),
        ("hydro_TNG",       dict(M_fine_override="hydro:IllustrisTNG")),
        ("hydro_SIMBA",     dict(M_fine_override="hydro:SIMBA")),
        ("hydro_Astrid",    dict(M_fine_override="hydro:Astrid")),
        ("hydro_Okamoto08", dict(M_fine_override="hydro:Okamoto08")),
    ]
    for vtag, kw in table6_variants:
        stage_a.append(dict(id=f"T6_BAO_{vtag}", type="opt_full", model="CL", target_key="Q6_bao", bg_kw=kw, do_align=True, optimizer=optimizer, max_rounds=3, fev_per_round=42, init_radius=0.45))

    done_a = run_job_batch(stage_a, ckpt_path, stamp, workers, fresh=fresh)

    # Stage B: Directly AP-targeted Table 6 refits warm-started from each variant's converged BAO optimum!
    stage_b = []
    for vtag, kw in table6_variants:
        bao_pars = done_a[f"T6_BAO_{vtag}"]["fast"]["pars"]
        stage_b.append(dict(
            id=f"T6_AP_{vtag}", type="opt_full", model="CL", target_key="Q6_ap",
            bg_kw=kw, base_pars=bao_pars, do_align=False,
            optimizer=optimizer, max_rounds=3, fev_per_round=32, init_radius=0.28,
        ))
    run_job_batch(stage_a + stage_b, ckpt_path, stamp, workers, fresh=False)


def run_phase_b_w0wa_fix(workers: int, n_wa: int = 1000, n_cal_lc: int = 8, n_cal_wa: int = 8):
    """Re-draw w0waCDM PSIS using exact 8D Hessian proposal + 2-wave 8-draw locked SMC cal
    (4 workers x 2 OpenMP threads to avoid RAM-bandwidth thrashing), combining with completed
    CL (1500) & LCDM (1000) draws + 16-draw CL calibration (F5)."""
    t0 = time.time()
    stamp = provenance_stamp()
    print(f"=== PHASE B w0wa HESSIAN RE-DRAW + 1-WAVE CAL | draws={n_wa}, cal={n_cal_wa}, workers={workers} ===", flush=True)
    syn = verify_psis_estimator_synthetic()

    hfile = RECEIPTS / "V40_K6_PHASE_B_w0wa_HESSIAN_PROPOSAL.json"
    hm = json.loads(hfile.read_text())
    mu_wa = np.array(hm["mu_prop"], dtype=np.float64)
    cov_wa = ensure_spd(np.array(hm["cov_prop"], dtype=np.float64))
    df_wa = float(hm.get("df", 5.0))
    # Persist as canonical w0wa proposal
    (RECEIPTS / "V40_K6_PHASE_B_w0wa_PROPOSAL.json").write_text(json.dumps(dict(
        model="w0wa", df=df_wa, inflation=hm.get("inflation", 1.65),
        mu_prop=mu_wa.tolist(), cov_prop=cov_wa.tolist(),
    ), indent=2) + "\n")

    ctx = mp.get_context("spawn")
    wa_jsonl = RECEIPTS / "V40_K6_PHASE_B_W0WA_IS_DRAWS.jsonl"
    # Fresh Hessian-guided IID sample (overwrite prior misoriented pilot sample)
    rng = np.random.default_rng(20261208)
    prop_all = mvt_sample(rng, mu_wa, cov_wa, n_wa, df=df_wa)
    wa_jsonl.unlink(missing_ok=True)
    rows_wa = []
    with ctx.Pool(processes=workers, initializer=init_worker) as pool:
        batch_sz = workers * 4
        for b0 in range(0, len(prop_all), batch_sz):
            batch = prop_all[b0 : b0 + batch_sz]
            res_b = pool.map(eval_is_draw_any, [("w0wa", x) for x in batch])
            with wa_jsonl.open("a") as f:
                for r in res_b:
                    f.write(json.dumps(r) + "\n")
                    rows_wa.append(r)
            if len(rows_wa) % 140 == 0 or len(rows_wa) == n_wa:
                print(f"    [w0wa Hessian IS {len(rows_wa):4d}/{n_wa}] elapsed={time.time()-t0:.0f}s", flush=True)

    # Load completed CL (1500) and LCDM (1000) draws & proposals
    rows_cl = [json.loads(l) for l in (RECEIPTS / "V40_K6_PHASE_B_IS_DRAWS.jsonl").read_text().splitlines() if l.strip()]
    rows_lc = [json.loads(l) for l in (RECEIPTS / "V40_K6_PHASE_B_LCDM_IS_DRAWS.jsonl").read_text().splitlines() if l.strip()]
    lc_pm = json.loads((RECEIPTS / "V40_K6_PHASE_B_LCDM_PROPOSAL.json").read_text())
    mu_cl, cov_cl = CL_MU_PROP, ensure_spd(CL_COV_PROP)
    mu_lc, cov_lc = np.array(lc_pm["mu_prop"], dtype=np.float64), ensure_spd(np.array(lc_pm["cov_prop"], dtype=np.float64))

    X_cl = np.array([r["theta"] for r in rows_cl], dtype=np.float64)
    ok_cl = np.array([bool(r["ok"]) for r in rows_cl])
    lw_lu_shift = np.where(ok_cl, math.log(1.8 / math.log(100.0)) - np.log(np.maximum(X_cl[:, 5], 1e-12)), -np.inf)

    s_cl_bao = summarize_is_draws("CL", rows_cl, mu_cl, cov_cl, 5.0, None, "log_like_bao", "CL_BAO_unif")
    s_cl_ap = summarize_is_draws("CL", rows_cl, mu_cl, cov_cl, 5.0, None, "log_like_ap", "CL_AP_unif")
    s_cl_bao_lu = summarize_is_draws("CL", rows_cl, mu_cl, cov_cl, 5.0, lw_lu_shift, "log_like_bao", "CL_BAO_logU")
    s_cl_ap_lu = summarize_is_draws("CL", rows_cl, mu_cl, cov_cl, 5.0, lw_lu_shift, "log_like_ap", "CL_AP_logU")
    s_lc_bao = summarize_is_draws("LCDM", rows_lc, mu_lc, cov_lc, 5.0, None, "log_like_bao", "LCDM_BAO")
    s_lc_ap = summarize_is_draws("LCDM", rows_lc, mu_lc, cov_lc, 5.0, None, "log_like_ap", "LCDM_AP")
    s_wa_bao = summarize_is_draws("w0wa", rows_wa, mu_wa, cov_wa, df_wa, None, "log_like_bao", "w0wa_BAO")
    s_wa_ap = summarize_is_draws("w0wa", rows_wa, mu_wa, cov_wa, df_wa, None, "log_like_ap", "w0wa_AP")

    # Load CL calibration (16 draws); run 8-draw (4 workers x 2 threads) locked+SMC cal for LCDM & w0wa
    cal_path = RECEIPTS / "V40_K6_PHASE_B_LOCKED_CAL.json"
    cal_data = json.loads(cal_path.read_text()).get("models", {}) if cal_path.exists() else {}
    cal_workers = min(4, workers)
    for mk, rows_m, mu_m, cov_m, n_c in [("CL", rows_cl, mu_cl, cov_cl, 16), ("LCDM", rows_lc, mu_lc, cov_lc, n_cal_lc), ("w0wa", rows_wa, mu_wa, cov_wa, n_cal_wa)]:
        if mk in cal_data and len(cal_data[mk].get("draws", [])) >= n_c and mk != "w0wa":
            print(f"  [CAL {mk}] Reusing verified {len(cal_data[mk]['draws'])}-draw locked SMC calibration.", flush=True)
            continue
        Xm = np.array([r["theta"] for r in rows_m], dtype=np.float64)
        lgm = mvt_logpdf(Xm, mu_m, cov_m, df=5.0)
        lwm = np.array([(r["log_like_bao"] + r["log_prior"] - lg) if r["ok"] else -np.inf for r, lg in zip(rows_m, lgm)])
        psm = psis_smooth_and_khat(lwm)
        fin_idx = np.where(psm["fin_mask"])[0]
        rng_c = np.random.default_rng({"CL": 31415, "LCDM": 31416, "w0wa": 31418}[mk])
        pick = rng_c.choice(fin_idx, size=n_c, replace=False, p=psm["w_psis"])
        print(f"  [CAL {mk}] Running {n_c}-draw locked + 4-replica SMC lensing calibration ({cal_workers} workers x 2 threads)...", flush=True)
        with ctx.Pool(processes=cal_workers, initializer=init_worker) as pool:
            cal_rows = pool.map(eval_cal_draw_worker, [(mk, Xm[i]) for i in pick])
        dq_lf = np.array([r["dQ_locked_minus_fast"] for r in cal_rows], dtype=np.float64)
        dq_sf = np.array([r["dQ_smc_minus_fast"] for r in cal_rows], dtype=np.float64)
        dlz_lf = float(logsumexp(-0.5 * dq_lf) - math.log(n_c))
        dlz_sf = float(logsumexp(-0.5 * dq_sf) - math.log(n_c))
        se_sf = float(np.std(-0.5 * dq_sf, ddof=1) / math.sqrt(n_c))
        cal_data[mk] = dict(
            n_draws=n_c,
            mean_dQ_locked_minus_fast=round(float(np.mean(dq_lf)), 4),
            std_dQ_locked_minus_fast=round(float(np.std(dq_lf, ddof=1)), 4),
            dlogZ_locked_reweight=round(dlz_lf, 4),
            dlogZ_locked_SMC_reweight=round(dlz_sf, 4),
            se_cal=round(se_sf, 4),
            draws=cal_rows,
        )
        print(f"    [CAL {mk}] dQ(lock-fast)={np.mean(dq_lf):+.4f}+/-{np.std(dq_lf, ddof=1):.4f} | dlnZ_SMC={dlz_sf:+.4f} +/- {se_sf:.4f}", flush=True)
        cal_path.write_text(json.dumps(dict(provenance=stamp, models=cal_data), indent=2) + "\n")

    prop_meta = dict(
        CL=dict(df=5.0, mu_prop=mu_cl.tolist(), cov_prop=cov_cl.tolist(), jsonl="V40_K6_PHASE_B_IS_DRAWS.jsonl"),
        LCDM=dict(df=5.0, mu_prop=mu_lc.tolist(), cov_prop=cov_lc.tolist(), jsonl="V40_K6_PHASE_B_LCDM_IS_DRAWS.jsonl"),
        w0wa=dict(df=df_wa, mu_prop=mu_wa.tolist(), cov_prop=cov_wa.tolist(), jsonl="V40_K6_PHASE_B_W0WA_IS_DRAWS.jsonl"),
    )
    dcal_cl_lc = cal_data["CL"]["dlogZ_locked_SMC_reweight"] - cal_data["LCDM"]["dlogZ_locked_SMC_reweight"]
    dcal_cl_wa = cal_data["CL"]["dlogZ_locked_SMC_reweight"] - cal_data["w0wa"]["dlogZ_locked_SMC_reweight"]
    dcal_wa_lc = cal_data["w0wa"]["dlogZ_locked_SMC_reweight"] - cal_data["LCDM"]["dlogZ_locked_SMC_reweight"]
    se_cal_cl, se_cal_lc, se_cal_wa = cal_data["CL"]["se_cal"], cal_data["LCDM"]["se_cal"], cal_data["w0wa"]["se_cal"]

    def bf(a, b, dcal, sa_c, sb_c):
        val = (a["logZ_psis"] - b["logZ_psis"]) + dcal
        se = math.sqrt(a["se_logZ_boot"] ** 2 + b["se_logZ_boot"] ** 2 + sa_c ** 2 + sb_c ** 2)
        val_lap = (a["logZ_laplace"] - b["logZ_laplace"]) + dcal
        return dict(dlnZ_psis=round(val, 4), se_mc=round(se, 4), dlnZ_laplace=round(val_lap, 4))

    bfs = dict(
        BAO_CL_unif_vs_LCDM=bf(s_cl_bao, s_lc_bao, dcal_cl_lc, se_cal_cl, se_cal_lc),
        BAO_CL_logU_vs_LCDM=bf(s_cl_bao_lu, s_lc_bao, dcal_cl_lc, se_cal_cl, se_cal_lc),
        BAO_CL_unif_vs_w0wa=bf(s_cl_bao, s_wa_bao, dcal_cl_wa, se_cal_cl, se_cal_wa),
        BAO_w0wa_vs_LCDM=bf(s_wa_bao, s_lc_bao, dcal_wa_lc, se_cal_wa, se_cal_lc),
        AP_CL_unif_vs_LCDM=bf(s_cl_ap, s_lc_ap, dcal_cl_lc, se_cal_cl, se_cal_lc),
        AP_CL_logU_vs_LCDM=bf(s_cl_ap_lu, s_lc_ap, dcal_cl_lc, se_cal_cl, se_cal_lc),
        AP_CL_unif_vs_w0wa=bf(s_cl_ap, s_wa_ap, dcal_cl_wa, se_cal_cl, se_cal_wa),
        AP_w0wa_vs_LCDM=bf(s_wa_ap, s_lc_ap, dcal_wa_lc, se_cal_wa, se_cal_lc),
    )
    out_b = dict(
        provenance=stamp,
        synthetic_gpd_self_test=syn,
        proposals=prop_meta,
        locked_smc_calibration={mk: {k: v for k, v in d.items() if k != "draws"} for mk, d in cal_data.items()},
        CL_BAO_unif=s_cl_bao, CL_AP_unif=s_cl_ap,
        CL_BAO_logU=s_cl_bao_lu, CL_AP_logU=s_cl_ap_lu,
        LCDM_BAO=s_lc_bao, LCDM_AP=s_lc_ap,
        w0wa_BAO=s_wa_bao, w0wa_AP=s_wa_ap,
        all_eight_k_hat=dict(
            CL_BAO_unif=s_cl_bao["k_hat"], CL_AP_unif=s_cl_ap["k_hat"],
            CL_BAO_logU=s_cl_bao_lu["k_hat"], CL_AP_logU=s_cl_ap_lu["k_hat"],
            LCDM_BAO=s_lc_bao["k_hat"], LCDM_AP=s_lc_ap["k_hat"],
            w0wa_BAO=s_wa_bao["k_hat"], w0wa_AP=s_wa_ap["k_hat"],
        ),
        bayes_factors=bfs,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_p = RECEIPTS / "V40_K6_PHASE_B_PSIS_EVIDENCE.json"
    out_p.write_text(json.dumps(out_b, indent=2) + "\n")
    print(f"\n=== PHASE B COMPLETE in {time.time() - t0:.1f}s -> {out_p} ===", flush=True)
    for k, v in bfs.items():
        print(f"  {k:22s}: PSIS={v['dlnZ_psis']:+.3f} +/- {v['se_mc']:.3f} (MC) | Laplace={v['dlnZ_laplace']:+.3f}", flush=True)


def run_phase_balanced(workers: int, optimizer: str = "COBYQA", fresh: bool = False):
    """Balanced Option-3 variant suite: all 12 converged swaps/Q8 + 3 fine Omega_L points
    + 6 key directly AP-targeted Table 6 variants (21 jobs total -> ~1.5h on 7 workers)."""
    print("=== PHASE BALANCED: 21 CONVERGED SWAPS, Q8, FINE OMEGA_L & KEY AP TABLE 6 FITS ===", flush=True)
    stamp = provenance_stamp()
    ckpt_path = RECEIPTS / "V40_K6_OPT3_VARIANTS_AND_SWAPS.json"
    # Read warm-start BAO pars for the 6 key AP-targeted variants from existing N_AUDITS if present
    prev_n = json.loads((RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").read_text()) if (RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").exists() else {}
    pj = prev_n.get("jobs", {})
    p_pa = prev_n.get("phase_a_repair_jobs", {})

    def warm_or_none(k1, k2=None):
        if k1 in pj and "fast" in pj[k1]:
            return pj[k1]["fast"]["pars"]
        if k2 and k2 in p_pa and "fast" in p_pa[k2]:
            return p_pa[k2]["fast"]["pars"]
        return None

    jobs = [
        # 12 converged swaps & Q8 across all 3 models
        dict(id="OPT_CL_AP",      type="opt_full", model="CL",   target_key="Q6_ap",   optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.35),
        dict(id="OPT_LCDM_AP",    type="opt_full", model="LCDM", target_key="Q6_ap",   optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.35),
        dict(id="OPT_w0wa_AP",    type="opt_full", model="w0wa", target_key="Q6_ap",   optimizer=optimizer, max_rounds=2, fev_per_round=52, init_radius=0.40),
        dict(id="OPT_CL_Q8",      type="opt_full", model="CL",   target_key="Q8_bao",  optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.45),
        dict(id="OPT_LCDM_Q8",    type="opt_full", model="LCDM", target_key="Q8_bao",  optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.45),
        dict(id="OPT_w0wa_Q8",    type="opt_full", model="w0wa", target_key="Q8_bao",  optimizer=optimizer, max_rounds=2, fev_per_round=52, init_radius=0.45),
        dict(id="OPT_CL_PP",      type="opt_full", model="CL",   target_key="Q6_pp",   optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.35),
        dict(id="OPT_LCDM_PP",    type="opt_full", model="LCDM", target_key="Q6_pp",   optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.35),
        dict(id="OPT_CL_U3",      type="opt_full", model="CL",   target_key="Q6_u3",   optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.35),
        dict(id="OPT_LCDM_U3",    type="opt_full", model="LCDM", target_key="Q6_u3",   optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.35),
        dict(id="OPT_CL_NoSN",    type="opt_full", model="CL",   target_key="Q5_nosn", optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.35),
        dict(id="OPT_LCDM_NoSN",  type="opt_full", model="LCDM", target_key="Q5_nosn", optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.35),
        # 3 missing fine Omega_Lambda points (F6)
        dict(id="OPT_OmL_m005",   type="opt_full", model="CL",   target_key="Q6_bao",  bg_kw=dict(OmL_bare=-0.05), do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.40),
        dict(id="OPT_OmL_p005",   type="opt_full", model="CL",   target_key="Q6_bao",  bg_kw=dict(OmL_bare=+0.05), do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.40),
        dict(id="OPT_OmL_p010",   type="opt_full", model="CL",   target_key="Q6_bao",  bg_kw=dict(OmL_bare=+0.10), do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.40),
        # 6 key directly AP-targeted Table 6 variants (F6)
        dict(id="T6_AP_M1e9",     type="opt_full", model="CL",   target_key="Q6_ap",   bg_kw=dict(M_fine_override="const:1e9"),  base_pars=warm_or_none("N12_logM_9p0"),  do_align=False, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        dict(id="T6_AP_M1e10",    type="opt_full", model="CL",   target_key="Q6_ap",   bg_kw=dict(M_fine_override="const:1e10"), base_pars=warm_or_none("N12_logM_10p0"), do_align=False, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        dict(id="T6_AP_no_Matom", type="opt_full", model="CL",   target_key="Q6_ap",   bg_kw=dict(include_atom=False),           base_pars=warm_or_none("N3_no_Matom"),   do_align=False, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        dict(id="T6_AP_zcut6",    type="opt_full", model="CL",   target_key="Q6_ap",   bg_kw=dict(z_cut=6.0),                    base_pars=warm_or_none("N1_var_zcut6", "P4_6D_zcut6"), do_align=False, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        dict(id="T6_AP_cw_6p0",   type="opt_full", model="CL",   target_key="Q6_ap",   bg_kw=dict(cw_wff=6.0),                   base_pars=warm_or_none("N12_cw_6p0"),    do_align=False, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        dict(id="T6_AP_cw_12p0",  type="opt_full", model="CL",   target_key="Q6_ap",   bg_kw=dict(cw_wff=12.0),                  base_pars=warm_or_none("N12_cw_12p0"),   do_align=False, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        # 6 monotonicity-polish BAO 6D fits warm-started from converged unified align_only (ensures 6D <= 1D everywhere!)
        dict(id="T6_BAO_cw_16p0",          type="opt_full", model="CL", target_key="Q6_bao", bg_kw=dict(cw_wff=16.0),                     do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        dict(id="T6_BAO_M1e8",             type="opt_full", model="CL", target_key="Q6_bao", bg_kw=dict(M_fine_override="const:1e8"),     do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        dict(id="T6_BAO_beta0",            type="opt_full", model="CL", target_key="Q6_bao", bg_kw=dict(beta_exp=0.0),                    do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        dict(id="T6_BAO_hydro_TNG",        type="opt_full", model="CL", target_key="Q6_bao", bg_kw=dict(M_fine_override="hydro:IllustrisTNG"), do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        dict(id="T6_BAO_hydro_Astrid",     type="opt_full", model="CL", target_key="Q6_bao", bg_kw=dict(M_fine_override="hydro:Astrid"),  do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
        dict(id="T6_BAO_hydro_Okamoto08",  type="opt_full", model="CL", target_key="Q6_bao", bg_kw=dict(M_fine_override="hydro:Okamoto08"), do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=34, init_radius=0.30),
    ]
    run_job_batch(jobs, ckpt_path, stamp, workers, fresh=fresh)


def eval_canonical_rsd_v40() -> dict:
    """Compute exact 12-pt RSD+PV and 7-pt BOSS-covariant chi^2 at the locked v4.0 Table 9 endpoints."""
    import v4_history as v4h
    from neutrino_config import NEUTRINO_CFG

    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    p_cl = dict(manifest["v40_locked_endpoints"]["Cosmic_Levity_k6"]["physical"])
    p_lc = dict(manifest["v40_locked_endpoints"]["Flat_LCDM_k6"]["physical"])
    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"
    exe_gr = SF_DIR / "pert_engine/gr_class"

    FS8_DATA = [
        {"name": "2M++ SNe Ia PV (Boruah+ 2020)", "z": 0.020, "obs": 0.400, "err": 0.017, "in_spec": False},
        {"name": "6dFGSv+SDSS FP (Said+ 2020)",   "z": 0.035, "obs": 0.338, "err": 0.027, "in_spec": False},
        {"name": "6dFGS PV+clust (Turner+ 2023)", "z": 0.037, "obs": 0.357, "err": 0.075, "in_spec": False},
        {"name": "6dFGS RSD (Beutler+ 2012)",     "z": 0.067, "obs": 0.423, "err": 0.055, "in_spec": True},
        {"name": "SDSS PV (Lai+ 2023)",           "z": 0.073, "obs": 0.405, "err": 0.074, "in_spec": False},
        {"name": "SDSS MGS (Howlett+ 2015)",      "z": 0.150, "obs": 0.490, "err": 0.145, "in_spec": True},
        {"name": "BOSS DR12 z1 (Alam+ 2017)",     "z": 0.380, "obs": 0.497, "err": 0.045, "in_spec": True},
        {"name": "BOSS DR12 z2 (Alam+ 2017)",     "z": 0.510, "obs": 0.458, "err": 0.038, "in_spec": True},
        {"name": "BOSS DR12 z3 (Alam+ 2017)",     "z": 0.610, "obs": 0.436, "err": 0.034, "in_spec": True},
        {"name": "eBOSS DR16 LRG (Alam+ 2021)",   "z": 0.700, "obs": 0.473, "err": 0.041, "in_spec": True},
        {"name": "eBOSS DR16 ELG (Alam+ 2021)",   "z": 0.850, "obs": 0.315, "err": 0.095, "in_spec": True},
        {"name": "eBOSS DR16 QSO (Alam+ 2021)",   "z": 1.480, "obs": 0.462, "err": 0.045, "in_spec": True},
    ]
    z_eval = [0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90, 1.20, 1.60, 2.00]

    def top_hat_w(x):
        out = np.ones_like(x, dtype=float)
        m = x > 1e-4
        xm = x[m]
        out[m] = 3.0 * (np.sin(xm) - xm * np.cos(xm)) / (xm ** 3)
        out[~m] = 1.0 - (x[~m] ** 2) / 10.0 + (x[~m] ** 4) / 280.0
        return out

    def get_fs8_spline(tag, exe, pars, is_cl):
        with tempfile.TemporaryDirectory(prefix=f"rsd_{tag}_") as td:
            td_p = Path(td)
            cfg = dict(manifest["locked_class_precision"])
            cfg.update(NEUTRINO_CFG)
            cfg["output"] = "mPk"
            cfg["lensing"] = "no"
            cfg["non linear"] = "none"
            cfg.pop("l_max_scalars", None)
            cfg.pop("accurate_lensing", None)
            cfg["P_k_max_1/Mpc"] = 5.0
            cfg["z_pk"] = ",".join(f"{z:.3f}" for z in z_eval)
            env = dict(os.environ, OMP_NUM_THREADS="4")
            if is_cl:
                hd = td_p / "hist"
                meta = v4h.build_v4_table(hd, pars, cw_wff=v4h.CW_VIR, locked_precision=True, c_E=0.25, alpha_D=0.5, sf_mode=14)
                cfg["h"] = float(meta["h"])
                cfg["Omega_Lambda"] = 0
                env["RT_BIND_BIAS"] = "-1.0"
                env["RT_BIND_TABLE"] = str(hd / "table.bin")
            else:
                cfg["h"] = float(pars["h"])
            cfg.update(omega_b=pars["wb"], omega_cdm=pars["wc"], A_s=1e-10 * math.exp(pars["logA"]), n_s=pars["ns"], tau_reio=pars["tau"])
            md = td_p / "run"
            md.mkdir()
            (md / "run.ini").write_text("\n".join([f"root = {md / 'out_'}"] + [f"{k} = {v}" for k, v in cfg.items()]) + "\n")
            subprocess.run([str(exe), str(md / "run.ini")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            import re
            zs, s8s = [], []
            for pf in sorted(md.glob("*_pk.dat")):
                if "_nl" in pf.name or "_cb" in pf.name:
                    continue
                zv = None
                with pf.open() as fh:
                    for line in fh:
                        if not line.startswith("#"):
                            break
                        m = re.search(r"z\s*=\s*([0-9.eE+-]+)", line)
                        if m:
                            zv = float(m.group(1))
                if zv is None:
                    continue
                arr = np.loadtxt(pf)
                k, pk = arr[:, 0], arr[:, 1]
                w = top_hat_w(k * 8.0)
                s8 = math.sqrt(float(_trapezoid((k ** 3) * pk * (w ** 2) / (2.0 * math.pi ** 2), np.log(k))))
                zs.append(zv)
                s8s.append(s8)
            zs = np.array(zs)
            s8s = np.array(s8s)
            ln_a = -np.log1p(zs)
            ord_a = np.argsort(ln_a)
            sp_s8 = CubicSpline(ln_a[ord_a], s8s[ord_a], bc_type="not-a-knot")
            sp_fs8 = sp_s8.derivative(1)
            return lambda z: float(sp_fs8(-math.log1p(z)))

    fs8_cl = get_fs8_spline("CL", exe_sf, p_cl, True)
    fs8_lc = get_fs8_spline("LCDM", exe_gr, p_lc, False)

    per_datum = []
    for d in FS8_DATA:
        v4 = fs8_cl(d["z"])
        lc = fs8_lc(d["z"])
        c_v4 = ((v4 - d["obs"]) / d["err"]) ** 2
        c_lc = ((lc - d["obs"]) / d["err"]) ** 2
        per_datum.append(dict(
            name=d["name"], z=d["z"], obs=d["obs"], err=d["err"], in_spec=d["in_spec"],
            fs8_v4=round(v4, 5), fs8_LCDM=round(lc, 5),
            chi2_v4=round(c_v4, 3), chi2_LCDM=round(c_lc, 3), dchi2=round(c_v4 - c_lc, 3),
        ))

    all12_v4 = sum(r["chi2_v4"] for r in per_datum)
    all12_lc = sum(r["chi2_LCDM"] for r in per_datum)
    spec8_v4 = sum(r["chi2_v4"] for r in per_datum if r["in_spec"])
    spec8_lc = sum(r["chi2_LCDM"] for r in per_datum if r["in_spec"])
    # 7-pt BOSS-covariant: 5 non-BOSS spectroscopic + Alam+ 2017 consensus 2x2 BOSS (z1=0.38, z2=0.51; C12=0.000825)
    non_boss = [r for r in per_datum if r["in_spec"] and "BOSS DR12" not in r["name"]]
    b1 = next(r for r in per_datum if "BOSS DR12 z1" in r["name"])
    b2 = next(r for r in per_datum if "BOSS DR12 z2" in r["name"])
    C_boss = np.array([[b1["err"] ** 2, 0.000825], [0.000825, b2["err"] ** 2]], dtype=float)
    P_boss = np.linalg.inv(C_boss)
    rv4 = np.array([b1["fs8_v4"] - b1["obs"], b2["fs8_v4"] - b2["obs"]])
    rlc = np.array([b1["fs8_LCDM"] - b1["obs"], b2["fs8_LCDM"] - b2["obs"]])
    boss7_v4 = sum(r["chi2_v4"] for r in non_boss) + float(rv4 @ P_boss @ rv4)
    boss7_lc = sum(r["chi2_LCDM"] for r in non_boss) + float(rlc @ P_boss @ rlc)

    out = dict(
        provenance=provenance_stamp(),
        canonical_pars_CL=p_cl,
        canonical_pars_LCDM=p_lc,
        all12_v4=round(all12_v4, 3), all12_LCDM=round(all12_lc, 3), all12_dchi2=round(all12_v4 - all12_lc, 3),
        spec8_v4=round(spec8_v4, 3), spec8_LCDM=round(spec8_lc, 3), spec8_dchi2=round(spec8_v4 - spec8_lc, 3),
        boss_cov7_v4=round(boss7_v4, 3), boss_cov7_LCDM=round(boss7_lc, 3), boss_cov7_dchi2=round(boss7_v4 - boss7_lc, 3),
        per_datum=per_datum,
    )
    (RECEIPTS / "V40_K6_CANONICAL_RSD.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"=== CANONICAL RSD COMPLETE: 7-pt BOSS-cov CL={boss7_v4:.2f} vs LCDM={boss7_lc:.2f} (d={boss7_v4-boss7_lc:+.2f}) | 12-pt CL={all12_v4:.2f} vs LCDM={all12_lc:.2f} (d={all12_v4-all12_lc:+.2f}) ===", flush=True)
    return out


def run_phase_prepost(workers: int, optimizer: str = "COBYQA"):
    """Surgical Option-B pre-posting polish (G1d, G1g, G2, G3-RSD, G5):
    8 targeted 6D/8D jobs + 1 warm-started CMB_CL_k077 refit + canonical RSD (~15-20 min)."""
    print("=== PHASE PREPOST: 8 SURGICAL VARIANT/Q8_AP JOBS + CMB k=0.77 + CANONICAL RSD ===", flush=True)
    t0 = time.time()
    stamp = provenance_stamp()

    # 1. Exact canonical RSD at locked Table 9 endpoints (~3 min; reuse if already computed)
    if not (RECEIPTS / "V40_K6_CANONICAL_RSD.json").is_file():
        eval_canonical_rsd_v40()

    # 2. Warm-started CMB_CL_k770 refit from CMB_CL_k760 (G2; skip if already smooth < 0.05)
    cmb_path = RECEIPTS / "V40_K6_OPT3_CMB_PROFILE.json"
    cmb_d = json.loads(cmb_path.read_text())
    if float(cmb_d.get("parabola_fit", {}).get("max_parabola_resid", 1.0)) >= 0.05:
        p_k76 = dict(cmb_d["jobs"]["CMB_CL_k760"]["res"]["pars"])
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=1, initializer=init_worker) as pool:
            rec_77 = pool.map(run_cmb_chain_worker, [dict(model="CL", kappas=[0.77], start_pars=p_k76, optimizer=optimizer)])[0][0]
        if rec_77["res"]["Q_cmb"] < cmb_d["jobs"]["CMB_CL_k770"]["res"]["Q_cmb"]:
            cmb_d["jobs"]["CMB_CL_k770"] = rec_77
            ks_fit = np.array([0.70, 0.72, 0.74, 0.75, 0.76, 0.77, 0.78])
            qs_fit = np.array([cmb_d["jobs"][f"CMB_CL_k{int(round(k*1000)):03d}"]["res"]["Q_cmb"] for k in ks_fit])
            a2, a1, a0 = np.polyfit(ks_fit, qs_fit, 2)
            k_min = float(-a1 / (2.0 * a2))
            q_min = float(a0 - a1 * a1 / (4.0 * a2))
            sig_k = float(1.0 / math.sqrt(max(a2, 1e-12)))
            max_resid = float(np.max(np.abs(qs_fit - np.polyval([a2, a1, a0], ks_fit))))
            cmb_d["parabola_fit"] = dict(
                k_grid=ks_fit.tolist(), q_cmb=np.round(qs_fit, 4).tolist(),
                kappa_min=round(k_min, 4), sigma_kappa=round(sig_k, 4),
                q_cmb_min=round(q_min, 4), max_parabola_resid=round(max_resid, 4),
                lcdm_q_cmb=cmb_d["jobs"]["CMB_LCDM"]["res"]["Q_cmb"],
                dq_cmb_above_lcdm=round(q_min - cmb_d["jobs"]["CMB_LCDM"]["res"]["Q_cmb"], 4),
            )
            cmb_d["provenance"] = stamp
            cmb_path.write_text(json.dumps(cmb_d, indent=2) + "\n")
            print(f"=== UPDATED CMB_CL_k770: Q_cmb={rec_77['res']['Q_cmb']:.2f} | kappa_CMB={k_min:.4f} +/- {sig_k:.4f} (max_resid={max_resid:.3f}, dQ_cmb={cmb_d['parabola_fit']['dq_cmb_above_lcdm']:+.2f}) ===", flush=True)

    # 3. 8 surgical 6D/8D fits appended to V40_K6_OPT3_VARIANTS_AND_SWAPS.json
    ckpt_path = RECEIPTS / "V40_K6_OPT3_VARIANTS_AND_SWAPS.json"
    v_prev = json.loads(ckpt_path.read_text()).get("jobs", {})
    jobs = [
        # G1d: M_c = 10^8.5 (warm from unified align) & 10^10 (warm from its AP-fit BAO point -7.52!)
        dict(id="T6_BAO_M3p16e8", type="opt_full", model="CL",   target_key="Q6_bao", bg_kw=dict(M_fine_override="const:3.16227766e8"), do_align=True,  optimizer=optimizer, max_rounds=2, fev_per_round=42, init_radius=0.35),
        dict(id="T6_BAO_M1e10",   type="opt_full", model="CL",   target_key="Q6_bao", bg_kw=dict(M_fine_override="const:1e10"),         base_pars=v_prev["T6_AP_M1e10"]["fast"]["pars"], do_align=False, optimizer=optimizer, max_rounds=2, fev_per_round=42, init_radius=0.30),
        # G1g: interior c_omega grid points so minimum is directly computed, not interpolated
        dict(id="T6_BAO_cw_6p5",  type="opt_full", model="CL",   target_key="Q6_bao", bg_kw=dict(cw_wff=6.5), do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.30),
        dict(id="T6_BAO_cw_7p0",  type="opt_full", model="CL",   target_key="Q6_bao", bg_kw=dict(cw_wff=7.0), do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.30),
        dict(id="T6_BAO_cw_8p0",  type="opt_full", model="CL",   target_key="Q6_bao", bg_kw=dict(cw_wff=8.0), do_align=True, optimizer=optimizer, max_rounds=2, fev_per_round=38, init_radius=0.30),
        # G5: All newest data combined (July 2026 Lya AP + DES Y6 & KiDS S8 = Q8_ap) for all 3 models!
        dict(id="OPT_CL_Q8_AP",   type="opt_full", model="CL",   target_key="Q8_ap",  base_pars=v_prev["OPT_CL_Q8"]["fast"]["pars"],   do_align=False, optimizer=optimizer, max_rounds=2, fev_per_round=40, init_radius=0.30),
        dict(id="OPT_LCDM_Q8_AP", type="opt_full", model="LCDM", target_key="Q8_ap",  base_pars=v_prev["OPT_LCDM_Q8"]["fast"]["pars"], do_align=False, optimizer=optimizer, max_rounds=2, fev_per_round=40, init_radius=0.30),
        dict(id="OPT_w0wa_Q8_AP", type="opt_full", model="w0wa", target_key="Q8_ap",  base_pars=v_prev["OPT_w0wa_Q8"]["fast"]["pars"], do_align=False, optimizer=optimizer, max_rounds=2, fev_per_round=52, init_radius=0.35),
    ]
    run_job_batch(jobs, ckpt_path, stamp, workers, fresh=False)
    print(f"=== PHASE PREPOST COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Portable Cosmic Levity v4.0 Option-3 full audit & PSIS driver.")
    ap.add_argument("--phase-b-all", action="store_true", help="All-3-models PSIS + Laplace + 16-draw locked SMC cal (F5).")
    ap.add_argument("--phase-b-w0wa-fix", action="store_true", help="Re-draw w0wa PSIS from exact 8D Hessian + 1-wave 7-draw cal.")
    ap.add_argument("--phase-canon", action="store_true", help="Converged canonical fits + Table 9/3/5/B.1 + sigma cache (F1, F9).")
    ap.add_argument("--phase-align", action="store_true", help="Unified Definition A align_only across all c_omega & Table 6 (F3).")
    ap.add_argument("--phase-cmb", action="store_true", help="Warm-started converged CMB-only kappa profile (F2).")
    ap.add_argument("--phase-variants", action="store_true", help="Full 69-job converged swaps, Q8, fine Omega_L, and BAO+AP Table 6.")
    ap.add_argument("--phase-balanced", action="store_true", help="Balanced 21-job converged swaps, Q8, fine Omega_L & key AP Table 6.")
    ap.add_argument("--phase-prepost", action="store_true", help="Surgical pre-posting polish: 8 variant/Q8_ap jobs + CMB k=0.77 + canonical RSD.")
    ap.add_argument("--all", action="store_true", help="Run all phases in canonical order (canon -> align -> cmb -> b-all -> variants).")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--optimizer", choices=["COBYQA", "Nelder-Mead"], default="COBYQA")
    ap.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and start clean.")
    args = ap.parse_args()

    if args.all or args.phase_canon:
        run_phase_canon(args.workers, optimizer=args.optimizer, fresh=args.fresh)
    if args.all or args.phase_align:
        run_phase_align(args.workers, fresh=args.fresh)
    if args.all or args.phase_cmb:
        run_phase_cmb(args.workers, optimizer=args.optimizer)
    if args.all or args.phase_b_all:
        run_phase_b_all(args.workers)
    if args.phase_b_w0wa_fix:
        run_phase_b_w0wa_fix(args.workers)
    if args.all or args.phase_variants:
        run_phase_variants(args.workers, optimizer=args.optimizer, fresh=args.fresh)
    if args.phase_balanced:
        run_phase_balanced(args.workers, optimizer=args.optimizer, fresh=args.fresh)
    if args.phase_prepost:
        run_phase_prepost(args.workers, optimizer=args.optimizer)
    if not any((args.all, args.phase_b_all, args.phase_b_w0wa_fix, args.phase_canon, args.phase_align, args.phase_cmb, args.phase_variants, args.phase_balanced, args.phase_prepost)):
        print("Synthetic PSIS self-test:", json.dumps(verify_psis_estimator_synthetic(), indent=2))


if __name__ == "__main__":
    main()
