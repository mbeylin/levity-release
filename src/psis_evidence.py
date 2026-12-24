#!/usr/bin/env python3
"""Self-contained Pareto-Smoothed Importance Sampling (PSIS) & prior-volume utilities
for Cosmic Levity v6.0 (Vehtari et al. 2024; Zhang & Stephens 2009).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

# Shared five early-universe parameter box (Table 6 / Section 4.4)
COMMON_BOUNDS = {
    "wb": (0.0205, 0.0240),
    "wc": (0.1050, 0.1350),
    "logA": (2.8500, 3.2500),
    "ns": (0.9200, 1.0100),
    "tau": (0.0200, 0.1000),
}
VC_LOG10_BOUNDS = (1.0, 2.5)  # Primary k=6 prior: 10 to 316 km/s (1.5 decades)
H_BOUNDS = (0.55, 0.85)
W0WA_AREA = 15.44  # Exact area of [-3, 1] x [-3, 2] clipped by w0 + wa < -0.02

LN_VOL_COMMON = sum(math.log(hi - lo) for lo, hi in COMMON_BOUNDS.values())
LN_VOL_CL_K5 = LN_VOL_COMMON
LN_VOL_CL_K6 = LN_VOL_COMMON + math.log(VC_LOG10_BOUNDS[1] - VC_LOG10_BOUNDS[0])
LN_VOL_LCDM = LN_VOL_COMMON + math.log(H_BOUNDS[1] - H_BOUNDS[0])
LN_VOL_W0WA = LN_VOL_COMMON + math.log(H_BOUNDS[1] - H_BOUNDS[0]) + math.log(W0WA_AREA)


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
    y = w_sorted[S - M :] - u
    k_hat, sigma_hat = gpd_fit_zhang_stephens(y)

    w_smooth_sorted = w_sorted.copy()
    if k_hat > -0.5 and sigma_hat > 0.0:
        p = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
        if abs(k_hat) > 1e-6:
            q_tail = u + (sigma_hat / k_hat) * ((1.0 - p) ** (-k_hat) - 1.0)
        else:
            q_tail = u - sigma_hat * np.log1p(-p)
        w_smooth_sorted[S - M :] = np.minimum(q_tail, float(w_sorted[-1]))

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


def load_is_jsonl(path: Path) -> list[dict]:
    """Load deduplicated importance-sampling JSONL sorted by draw index."""
    raw = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    by_idx = {int(r["idx"]): r for r in raw}
    return [by_idx[i] for i in sorted(by_idx.keys())]
