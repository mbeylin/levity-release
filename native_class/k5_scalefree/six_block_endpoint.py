#!/usr/bin/env python3
"""Standalone, zero-private-path six-block locked endpoint evaluator for Cosmic Levity v4.0.

Independently reproduces the full six-block cosmological likelihood comparison (N = 11,875)
for the Table 9 locked endpoints (Cosmic Levity k=6 vs. Flat LCDM k=6 & Flat w0waCDM k=8;
pass --v3-legacy for historical v3.1 k=5):
  1. Planck PR4 CamSpec NPIPE TTTEEE (9,915 bins) + 9-nuisance L-BFGS-B profiling
  2. Planck 2018 Commander low-ell TT (28 multipoles)
  3. Planck 2018 SimAll low-ell EE (28 multipoles, step-plateau calibration scan)
  4. ACT DR6 + Planck PR4 CMB lensing x unWISE 3x2pt (71 bandpowers, 36-nuisance profiling
     + optional 4-replica SMC lensing-nuisance marginalization with --marginal)
  5. DESI DR2 BAO (13 measurements, bundled in data/desi_bao_dr2/)
  6. DES-Dovekie Type Ia supernovae (1,820 SNe, analytically M_B-marginalized, bundled in data/des_dovekie/)

Required compiled binaries (see native_class/BUILD_CLASS.md):
  native_class/k5_scalefree/pert_engine/qb_class_scalefree
  native_class/k5_scalefree/pert_engine/gr_class

Required external public data packages (auto-discovered via env vars or CLI flags):
  COBAYA_PACKAGES_PATH : directory containing Planck 2018 lowTT/lowEE & CamSpec NPIPE data
  CAMSPEC_PATH         : optional override for CamSpec parent dir (default: <COBAYA_PACKAGES_PATH>/data/planck_NPIPE_highl_CamSpec)
  UNWISE_LKLH_DIR      : directory containing ACTCollaboration/unWISExLens_lklh checkout
  HEALPIX_DATA_PATH    : optional directory containing pixel_window_functions/pixel_window_n2048.fits
"""
import argparse
import ast
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.polynomial.chebyshev import chebder, chebval, chebvander
from numpy.random import default_rng
from scipy import integrate, stats
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.linalg.blas import dsymm
from scipy.optimize import brentq, minimize
from scipy.special import log_ndtr, logsumexp, roots_chebyt, softmax, spherical_jn

if not hasattr(integrate, 'cumtrapz'):
    integrate.cumtrapz = integrate.cumulative_trapezoid

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent
REPO = NATIVE.parent
MANIFEST_PATH = HERE / 'likelihood_manifest.json'
SAMPLES = ['Blue_ACT', 'Green_ACT', 'Blue_Planck', 'Green_Planck']

sys.path.insert(0, str(HERE))
from neutrino_config import NEUTRINO_CFG
from scalefree_history import build_native


def read_class_table(path: Path):
    cols = []
    with path.open() as f:
        for line in f:
            if line.startswith('#'):
                if '1:' in line:
                    cols = [m.group(2).strip() for m in re.finditer(r'(\d+):(.*?)(?=\s+\d+:|$)', line[1:])]
            else:
                break
    arr = np.loadtxt(path)
    return {c: arr[:, i] for i, c in enumerate(cols)}


def dl_from_folder(folder: Path, key='TT', lensed=True):
    suffix = '*_cl_lensed.dat' if lensed else '*_cl.dat'
    path, = folder.glob(suffix)
    t = read_class_table(path)
    np.testing.assert_array_equal(t['l'], np.arange(2, len(t['l']) + 2))
    return np.r_[0.0, 0.0, t[key] * (2.7255e6 ** 2)]


def resolve_external_paths(args):
    cobaya_env = args.cobaya_path or os.environ.get('COBAYA_PACKAGES_PATH')
    unwise_env = args.unwise_dir or os.environ.get('UNWISE_LKLH_DIR')
    camspec_env = args.camspec_path or os.environ.get('CAMSPEC_PATH')
    healpix_env = args.healpix_data or os.environ.get('HEALPIX_DATA_PATH')

    cobaya_cands = ([Path(cobaya_env)] if cobaya_env else []) + [
        REPO / 'external/cobaya_packages',
        REPO.parent / 'external_cobaya_packages',
    ]
    cobaya_path = next((p.resolve() for p in cobaya_cands if p.is_dir()), None)

    unwise_cands = ([Path(unwise_env)] if unwise_env else []) + [
        REPO / 'external/unWISExLens_lklh',
    ]
    unwise_dir = next((p.resolve() for p in unwise_cands if (p / 'unWISExLens_lklh').is_dir()), None)

    camspec_cands = ([Path(camspec_env)] if camspec_env else []) + (
        [cobaya_path / 'data/planck_NPIPE_highl_CamSpec'] if cobaya_path else []
    ) + [
        REPO / 'external/CamSpec',
    ]
    camspec_path = next((p.resolve() for p in camspec_cands if p.is_dir() and any(p.glob('*CamSpec*'))), None)

    healpix_cands = ([Path(healpix_env)] if healpix_env else []) + [
        REPO / 'external/healpix',
    ]
    healpix_path = next(
        (p.resolve() for p in healpix_cands if (p / 'pixel_window_functions/pixel_window_n2048.fits').exists()),
        None,
    )

    missing = []
    if cobaya_path is None:
        missing.append('COBAYA_PACKAGES_PATH (install via: cobaya-install planck_2018_lowl.TT planck_2018_lowl.EE planck_NPIPE_highl_CamSpec.TTTEEE)')
    if camspec_path is None:
        missing.append('CAMSPEC_PATH (Planck PR4 CamSpec NPIPE data directory)')
    if unwise_dir is None:
        missing.append('UNWISE_LKLH_DIR (clone https://github.com/ACTCollaboration/unWISExLens_lklh)')
    if missing:
        msg = (
            'Missing required external public likelihood archives for full six-block evaluation:\n  - '
            + '\n  - '.join(missing)
            + '\nSee native_class/BUILD_CLASS.md (Section 4) and native_class/k5_scalefree/likelihood_manifest.json.'
        )
        raise SystemExit(msg)
    return dict(cobaya=cobaya_path, camspec=camspec_path, unwise=unwise_dir, healpix=healpix_path)


# --- Exact quadratic template & fast window-binning for ACT/Planck x unWISE 3x2pt ---
def _unwise_coords(X, keys, sample, norm):
    def v(k):
        return X[..., keys.index(k)]
    pcs = [v(k) for k in keys if k.startswith(sample + '_pca_')]
    b = v('b_' + sample) / (norm[0] + norm[1] + sum(w * x for w, x in zip(norm[2:], pcs)))
    base = [b, *[b * x for x in pcs], 5.0 * v('s_' + sample) - 2.0]
    for k in keys:
        if k.startswith(sample + '_shift_'):
            base.append(v(k))
    arr = np.stack(base, axis=-1)
    return arr, 10.0 ** (v('log10SN_' + sample) + 7.0)


def _unwise_features(X, keys, sample, norm):
    v, sn = _unwise_coords(X, keys, sample, norm)
    i, j = np.triu_indices(v.shape[-1])
    return np.concatenate([np.ones_like(sn)[..., None], v, v[..., i] * v[..., j], sn[..., None]], axis=-1)


def _fastbin(like):
    for op in like._binning_function_gg + like._binning_function_kg:
        if not hasattr(op, 'get_bpw'):
            continue
        W = op.get_bpw()[:, op.get_input_ells()]
        noise = op.bin(np.zeros(W.shape[1]), white_noise=1.0)
        x = np.linspace(0.1, 1.0, W.shape[1])
        np.testing.assert_allclose(W @ x + noise * 0.12, op.bin(x, white_noise=0.12), rtol=5e-10, atol=5e-12)
        op.bin = lambda x, white_noise=None, W=W, noise=noise: W @ x + noise * (0.0 if white_noise is None else white_noise)


def _build_unwise_predictor(unWISExLensLklh):
    src = textwrap.dedent(inspect.getsource(unWISExLensLklh.logp))
    for key in ('gg', 'kg', 'kk'):
        src = src.replace(f'self._data_{key}[i] - ', '')
    src = src[: src.index('    chi2 =')] + '    return np.concatenate(residuals)\n'
    env = dict(unWISExLensLklh.logp.__globals__)
    exec(src, env)
    return env['logp']


def _build_template(path: Path, predict_fn, like, state, to_params, pars, specs):
    rng = default_rng(20161121)
    keys = list(pars)
    x0 = np.array(list(pars.values()))
    widths = np.array([
        specs[k]['ref']['scale'] if '_pca_' not in k else (specs[k]['prior']['max'] - specs[k]['prior']['min']) / 5.0
        for k in keys
    ])
    widths = np.array([0.5 if k.startswith('b_') else w for w, k in zip(widths, keys)])
    X = x0 + rng.normal(size=(110, len(keys))) * widths
    truth = np.array([predict_fn(like, **dict(zip(keys, x))) for x in X])
    coeff, norms, offsets = {}, {}, [0]
    approx = np.tile(truth[0], (len(X), 1))
    for i, s in enumerate(SAMPLES):
        norms[s] = state['cls'][to_params.index(s.split('_')[0])]['bdndz_norm']
        design = _unwise_features(X, keys, s, norms[s])
        lo = offsets[-1]
        hi = lo + sum(np.count_nonzero(v) for v in like._ell_conds[i])
        offsets.append(hi)
        coeff[s] = np.linalg.lstsq(design[:90], truth[:90, lo:hi], rcond=1e-12)[0]
        approx[:, lo:hi] = design @ coeff[s]
    delta = truth[90:] - approx[90:]
    maxerr = float(np.sqrt(np.max(np.einsum('ij,jk,ik->i', delta, like._inv_cov, delta))))
    if maxerr > 1e-6:
        raise ArithmeticError(('nuisance template mismatch', maxerr))
    np.savez_compressed(
        path,
        **{'coef_' + k: v for k, v in coeff.items()},
        **{'norm_' + k: v for k, v in norms.items()},
        keys=keys, offsets=offsets, tail=truth[0, offsets[-1]:], validation_sigma=maxerr,
    )


def _profile_unwise(template_path: Path, data, precision, cfg):
    with np.load(template_path) as packed:
        r = dict(packed)
    keys = list(r['keys'])
    specs = [cfg['params'][k] for k in keys]
    base = np.array([v['ref']['loc'] for v in specs])
    scale = np.array([0.2 if k.startswith('b_') else v['ref']['scale'] for k, v in zip(keys, specs)])
    priors = [v['prior'] for v in specs]
    bounds = [((p.get('min', -np.inf) - b) / s, (p.get('max', np.inf) - b) / s) for b, s, p in zip(base, scale, priors)]
    skew = {}
    for i, k in enumerate(keys):
        if '_pca_' in k:
            args = ast.parse(cfg['prior'][k + '_prior'], mode='eval').body.body.args
            skew[i] = [ast.literal_eval(v) for v in args[1:]]

    def vector(x):
        parts = [_unwise_features(x, keys, s, r['norm_' + s]) @ r['coef_' + s] for s in SAMPLES]
        return np.concatenate([*parts, np.broadcast_to(r['tail'], (*x.shape[:-1], len(r['tail'])))], axis=-1)

    offsets = 1j * 1e-22 * np.diag(scale)

    def evaluate(u):
        x = base + scale * u
        err = vector(x) - data
        weighted = precision @ err
        q = err @ weighted
        deriv = 2.0 * (vector(x + offsets).imag / 1e-22) @ weighted
        for i, p in enumerate(priors):
            if i in skew:
                a, mu, s = skew[i]
                z = (x[i] - mu) / s
                v = log_ndtr(a * z)
                q += z * z - 2.0 * v
                deriv[i] += 2.0 * scale[i] / s * (z - a * np.exp(-0.5 * (a * z) ** 2 - 0.5 * np.log(2.0 * np.pi) - v))
            elif 'scale' in p:
                z = (x[i] - p['loc']) / p['scale']
                q += z * z
                deriv[i] += 2.0 * z * scale[i] / p['scale']
        return float(q), deriv

    rng = default_rng(20261121)
    fits = [
        minimize(evaluate, u, jac=True, bounds=bounds, method='L-BFGS-B',
                 options=dict(ftol=1e-12, gtol=1e-7, maxiter=5000, maxls=60, maxcor=40))
        for u in (np.zeros(len(keys)), rng.normal(0.0, 0.3, len(keys)))
    ]
    if not any(f.success for f in fits) or abs(fits[0].fun - fits[1].fun) > 1e-3:
        raise ArithmeticError([(f.message, f.fun) for f in fits])
    best = min((f for f in fits if f.success), key=lambda f: f.fun)
    x = base + scale * best.x
    return dict(q=float(best.fun), params=dict(zip(keys, map(float, x))), template_validation_sigma=float(r['validation_sigma']))


def _smc_marginal_unwise(template_path: Path, data, precision, cfg, seeds=(611211, 611212, 611213, 611214), size=2048):
    with np.load(template_path) as packed:
        r = {k: packed[k] for k in packed.files}
    keys = list(r['keys'])
    chol = np.linalg.cholesky(precision)
    gauss, flat, skew = [], [], []
    for i, k in enumerate(keys):
        prior = cfg['params'][k]['prior']
        if 'scale' in prior:
            gauss.append((i, prior['loc'], prior['scale']))
        elif '_pca_' in k:
            args = ast.parse(cfg['prior'][k + '_prior'], mode='eval').body.body.args
            skew.append((i, *[ast.literal_eval(v) for v in args[1:]], prior['min'], prior['max']))
        else:
            flat.append((i, prior['min'], prior['max']))

    def prior_fn(x):
        lp = np.zeros(len(x))
        for i, lo, hi in flat:
            lp = np.where((x[:, i] >= lo) & (x[:, i] <= hi), lp, -np.inf)
        for i, mu, s in gauss:
            lp -= 0.5 * ((x[:, i] - mu) / s) ** 2
        for i, a, mu, s, lo, hi in skew:
            z = (x[:, i] - mu) / s
            lp += log_ndtr(a * z) - 0.5 * z * z
            lp = np.where((x[:, i] >= lo) & (x[:, i] <= hi), lp, -np.inf)
        return lp

    def sample_fn(num, rng):
        x = np.empty((num, len(keys)))
        for i, lo, hi in flat:
            x[:, i] = rng.uniform(lo, hi, num)
        for i, mu, s in gauss:
            x[:, i] = rng.normal(mu, s, num)
        for i, a, mu, s, lo, hi in skew:
            d = stats.skewnorm(a, mu, s)
            x[:, i] = d.ppf(rng.uniform(d.cdf(lo), d.cdf(hi), num))
        return x

    def ll_fn(x):
        parts = [_unwise_features(x, keys, s, r['norm_' + s]) @ r['coef_' + s] for s in SAMPLES]
        v = np.column_stack([*parts, np.broadcast_to(r['tail'], (len(x), len(r['tail'])))])
        e = (v - data) @ chol
        return -0.5 * np.einsum('ij,ij->i', e, e)

    subsets = [np.array([i for i, k in enumerate(keys) if sample in k]) for sample in SAMPLES]
    replicas = []
    for seed in seeds:
        rng = default_rng(seed)
        x = sample_fn(size, rng)
        prior = prior_fn(x)
        ll = ll_fn(x)
        beta, logz, nstep = 0.0, 0.0, 0
        while beta < 1.0 - 1e-12:
            def target(b):
                w = softmax((b - beta) * ll)
                return 1.0 / (w @ w) - 0.78 * size
            nxt = 1.0 if target(1.0) >= 0.0 else brentq(target, beta, 1.0)
            dl = (nxt - beta) * ll
            logz += float(logsumexp(dl) - np.log(size))
            order = rng.permutation(size)
            cdf = np.cumsum(softmax(dl[order]))
            cdf[-1] = 1.0
            ix = order[np.searchsorted(cdf, (np.arange(size) + rng.random()) / size)]
            x, prior, ll, beta = x[ix], prior[ix], ll[ix], nxt
            cov = np.cov(x.T)
            cov += np.diag(np.diag(cov) * 1e-8)
            R = np.linalg.cholesky(cov)
            pi = np.linalg.inv(cov)
            Rs = [np.linalg.cholesky(np.linalg.inv(pi[np.ix_(g, g)])) for g in subsets]
            for trial in range(30):
                if trial % 5 == 4:
                    prop = x + (rng.normal(size=x.shape) @ R.T) * (1.4 / np.sqrt(x.shape[1]))
                else:
                    m = trial % 5
                    g = subsets[m]
                    prop = x.copy()
                    prop[:, g] += (rng.normal(size=(size, len(g))) @ Rs[m].T) * (1.9 / np.sqrt(len(g)))
                pp = prior_fn(prop)
                valid = np.isfinite(pp)
                nl = np.full_like(ll, -np.inf)
                nl[valid] = ll_fn(prop[valid])
                ok = np.log(rng.random(size)) < pp - prior + beta * (nl - ll)
                x[ok], prior[ok], ll[ok] = prop[ok], pp[ok], nl[ok]
            nstep += 1
        replicas.append(dict(seed=seed, logZ=logz, stages=nstep))
    logs = np.array([rep['logZ'] for rep in replicas])
    score = float(-2.0 * (logsumexp(logs) - np.log(len(logs))))
    se = float(2.0 * logs.std(ddof=1) / np.sqrt(len(logs)))
    return dict(score=score, se=se, replicas=replicas)


# --- Exact 9-nuisance Planck PR4 CamSpec + lowTT + SimAll lowEE profiler ---
def _profile_cmb(primary, low_tt, low_ee, dt, dx, de):
    spec = primary.get_defaults()['params']
    names = ['A_planck', 'calTE', 'calEE', 'amp_143', 'amp_217', 'amp_143x217', 'n_143', 'n_217', 'n_143x217']
    center = np.array([spec[k]['ref']['loc'] for k in names], float)
    scales = np.array([spec[k]['ref']['scale'] for k in names], float)
    bounds = np.array([
        [(spec[k]['prior'].get(side, default) - c) / s for side, default in [('min', -np.inf), ('max', np.inf)]]
        for k, c, s in zip(names, center, scales)
    ])
    count = 26
    nodes = roots_chebyt(count)[0]
    design = chebvander(nodes, count - 1)
    size = len(primary.data_vector)
    basis = np.zeros((size, 1 + 3 * count), order='F')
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

    sky = np.zeros((size, 3), order='F')
    offset = 0
    for i, n in enumerate(primary.used_sizes):
        if not n:
            continue
        j = max(0, i - 3)
        sky[offset : offset + n, j] = (dt, dx, de)[j][primary.ell_ranges[i]]
        offset += n
    cross = weighted.T @ sky
    gram = np.block([[static, cross], [cross.T, sky.T @ dsymm(1.0, inv, sky, lower=0)]])
    constants = {k: v for k, v in primary.get_defaults()['params'].items() if k not in names}

    def coeff(x):
        a, te, ec, *_ = x
        tilts = chebvander(x[6:] / 2.5 - 1.0, count - 1)
        return np.r_[1.0, (-x[3:6, None] * tilts / (a ** 2)).ravel(), -1.0 / (a * a * np.array([1.0, te, ec]))]

    low_cache = {}

    def low(ca):
        if ca not in low_cache:
            low_cache[ca] = float(-2.0 * low_tt.log_likelihood(dt, ca))
        return low_cache[ca]

    polishing = False
    origin = coeff(center)
    origin_grad = gram @ origin
    origin_Q = origin @ origin_grad

    def smooth(u):
        x = center + u * scales
        a, te, ec = x[:3]
        c = coeff(x)
        if polishing:
            delta = c - origin
            v = gram @ delta + origin_grad
            data_Q = origin_Q + delta @ (origin_grad + v)
        else:
            v = gram @ c
            data_Q = c @ v
        prior = np.sum(((x[:3] - 1.0) / [0.0025, 0.01, 0.01]) ** 2)
        fg_v = v[1:-3].reshape(3, count).T
        tilt = x[6:] / 2.5 - 1.0
        fg_value = chebval(tilt, fg_v, tensor=False)
        fg_deriv = chebder(fg_v)
        fg_deriv_val = chebval(tilt, fg_deriv, tensor=False) / 2.5
        grad = np.r_[
            -2.0 * (c[1:] @ v[1:]) / a,
            -c[-2] * v[-2] / te,
            -c[-1] * v[-1] / ec,
            -fg_value / (a ** 2),
            -x[3:6] * fg_deriv_val / (a ** 2),
        ] * 2.0 * scales
        grad[:3] += 2.0 * (x[:3] - 1.0) * scales[:3] / (np.array([0.0025, 0.01, 0.01]) ** 2)
        grad[0] += (low(a + 2e-7) - low(a - 2e-7)) * scales[0] / 4e-7
        return float(data_Q + low(a) + prior), grad

    def fit(start, interval=None):
        b = bounds.copy()
        if interval is not None:
            b[0] = (np.asarray(interval) - center[0]) / scales[0]
        x0 = np.clip(start, b[:, 0], b[:, 1])
        opts = dict(ftol=1e-14, gtol=1e-9 if polishing else 2e-6, maxiter=500, maxls=100 if polishing else 50, maxcor=20)
        opt = minimize(smooth, x0, jac=True, bounds=b, method='L-BFGS-B', options=opts)
        if 'ABNORMAL' in str(opt.message).upper() and polishing:
            free = b[:, 1] > b[:, 0]
            x = opt.x.copy()
            powell = minimize(
                lambda v: smooth(np.where(free, np.pad(v, (0, len(x) - len(v))), x))[0] if False else (
                    x.__setitem__(free, v) or smooth(x)[0]
                ),
                x[free], method='Powell', bounds=b[free], options=dict(xtol=1e-10, ftol=1e-14, maxiter=1200),
            )
            if powell.success:
                x[free] = powell.x
                opt = powell
                opt.x = x
        return opt

    def one(start):
        opt = fit(start)
        if not opt.success:
            raise ArithmeticError(str(opt.message))
        x = center + scales * opt.x
        a = x[0]
        width = 0.012
        for _ in range(4):
            lo, hi = a - width, a + width
            edges = [lo, hi]
            for power in de[low_ee._lmin : low_ee._lmax + 1] / low_ee._stepEE:
                indices = np.arange(max(1, int(power / (hi ** 2))), min(low_ee._nstepsEE, int(power / (lo ** 2)) + 2))
                edges.extend(np.sqrt(power / indices))
            edges = np.unique(np.clip(edges, lo, hi))
            lower, upper = edges[:-1] + 1e-12, edges[1:] - 1e-12
            keep = upper >= lower
            sample = np.clip(a, lower[keep], upper[keep])
            values = de[None, low_ee._lmin : low_ee._lmax + 1] / ((sample[:, None] ** 2) * low_ee._stepEE)
            valid = np.all((values >= 0) & (values < low_ee._nstepsEE), axis=1)
            lowq = np.full(len(sample), np.inf)
            lowq[valid] = -2.0 * low_ee.probEE[values[valid].astype(int), np.arange(values.shape[1])].sum(axis=1)
            delta = 0.0003
            flank = [fit(opt.x, (t, t)).fun for t in (a - delta, a + delta)]
            curv = max(1.0, (sum(flank) - 2.0 * opt.fun) / (2.0 * delta * delta))
            order = np.argsort(lowq + curv * ((sample - a) ** 2))
            best = None
            for idx in order[:12]:
                ca = sample[idx]
                f = fit(opt.x if polishing else start, (ca, ca))
                if not f.success:
                    continue
                pars = center + scales * f.x
                actual = f.fun - 2.0 * low_ee.log_likelihood(de, pars[0])
                if best is None or actual < best[0]:
                    best = (actual, pars)
            if best is not None and abs(best[1][0] - a) < 0.85 * width:
                return best
            width *= 2.0
        raise ArithmeticError('Calibration scan did not bracket an interior optimum')

    starts = (np.zeros(len(names)), default_rng(14041).normal(0.0, 0.35, len(names)))
    try:
        fits = [one(s) for s in starts]
        if abs(fits[0][0] - fits[1][0]) >= 1e-4:
            polishing = True
            fits = [one(s) for s in starts]
    except ArithmeticError:
        polishing = True
        fits = [one(s) for s in starts]

    objective, x = min(fits, key=lambda r: r[0])
    pars = dict(constants, **{k: float(v) for k, v in zip(names, x)})
    terms = dict(
        CamSpec_PR4=float(primary.chi_squared(dt, dx, de, pars)),
        lowTT=float(-2.0 * low_tt.log_likelihood(dt, x[0])),
        lowEE=float(-2.0 * low_ee.log_likelihood(de, x[0])),
    )
    prior = float(np.sum(((x[:3] - 1.0) / [0.0025, 0.01, 0.01]) ** 2))
    assert abs(sum(terms.values()) + prior - objective) < 2e-6
    terms['CamSpec_PR4'] += prior
    return dict(blocks=terms, prior_Q=prior, nuisance=pars)


def _score_bao_sn(folder: Path):
    obs = np.array([
        l.split() for l in (REPO / 'data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt').read_text().splitlines()
        if l.strip() and not l.strip().startswith('#')
    ], dtype=str)
    C = np.loadtxt(REPO / 'data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt')
    rows = [
        l.split() for l in (REPO / 'data/des_dovekie/DES-Dovekie_HD.csv').read_text().splitlines()
        if l.startswith(('VARNAMES:', 'SN:'))
    ]
    names = rows.pop(0)
    z, zhel, mu = np.array([[float(r[names.index(k)]) for k in ('zHD', 'zHEL', 'MU')] for r in rows]).T
    with np.load(REPO / 'data/des_dovekie/STAT+SYS.npz') as f:
        n_sn = int(f['nsn'][0])
        precision = np.zeros((n_sn, n_sn))
        precision[np.triu_indices(n_sn)] = f['cov']
    precision = precision + np.triu(precision, 1).T
    weights = precision.sum(axis=0)

    b = read_class_table(next(folder.glob('*background.dat')))
    th = read_class_table(next(folder.glob('*thermodynamics.dat')))
    zb = b['z'][::-1]
    at = lambda key: PchipInterpolator(zb, b[key][::-1], extrapolate=False)
    zd = float(PchipInterpolator(th['kappa_b'], th['z'])(1.0)) if min(np.diff(th['kappa_b'])) > 0 else float(np.interp(1.0, th['kappa_b'], th['z']))
    rd = float(at('comov.snd.hrz.')(zd))
    dm = at('comov. dist.')
    hz = at('H [1/Mpc]')
    pred = []
    for zi, _, label in obs:
        zi = float(zi)
        dm_rs = float(dm(zi)) / rd
        dh_rs = 1.0 / (float(hz(zi)) * rd)
        pred.append({'DM_over_rs': dm_rs, 'DH_over_rs': dh_rs, 'DV_over_rs': (zi * dm_rs * dm_rs * dh_rs) ** (1.0 / 3.0)}[label])
    e = np.array(pred) - obs[:, 1].astype(float)
    delta = 5.0 * np.log10((1.0 + zhel) * dm(z)) + 25.0 - mu
    offset = float(delta @ weights / weights.sum())
    d = delta - offset
    return dict(DESI=float(e @ np.linalg.solve(C, e)), SN=float(d @ precision @ d), rd_Mpc=rd, H0=float(hz(0.0) * 299792.458), n_bao=len(obs), n_sn=n_sn)


def _growth_s8(folder: Path, wb, wc):
    bg = read_class_table(next(folder.glob('*background.dat')))
    h = float(bg['H [1/Mpc]'][-1] * 299792.458 / 100.0)
    rnu = float(bg['(.)rho_ncdm[0]'][-1]) if '(.)rho_ncdm[0]' in bg else 0.0
    pnu = float(bg['(.)p_ncdm[0]'][-1]) if '(.)p_ncdm[0]' in bg else 0.0
    omega_m = (wb + wc + (rnu - 3.0 * pnu) * ((299792.458 / 100.0) ** 2)) / (h * h)
    for path in folder.glob('*_pk.dat'):
        with path.open() as f:
            zi = float(re.search(r'z=([.\dEe+-]+)', f.readline())[1])
        if abs(zi) < 1e-6:
            k, pk = np.loadtxt(path, unpack=True)
            W = 3.0 * spherical_jn(1, 8.0 * k) / (8.0 * k)
            sigma8 = float(np.sqrt(integrate.simpson((k ** 3) * pk * (W ** 2) / (2.0 * np.pi ** 2), x=np.log(k))))
            return dict(sigma8=sigma8, S8=sigma8 * math.sqrt(omega_m / 0.3), Omega_m=omega_m)
    raise RuntimeError('Missing z=0 matter power spectrum (*_pk.dat)')


def load_likelihood_backends(paths):
    if str(paths['unwise']) not in sys.path:
        sys.path.insert(0, str(paths['unwise']))
    try:
        import healpy
    except ImportError as exc:
        raise SystemExit('Missing Python package healpy. Install with: pip install healpy') from exc
    if paths['healpix'] is not None:
        healpy.pixwin = partial(healpy.pixwin, datapath=str(paths['healpix']))
    try:
        from cobaya.likelihoods.planck_2018_lowl.EE import EE
        from cobaya.likelihoods.planck_2018_lowl.TT import TT
        from cobaya.likelihoods.planck_NPIPE_highl_CamSpec.TTTEEE import TTTEEE
        from unWISExLens_lklh import unWISExLensTheory
        from unWISExLens_lklh.ThreeXTwoACTPlanck import ThreeXTwoACTPlanck
        from unWISExLens_lklh.auxiliary.pk_interpolator import PowerSpectrumInterpolator
        from unWISExLens_lklh.lensing_lklh_correction import LensingLklhCorrection
        from unWISExLens_lklh.unWISExLensLklh import unWISExLensLklh
    except ImportError as exc:
        raise SystemExit(
            f'Missing likelihood Python dependency ({exc}). Install cobaya and clone unWISExLens_lklh '
            '(see native_class/BUILD_CLASS.md Section 4).'
        ) from exc

    primary = TTTEEE({'path': str(paths['camspec'])})
    low_tt = TT({}, packages_path=str(paths['cobaya']))
    low_ee = EE({}, packages_path=str(paths['cobaya']))
    like = ThreeXTwoACTPlanck({'want_lensing_lklh_correction': True})
    _fastbin(like)
    th_u = unWISExLensTheory(dict(use_linear_theory=False, use_cleft=True))
    th_u.initialize_with_provider(SimpleNamespace(model=SimpleNamespace(components=[])))
    req = like.get_requirements()
    th_u.must_provide(**req)
    corr = LensingLklhCorrection({})
    corr.must_provide(lensing_lklh_correction=req['lensing_lklh_correction'])
    cfg_u = ThreeXTwoACTPlanck.get_defaults()
    refs_u = {k: v['ref']['loc'] for k, v in cfg_u['params'].items()}
    obs_u = np.concatenate([v for pair in zip(like._data_gg, like._data_kg) for v in pair] + list(like._data_kk))
    pred_fn = _build_unwise_predictor(unWISExLensLklh)
    return dict(
        primary=primary, low_tt=low_tt, low_ee=low_ee, like=like, th_u=th_u, corr=corr,
        cfg_u=cfg_u, refs_u=refs_u, obs_u=obs_u, pred_fn=pred_fn,
        PowerSpectrumInterpolator=PowerSpectrumInterpolator,
    )


FAST_CLASS_PRECISION = dict(
    background_Nloga=8000, tol_background_integration=1e-8, tol_thermo_integration=1e-6,
    k_step_super=0.01, k_step_sub=0.05, perturbations_integration_stepsize=0.25,
    perturbations_sampling_stepsize=0.05, tol_perturbations_integration=5e-6,
    l_logstep=1.05, l_linstep=12, q_linstep=0.35, k_per_decade_for_pk=30,
)


def evaluate_endpoint(label, spec, manifest, backends, exe_sf, exe_gr, work_dir: Path,
                      run_marginal=False, threads=4, precision='locked'):
    t0 = time.time()
    phys = spec['physical']
    run_dir = work_dir / label
    full = run_dir / 'full'
    full.mkdir(parents=True, exist_ok=True)

    cfg = dict(manifest['locked_class_precision'])
    if precision == 'fast':
        cfg.update(FAST_CLASS_PRECISION)
    cfg.update(NEUTRINO_CFG)
    cfg.update(
        omega_b=phys['wb'],
        omega_cdm=phys['wc'],
        A_s=float(1e-10 * math.exp(phys['logA'])),
        n_s=phys['ns'],
        tau_reio=phys['tau'],
        root=str(full / 'out_'),
    )
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    bg_consistency = None

    if spec['model'] == 'LCDM':
        cfg['h'] = phys['h']
        exe = exe_gr
    elif spec['model'] == 'w0waCDM':
        cfg['h'] = phys['h']
        cfg['Omega_Lambda'] = 0
        cfg['fluid_equation_of_state'] = 'CLP'
        cfg['w0_fld'] = phys['w0']
        cfg['wa_fld'] = phys['wa']
        cfg['cs2_fld'] = 1.0
        cfg['use_ppf'] = 'yes'
        exe = exe_gr
    elif spec['model'] == 'V50_K6_HMF_ConservedFlux':
        from v5_history import build_v5_table
        hist = run_dir / 'history'
        meta = build_v5_table(
            hist, phys, locked_precision=(precision == 'locked'),
            cw_wff=spec.get('c_omega', 6.0 * math.sqrt(2.0)),
            alpha_D=spec.get('alpha_D', 0.5),
            c_E=spec.get('c_E', 0.25),
        )
        cfg['h'] = meta['h']
        cfg['Omega_Lambda'] = 0
        exe = exe_sf
        env['RT_BIND_BIAS'] = '-1.0'
        env['RT_BIND_CPERP'] = str(spec.get('c_perp', 0.0))
        env['RT_BIND_TABLE'] = str(hist / 'table.bin')
        bg_py = np.load(hist / 'background.npz')
    elif spec['model'] == 'V40_K6_ConservedFlux':
        from v4_history import build_v4_native
        hist = run_dir / 'history'
        meta = build_v4_native(
            hist, phys, locked_precision=(precision == 'locked'),
            c_omega=spec.get('c_omega', 6.0 * math.sqrt(2.0)),
            alpha_D=spec.get('alpha_D', 0.5),
            c_E=spec.get('c_E', 0.25),
            causal_pert=spec.get('causal_pert', True),
        )
        cfg['h'] = meta['h']
        cfg['Omega_Lambda'] = 0
        exe = exe_sf
        env['RT_BIND_BIAS'] = '-1.0'
        env['RT_BIND_TABLE'] = str(hist / 'table.bin')
        bg_py = np.load(hist / 'background.npz')
    else:
        hist = run_dir / 'history'
        meta = build_native(
            hist, spec['model'], phys, causal_pert=True, locked_precision=(precision == 'locked'),
            alpha_D=spec['alpha_D'], c_E=spec['c_E'],
        )
        cfg['h'] = meta['h']
        cfg['Omega_Lambda'] = 0
        exe = exe_sf
        env['RT_BIND_BIAS'] = '-1.0'
        env['RT_BIND_TABLE'] = str(hist / 'table.bin')
        bg_py = np.load(hist / 'background.npz')

    ini = full / 'run.ini'
    ini.write_text('\n'.join(f'{k} = {v}' for k, v in cfg.items()) + '\n')
    subprocess.run([str(exe), str(ini)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)

    if spec['model'] not in ('LCDM', 'w0waCDM'):
        bg_cl = read_class_table(next(full.glob('*background.dat')))
        z_cl = bg_cl['z'][::-1]
        H_cl_100 = bg_cl['H [1/Mpc]'][::-1] * 299792.458 / 100.0
        sp_H_py = CubicSpline(bg_py['N'], bg_py['H'])
        z_chk = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0])
        H_py_v = sp_H_py(-np.log1p(z_chk))
        H_cl_v = np.interp(z_chk, z_cl, H_cl_100)
        bg_consistency = dict(
            H0_python=float(H_py_v[0] * 100.0),
            H0_class=float(H_cl_v[0] * 100.0),
            max_rel_H_diff_z0_to_100=float(np.max(np.abs(H_cl_v - H_py_v) / H_py_v)),
        )

    primary = backends['primary']
    low_tt = backends['low_tt']
    low_ee = backends['low_ee']
    like = backends['like']
    th_u = backends['th_u']
    corr = backends['corr']
    cfg_u = backends['cfg_u']
    refs_u = backends['refs_u']
    obs_u = backends['obs_u']
    pred_fn = backends['pred_fn']
    PowerSpectrumInterpolator = backends['PowerSpectrumInterpolator']

    dt = dl_from_folder(full, 'TT', lensed=True)
    dx = dl_from_folder(full, 'TE', lensed=True)
    de = dl_from_folder(full, 'EE', lensed=True)
    cmb = _profile_cmb(primary, low_tt, low_ee, dt, dx, de)

    raw_cl = read_class_table(next(full.glob('*_cl.dat')))
    len_cl = read_class_table(next(full.glob('*_cl_lensed.dat')))
    ell = np.arange(2, 3001)
    fac = 2.0 * np.pi / (ell * (ell + 1.0))
    cl_map = {
        k: np.r_[0.0, 0.0, len_cl[k.upper()][: len(ell)] * (2.7255e6 ** 2) * fac]
        for k in ('tt', 'te', 'ee', 'bb')
    }
    cl_map.update(ell=np.arange(3001), pp=np.r_[0.0, 0.0, raw_cl['phiphi'][: len(ell)] * fac])

    bg = read_class_table(next(full.glob('*background.dat')))
    th = read_class_table(next(full.glob('*thermodynamics.dat')))
    zb = bg['z'][::-1]
    Hb = bg['H [1/Mpc]'][::-1]
    h_val = float(Hb[0] * 299792.458 / 100.0)
    chi = bg['comov. dist.'][::-1]
    order = np.r_[True, np.diff(chi) > 0]
    wm = phys['wb'] + phys['wc']
    cosmo_ns = SimpleNamespace(
        curv=0.0,
        comoving_radial_distance=PchipInterpolator(zb, chi),
        redshift_at_comoving_radial_distance=PchipInterpolator(chi[order], zb[order]),
        h_of_z=PchipInterpolator(zb, Hb),
        conformal_time=lambda unused: float(bg['conf. time [Mpc]'][-1]),
        tau_maxvis=float(th['conf. time [Mpc]'][np.argmax(th['g [Mpc^-1]'])]),
        Params=SimpleNamespace(
            H0=h_val * 100.0, ombh2=phys['wb'], omch2=phys['wc'],
            omnuh2=float(bg['(.)rho_ncdm[0]'][-1] * ((299792.458 / 100.0) ** 2)) if '(.)rho_ncdm[0]' in bg else 0.0,
        ),
    )
    rows = []
    A_s = float(1e-10 * math.exp(phys['logA']))
    for path in full.glob('*_tk.dat'):
        with path.open() as f:
            zi = float(re.search(r'z=([.\dEe+-]+)', f.readline())[1])
        t = read_class_table(path)
        k = t['k (h/Mpc)'] * h_val
        cb = (t['d_b'] * phys['wb'] + t['d_cdm'] * phys['wc']) / wm
        weyl = (k ** 2) * (t['phi'] + t['psi']) / 2.0
        base = 2.0 * (np.pi ** 2) / (k ** 3) * A_s * ((k / 0.05) ** (phys['ns'] - 1.0))

        def _pk(end):
            fp = Path(str(path).replace('_tk.dat', end))
            if not fp.exists() and '_cb' in end:
                fp = Path(str(fp).replace('_cb', ''))
            a, b = np.loadtxt(fp, unpack=True)
            np.testing.assert_allclose(a * h_val, k, rtol=1e-8)
            return b / (h_val ** 3)

        cb_lin = _pk('_pk_cb.dat')
        cb_boost = _pk('_pk_cb_nl.dat') / cb_lin
        w_boost = _pk('_pk_nl.dat') / _pk('_pk.dat')
        rows.append((zi, base * (cb ** 2) * cb_boost, base * weyl * cb * np.sqrt(cb_boost * w_boost), base * (weyl ** 2) * w_boost))
    rows.sort(key=lambda r: r[0])
    pk_dict = {}
    for idx_c, key in enumerate([('delta_nonu', 'delta_nonu'), ('Weyl', 'delta_nonu'), ('Weyl', 'Weyl')], 1):
        vals = np.array([r[idx_c] for r in rows])
        sgn = np.sign(vals[-1, -1])
        pk_dict[key] = PowerSpectrumInterpolator([r[0] for r in rows], k, np.log(vals * sgn), logP=True, logsign=sgn)

    provider = SimpleNamespace(
        model=SimpleNamespace(components=[]),
        theory=th_u,
        get_Pk_interpolator=lambda var_pair, **kw: pk_dict[var_pair],
        get_CAMBdata=lambda: cosmo_ns,
        get_Cl=lambda **kw: cl_map,
        get_cls=lambda **kw: th_u.get_cls(**kw),
        get_lensing_lklh_correction=corr.get_lensing_lklh_correction,
    )
    th_u.provider = like.provider = corr.provider = provider
    cs = {}
    corr.calculate(cs)
    corr._current_state = cs
    st = {}
    th_u.calculate(st)
    th_u._current_state = st
    like.include_lensing_auto_spectrum = True
    center_vec = pred_fn(like, **refs_u)
    n_gal = sum(sum(np.count_nonzero(v) for v in pair) for pair in like._ell_conds)
    tail = center_vec[n_gal:]
    like.include_lensing_auto_spectrum = False
    tpath = full / 'templates.npz'
    _build_template(tpath, lambda l, **kw: np.r_[pred_fn(l, **kw), tail], like, st, list(th_u._samples), refs_u, cfg_u['params'])
    unwise_prof = _profile_unwise(tpath, obs_u, like._inv_cov, cfg_u)
    unwise_marg = _smc_marginal_unwise(tpath, obs_u, like._inv_cov, cfg_u) if run_marginal else None

    geom = _score_bao_sn(full)
    growth = _growth_s8(full, phys['wb'], phys['wc'])
    counts = dict(
        CamSpec_PR4=len(primary.data_vector),
        lowTT=low_tt.lmax - low_tt.lmin + 1,
        lowEE=low_ee._lmax - low_ee._lmin + 1,
        ThreeXTwoACTPlanck=len(obs_u),
        DESI=geom['n_bao'],
        SN=geom['n_sn'],
    )
    expected_counts = {k: v for k, v in manifest['authoritative_six_block_counts'].items() if k in counts}
    assert counts == expected_counts, f'Data count mismatch: {counts} vs {expected_counts}'

    blocks_profile = dict(
        CamSpec_PR4=cmb['blocks']['CamSpec_PR4'],
        lowTT=cmb['blocks']['lowTT'],
        lowEE=cmb['blocks']['lowEE'],
        ThreeXTwoACTPlanck=unwise_prof['q'],
        DESI=geom['DESI'],
        SN=geom['SN'],
    )
    Q6 = float(sum(blocks_profile.values()))
    out = dict(
        label=label, k_params=spec['k_params'], precision=precision, counts=counts, N_total=sum(counts.values()),
        Q6=Q6, blocks_profile=blocks_profile,
        H0=geom['H0'], rd_Mpc=geom['rd_Mpc'], S8=growth['S8'], sigma8=growth['sigma8'],
        background_consistency=bg_consistency,
        cmb_prior_Q=cmb['prior_Q'], cmb_nuisance=cmb['nuisance'],
        lensing_nuisance=unwise_prof['params'],
        elapsed_s=round(time.time() - t0, 1),
    )
    if unwise_marg is not None:
        bm = dict(blocks_profile, ThreeXTwoACTPlanck=unwise_marg['score'])
        out['blocks_marginal'] = bm
        out['Q6_marginal'] = float(sum(bm.values()))
        out['marginal_se'] = unwise_marg['se']
        out['marginal_replicas'] = unwise_marg['replicas']
    return out


def main():
    ap = argparse.ArgumentParser(description='Standalone six-block locked endpoint evaluator (Cosmic Levity v5.0).')
    ap.add_argument('--endpoint-only', action='store_true', default=False, help='Evaluate only the locked Table 3/9 endpoints (default behavior; kept for CLI compatibility).')
    ap.add_argument('--v4-legacy', action='store_true', help='Evaluate legacy v4.0 k=6 endpoint instead of canonical v5.0 k=6.')
    ap.add_argument('--v3-legacy', action='store_true', help='Evaluate legacy v3.1 k=5 endpoint instead of canonical v5.0 k=6.')
    ap.add_argument('--c-perp', type=float, default=0.0, help='Optional covariant transverse-vector damping c_perp (e.g., 0.50 for global Bianchi I stabilization).')
    ap.add_argument('--include-w0wa', action='store_true', help='Also evaluate the 8-parameter flat w0waCDM benchmark.')
    ap.add_argument('--marginal', action='store_true', help='Also run 4-replica SMC lensing nuisance marginalization.')
    ap.add_argument('--precision', choices=['locked', 'fast'], default='locked', help='CLASS precision level (default: locked).')
    ap.add_argument('--threads', type=int, default=4, help='OpenMP threads for CLASS (default: 4; thread-safe in v4.0).')
    ap.add_argument('--cobaya-path', default=None)
    ap.add_argument('--camspec-path', default=None)
    ap.add_argument('--unwise-dir', default=None)
    ap.add_argument('--healpix-data', default=None)
    ap.add_argument('--out', default=None, help='Optional output JSON path.')
    args = ap.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text())
    pe = HERE / 'pert_engine'
    exe_sf, exe_gr = pe / 'qb_class_scalefree', pe / 'gr_class'
    if not exe_sf.is_file() or not exe_gr.is_file():
        raise SystemExit(
            'Missing compiled qb_class_scalefree / gr_class. '
            'Run: MOCHI_CLASS_DIR=... python native_class/k5_scalefree/build_scalefree_pert_engine.py'
        )
    paths = resolve_external_paths(args)
    rel_tag = 'v3.1' if args.v3_legacy else ('v4.0' if args.v4_legacy else 'v5.0')
    ep_map = manifest['table7_locked_endpoints'] if args.v3_legacy else (manifest['v40_locked_endpoints'] if args.v4_legacy else manifest['v50_locked_endpoints'])
    cl_key = 'Cosmic_Levity_k5' if args.v3_legacy else 'Cosmic_Levity_k6'
    cl_spec = dict(ep_map[cl_key])
    if rel_tag == 'v5.0':
        cl_spec['c_perp'] = float(args.c_perp)
    print(f'=== Cosmic Levity {rel_tag}: Standalone Six-Block Endpoint Evaluation (N = 11,875, precision={args.precision}, c_perp={args.c_perp}) ===', flush=True)
    backends = load_likelihood_backends(paths)

    with tempfile.TemporaryDirectory(prefix='levity_v50_ep_') as td:
        td_p = Path(td)
        res_cl = evaluate_endpoint(
            cl_key, cl_spec,
            manifest, backends, exe_sf, exe_gr, td_p, run_marginal=args.marginal, threads=args.threads, precision=args.precision,
        )
        res_lc = evaluate_endpoint(
            'Flat_LCDM_k6', ep_map['Flat_LCDM_k6'],
            manifest, backends, exe_sf, exe_gr, td_p, run_marginal=args.marginal, threads=args.threads, precision=args.precision,
        )
        res_wa = None
        if args.include_w0wa and 'Flat_w0waCDM_k8' in ep_map:
            res_wa = evaluate_endpoint(
                'Flat_w0waCDM_k8', ep_map['Flat_w0waCDM_k8'],
                manifest, backends, exe_sf, exe_gr, td_p, run_marginal=args.marginal, threads=args.threads, precision=args.precision,
            )

    dQ6 = res_cl['Q6'] - res_lc['Q6']
    lnN = math.log(res_cl['N_total'])
    dk = res_cl['k_params'] - res_lc['k_params']
    dBIC6 = dQ6 + dk * lnN
    print('\n--- Six-Block Profile Comparison (Unified 3 x 0.02 eV Neutrinos, N_eff = 3.044) ---')
    for bk in ('CamSpec_PR4', 'lowTT', 'lowEE', 'ThreeXTwoACTPlanck', 'DESI', 'SN'):
        v_c = res_cl['blocks_profile'][bk]
        v_l = res_lc['blocks_profile'][bk]
        print(f'  {bk:20s}: CL={v_c:10.3f} | LCDM={v_l:10.3f} | dQ={v_c - v_l:+7.3f}')
    print(f'  {"TOTAL Q6":20s}: CL={res_cl["Q6"]:10.3f} | LCDM={res_lc["Q6"]:10.3f} | dQ6={dQ6:+7.3f} | raw dBIC6={dBIC6:+7.3f}')
    if res_wa is not None:
        dQ_wa = res_wa['Q6'] - res_lc['Q6']
        print(f'  {"w0waCDM (k=8)":20s}: Q6={res_wa["Q6"]:10.3f} | dQ6={dQ_wa:+7.3f} | raw dBIC6={dQ_wa + 2 * lnN:+7.3f}')
    bc = res_cl['background_consistency']
    print(f'  Background consistency (Python vs CLASS, z=0..100): H0_py={bc["H0_python"]:.5f}, H0_class={bc["H0_class"]:.5f}, max rel diff={bc["max_rel_H_diff_z0_to_100"]:.2e}')
    if args.marginal:
        dQm = res_cl['Q6_marginal'] - res_lc['Q6_marginal']
        print(f'  {"MARGINALIZED Q6":20s}: CL={res_cl["Q6_marginal"]:10.3f} (SE {res_cl["marginal_se"]:.3f}) | LCDM={res_lc["Q6_marginal"]:10.3f} (SE {res_lc["marginal_se"]:.3f}) | dQ6_marg={dQm:+7.3f} | dBIC_marg={dQm + dk * lnN:+7.3f}')

    summary = dict(
        release=rel_tag,
        neutrino_prescription=manifest['neutrino_prescription'],
        N_total=res_cl['N_total'],
        ln_N=lnN,
        Flat_LCDM_k6=res_lc,
        dQ6=dQ6,
        raw_dBIC6=dBIC6,
    )
    summary[cl_key] = res_cl
    if res_wa is not None:
        summary['Flat_w0waCDM_k8'] = res_wa
    if args.marginal:
        summary['dQ6_marginal'] = res_cl['Q6_marginal'] - res_lc['Q6_marginal']
        summary['raw_dBIC6_marginal'] = summary['dQ6_marginal'] + dk * lnN
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2) + '\n')
        print(f'Wrote endpoint evaluation receipt -> {args.out}')


if __name__ == '__main__':
    main()
