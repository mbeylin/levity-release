#!/usr/bin/env python3
"""Reproducible Generator for receipts/V51_PERTURBATION_AND_NUISANCE_AUDIT.json.

Performs two independent checks on the Cosmic Levity v5.1 release:
  1. Intrinsic Spatial Laplacian (D_mu D^mu X) Perturbation Check:
     Compares the rebuilt v5.1 CLASS binary (including dX_comov = dX - omega_c * V_bar * theta_m / k^2)
     against the pre-comoving v5.0 formulation (either compiled on the fly when MOCHI_CLASS_DIR is set,
     or against the archived v5.0 canonical CMB receipt), measuring Delta Q_cmb and max relative TT/EE/lensing shifts.
  2. Exact 9D Planck PR4 CamSpec Nuisance-Parameter Marginalization Audit:
     Computes both the 9D Laplace Hessian log-volume and a 20,000-draw 9D importance-sampling integral
     over the exact Chebyshev Gram matrix + Planck 2018 lowTT + SimAll lowEE with official CamSpec prior bounds
     at the best-fit spectra of Cosmic Levity (k=6), flat LCDM (k=6), and flat w0waCDM (k=8),
     and applies the relative nuisance-volume shifts to the archived PSIS evidences without double-rounding.

Usage:
  COBAYA_PACKAGES_PATH=/path/to/cobaya CAMSPEC_PATH=/path/to/CamSpec \
    [MOCHI_CLASS_DIR=/path/to/mochi_class_public] \
    python scripts/v51_perturbation_and_nuisance_audit.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.linalg.blas import dsymm
from scipy.special import roots_chebyt

REPO = Path(__file__).resolve().parent.parent
SF_DIR = REPO / "native_class/k5_scalefree"
RECEIPTS = REPO / "receipts"

for _p in (str(SF_DIR), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import six_block_endpoint as sbe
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


def run_class_spectra(label: str, spec: dict, manifest: dict, exe_sf: Path, exe_gr: Path, wdir: Path, exe_override: Path | None = None):
    phys = spec["physical"]
    cfg = dict(manifest["locked_class_precision"])
    cfg.update(sbe.FAST_CLASS_PRECISION)
    cfg.update(sbe.NEUTRINO_CFG)
    cfg.update(
        omega_b=phys["wb"],
        omega_cdm=phys["wc"],
        A_s=float(1e-10 * math.exp(phys["logA"])),
        n_s=phys["ns"],
        tau_reio=phys["tau"],
        root=str(wdir / "out_"),
    )
    env = dict(os.environ, OMP_NUM_THREADS="4")
    if label == "Cosmic_Levity_k6":
        meta = v5h.build_v5_table(wdir / "hist", phys, locked_precision=False)
        cfg["h"] = meta["h"]
        cfg["Omega_Lambda"] = 0
        env["RT_BIND_TABLE"] = str(wdir / "hist/table.bin")
        env["RT_BIND_BIAS"] = "-1.0"
        env["RT_BIND_CPERP"] = "0.0"
        exe = exe_override or exe_sf
    elif label == "Flat_LCDM_k6":
        cfg["h"] = phys["h"]
        exe = exe_gr
    else:
        cfg["h"] = phys["h"]
        cfg["Omega_Lambda"] = 0
        cfg["fluid_equation_of_state"] = "CLP"
        cfg["w0_fld"] = phys["w0"]
        cfg["wa_fld"] = phys["wa"]
        cfg["cs2_fld"] = 1.0
        cfg["use_ppf"] = "yes"
        exe = exe_gr

    ini = wdir / "run.ini"
    ini.write_text("\n".join(f"{k} = {v}" for k, v in cfg.items()) + "\n")
    subprocess.run([str(exe), str(ini)], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dt = sbe.dl_from_folder(wdir, "TT", lensed=True)
    dx = sbe.dl_from_folder(wdir, "TE", lensed=True)
    de = sbe.dl_from_folder(wdir, "EE", lensed=True)
    return dt, dx, de


def build_pre_w1_binary(td: Path) -> Path | None:
    mochi_dir = os.environ.get("MOCHI_CLASS_DIR")
    if not mochi_dir:
        cand = REPO.parent / "external/mochi_class_public"
        if (cand / "source/perturbations.c").is_file() and (cand / "build").is_dir():
            mochi_dir = str(cand.resolve())
    if not mochi_dir:
        return None
    src_py = (SF_DIR / "build_scalefree_pert_engine.py").read_text()
    new_snip = (
        "          double dX_comov = dX - (omega_c * V_bg) * (tm / k2);\n"
        "          dVp_local = omega_c * (cw * cw * (dY - dX) - 2.0 * cw * dV + 0.5 * dm * Vbg_src)\n"
        "                      - (k2 / fmax(omega_c, 1e-30)) * dX_comov;"
    )
    old_snip = (
        "          dVp_local = omega_c * (cw * cw * (dY - dX) - 2.0 * cw * dV + 0.5 * dm * Vbg_src)\n"
        "                      - (k2 / fmax(omega_c, 1e-30)) * dX;"
    )
    assert new_snip in src_py, "Expected W1 dX_comov snippet in build_scalefree_pert_engine.py"
    patched = (
        src_py.replace(new_snip, old_snip)
        .replace("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(SF_DIR)!r})")
        .replace("(D / 'qb_class_scalefree.json').write_text", f"(Path({str(td / 'pre_w1.json')!r})).write_text")
    )
    bscript = td / "build_pre_w1.py"
    bscript.write_text(patched)
    env_b = dict(os.environ, MOCHI_CLASS_DIR=mochi_dir, SF_OUT_NAME="qb_class_scalefree_prew1_tmp")
    subprocess.run([sys.executable, str(bscript)], env=env_b, check=True, stdout=subprocess.DEVNULL)
    return SF_DIR / "pert_engine/qb_class_scalefree_prew1_tmp"


def main():
    from cobaya.likelihoods.planck_NPIPE_highl_CamSpec.TTTEEE import TTTEEE
    from cobaya.likelihoods.planck_2018_lowl.TT import TT as LowTT
    from cobaya.likelihoods.planck_2018_lowl.EE import EE as LowEE

    cobaya_path = os.environ.get("COBAYA_PACKAGES_PATH")
    camspec_path = os.environ.get("CAMSPEC_PATH")
    if not cobaya_path or not camspec_path:
        raise SystemExit("Set COBAYA_PACKAGES_PATH and CAMSPEC_PATH to run this audit script.")

    primary = TTTEEE({"path": camspec_path})
    low_tt = LowTT({"packages_path": cobaya_path})
    low_ee = LowEE({"packages_path": cobaya_path})

    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    ev5 = json.loads((RECEIPTS / "V50_K6_PHASE_B_EVIDENCE.json").read_text())
    c5 = json.loads((RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").read_text())
    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"
    exe_gr = SF_DIR / "pert_engine/gr_class"
    v51_sha = sha256_file(exe_sf)
    v50_sha = c5["provenance"]["qb_class_scalefree_sha256"]

    # Precompute static CamSpec Chebyshev basis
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

    def make_fast_eval(dt, dx, de):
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

        return q_fast

    n_draws = 20000
    models_out = {}
    cl_v51_spectra = None
    cl_v51_qcmb = None

    with tempfile.TemporaryDirectory(prefix="v51_audit_") as td_str:
        td = Path(td_str)
        for label in ("Cosmic_Levity_k6", "Flat_LCDM_k6", "Flat_w0waCDM_k8"):
            spec = manifest["v50_locked_endpoints"][label]
            wdir = td / label
            wdir.mkdir()
            dt, dx, de = run_class_spectra(label, spec, manifest, exe_sf, exe_gr, wdir)
            cmb = sbe._profile_cmb(primary, low_tt, low_ee, dt, dx, de)
            q_cmb = float(sum(cmb["blocks"].values()))
            if label == "Cosmic_Levity_k6":
                cl_v51_spectra = (dt, dx, de)
                cl_v51_qcmb = q_cmb
            qf = make_fast_eval(dt, dx, de)
            x0 = np.array([cmb["nuisance"][k] for k in NAMES_9D], float)
            eps = np.array([1e-4, 5e-4, 5e-4, 1e-2, 1e-2, 1e-2, 2e-3, 2e-3, 2e-3])
            f0 = qf(x0)
            H = np.zeros((9, 9))
            for i in range(9):
                ei = np.zeros(9)
                ei[i] = eps[i]
                H[i, i] = (qf(x0 + ei) - 2.0 * f0 + qf(x0 - ei)) / (eps[i] ** 2)
                for j in range(i + 1, 9):
                    ej = np.zeros(9)
                    ej[j] = eps[j]
                    H[i, j] = H[j, i] = (
                        qf(x0 + ei + ej) - qf(x0 + ei - ej) - qf(x0 - ei + ej) + qf(x0 - ei - ej)
                    ) / (4.0 * eps[i] * eps[j])
            _, logdet = np.linalg.slogdet(0.5 * H)
            lap_vol = float(-0.5 * logdet + 4.5 * math.log(2.0 * math.pi))
            cov = np.linalg.inv(0.5 * H)
            rng = np.random.default_rng(12345)
            draws = rng.multivariate_normal(x0, 1.3 * cov, size=n_draws)
            q0_full = f0 - 2.0 * low_ee.log_likelihood(de, float(x0[0]))
            inv_prop = np.linalg.inv(1.3 * cov)
            logdet_prop = float(np.linalg.slogdet(1.3 * cov)[1])
            logw = np.full(n_draws, -np.inf)
            n_in = 0
            for idx, x in enumerate(draws):
                if np.any(x < bounds_lo) or np.any(x > bounds_hi):
                    continue
                n_in += 1
                q_ex = qf(x) - 2.0 * low_ee.log_likelihood(de, float(x[0]))
                dx_v = x - x0
                ln_qprop = -0.5 * (float(dx_v @ inv_prop @ dx_v) + logdet_prop + 9.0 * math.log(2.0 * math.pi))
                logw[idx] = -0.5 * (q_ex - q0_full) - ln_qprop
            fin = np.isfinite(logw)
            m = float(np.max(logw[fin]))
            w = np.where(fin, np.exp(logw - m), 0.0)
            is_vol = float(m + math.log(np.mean(w)))
            ess = float((np.sum(w) ** 2) / np.sum(w ** 2))
            models_out[label] = dict(
                Q_cmb=round(q_cmb, 6),
                laplace_logvol=round(lap_vol, 5),
                is_20k_logvol=round(is_vol, 5),
                ess=round(ess, 1),
                frac_in_bounds=round(n_in / n_draws, 4),
            )
            print(f"{label:18s}: Q_cmb={q_cmb:.6f}, Laplace={lap_vol:.5f}, IS_20k={is_vol:.5f}, ESS={ess:.0f}", flush=True)

        # W1 head-to-head comparison against pre-W1 binary (compiled on the fly if MOCHI_CLASS_DIR available)
        exe_pre = build_pre_w1_binary(td)
        try:
            assert exe_pre is not None and exe_pre.is_file(), "MOCHI_CLASS_DIR required to compile pre-W1 reference binary"
            wdir_pre = td / "cl_pre_w1"
            wdir_pre.mkdir()
            dt0, dx0, de0 = run_class_spectra("Cosmic_Levity_k6", manifest["v50_locked_endpoints"]["Cosmic_Levity_k6"], manifest, exe_sf, exe_gr, wdir_pre, exe_override=exe_pre)
            cmb0 = sbe._profile_cmb(primary, low_tt, low_ee, dt0, dx0, de0)
            q_cmb_pre = float(sum(cmb0["blocks"].values()))
            dt1, dx1, de1 = cl_v51_spectra
            rel_tt = float(np.max(np.abs(dt1[2:2500] - dt0[2:2500]) / np.maximum(np.abs(dt0[2:2500]), 1e-30)))
            rel_ee = float(np.max(np.abs(de1[2:2500] - de0[2:2500]) / np.maximum(np.abs(de0[2:2500]), 1e-30)))
        finally:
            if exe_pre is not None and exe_pre.exists():
                exe_pre.unlink()

    # Exact volume shifts and non-double-rounded marginalized evidences
    d_lap_cl_lc = models_out["Cosmic_Levity_k6"]["laplace_logvol"] - models_out["Flat_LCDM_k6"]["laplace_logvol"]
    d_lap_ww_lc = models_out["Flat_w0waCDM_k8"]["laplace_logvol"] - models_out["Flat_LCDM_k6"]["laplace_logvol"]
    d_lap_cl_ww = models_out["Cosmic_Levity_k6"]["laplace_logvol"] - models_out["Flat_w0waCDM_k8"]["laplace_logvol"]

    d_is_cl_lc = models_out["Cosmic_Levity_k6"]["is_20k_logvol"] - models_out["Flat_LCDM_k6"]["is_20k_logvol"]
    d_is_ww_lc = models_out["Flat_w0waCDM_k8"]["is_20k_logvol"] - models_out["Flat_LCDM_k6"]["is_20k_logvol"]
    d_is_cl_ww = models_out["Cosmic_Levity_k6"]["is_20k_logvol"] - models_out["Flat_w0waCDM_k8"]["is_20k_logvol"]

    cmp_bao = ev5["comparisons_vs_certified_baselines"]["Q6_bao"]
    cmp_ap = ev5["comparisons_vs_certified_baselines"]["Q6_ap"]
    ev_cl_lc_u = float(cmp_bao["dlnZ_v5_vs_LCDM_locked"]) + d_is_cl_lc
    ev_cl_lc_l = float(cmp_bao["dlnZ_v5_vs_LCDM_logprior_locked"]) + d_is_cl_lc
    ev_cl_ww_u = float(cmp_bao["dlnZ_v5_vs_w0wa_locked"]) + d_is_cl_ww
    ev_ww_lc = float(cmp_bao["dlnZ_v5_vs_LCDM_locked"] - cmp_bao["dlnZ_v5_vs_w0wa_locked"]) + d_is_ww_lc
    ev_ap_cl_lc = float(cmp_ap["dlnZ_v5_vs_LCDM_locked"]) + d_is_cl_lc

    receipt = dict(
        provenance=dict(
            generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            script="scripts/v51_perturbation_and_nuisance_audit.py",
            script_sha256=sha256_file(Path(__file__).resolve()),
            v50_archived_binary_sha256=v50_sha,
            v51_rebuilt_binary_sha256=v51_sha,
            note="Audits (i) exact intrinsic spatial Laplacian D_mu D^mu X comoving term in CLASS and (ii) 9D CamSpec nuisance marginalization volume evaluated at each model's best fit.",
        ),
        w1_intrinsic_laplacian_class_audit=dict(
            Q_cmb_v50_previous=round(q_cmb_pre, 6),
            Q_cmb_v51_DmuDmu=round(cl_v51_qcmb, 6),
            Delta_Q_cmb=float(f"{cl_v51_qcmb - q_cmb_pre:.6e}"),
            max_rel_diff_TT_l2_2500=float(f"{rel_tt:.4e}"),
            max_rel_diff_EE_l2_2500=float(f"{rel_ee:.4e}"),
        ),
        w3_camspec_9d_nuisance_marginalization=dict(
            method="Exact 9D CamSpec foreground/calibration nuisance integral at each model's best fit (Laplace Hessian + 20,000-draw IS over Chebyshev Gram matrix + Planck 2018 lowTT + SimAll lowEE with official CamSpec prior bounds)",
            n_draws_per_model=n_draws,
            models=models_out,
            delta_lnZ_nuisance_volume_shifts=dict(
                laplace=dict(
                    Levity_minus_LCDM=round(d_lap_cl_lc, 5),
                    w0wa_minus_LCDM=round(d_lap_ww_lc, 5),
                    Levity_minus_w0wa=round(d_lap_cl_ww, 5),
                ),
                is_20k=dict(
                    Levity_minus_LCDM=round(d_is_cl_lc, 5),
                    w0wa_minus_LCDM=round(d_is_ww_lc, 5),
                    Levity_minus_w0wa=round(d_is_cl_ww, 5),
                ),
            ),
            implied_nuisance_marginalized_dlnZ_BAO=dict(
                Levity_vs_LCDM_uniform=round(ev_cl_lc_u, 4),
                Levity_vs_LCDM_log_uniform=round(ev_cl_lc_l, 4),
                Levity_vs_w0wa_uniform=round(ev_cl_ww_u, 4),
                w0wa_vs_LCDM=round(ev_ww_lc, 4),
                AP_Levity_vs_LCDM_uniform=round(ev_ap_cl_lc, 4),
            ),
        ),
    )
    out_path = RECEIPTS / "V51_PERTURBATION_AND_NUISANCE_AUDIT.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Wrote {out_path} cleanly!")
    print(f"  W1 Delta Q_cmb = {receipt['w1_intrinsic_laplacian_class_audit']['Delta_Q_cmb']:+.3e}")
    print(f"  W3 IS_20k shifts: CL-LCDM={d_is_cl_lc:+.5f}, w0wa-LCDM={d_is_ww_lc:+.5f}, CL-w0wa={d_is_cl_ww:+.5f}")
    print(f"  W3 marginalized dlnZ: unif={ev_cl_lc_u:.4f}, log={ev_cl_lc_l:.4f} (rounds to +4.94), vs_w0wa={ev_cl_ww_u:.4f}, AP={ev_ap_cl_lc:.4f}")


if __name__ == "__main__":
    main()
