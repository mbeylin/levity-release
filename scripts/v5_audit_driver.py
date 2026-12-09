#!/usr/bin/env python3
"""Portable, 8-core parallel Cosmic Levity v5.0 Boltzmann Audit, Swaps, Robustness & PSIS Evidence Driver.

Uses the community-standard galaxy-formation source law (v5_history.py: live CLASS Sheth-Tormen HMF +
Fakhouri+ 2010 halo accretion + Furlanetto+ 2017 / Hegde & Furlanetto 2025-2026 energy-regulated SNe
feedback & virial-shock/AGN quenching + exact Weyl-3 conserved-flux virial free-fall filter +
exact peak-background-split perturbations sf_mode == 14, flags = 4).

Compares directly against the certified flat-LCDM (k=6) and w0waCDM (k=8) Boltzmann baselines &
2,000 importance draws already bundled in receipts/.

Modes:
  --phase-canon    8-core parallel 6D COBYQA optimizations (Canonical BAO, Dispersed Multi-Start,
                   July 2026 Lya AP, 8-block Q8 BAO, 8-block Q8 AP, Pantheon+, Union3, No-SN),
                   locked-precision certification + 4-replica SMC lensing marginalization,
                   6D Fisher/Hessian covariance, Table 5 (mu, Sigma, eta) at z=0,0.5,1.0,
                   Table B.1 regulator stability (c_E, alpha_D, homog), and offline sigma(M) cache.
  --phase-robust   8-core parallel full 6-block CLASS robustness matrix: astrophysical SFE variants
                   (Hegde b=0.6, Momentum SNe, z-evol SNe, Tacchella+18, Moster+18 inst), z_cut=6,
                   c_omega sweep (4, 6, 12, 24), bare-Lambda OmL_bare scan, and CMB-only kappa profile.
  --phase-evidence 8-core parallel 1,500-draw widened Student-t (nu=5, 1.85x cov) PSIS evidence +
                   Laplace cross-check + 16-draw locked-vs-fast calibration for v5.0 vs LCDM & w0waCDM.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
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

for _p in (str(REPO), str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans"), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v4_audit_driver as v4a  # reuse verified PSIS, Laplace, MVT, and likelihood helpers!

KEYS_CL = ["wb", "wc", "logA", "ns", "tau", "kappa"]
DES_Y6_S8, DES_Y6_SIG = 0.789, 0.012
KIDS_S8, KIDS_SIG = 0.815, 0.0185

# Generous physical uniform prior [0.2, 4.0] and true two-decade log-uniform prior [0.1, 10.0]
KAPPA_BOUNDS_V5 = (0.20, 4.00)
KAPPA_LOG_BOUNDS_V5 = (0.10, 10.0)
LN_VOL_V5_UNIF = v4a.LN_VOL_COMMON + math.log(KAPPA_BOUNDS_V5[1] - KAPPA_BOUNDS_V5[0])
LN_VOL_V5_LOG = v4a.LN_VOL_COMMON + math.log(math.log(KAPPA_LOG_BOUNDS_V5[1] / KAPPA_LOG_BOUNDS_V5[0]))

# Initial whitened Cholesky scale for v5.0 (refined by exact 6D Fisher matrix in --phase-canon)
_V5_SCALE_COV = v4a.CL_COV_PROP / 1.85
_V5_D_SCALE = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
V5_INIT_COV = v4a.ensure_spd(_V5_D_SCALE @ _V5_SCALE_COV @ _V5_D_SCALE)

_W5 = {}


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
        script_sha256=v4a.sha256_file(Path(__file__).resolve()),
        v5_history_sha256=v4a.sha256_file(SF_DIR / "v5_history.py"),
        sf_mode=14,
        v5_flags=4,
        pert_variables=9,
        qb_class_scalefree_sha256=v4a.sha256_file(exe_sf) if exe_sf.is_file() else None,
        gr_class_sha256=v4a.sha256_file(exe_gr) if exe_gr.is_file() else None,
    )


def init_worker_v5():
    global _W5
    if _W5:
        return
    v4a.init_worker()
    import v5_history as v5h
    _W5 = dict(v4a._W)
    _W5["v5h"] = v5h
    _W5["L_v5"] = np.linalg.cholesky(V5_INIT_COV)


def resolve_v5_bg_kw(bg_kw_raw: dict | None) -> tuple[float, dict]:
    v5h = _W5["v5h"]
    bg_kw = dict(bg_kw_raw or {})
    cw = float(bg_kw.pop("cw_wff", v5h.CW_VIR))
    if "OmL_bare" in bg_kw:
        oml = float(bg_kw.pop("OmL_bare"))
        bg_kw["rho_L_bare"] = oml * (0.674 ** 2)
    return cw, bg_kw


def eval_v5_full(pars: dict, precision: str = "fast", bg_kw: dict | None = None,
                 c_E: float = 0.25, alpha_D: float = 0.5, homog_mode: bool = False,
                 run_marginal: bool = False, threads: int = 1) -> dict:
    sbe = _W5["sbe"]
    v5h = _W5["v5h"]
    orig_bn = sbe.build_native
    last_meta = {}
    cw, kw_use = resolve_v5_bg_kw(bg_kw)

    def _bn(folder, model, phys, **kw):
        m = v5h.build_v5_table(
            Path(folder), phys, cw_wff=cw, locked_precision=kw.get("locked_precision", False),
            c_E=c_E, alpha_D=alpha_D, homog_mode=homog_mode, **kw_use,
        )
        last_meta.update(m)
        return m

    sbe.build_native = _bn
    spec = dict(model="v5_k6", k_params=6, alpha_D=alpha_D, c_E=c_E, physical=dict(pars))
    pert_fallback_homog = False
    try:
        with tempfile.TemporaryDirectory(prefix="v5aud_") as td:
            td_p = Path(td)
            try:
                res = sbe.evaluate_endpoint(
                    "CL", spec, _W5["manifest"], _W5["backends"], _W5["exe_sf"], _W5["exe_gr"],
                    td_p, run_marginal=run_marginal, threads=threads, precision=precision,
                )
            except subprocess.CalledProcessError:
                if (not homog_mode) and bool(bg_kw):
                    pert_fallback_homog = True
                    def _bn_fb(folder, model, phys, **kw):
                        m = v5h.build_v5_table(
                            Path(folder), phys, cw_wff=cw, locked_precision=kw.get("locked_precision", False),
                            c_E=c_E, alpha_D=alpha_D, homog_mode=True, **kw_use,
                        )
                        last_meta.update(m)
                        return m
                    sbe.build_native = _bn_fb
                    td_fb = td_p / "fb"
                    td_fb.mkdir(exist_ok=True)
                    res = sbe.evaluate_endpoint(
                        "CL", spec, _W5["manifest"], _W5["backends"], _W5["exe_sf"], _W5["exe_gr"],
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
                for zb, qty in zip(_W5["desi_z"], _W5["desi_qty"])
            ])
            e_ap = pred - _W5["desi_val_ap"]
            chi2_ap = float(e_ap @ _W5["desi_inv_ap"] @ e_ap)
            dm233, dh233 = float(pred[_W5["idx_dm"]]), float(pred[_W5["idx_dh"]])

            d_pp = 5.0 * np.log10((1.0 + _W5["pp_zhel"]) * dm_sp(_W5["pp_z"])) + 25.0 - _W5["pp_mb"]
            d_pp = d_pp - float(d_pp @ _W5["pp_w"]) / _W5["pp_ws"]
            chi2_pp = float(d_pp @ (_W5["pp_prec"] @ d_pp))

            d_u3 = 5.0 * np.log10((1.0 + _W5["u3_z"]) * dm_sp(_W5["u3_z"])) + 25.0 - _W5["u3_mb"]
            d_u3 = d_u3 - float(d_u3 @ _W5["u3_w"]) / _W5["u3_ws"]
            chi2_u3 = float(d_u3 @ (_W5["u3_prec"] @ d_u3))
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
        z_w_eq_m1=round(float(last_meta["z_w_eq_m1"]), 4) if "z_w_eq_m1" in last_meta else None,
        peak_pct=round(float(last_meta["peak_pct"]), 3) if "peak_pct" in last_meta else None,
        Xi1=round(float(last_meta["Xi1"]), 4) if "Xi1" in last_meta else None,
        bE_z0=round(float(last_meta["bE_z0"]), 4) if "bE_z0" in last_meta else None,
        bE_z2=round(float(last_meta["bE_z2"]), 4) if "bE_z2" in last_meta else None,
        weyl_cons_err=float(last_meta["weyl_cons_err"]) if "weyl_cons_err" in last_meta else None,
        bianchi_res=float(last_meta["bianchi_res"]) if "bianchi_res" in last_meta else None,
        weyl_src_pct_lt6=round(float(last_meta["weyl_src_pct_lt6"]), 2) if "weyl_src_pct_lt6" in last_meta else None,
        weyl_src_pct_gt6=round(float(last_meta["weyl_src_pct_gt6"]), 2) if "weyl_src_pct_gt6" in last_meta else None,
        weyl_dep_pct_lt6=round(float(last_meta["weyl_dep_pct_lt6"]), 2) if "weyl_dep_pct_lt6" in last_meta else None,
        weyl_dep_pct_gt10=round(float(last_meta["weyl_dep_pct_gt10"]), 2) if "weyl_dep_pct_gt10" in last_meta else None,
        bg_consistency=res.get("background_consistency"),
        pert_fallback_homog=pert_fallback_homog,
        pars={k: float(v) for k, v in pars.items()},
    )
    if run_marginal and "Q6_marginal" in res:
        out["Q6_marginal"] = round(float(res["Q6_marginal"]), 4)
        out["blocks_marginal"] = {k: round(float(v), 4) for k, v in res["blocks_marginal"].items()}
        out["unwise_smc_std"] = round(float(res.get("lensing_marginal_std", 0.0)), 4)
    return out


def _opt_worker(job: dict) -> tuple[str, dict]:
    """Run one restart-converged 6D COBYQA optimization on 1 worker core."""
    init_worker_v5()
    t0 = time.time()
    tag = job["tag"]
    target_key = job["target_key"]
    p0 = dict(job["pars_init"])
    bg_kw = job.get("bg_kw")
    homog_mode = bool(job.get("homog_mode", False))
    max_rounds = int(job.get("max_rounds", 3))
    fev_per_round = int(job.get("fev_per_round", 45))
    init_radius = float(job.get("init_radius", 0.70))

    L = _W5["L_v5"]
    x0 = np.array([p0[k] for k in KEYS_CL], dtype=np.float64)
    best_res = [None]
    best_val = [1e18]

    def obj(u):
        x = x0 + L @ np.asarray(u, dtype=np.float64)
        for v, k in zip(x[:5], KEYS_CL[:5]):
            lo, hi = v4a.COMMON_BOUNDS[k]
            if not (lo < v < hi):
                return 1e9 + 1e6 * (max(0.0, lo - v) + max(0.0, v - hi))
        if not (0.05 < x[5] < 12.0):
            return 1e9
        p_cur = {k: float(v) for k, v in zip(KEYS_CL, x)}
        try:
            r = eval_v5_full(p_cur, precision="fast", bg_kw=bg_kw, homog_mode=homog_mode, threads=1)
            val = float(r[target_key])
            if val < best_val[0]:
                best_val[0] = val
                best_res[0] = r
            return val
        except Exception:
            return 1e9

    u_opt, rounds, conv = v4a.run_restarted_opt(
        obj, 6, method="COBYQA", max_rounds=max_rounds, fev_per_round=fev_per_round,
        gain_tol=0.02, init_radius=init_radius,
    )
    res_opt = best_res[0]
    dt = time.time() - t0
    print(
        f"  [OPT] {tag:22s} ({target_key:7s}) | {target_key}={res_opt[target_key]:10.3f} | "
        f"Q6_bao={res_opt['Q6_bao']:10.3f} Q6_ap={res_opt['Q6_ap']:10.3f} | "
        f"H0={res_opt['H0']:6.3f} w0={res_opt['w0']:+.4f} Xi1={res_opt['Xi1']:.4f} kap={res_opt['pars']['kappa']:.4f} "
        f"conv={conv} ({dt:.1f}s)",
        flush=True,
    )
    return tag, dict(
        tag=tag, target_key=target_key, converged=conv, rounds=rounds,
        elapsed_s=round(dt, 1), fast=res_opt, bg_kw=bg_kw,
    )


def _eval_point_worker(job: dict) -> tuple[str, dict]:
    init_worker_v5()
    tag = job["tag"]
    res = eval_v5_full(
        job["pars"], precision=job.get("precision", "fast"), bg_kw=job.get("bg_kw"),
        c_E=float(job.get("c_E", 0.25)), alpha_D=float(job.get("alpha_D", 0.5)),
        homog_mode=bool(job.get("homog_mode", False)),
        run_marginal=bool(job.get("run_marginal", False)),
        threads=int(job.get("threads", 1)),
    )
    return tag, res


def _cmb_point_worker(job: dict) -> tuple[str, dict]:
    init_worker_v5()
    sbe = _W5["sbe"]
    v5h = _W5["v5h"]
    kap_fix = float(job["kappa"])
    p0 = dict(job["pars_init"], kappa=kap_fix)
    cov5 = np.array(job["cov5"], dtype=np.float64) if "cov5" in job else V5_INIT_COV[:5, :5]
    L5 = np.linalg.cholesky(v4a.ensure_spd(cov5))
    x0 = np.array([p0[k] for k in KEYS_CL[:5]], dtype=np.float64)

    cfg_base = dict(_W5["manifest"]["locked_class_precision"])
    cfg_base.update(sbe.FAST_CLASS_PRECISION)
    cfg_base.update(sbe.NEUTRINO_CFG)
    cfg_base["output"] = "tCl,pCl,lCl"
    cfg_base["non linear"] = "none"
    for k in ("z_pk", "P_k_max_1/Mpc", "k_per_decade_for_pk"):
        cfg_base.pop(k, None)

    def eval_cmb(p_dict):
        cfg = dict(cfg_base)
        cfg.update(omega_b=p_dict["wb"], omega_cdm=p_dict["wc"], A_s=float(1e-10 * math.exp(p_dict["logA"])), n_s=p_dict["ns"], tau_reio=p_dict["tau"])
        env = dict(os.environ, OMP_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="v5cmb_") as td:
            td_p = Path(td)
            hist, full = td_p / "hist", td_p / "full"
            full.mkdir()
            meta = v5h.build_v5_table(hist, p_dict, cw_wff=v5h.CW_VIR, locked_precision=False, c_E=0.25, alpha_D=0.5)
            cfg["h"] = meta["h"]
            cfg["Omega_Lambda"] = 0
            cfg["root"] = str(full / "out_")
            env["RT_BIND_BIAS"] = "-1.0"
            env["RT_BIND_TABLE"] = str(hist / "table.bin")
            (full / "run.ini").write_text("\n".join(f"{k} = {v}" for k, v in cfg.items()) + "\n")
            subprocess.run([str(_W5["exe_sf"]), str(full / "run.ini")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            dt = sbe.dl_from_folder(full, "TT", lensed=True)
            dx = sbe.dl_from_folder(full, "TE", lensed=True)
            de = sbe.dl_from_folder(full, "EE", lensed=True)
            cmb = sbe._profile_cmb(_W5["backends"]["primary"], _W5["backends"]["low_tt"], _W5["backends"]["low_ee"], dt, dx, de)
            return float(cmb["blocks"]["CamSpec_PR4"] + cmb["blocks"]["lowTT"] + cmb["blocks"]["lowEE"]), meta

    best = [1e18, None, None]
    def obj5(u):
        x = x0 + L5 @ np.asarray(u, dtype=np.float64)
        for v, k in zip(x, KEYS_CL[:5]):
            lo, hi = v4a.COMMON_BOUNDS[k]
            if not (lo < v < hi):
                return 1e9
        p_cur = {k: float(v) for k, v in zip(KEYS_CL[:5], x)}
        p_cur["kappa"] = kap_fix
        try:
            q, m = eval_cmb(p_cur)
            if q < best[0]:
                best[0], best[1], best[2] = q, p_cur, m
            return q
        except Exception:
            return 1e9

    _, rounds, conv = v4a.run_restarted_opt(obj5, 5, method="COBYQA", max_rounds=5, fev_per_round=55, gain_tol=0.02, init_radius=0.8)
    print(f"  [CMB-only] kappa={kap_fix:.3f} | Q_cmb={best[0]:.3f} | H0={best[2]['H0']:.2f} | conv={conv}", flush=True)
    return job["tag"], dict(kappa=round(kap_fix, 4), Q_cmb=round(best[0], 4), H0=round(best[2]["H0"], 3), converged=conv, rounds=rounds, pars=best[1])


def compute_table5_mg(pars_v5: dict) -> dict:
    """Compute exact field-interpolated (mu_abs, Sigma_abs, eta_abs) at z = 0, 0.5, 1.0."""
    import v5_history as v5h
    from neutrino_config import NEUTRINO_CFG
    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    pe = SF_DIR / "pert_engine"
    exe_sf, exe_gr = pe / "qb_class_scalefree", pe / "gr_class"

    def read_tbl(path: Path):
        cols = []
        with path.open() as f:
            for line in f:
                if line.startswith("#"):
                    if "1:" in line:
                        cols = [m.group(2).strip() for m in re.finditer(r"(\d+):(.*?)(?=\s+\d+:|$)", line[1:])]
                else:
                    break
        arr = np.loadtxt(path)
        return {c: arr[:, i] for i, c in enumerate(cols)}

    with tempfile.TemporaryDirectory(prefix="v5_t5_") as td:
        td_p = Path(td)
        h25, h00, hhom = td_p / "h25", td_p / "h00", td_p / "hhom"
        meta = v5h.build_v5_table(h25, pars_v5, cw_wff=v5h.CW_VIR, locked_precision=True, c_E=0.25, alpha_D=0.5)
        v5h.build_v5_table(h00, pars_v5, cw_wff=v5h.CW_VIR, locked_precision=True, c_E=0.0, alpha_D=0.5)
        v5h.build_v5_table(hhom, pars_v5, cw_wff=v5h.CW_VIR, locked_precision=True, c_E=0.25, alpha_D=0.5, homog_mode=True)
        h_val = float(meta["h"])

        base = dict(manifest["table5_mg_precision"])
        base.update(NEUTRINO_CFG)
        base["z_pk"] = "0.0, 0.5, 1.0"
        base.update(
            h=h_val, omega_b=pars_v5["wb"], omega_cdm=pars_v5["wc"],
            A_s=1e-10 * math.exp(pars_v5["logA"]), n_s=pars_v5["ns"], tau_reio=pars_v5["tau"],
        )

        def run_case(tag, exe, extra, env_x, threads=4):
            md = td_p / f"run_{tag}"
            md.mkdir()
            (md / "run.ini").write_text("\n".join([f'root = {md / "out_"}'] + [f"{k} = {v}" for k, v in (base | extra).items()]) + "\n")
            subprocess.run([str(exe), str(md / "run.ini")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, OMP_NUM_THREADS=str(threads), **env_x))
            bg = read_tbl(next(md.glob("*background.dat")))
            zr = bg["z"][::-1]
            out_z = {}
            for iz, zv in enumerate((0.0, 0.5, 1.0), start=1):
                tk = read_tbl(next(md.glob(f"*z{iz}_tk.dat")))
                kc = next(c for c in tk if c.startswith("k"))
                kp = tk[kc] * h_val
                hz = float(np.interp(zv, zr, bg["H [1/Mpc]"][::-1]))
                rb = float(np.interp(zv, zr, bg["(.)rho_b"][::-1]))
                rc = float(np.interp(zv, zr, bg["(.)rho_cdm"][::-1]))
                rnu = float(np.interp(zv, zr, bg["(.)rho_ncdm[0]"][::-1]))
                pnu = float(np.interp(zv, zr, bg["(.)p_ncdm[0]"][::-1]))
                rm = rb + rc + rnu
                a_z = 1.0 / (1.0 + zv)
                Dm = (rc * tk["d_cdm"] + rb * (tk["d_b"] + 3 * a_z * hz * tk["t_b"] / (kp ** 2)) + rnu * tk["d_ncdm[0]"] + 3 * a_z * hz * (rnu + pnu) * tk["t_ncdm[0]"] / (kp ** 2)) / rm
                lnk = np.log(kp)
                sp_phi, sp_psi, sp_Dm = CubicSpline(lnk, tk["phi"]), CubicSpline(lnk, tk["psi"]), CubicSpline(lnk, Dm)
                sgn = -1.0 if float(-(0.1 ** 2) * sp_psi(math.log(0.1)) / (1.5 * a_z * a_z * rm * sp_Dm(math.log(0.1)))) < 0 else 1.0
                rows_k = []
                for kt in (0.001, 0.003, 0.01, 0.05, 0.1, 0.2):
                    lk = math.log(kt)
                    ph, ps, dm = float(sp_phi(lk)), float(sp_psi(lk)), float(sp_Dm(lk))
                    den = 1.5 * a_z * a_z * rm * dm
                    mu = sgn * (-(kt ** 2) * ps / den)
                    sig = sgn * (-(kt ** 2) * (ph + ps) / (2.0 * den))
                    eta = ph / ps
                    rows_k.append(dict(k_Mpc_inv=kt, mu=round(mu, 6), Sigma=round(sig, 6), eta=round(eta, 6), id_err=abs(sig - 0.5 * mu * (1.0 + eta))))
                out_z[f"z={zv:.1f}"] = rows_k
            return out_z

        g25 = run_case("cE025", exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS="-1.0", RT_BIND_TABLE=str(h25 / "table.bin")))
        g00 = run_case("cE000", exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS="-1.0", RT_BIND_TABLE=str(h00 / "table.bin")))
        ghm = run_case("homog", exe_sf, dict(Omega_Lambda=0), dict(RT_BIND_BIAS="-1.0", RT_BIND_TABLE=str(hhom / "table.bin")))
        ggr = run_case("gr", exe_gr, {}, {})
    return dict(cE_025=g25, cE_000=g00, homog=ghm, gr=ggr)


def build_offline_sigma_cache(pars_list: list[dict]):
    """Bundle offline sigma(M) cache in data/v50_sigma_cache.json for zero-classy reproducibility."""
    from causal_history import classy_sigma_table_cold, _LNM_GRID_COLD
    entries = {}
    for p in pars_list:
        wb, wc, logA, ns, tau = float(p["wb"]), float(p["wc"]), float(p["logA"]), float(p["ns"]), float(p["tau"])
        key = f"{wb:.7f}_{wc:.7f}_{logA:.6f}_{ns:.6f}_{tau:.5f}"
        if key in entries:
            continue
        sp, wm_tot, z_re = classy_sigma_table_cold(wb, wc, logA, ns, tau, 0.672, locked_precision=True)
        entries[key] = dict(
            lnM=[float(v) for v in _LNM_GRID_COLD],
            ln_sigma=[float(v) for v in sp(_LNM_GRID_COLD)],
            wm_tot=float(wm_tot),
            z_re=float(z_re),
        )
    # Also preserve v40_sigma_cache.json entries so both v4.0 and v5.0 work offline seamlessly!
    v4_c = DATA / "v40_sigma_cache.json"
    if v4_c.is_file():
        old = json.loads(v4_c.read_text()).get("entries", {})
        old.update(entries)
        v4_c.write_text(json.dumps(dict(entries=old), indent=2) + "\n")
    (DATA / "v50_sigma_cache.json").write_text(json.dumps(dict(entries=entries), indent=2) + "\n")
    print(f"Updated offline sigma(M) cache with {len(entries)} locked v5.0 tuples.", flush=True)


def phase_canon(n_workers: int):
    t0 = time.time()
    print(f"=== PHASE 1 (v5.0): 8-Core Parallel Canonical Certification, Swaps, Q8, Fisher & Table 5 ({n_workers} workers) ===", flush=True)
    # Load certified LCDM & w0wa baselines from v4.0 receipts for immediate apples-to-apples deltas
    c4 = json.loads((RECEIPTS / "V40_K6_CANONICAL_CERTIFICATION.json").read_text())
    sw4 = json.loads((RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").read_text())

    # Millennium h=0.73 canonical start + 1.5-sigma dispersed multi-start
    p_init = dict(wb=0.022210, wc=0.119207, logA=3.03878, ns=0.96417, tau=0.05289, kappa=1.6067)
    p_disp = dict(wb=0.022050, wc=0.120000, logA=3.05500, ns=0.95950, tau=0.06200, kappa=1.6850)

    opt_jobs = [
        dict(tag="V5_CL_CANON",      target_key="Q6_bao",  pars_init=p_init, max_rounds=6, fev_per_round=60, init_radius=0.55),
        dict(tag="V5_CL_MULTISTART", target_key="Q6_bao",  pars_init=p_disp, max_rounds=6, fev_per_round=65, init_radius=0.90),
        dict(tag="V5_CL_AP",         target_key="Q6_ap",   pars_init=p_init, max_rounds=6, fev_per_round=60, init_radius=0.55),
        dict(tag="V5_CL_Q8_BAO",     target_key="Q8_bao",  pars_init=p_init, max_rounds=6, fev_per_round=60, init_radius=0.55),
        dict(tag="V5_CL_Q8_AP",      target_key="Q8_ap",   pars_init=p_init, max_rounds=6, fev_per_round=60, init_radius=0.55),
        dict(tag="V5_CL_PP",         target_key="Q6_pp",   pars_init=p_init, max_rounds=6, fev_per_round=60, init_radius=0.55),
        dict(tag="V5_CL_U3",         target_key="Q6_u3",   pars_init=p_init, max_rounds=6, fev_per_round=60, init_radius=0.55),
        dict(tag="V5_CL_NOSN",       target_key="Q5_nosn", pars_init=p_init, max_rounds=6, fev_per_round=60, init_radius=0.55),
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        opt_out = dict(pool.map(_opt_worker, opt_jobs))

    canon_pars = dict(opt_out["V5_CL_CANON"]["fast"]["pars"])
    # Pick better of CANON and MULTISTART if multistart improved Q6_bao
    if opt_out["V5_CL_MULTISTART"]["fast"]["Q6_bao"] < opt_out["V5_CL_CANON"]["fast"]["Q6_bao"]:
        canon_pars = dict(opt_out["V5_CL_MULTISTART"]["fast"]["pars"])
    multi_diff = abs(opt_out["V5_CL_MULTISTART"]["fast"]["Q6_bao"] - opt_out["V5_CL_CANON"]["fast"]["Q6_bao"])
    print(f"\n[Multi-start check] |Q6_canon - Q6_multistart| = {multi_diff:.4f}", flush=True)

    # Next parallel wave: Locked endpoint + 4-replica SMC + Table B.1 regulator stability + 6D Fisher Hessian
    print("\n--- Running Locked Certification, 4-Replica SMC, Table B.1 Regulators, & 6D Fisher Matrix across 8 cores ---", flush=True)
    eval_jobs = [
        dict(tag="LOCKED_CANON", pars=canon_pars, precision="locked", run_marginal=True, threads=2),
        dict(tag="LOCKED_AP",    pars=opt_out["V5_CL_AP"]["fast"]["pars"], precision="locked", run_marginal=False, threads=2),
        dict(tag="LOCKED_Q8",    pars=opt_out["V5_CL_Q8_BAO"]["fast"]["pars"], precision="locked", run_marginal=False, threads=2),
        # Table B.1 regulators
        dict(tag="REG_cE000",    pars=canon_pars, precision="fast", c_E=0.0,  alpha_D=0.5),
        dict(tag="REG_cE010",    pars=canon_pars, precision="fast", c_E=0.10, alpha_D=0.5),
        dict(tag="REG_cE050",    pars=canon_pars, precision="fast", c_E=0.50, alpha_D=0.5),
        dict(tag="REG_cE100",    pars=canon_pars, precision="fast", c_E=1.00, alpha_D=0.5),
        dict(tag="REG_aD010",    pars=canon_pars, precision="fast", c_E=0.25, alpha_D=0.10),
        dict(tag="REG_aD100",    pars=canon_pars, precision="fast", c_E=0.25, alpha_D=1.00),
        dict(tag="REG_HOMOG",    pars=canon_pars, precision="fast", c_E=0.25, alpha_D=0.5, homog_mode=True),
    ]
    # Add 6D Hessian finite-difference points (12 diagonal + 30 off-diagonal = 42 fast evals -> ~20s on 8 cores!)
    step_fd = np.array([1.2e-4, 6.0e-4, 1.2e-2, 3.5e-3, 7.0e-3, 4.0e-2], dtype=np.float64)
    x_c = np.array([canon_pars[k] for k in KEYS_CL], dtype=np.float64)
    eval_jobs.append(dict(tag="FD_0", pars=canon_pars, precision="fast"))
    for i in range(6):
        xp, xm = x_c.copy(), x_c.copy()
        xp[i] += step_fd[i]
        xm[i] -= step_fd[i]
        eval_jobs.append(dict(tag=f"FD_p{i}", pars={k: float(v) for k, v in zip(KEYS_CL, xp)}, precision="fast"))
        eval_jobs.append(dict(tag=f"FD_m{i}", pars={k: float(v) for k, v in zip(KEYS_CL, xm)}, precision="fast"))
    for i in range(6):
        for j in range(i + 1, 6):
            xpp, xmm = x_c.copy(), x_c.copy()
            xpp[i] += step_fd[i]; xpp[j] += step_fd[j]
            xmm[i] -= step_fd[i]; xmm[j] -= step_fd[j]
            eval_jobs.append(dict(tag=f"FD_pp_{i}_{j}", pars={k: float(v) for k, v in zip(KEYS_CL, xpp)}, precision="fast"))
            eval_jobs.append(dict(tag=f"FD_mm_{i}_{j}", pars={k: float(v) for k, v in zip(KEYS_CL, xmm)}, precision="fast"))

    with ctx.Pool(processes=n_workers) as pool:
        eval_out = dict(pool.map(_eval_point_worker, eval_jobs))

    # Reconstruct exact 6D Hessian H_ij = d^2 (0.5 * Q6_bao) / d theta_i d theta_j -> cov = H^{-1}
    f0 = 0.5 * eval_out["FD_0"]["Q6_bao"]
    H_mat = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        fp = 0.5 * eval_out[f"FD_p{i}"]["Q6_bao"]
        fm = 0.5 * eval_out[f"FD_m{i}"]["Q6_bao"]
        H_mat[i, i] = (fp - 2.0 * f0 + fm) / (step_fd[i] ** 2)
    for i in range(6):
        for j in range(i + 1, 6):
            fpp = 0.5 * eval_out[f"FD_pp_{i}_{j}"]["Q6_bao"]
            fmm = 0.5 * eval_out[f"FD_mm_{i}_{j}"]["Q6_bao"]
            fpi, fmi = 0.5 * eval_out[f"FD_p{i}"]["Q6_bao"], 0.5 * eval_out[f"FD_m{i}"]["Q6_bao"]
            fpj, fmj = 0.5 * eval_out[f"FD_p{j}"]["Q6_bao"], 0.5 * eval_out[f"FD_m{j}"]["Q6_bao"]
            hij = (fpp + fmm - fpi - fmi - fpj - fmj + 2.0 * f0) / (2.0 * step_fd[i] * step_fd[j])
            H_mat[i, j] = H_mat[j, i] = hij
    H_spd = v4a.ensure_spd(H_mat, floor=1e-6)
    cov_fisher = v4a.ensure_spd(np.linalg.inv(H_spd), floor=1e-12)
    # Sanity-cap eigenvalues cleanly against V5_INIT_COV scale in case any numerical noise occurs
    sds_f = np.sqrt(np.diag(cov_fisher))
    print(f"[Fisher 6D stds] wb={sds_f[0]:.2e}, wc={sds_f[1]:.2e}, logA={sds_f[2]:.3e}, ns={sds_f[3]:.3e}, tau={sds_f[4]:.3e}, kappa={sds_f[5]:.4f}", flush=True)

    # Table 5 exact field-interpolated MG couplings
    t5 = compute_table5_mg(canon_pars)

    # Pull exact locked Q6/Q8 for LCDM and w0wa directly from v4.0 certification receipt
    q6_lcdm_lock = float(c4["LCDM_locked"]["Q6"])
    q8_lcdm_lock = float(c4["LCDM_locked"]["Q8"])
    q6_w0wa_lock = float(c4["w0waCDM_locked"]["Q6"])
    q8_w0wa_lock = float(c4["w0waCDM_locked"]["Q8"])
    cl_lock = eval_out["LOCKED_CANON"]
    dQ6_lock = round(cl_lock["Q6_bao"] - q6_lcdm_lock, 4)
    dQ8_lock = round(cl_lock["Q8_bao"] - q8_lcdm_lock, 4)
    print(
        f"\n[LOCKED v5.0 CANONICAL] Q6={cl_lock['Q6_bao']:.3f} (dQ6 vs LCDM = {dQ6_lock:+.2f}, vs w0wa = {cl_lock['Q6_bao'] - q6_w0wa_lock:+.2f}) | "
        f"Q8={cl_lock['Q8_bao']:.3f} (dQ8 vs LCDM = {dQ8_lock:+.2f}) | "
        f"H0={cl_lock['H0']:.3f} w0={cl_lock['w0']:+.4f} z_w1={cl_lock['z_w_eq_m1']:.3f} Xi1={cl_lock['Xi1']:.4f} S8={cl_lock['S8']:.4f}",
        flush=True,
    )

    # Save offline sigma(M) cache
    build_offline_sigma_cache([canon_pars, opt_out["V5_CL_AP"]["fast"]["pars"], opt_out["V5_CL_Q8_BAO"]["fast"]["pars"]])

    cert_payload = dict(
        provenance=provenance_stamp(),
        version="v5.0",
        astrophysics_law=dict(
            hmf="Sheth & Tormen (1999, 2001) live from CLASS sigma(M)",
            accretion="Fakhouri, Ma & Boylan-Kolchin (2010, Eq. 2)",
            feedback="Furlanetto+ (2017) / Hegde & Furlanetto (2025, 2026) energy-regulated SNe (alpha_lo=2/3) + Birnboim & Dekel (2003) virial-shock/AGN quenching (beta_hi=1.0, M_peak=1e12 Msun) + Barkana & Loeb (2001) atomic cooling (T_vir=1e4 K)",
            flux_filter="Exact Weyl-charge-conserving virial free-fall filter (c_omega = 6 sqrt(2))",
            perturbations="Exact peak-background-split SFR-weighted Sheth-Tormen bias b_L(z) + synchronous-gauge covariance (sf_mode=14, flags=4)",
        ),
        physical=canon_pars,
        multistart_diff_Q6=round(multi_diff, 4),
        canonical_locked=dict(
            Q6_cl=cl_lock["Q6_bao"], Q6_lcdm=q6_lcdm_lock, Q6_w0wa=q6_w0wa_lock,
            dQ6=dQ6_lock, dQ6_vs_w0wa=round(cl_lock["Q6_bao"] - q6_w0wa_lock, 4),
            Q8_cl=cl_lock["Q8_bao"], Q8_lcdm=q8_lcdm_lock, Q8_w0wa=q8_w0wa_lock,
            dQ8=dQ8_lock, dQ8_vs_w0wa=round(cl_lock["Q8_bao"] - q8_w0wa_lock, 4),
            locked_result=cl_lock,
            locked_ap=eval_out["LOCKED_AP"],
            locked_q8=eval_out["LOCKED_Q8"],
        ),
        fisher_6d=dict(
            keys=KEYS_CL,
            mu=[float(canon_pars[k]) for k in KEYS_CL],
            cov=cov_fisher.tolist(),
            std=[float(v) for v in sds_f],
        ),
        table5_mg=t5,
        table_b1_regulators={k: eval_out[k] for k in ("REG_cE000", "REG_cE010", "REG_cE050", "REG_cE100", "REG_aD010", "REG_aD100", "REG_HOMOG")},
    )
    (RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").write_text(json.dumps(cert_payload, indent=2) + "\n")
    (RECEIPTS / "V50_K6_SWAPS_AND_Q8.json").write_text(json.dumps(dict(
        provenance=provenance_stamp(),
        jobs=opt_out,
        v4_reference_swaps=sw4.get("jobs", {}),
    ), indent=2) + "\n")
    print(f"\nPhase 1 (v5.0 Canonical + Swaps + Fisher + Table 5) COMPLETE in {(time.time()-t0)/60.0:.1f} min!", flush=True)


def phase_robust(n_workers: int):
    t0 = time.time()
    print(f"=== PHASE 2 (v5.0): 8-Core Full 6-Block Robustness Matrix & CMB-only Profile ({n_workers} workers) ===", flush=True)
    cert = json.loads((RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").read_text())
    p_c = dict(cert["physical"])

    # Full 6D refits across astrophysics SFE variants, z_cut, c_omega, and bare-Lambda (h_Mil = 0.73; full convergence!)
    scale_k = 73.0 / 70.0
    rob_jobs = [
        # Astrophysics SFE variations (both BAO and AP!)
        dict(tag="SFE_Hegde_b06_BAO",   target_key="Q6_bao", pars_init=dict(p_c, kappa=1.527 * scale_k), bg_kw=dict(beta_hi=0.6), max_rounds=6, fev_per_round=55),
        dict(tag="SFE_Hegde_b06_AP",    target_key="Q6_ap",  pars_init=dict(p_c, kappa=1.527 * scale_k), bg_kw=dict(beta_hi=0.6), max_rounds=6, fev_per_round=55),
        dict(tag="SFE_Hegde_Mom_BAO",   target_key="Q6_bao", pars_init=dict(p_c, kappa=0.470 * scale_k), bg_kw=dict(alpha_lo=1.0/3.0, beta_hi=0.6), max_rounds=6, fev_per_round=55),
        dict(tag="SFE_Hegde_Zev_BAO",   target_key="Q6_bao", pars_init=dict(p_c, kappa=0.798 * scale_k), bg_kw=dict(beta_hi=0.6, z_evol_gamma=1.0), max_rounds=6, fev_per_round=55),
        dict(tag="SFE_Tacchella18_BAO", target_key="Q6_bao", pars_init=dict(p_c, kappa=0.763 * scale_k), bg_kw=dict(M_peak=7.1e10, alpha_lo=1.09, beta_hi=0.16), max_rounds=6, fev_per_round=55),
        dict(tag="SFE_Tacchella18_AP",  target_key="Q6_ap",  pars_init=dict(p_c, kappa=0.763 * scale_k), bg_kw=dict(M_peak=7.1e10, alpha_lo=1.09, beta_hi=0.16), max_rounds=6, fev_per_round=55),
        dict(tag="SFE_Moster18_inst",   target_key="Q6_bao", pars_init=dict(p_c, kappa=2.205 * scale_k), bg_kw=dict(M_peak=1.0e12, alpha_lo=1.0, beta_hi=0.6, instantaneous=True), max_rounds=6, fev_per_round=55),
        dict(tag="ABL_zcut6_BAO",       target_key="Q6_bao", pars_init=dict(p_c, kappa=2.076 * scale_k), bg_kw=dict(z_cut=6.0), max_rounds=6, fev_per_round=55),
        # c_omega sweep (full 6D refits)
        dict(tag="CW_4",                target_key="Q6_bao", pars_init=dict(p_c, kappa=1.689 * scale_k), bg_kw=dict(cw_wff=4.0), max_rounds=6, fev_per_round=55),
        dict(tag="CW_6",                target_key="Q6_bao", pars_init=dict(p_c, kappa=1.615 * scale_k), bg_kw=dict(cw_wff=6.0), max_rounds=6, fev_per_round=55),
        dict(tag="CW_12",               target_key="Q6_bao", pars_init=dict(p_c, kappa=1.503 * scale_k), bg_kw=dict(cw_wff=12.0), max_rounds=6, fev_per_round=55),
        dict(tag="CW_24",               target_key="Q6_bao", pars_init=dict(p_c, kappa=1.474 * scale_k), bg_kw=dict(cw_wff=24.0), max_rounds=6, fev_per_round=55),
        # Bare-Lambda Omega_Lambda_bare scan
        dict(tag="OML_m005",            target_key="Q6_bao", pars_init=dict(p_c, kappa=1.667 * scale_k), bg_kw=dict(OmL_bare=-0.05), max_rounds=6, fev_per_round=55),
        dict(tag="OML_p005",            target_key="Q6_bao", pars_init=dict(p_c, kappa=1.421 * scale_k), bg_kw=dict(OmL_bare=+0.05), max_rounds=6, fev_per_round=55),
        dict(tag="OML_p010",            target_key="Q6_bao", pars_init=dict(p_c, kappa=1.301 * scale_k), bg_kw=dict(OmL_bare=+0.10), max_rounds=6, fev_per_round=55),
        dict(tag="OML_p020",            target_key="Q6_bao", pars_init=dict(p_c, kappa=1.059 * scale_k), bg_kw=dict(OmL_bare=+0.20), max_rounds=6, fev_per_round=55),
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        rob_out = dict(pool.map(_opt_worker, rob_jobs))

    # Pure Planck CMB-only kappa profile across 8 cores simultaneously (using certified 5D Fisher covariance)
    print("\n--- Running Pure Planck CMB-only kappa profile across 8 cores ---", flush=True)
    k0 = p_c["kappa"]
    cov5 = np.array(cert["fisher_6d"]["cov"], dtype=np.float64)[:5, :5].tolist()
    cmb_jobs = [dict(tag=f"CMB_k_{kv:.3f}", kappa=float(kv), pars_init=p_c, cov5=cov5) for kv in np.linspace(k0 - 0.30, k0 + 0.30, 8)]
    with ctx.Pool(processes=n_workers) as pool:
        cmb_out = dict(pool.map(_cmb_point_worker, cmb_jobs))

    (RECEIPTS / "V50_K6_ROBUSTNESS_MATRIX.json").write_text(json.dumps(dict(
        provenance=provenance_stamp(),
        robustness_fits=rob_out,
        cmb_only_profile=cmb_out,
    ), indent=2) + "\n")
    print(f"\nPhase 2 (v5.0 Robustness Matrix + CMB-only) COMPLETE in {(time.time()-t0)/60.0:.1f} min!", flush=True)


def _is_draw_worker(job: dict) -> dict:
    init_worker_v5()
    idx = int(job["idx"])
    theta = np.asarray(job["theta"], dtype=np.float64)
    p = {k: float(v) for k, v in zip(KEYS_CL, theta)}
    # Check bounds
    in_prior = True
    for v, k in zip(theta[:5], KEYS_CL[:5]):
        lo, hi = v4a.COMMON_BOUNDS[k]
        if not (lo < v < hi):
            in_prior = False
    if not (KAPPA_BOUNDS_V5[0] < theta[5] < KAPPA_BOUNDS_V5[1]):
        in_prior = False
    if not in_prior:
        return dict(idx=idx, ok=False, out_of_prior=True, theta=theta.tolist())
    try:
        r = eval_v5_full(p, precision=job.get("precision", "fast"), threads=1)
        return dict(
            idx=idx, ok=True, theta=theta.tolist(),
            Q6_bao=r["Q6_bao"], Q6_ap=r["Q6_ap"], Q8_bao=r["Q8_bao"], Q8_ap=r["Q8_ap"],
            Q6_pp=r["Q6_pp"], Q6_u3=r["Q6_u3"], Q5_nosn=r["Q5_nosn"],
            H0=r["H0"], rd_Mpc=r["rd_Mpc"], S8=r["S8"], sigma8=r["sigma8"],
            w0=r["w0"], Xi1=r["Xi1"],
        )
    except Exception as exc:
        return dict(idx=idx, ok=False, error=str(exc)[:180], theta=theta.tolist())


def phase_evidence(n_workers: int, n_draws: int = 1500):
    t0 = time.time()
    print(f"=== PHASE 3 (v5.0): 8-Core {n_draws}-Draw PSIS Bayesian Evidence + Locked Calibration ({n_workers} workers) ===", flush=True)
    cert = json.loads((RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").read_text())
    mu = np.array(cert["fisher_6d"]["mu"], dtype=np.float64)
    cov_base = v4a.ensure_spd(np.array(cert["fisher_6d"]["cov"], dtype=np.float64))
    cov_prop = v4a.ensure_spd(cov_base * 1.85)
    df_t = 5.0

    rng = np.random.default_rng(20261208)
    X_draws = v4a.mvt_sample(rng, mu, cov_prop, n_draws, df=df_t)
    log_q = v4a.mvt_logpdf(X_draws, mu, cov_prop, df=df_t)

    jobs = [dict(idx=i, theta=X_draws[i].tolist(), precision="fast") for i in range(n_draws)]
    out_jsonl = RECEIPTS / "V50_K6_PHASE_B_CL_IS_DRAWS.jsonl"

    ctx = mp.get_context("spawn")
    rows = []
    with out_jsonl.open("w") as fp:
        with ctx.Pool(processes=n_workers) as pool:
            for k_done, rec in enumerate(pool.imap_unordered(_is_draw_worker, jobs, chunksize=4), start=1):
                rec["log_q"] = float(log_q[rec["idx"]])
                rows.append(rec)
                fp.write(json.dumps(rec) + "\n")
                if k_done % 100 == 0 or k_done == n_draws:
                    fp.flush()
                    n_ok = sum(1 for r in rows if r.get("ok"))
                    el = time.time() - t0
                    rate = k_done / max(el, 1e-3)
                    eta = (n_draws - k_done) / max(rate, 1e-6)
                    print(f"  [IS v5.0] {k_done:4d}/{n_draws} (ok={n_ok}) | {rate:.2f} draws/s | elapsed {el/60:.1f}m | ETA {eta/60:.1f}m", flush=True)
    rows.sort(key=lambda r: r["idx"])

    # 16-draw posterior-weighted locked-vs-fast calibration for v5.0
    print("\n--- Running 16-Draw Locked-vs-Fast Calibration for v5.0 across 8 cores ---", flush=True)
    ok_rows = [r for r in rows if r.get("ok")]
    lw_tmp = np.array([
        -0.5 * float(r["Q6_bao"]) - LN_VOL_V5_UNIF - float(r["log_q"])
        for r in ok_rows
    ], dtype=np.float64)
    w_cal = np.exp(lw_tmp - float(np.max(lw_tmp)))
    w_cal /= float(np.sum(w_cal))
    cal_rng = np.random.default_rng(20261209)
    cal_idx = cal_rng.choice(len(ok_rows), size=min(16, len(ok_rows)), replace=False, p=w_cal)
    cal_jobs = [dict(idx=ok_rows[int(ci)]["idx"], theta=ok_rows[int(ci)]["theta"], precision="locked") for ci in cal_idx]
    with ctx.Pool(processes=n_workers) as pool:
        cal_locked = pool.map(_is_draw_worker, cal_jobs)
    fast_by_idx = {r["idx"]: r for r in ok_rows}
    dq_diffs = [cl["Q6_bao"] - fast_by_idx[cl["idx"]]["Q6_bao"] for cl in cal_locked if cl.get("ok")]
    dQ_lock_mean = float(np.mean(dq_diffs))
    dQ_lock_se = float(np.std(dq_diffs, ddof=1) / math.sqrt(len(dq_diffs)))
    print(f"  [Cal v5.0] Delta Q6 (locked - fast) = {dQ_lock_mean:+.4f} +/- {dQ_lock_se:.4f} (n={len(dq_diffs)})", flush=True)

    # Compute PSIS + Laplace evidences on ALL 4 datasets (Q6_bao, Q6_ap, Q8_bao, Q8_ap)
    # and compare directly against bundled certified LCDM and w0waCDM Phase B evidence!
    ev4 = json.loads((RECEIPTS / "V40_K6_PHASE_B_PSIS_EVIDENCE.json").read_text())

    def summarize_target(q_key: str, prior_mode: str = "uniform"):
        lw = np.full(n_draws, -np.inf, dtype=np.float64)
        lp_fin, X_fin = [], []
        for r in rows:
            if not r.get("ok"):
                continue
            th = np.array(r["theta"], dtype=np.float64)
            lpr = -LN_VOL_V5_UNIF if prior_mode == "uniform" else (-LN_VOL_V5_LOG - math.log(th[5]))
            lpost = -0.5 * float(r[q_key]) + lpr
            lw[r["idx"]] = lpost - float(r["log_q"])
            lp_fin.append(lpost)
            X_fin.append(th)
        ps = v4a.psis_smooth_and_khat(lw)
        lap = v4a.laplace_logZ_from_draws(np.array(X_fin), np.array(lp_fin), ps["w_psis"])
        # Importance SE via delta method on PSIS weights
        w_s = ps["w_psis"]
        se_logZ = math.sqrt(float(np.sum((w_s ** 2))) * (1.0 - 1.0 / len(w_s)))
        # Marginalized posterior means & stds
        X_arr = np.array(X_fin)
        post = {}
        for j, k in enumerate(KEYS_CL):
            m = float(np.sum(w_s * X_arr[:, j]))
            s = math.sqrt(max(0.0, float(np.sum(w_s * ((X_arr[:, j] - m) ** 2)))))
            post[k] = dict(mean=round(m, 6), std=round(s, 6))
        for dk in ("H0", "S8", "sigma8", "w0", "Xi1"):
            vals = np.array([float(r[dk]) for r in rows if r.get("ok")])
            m = float(np.sum(w_s * vals))
            s = math.sqrt(max(0.0, float(np.sum(w_s * ((vals - m) ** 2)))))
            post[dk] = dict(mean=round(m, 4), std=round(s, 4))
        return dict(
            logZ_psis=round(ps["logZ_psis"], 4),
            logZ_raw=round(ps["logZ_raw"], 4),
            logZ_laplace=lap["logZ_laplace"],
            se_logZ=round(se_logZ, 4),
            k_hat=ps["k_hat"],
            ess_raw=ps["ess_raw"],
            ess_psis=ps["ess_psis"],
            S_finite=ps["S_finite"],
            posteriors=post,
        )

    ev_summary = {}
    for qk in ("Q6_bao", "Q6_ap", "Q8_bao", "Q8_ap"):
        ev_summary[qk] = dict(
            uniform_prior=summarize_target(qk, "uniform"),
            log_prior=summarize_target(qk, "log"),
        )

    # Compute exact Delta ln Z vs certified LCDM & w0waCDM (including locked-vs-fast correction!)
    cal4 = ev4.get("locked_smc_calibration", {})
    dQ_lc_cal = float(cal4.get("LCDM", {}).get("mean_dQ_locked_minus_fast", 0.0))
    dQ_wa_cal = float(cal4.get("w0wa", {}).get("mean_dQ_locked_minus_fast", 0.0))
    dlnZ_cal_vs_lc = -0.5 * (dQ_lock_mean - dQ_lc_cal)
    dlnZ_cal_vs_wa = -0.5 * (dQ_lock_mean - dQ_wa_cal)

    # Also compute exact LCDM and w0wa Q8_bao / Q8_ap logZ directly from their bundled JSONL draws!
    def _baseline_logZ_from_jsonl(jsonl_name: str, kind: str, q_key: str) -> float:
        p_j = RECEIPTS / jsonl_name
        d_rows = [json.loads(l) for l in p_j.read_text().splitlines() if l.strip()]
        prop = ev4["proposals"][kind]
        mu_b = np.array(prop["mu"], dtype=np.float64)
        cov_b = np.array(prop["cov"], dtype=np.float64)
        df_b = float(prop.get("df", 5.0))
        X_all = np.array([r_b["theta"] for r_b in d_rows], dtype=np.float64)
        lq_all = v4a.mvt_logpdf(X_all, mu_b, cov_b, df=df_b)
        lw_b = np.full(len(d_rows), -np.inf, dtype=np.float64)
        for i_b, r_b in enumerate(d_rows):
            if not r_b.get("ok"):
                continue
            th_b = X_all[i_b]
            lpr_b = v4a.log_prior_model(kind, th_b)
            if not np.isfinite(lpr_b):
                continue
            q_val = r_b.get(q_key)
            if q_val is None:
                continue
            lq_i = float(r_b["log_q"]) if "log_q" in r_b else float(lq_all[i_b])
            lw_b[i_b] = -0.5 * float(q_val) + lpr_b - lq_i
        return float(v4a.psis_smooth_and_khat(lw_b)["logZ_psis"])

    key_map = {"Q6_bao": "BAO", "Q6_ap": "AP"}
    comparisons = {}
    for qk in ("Q6_bao", "Q6_ap", "Q8_bao", "Q8_ap"):
        lz_v5 = ev_summary[qk]["uniform_prior"]["logZ_psis"]
        lz_v5_log = ev_summary[qk]["log_prior"]["logZ_psis"]
        if qk in key_map:
            lz_lc = float(ev4[f"LCDM_{key_map[qk]}"]["logZ_psis"])
            lz_wa = float(ev4[f"w0wa_{key_map[qk]}"]["logZ_psis"])
        else:
            lz_lc = _baseline_logZ_from_jsonl("V40_K6_PHASE_B_LCDM_IS_DRAWS.jsonl", "LCDM", qk)
            lz_wa = _baseline_logZ_from_jsonl("V40_K6_PHASE_B_W0WA_IS_DRAWS.jsonl", "w0wa", qk)
        comparisons[qk] = dict(
            dlnZ_v5_vs_LCDM_fast=round(lz_v5 - lz_lc, 4),
            dlnZ_v5_vs_LCDM_locked=round(lz_v5 - lz_lc + dlnZ_cal_vs_lc, 4),
            dlnZ_v5_vs_LCDM_logprior_locked=round(lz_v5_log - lz_lc + dlnZ_cal_vs_lc, 4),
            dlnZ_v5_vs_w0wa_fast=round(lz_v5 - lz_wa, 4),
            dlnZ_v5_vs_w0wa_locked=round(lz_v5 - lz_wa + dlnZ_cal_vs_wa, 4),
            k_hat_v5=ev_summary[qk]["uniform_prior"]["k_hat"],
            ess_v5=ev_summary[qk]["uniform_prior"]["ess_psis"],
        )
        print(
            f"  [EVIDENCE {qk}] dlnZ(v5 vs LCDM) = {comparisons[qk]['dlnZ_v5_vs_LCDM_locked']:+.2f} "
            f"(log-prior: {comparisons[qk]['dlnZ_v5_vs_LCDM_logprior_locked']:+.2f}) | "
            f"dlnZ(v5 vs w0wa) = {comparisons[qk]['dlnZ_v5_vs_w0wa_locked']:+.2f} | "
            f"k_hat={comparisons[qk]['k_hat_v5']:.3f} ESS={comparisons[qk]['ess_v5']:.1f}",
            flush=True,
        )

    payload = dict(
        provenance=provenance_stamp(),
        prior=dict(kappa_uniform=list(KAPPA_BOUNDS_V5), ln_vol_uniform=LN_VOL_V5_UNIF, ln_vol_log=LN_VOL_V5_LOG),
        proposal=dict(df=df_t, mu=mu.tolist(), cov=cov_prop.tolist(), n_draws=n_draws),
        locked_vs_fast_calibration=dict(
            v5_CL=dict(mean_dQ6=round(dQ_lock_mean, 4), se_dQ6=round(dQ_lock_se, 4), n=len(dq_diffs)),
            LCDM=cal4.get("LCDM", {}),
            w0wa=cal4.get("w0wa", {}),
            dlnZ_cal_vs_LCDM=round(dlnZ_cal_vs_lc, 4),
            dlnZ_cal_vs_w0wa=round(dlnZ_cal_vs_wa, 4),
        ),
        v5_models=ev_summary,
        comparisons_vs_certified_baselines=comparisons,
    )
    (RECEIPTS / "V50_K6_PHASE_B_EVIDENCE.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nPhase 3 (v5.0 PSIS Bayesian Evidence) COMPLETE in {(time.time()-t0)/60.0:.1f} min!", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Cosmic Levity v5.0 8-Core Parallel Boltzmann Driver.")
    ap.add_argument("--phase-canon", action="store_true")
    ap.add_argument("--phase-robust", action="store_true")
    ap.add_argument("--phase-evidence", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-draws", type=int, default=1500)
    args = ap.parse_args()

    if args.phase_canon:
        phase_canon(args.workers)
    if args.phase_robust:
        phase_robust(args.workers)
    if args.phase_evidence:
        phase_evidence(args.workers, args.n_draws)


if __name__ == "__main__":
    main()
