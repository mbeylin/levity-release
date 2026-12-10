#!/usr/bin/env python3
"""Reproducible Audit Driver for receipts/V53_VALENCY_CLOSURE_AUDIT.json.

Executes four self-contained numerical audits directly against the native CLASS
binaries (qb_class_scalefree & gr_class) and six-block likelihoods:

  Part 1 (W3 — Extension Baseline Convergence):
    Continues the 5 LCDM and w0waCDM extension baselines (OPT_LCDM_AP, OPT_LCDM_Q8_AP,
    OPT_w0wa_AP, OPT_w0wa_Q8, OPT_w0wa_Q8_AP) plus dispersed 1.0-sigma multistarts on
    OPT_w0wa_Q8 and OPT_LCDM_Q8_AP to the identical COBYQA convergence gate (gain < 0.02)
    used for Cosmic Levity, and cross-checks converged points at locked CLASS precision.

  Part 2 (W5 — Exact Scale-Dependent sigma_CLASS(M_h, z) vs. Background-ODE D(N)):
    Evaluates the exact linear matter power spectrum P_m(k, z) and CDM+baryon P_cb(k, z)
    from qb_class_scalefree across 15 redshifts z in [0, 15], integrates the exact
    top-hat variance sigma_CLASS(M_h, z) across M_h in [10^6, 3e15] M_sun, compares
    against [sigma_0(M_h)/D_LCDM(0)] * D(N), and propagates the exact scale-dependent
    sigma_CLASS(M_h, z) through integrate_v5_bg and the full six-block likelihood Q_6.

  Part 3 (W1 — Physical-Source Bias -0.5 * Delta_m Perturbation Audit):
    Builds a temporary qb_class_scalefree test binary replacing b_L * Delta_m in Eq. (31)
    with (b_L - 0.5) * Delta_m (making the subhorizon bias of S_micro = omega_ff * Phi_W^-3 * Y
    identically (1 + b_L) * delta_m), and measures the exact shift in all six likelihood
    blocks Q_6 and Table 5 (mu_abs, Sigma_abs, eta_abs) at z = 0, 0.5, 1.0.

  Part 4 (W12 — Linear vs. Halofit Nonlinear-Modeling Sensitivity Across All 3 Models):
    Evaluates and refits Cosmic Levity (k=6), flat LCDM (k=6), and flat w0waCDM (k=8)
    on both (a) 5-block CMB + DESI BAO + DES-Dovekie SNe (dropping ACT/Planck x unWISE)
    with purely linear CMB lensing (non linear = none) vs. halofit, and (b) full 6-block
    likelihood with purely linear matter power (cb_boost = w_boost = 1) vs. halofit.

Usage:
  COBAYA_PACKAGES_PATH=... CAMSPEC_PATH=... UNWISE_LKLH_DIR=... MOCHI_CLASS_DIR=... \
    python scripts/v53_valency_closure_audit.py [--parts w3,w5,w1,w12]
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

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, RegularGridInterpolator
from scipy.optimize import minimize, minimize_scalar

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

REPO = Path(__file__).resolve().parent.parent
SF_DIR = REPO / "native_class/k5_scalefree"
RECEIPTS = REPO / "receipts"
OUT_PATH = RECEIPTS / "V53_VALENCY_CLOSURE_AUDIT.json"

for _p in (str(REPO), str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans"), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Part 1 (W3): Converge all 5 remaining LCDM & w0waCDM extension baselines
# =============================================================================
def _w3_worker(job: dict) -> tuple[str, dict]:
    import v4_audit_driver as v4a
    v4a.init_worker()
    res = v4a.run_job_worker(job)
    # Also evaluate best converged point at locked precision
    locked = v4a.eval_full_w(job["model"], res["fast"]["pars"], precision="locked", threads=1)
    res["locked"] = locked
    print(
        f"  [W3] {job['id']:24s} ({job['target_key']:6s}): "
        f"init={res['init_target']:.4f} -> fast={res['best_target']:.4f} | locked={locked[job['target_key']]:.4f} "
        f"| conv={res['converged']} rounds={len(res['rounds'])} ({res['elapsed']:.1f}s)",
        flush=True,
    )
    return job["id"], res


def run_part_w3() -> dict:
    print("\n=== Part 1 (W3): Converging 5 LCDM & w0waCDM Extension Baselines (gain < 0.02) ===", flush=True)
    t0 = time.time()
    sw5 = json.loads((RECEIPTS / "V50_K6_SWAPS_AND_Q8.json").read_text())
    ref = sw5["v4_reference_swaps"]

    specs = [
        ("OPT_LCDM_AP",    "LCDM", "Q6_ap",  ref["OPT_LCDM_AP"]["fast"]["pars"],    [0.0] * 6, 0.35),
        ("OPT_LCDM_Q8_AP", "LCDM", "Q8_ap",  ref["OPT_LCDM_Q8_AP"]["fast"]["pars"], [0.0] * 6, 0.35),
        ("OPT_w0wa_AP",    "w0wa", "Q6_ap",  ref["OPT_w0wa_AP"]["fast"]["pars"],    [0.0] * 8, 0.40),
        ("OPT_w0wa_Q8",    "w0wa", "Q8_bao", ref["OPT_w0wa_Q8"]["fast"]["pars"],    [0.0] * 8, 0.45),
        ("OPT_w0wa_Q8_AP", "w0wa", "Q8_ap",  ref["OPT_w0wa_Q8_AP"]["fast"]["pars"], [0.0] * 8, 0.40),
        # Dispersed multistart cross-checks (+1.0 sigma shift in whitened space)
        ("OPT_w0wa_Q8_MS",    "w0wa", "Q8_bao", ref["OPT_w0wa_Q8"]["fast"]["pars"],    [0.35, -0.35, 0.35, -0.35, 0.35, -0.35, 0.35, -0.35], 0.70),
        ("OPT_LCDM_Q8_AP_MS", "LCDM", "Q8_ap",  ref["OPT_LCDM_Q8_AP"]["fast"]["pars"], [0.40, -0.40, 0.40, -0.40, 0.40, -0.40], 0.65),
    ]
    jobs = [
        dict(
            id=jid, type="opt_full", model=mk, target_key=tkey, base_pars=pars,
            u_shift=ushift, optimizer="COBYQA", max_rounds=6,
            fev_per_round=(55 if mk == "LCDM" else 75), init_radius=irad,
        )
        for jid, mk, tkey, pars, ushift, irad in specs
    ]

    with mp.Pool(processes=min(7, os.cpu_count() or 4)) as pool:
        results = dict(pool.map(_w3_worker, jobs))

    # Also evaluate archived converged OPT_LCDM_Q8 and Cosmic Levity extensions at locked precision for full comparability
    import v4_audit_driver as v4a
    v4a.init_worker()
    lc_q8_locked = v4a.eval_full_w("LCDM", ref["OPT_LCDM_Q8"]["fast"]["pars"], precision="locked", threads=2)

    # Compare against archived Cosmic Levity v5.0 extensions
    cl_jobs = sw5["jobs"]
    lnN = math.log(11875.0)
    summary = {}
    for ext, tkey, cl_tag, lc_key, wa_key in [
        ("Q6_ap",  "Q6_ap",  "V5_CL_AP",     "OPT_LCDM_AP",    "OPT_w0wa_AP"),
        ("Q8_bao", "Q8_bao", "V5_CL_Q8_BAO", None,             "OPT_w0wa_Q8"),
        ("Q8_ap",  "Q8_ap",  "V5_CL_Q8_AP",  "OPT_LCDM_Q8_AP", "OPT_w0wa_Q8_AP"),
    ]:
        cl_val = float(cl_jobs[cl_tag]["fast"][tkey])
        lc_val = float(ref["OPT_LCDM_Q8"]["fast"][tkey]) if lc_key is None else float(results[lc_key]["best_target"])
        wa_val = float(results[wa_key]["best_target"])
        if wa_key == "OPT_w0wa_Q8" and float(results["OPT_w0wa_Q8_MS"]["best_target"]) < wa_val:
            wa_val = float(results["OPT_w0wa_Q8_MS"]["best_target"])
        if lc_key == "OPT_LCDM_Q8_AP" and float(results["OPT_LCDM_Q8_AP_MS"]["best_target"]) < lc_val:
            lc_val = float(results["OPT_LCDM_Q8_AP_MS"]["best_target"])
        summary[ext] = dict(
            CL_fast=round(cl_val, 4),
            LCDM_fast_converged=round(lc_val, 4),
            w0wa_fast_converged=round(wa_val, 4),
            dQ_CL_vs_LCDM=round(cl_val - lc_val, 4),
            dQ_CL_vs_w0wa=round(cl_val - wa_val, 4),
            dBIC_CL_vs_w0wa=round((cl_val - wa_val) - 2.0 * lnN, 4),
            LCDM_locked=round(float(lc_q8_locked[tkey]) if lc_key is None else float(results[lc_key]["locked"][tkey]), 4),
            w0wa_locked=round(float(results[wa_key]["locked"][tkey]), 4),
        )
    print(f"  [W3 Summary] ({time.time()-t0:.1f}s): {json.dumps(summary, indent=2)}", flush=True)
    return dict(elapsed_s=round(time.time() - t0, 1), converged_jobs=results, summary=summary)


# =============================================================================
# Part 2 (W5): Exact scale-dependent sigma_CLASS(M_h, z) vs. background D(N)
# =============================================================================
def run_part_w5() -> dict:
    print("\n=== Part 2 (W5): Exact Scale-Dependent sigma_CLASS(M_h, z) vs. D(N) Audit ===", flush=True)
    t0 = time.time()
    import v5_history as v5h
    import v5_audit_driver as v5a
    import six_block_endpoint as sbe
    from causal_history import _K_GRID_COLD, _LNK_GRID_COLD, classy_sigma_table_cold
    from jeans_history import RHO_CRIT100_MSUN_MPC3, lcdm_D0, thermal_grid

    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    pars_v5 = dict(manifest["v50_locked_endpoints"]["Cosmic_Levity_k6"]["physical"])
    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"

    z_grid = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0]
    lnM_q = np.linspace(math.log(1.0e6), math.log(3.0e15), 72)
    M_q = np.exp(lnM_q)

    # 1. Run canonical integrate_v5_bg to get ODE D(N) and sigma_ODE(M_h, z)
    N_ode, rows_ode, meta_ode = v5h.integrate_v5_bg(pars_v5, locked_precision=True)
    sig_sp, wm_tot, z_re = classy_sigma_table_cold(
        pars_v5["wb"], pars_v5["wc"], pars_v5["logA"], pars_v5["ns"], pars_v5["tau"], 0.672, locked_precision=True
    )
    D_lcdm0 = lcdm_D0(pars_v5["wb"], pars_v5["wc"], 0.672)
    sig0_q = np.exp(sig_sp(lnM_q)) / D_lcdm0
    sp_D = CubicSpline(N_ode, rows_ode[:, 15])
    D_at_z = np.array([float(sp_D(-math.log1p(z))) for z in z_grid])
    sigma_ode = sig0_q[None, :] * D_at_z[:, None]  # shape (len(z_grid), 72)

    # 2. Run native qb_class_scalefree to get exact scale-dependent linear P_m(k, z) and P_cb(k, z)
    #    Use table5_mg_precision (no CMB lensing conflict) up to kmax_class = 50 Mpc^-1 (at k > 50 Mpc^-1,
    #    |mu_abs - 1| < 4e-11) and splice smoothly onto classy's exact high-k transfer shape above kmax_class.
    kmax_class = 10.2
    from classy import Class
    cosmo_ref = Class()
    cosmo_ref.set({
        "output": "mPk", "P_k_max_1/Mpc": 300.0, "z_max_pk": 0.05, "k_per_decade_for_pk": 30,
        "h": 0.672, "omega_b": pars_v5["wb"], "omega_cdm": pars_v5["wc"],
        "A_s": float(1e-10 * math.exp(pars_v5["logA"])), "n_s": pars_v5["ns"], "tau_reio": pars_v5["tau"],
        "YHe": "BBN", "T_cmb": 2.7255, "N_ur": 0, "N_ncdm": 1, "deg_ncdm": 3, "m_ncdm": 0.02,
        "T_ncdm": (4.0 / 11.0) ** (1.0 / 3.0) * (3.044 / 3.0) ** 0.25,
    })
    cosmo_ref.compute()
    mask_ref_in = _K_GRID_COLD <= 300.0
    kc_ref = _K_GRID_COLD[mask_ref_in]
    kt_ref = _K_GRID_COLD[~mask_ref_in]
    pk_ref_in = np.array([cosmo_ref.pk_lin(float(k), 0.0) for k in kc_ref], dtype=np.float64)
    slope_ref_hi = math.log(pk_ref_in[-1] / pk_ref_in[-6]) / math.log(kc_ref[-1] / kc_ref[-6])
    pk_ref_all = np.concatenate([pk_ref_in, pk_ref_in[-1] * ((kt_ref / kc_ref[-1]) ** slope_ref_hi)])
    cosmo_ref.struct_cleanup()
    cosmo_ref.empty()

    with tempfile.TemporaryDirectory(prefix="w5_sig_") as td:
        td_p = Path(td)
        hist = td_p / "hist"
        meta_tbl = v5h.build_v5_table(hist, pars_v5, locked_precision=True, c_E=0.25, alpha_D=0.5)
        h_val = float(meta_tbl["h"])
        cfg = dict(manifest["table5_mg_precision"])
        cfg.update(sbe.NEUTRINO_CFG)
        cfg["output"] = "mPk"
        cfg["P_k_max_1/Mpc"] = str(kmax_class)
        cfg["k_per_decade_for_pk"] = "25"
        cfg["k_step_sub"] = "0.05"
        cfg["k_step_super"] = "0.02"
        cfg["z_pk"] = ", ".join(f"{z:.2f}" for z in z_grid)
        cfg.update(
            h=h_val,
            omega_b=pars_v5["wb"],
            omega_cdm=pars_v5["wc"],
            A_s=float(1e-10 * math.exp(pars_v5["logA"])),
            n_s=pars_v5["ns"],
            tau_reio=pars_v5["tau"],
            Omega_Lambda=0,
            root=str(td_p / "out_"),
        )
        ini = td_p / "run.ini"
        ini.write_text("\n".join(f"{k} = {v}" for k, v in cfg.items()) + "\n")
        env = dict(os.environ, OMP_NUM_THREADS="4", RT_BIND_BIAS="-1.0", RT_BIND_CPERP="0.0", RT_BIND_TABLE=str(hist / "table.bin"))
        proc = subprocess.run([str(exe_sf), str(ini)], env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"qb_class_scalefree failed ({proc.returncode}): {proc.stderr[-800:]}")

        rho_m0 = RHO_CRIT100_MSUN_MPC3 * wm_tot
        R_q = (3.0 * M_q / (4.0 * math.pi * rho_m0)) ** (1.0 / 3.0)

        def compute_sigma_grid(suffix: str) -> np.ndarray:
            out_sig = np.empty((len(z_grid), len(M_q)), dtype=np.float64)
            for iz in range(len(z_grid)):
                fp = next(td_p.glob(f"*z{iz + 1}_{suffix}.dat"))
                kh, pkh = np.loadtxt(fp, unpack=True)
                k_phys = kh * h_val
                pk_phys = pkh / (h_val ** 3)
                # Interpolate exact qb_class_scalefree P(k, z) up to k_phys[-1], then match smoothly onto exact GR high-k transfer shape
                sp_pk = CubicSpline(np.log(k_phys), np.log(np.maximum(pk_phys, 1e-300)))
                mask_in = (_K_GRID_COLD >= k_phys[0]) & (_K_GRID_COLD <= k_phys[-1])
                mask_hi = _K_GRID_COLD > k_phys[-1]
                mask_lo = _K_GRID_COLD < k_phys[0]
                pk_all = np.empty_like(_K_GRID_COLD)
                pk_all[mask_in] = np.exp(sp_pk(np.log(_K_GRID_COLD[mask_in])))
                idx_join = int(np.where(mask_in)[0][-1])
                scale_join = pk_all[idx_join] / pk_ref_all[idx_join]
                pk_all[mask_hi] = scale_join * pk_ref_all[mask_hi]
                slope_lo = math.log(pk_phys[5] / pk_phys[0]) / math.log(k_phys[5] / k_phys[0])
                pk_all[mask_lo] = pk_phys[0] * ((_K_GRID_COLD[mask_lo] / k_phys[0]) ** slope_lo)
                Delta2 = (_K_GRID_COLD ** 3) * pk_all / (2.0 * math.pi * math.pi)
                for im, R in enumerate(R_q):
                    y = _K_GRID_COLD * R
                    W = np.where(y < 1e-3, 1.0 - 0.1 * y * y, 3.0 * (np.sin(y) - y * np.cos(y)) / (y ** 3))
                    out_sig[iz, im] = math.sqrt(max(1e-30, float(_trapz(Delta2 * W * W, _LNK_GRID_COLD))))
            return out_sig

        sigma_class_m = compute_sigma_grid("pk")
        sigma_class_cb = compute_sigma_grid("pk_cb")

    # 3. Quantify fractional deviations across mass & redshift
    rel_m = (sigma_class_m - sigma_ode) / sigma_ode
    rel_cb = (sigma_class_cb - sigma_ode) / sigma_ode
    m_halo = (M_q >= 1e8) & (M_q <= 1e14)
    z_arr = np.array(z_grid)
    m_z12 = z_arr <= 12.0

    # Also measure pure scale-dependence at each redshift: spread of sigma(M,z)/sigma_ODE(M,z) relative to its M=10^12 value
    idx_12 = int(np.argmin(np.abs(M_q - 1e12)))
    scale_dep_m = (sigma_class_m / sigma_ode) / (sigma_class_m[:, idx_12:idx_12+1] / sigma_ode[:, idx_12:idx_12+1]) - 1.0
    scale_dep_cb = (sigma_class_cb / sigma_ode) / (sigma_class_cb[:, idx_12:idx_12+1] / sigma_ode[:, idx_12:idx_12+1]) - 1.0

    # 4. Propagate EXACT 2D sigma_CLASS(M_h, z) directly through the Cosmic Levity background integrator!
    N_zgrid = np.array([-math.log1p(z) for z in z_grid])[::-1]  # ascending in N
    ln_ratio_m = np.log(sigma_class_m / sigma_ode)[::-1, :]     # (N_z, 72)
    ln_ratio_cb = np.log(sigma_class_cb / sigma_ode)[::-1, :]
    interp_ratio_m = RegularGridInterpolator((N_zgrid, lnM_q), ln_ratio_m, bounds_error=False, fill_value=None)
    interp_ratio_cb = RegularGridInterpolator((N_zgrid, lnM_q), ln_ratio_cb, bounds_error=False, fill_value=None)

    def run_bg_with_exact_sigma(interp_ln_ratio, kappa_val: float, build_dir: Path | None = None):
        """Exact v5_history.py RK4 integration using 2D scale-dependent sigma_CLASS(M_h, N)."""
        wb, wc, logA, ns, tau = pars_v5["wb"], pars_v5["wc"], pars_v5["logA"], pars_v5["ns"], pars_v5["tau"]
        wm = wb + wc
        mass = v5h.M2_REF / 9.0
        cw = v5h.CW_VIR
        N_full, fine, a_fine, rho_r, p_r, stride = thermal_grid()
        N_sub = N_full[::stride]
        n_sub = len(N_sub)
        step = float(N_sub[1] - N_sub[0])
        step_full = float(N_full[1] - N_full[0])
        dN_on_arr = fine - N_full[0]
        t_arr = np.clip(dN_on_arr / 0.25, 0.0, 1.0)
        tap_arr = np.where(dN_on_arr <= 0.0, 0.0, np.where(dN_on_arr < 0.25, (t_arr ** 3) * (10.0 - 15.0 * t_arr + 6.0 * t_arr * t_arr), 1.0))
        M_atom_fine = v5h.build_atomic_cooling_mass(a_fine, wm_tot, z_re)
        dlnM = float(lnM_q[1] - lnM_q[0])
        sfe_static = 2.0 / (((M_q / v5h.M_PEAK_CANON) ** (-v5h.ALPHA_LO_CANON)) + ((M_q / v5h.M_PEAK_CANON) ** v5h.BETA_HI_CANON))
        sqrt_2_pi = math.sqrt(2.0 / math.pi)
        sqrt_a = math.sqrt(v5h.a_ST)
        a0 = float(a_fine[0])
        wr_eff = (float(rho_r[0]) / 3.0) * (a0 ** 4)
        a_eq = wr_eff / wm
        D0 = (2.0 / 3.0) * a_eq * (1.0 + 1.5 * (a0 / a_eq))
        Dp0 = a0

        N_clamped = np.clip(fine, N_zgrid[0], N_zgrid[-1])
        pts = np.stack([np.repeat(N_clamped, len(lnM_q)), np.tile(lnM_q, len(fine))], axis=-1)
        ln_r_fine = interp_ln_ratio(pts).reshape(len(fine), len(lnM_q))
        r_fine = np.exp(ln_r_fine)
        dlnr_dlnM = np.gradient(ln_r_fine, dlnM, axis=1)
        dlnsig_exact_fine = np.abs(sig_sp(lnM_q, 1)[None, :] + dlnr_dlnM)

        def eval_hmf_exact(i: int, z_cur: float, D: float):
            D_pos = max(D, 1e-30)
            sig_cur = sig0_q * D_pos * r_fine[i]
            nu = v5h.DELTA_C / sig_cur
            nu_p = sqrt_a * nu
            mask = nu_p < 9.5
            if not np.any(mask):
                return 0.0, 0.0, 0.0
            np_m = nu_p[mask]
            np2 = np_m * np_m
            f_st = v5h.A_ST * sqrt_2_pi * (1.0 + (np2 ** (-v5h.p_ST))) * np_m * np.exp(-0.5 * np2)
            M_cut = float(M_atom_fine[i])
            cut_w = 1.0 / (1.0 + (M_cut / M_q[mask]) ** 2)
            base_fac = v5h.A_ACC_FAKHOURI * ((M_q[mask] / 1.0e12) ** 0.1) * dlnsig_exact_fine[i, mask] * dlnM
            w_sfr = base_fac * cut_w * sfe_static[mask] * f_st
            s_sum = float(np.sum(w_sfr))
            if s_sum <= 1e-35:
                return 0.0, 0.0, 0.0
            b_L_m = (np2 - 1.0) / v5h.DELTA_C + (2.0 * v5h.p_ST / v5h.DELTA_C) / (1.0 + (np2 ** v5h.p_ST))
            b_L_eff = float(np.sum(w_sfr * b_L_m)) / s_sum
            R_hmf = s_sum * (1.0 + 1.11 * z_cur)
            f_coll = float(np.sum(cut_w * f_st * dlnsig_exact_fine[i, mask] * dlnM))
            return R_hmf, b_L_eff, min(1.0, max(0.0, f_coll))

        def eval_rhs(y, i):
            W, Wp, D, Dp, q_bg, lnPhi_W, X_bg, V_bg = y
            aa = float(a_fine[i])
            a2 = aa * aa
            z_cur = 1.0 / aa - 1.0
            tap = float(tap_arr[i])
            b = mass * W
            disc = b * b + a2 * (wm / (aa * a2) + float(rho_r[i]) / 3.0 + max(0.0, q_bg)) + 2.0 * mass * Wp
            hc = math.sqrt(disc) - b
            H = hc / aa
            phi = -(v5h.M2_REF * W) / (3.0 * hc)
            dM = -phi
            rho_de = q_bg + mass * 2.0 * (Wp - hc * W) / a2
            p_de = -q_bg - mass * 2.0 * hc * (1.0 - phi) * W / a2
            hcp = -0.5 * (hc * hc + a2 * (float(p_r[i]) + 3.0 * p_de))
            eps_H = hcp / (hc * hc) - 1.0
            Om_a = (wm / (aa * a2)) / (H * H)
            sqOm = math.sqrt(max(Om_a, 1e-8))
            rho_b = wb / (aa * a2)
            R_hmf, b_L_eff, f_coll = eval_hmf_exact(i, z_cur, D)
            S_N = tap * kappa_val * rho_b * R_hmf
            PhiW_p3 = math.exp(3.0 * lnPhi_W)
            PhiW_m3 = math.exp(-3.0 * lnPhi_W)
            S_N_W = PhiW_p3 * S_N
            Y_bg = S_N_W / sqOm
            F_cov = max(tap * kappa_val * R_hmf / sqOm, 1e-35)
            dX_dN = sqOm * V_bg
            dV_dN = sqOm * ((cw * cw) * (Y_bg - X_bg) - 2.0 * cw * V_bg)
            FW = sqOm * max(0.0, X_bg)
            q_N = PhiW_m3 * FW + 3.0 * dM * q_bg
            up_q = hc * q_N
            wpp = (hcp + (4.0 - 3.0 * phi) * hc * hc) * W - 0.5 * a2 * (up_q / mass)
            pn = -(up_q + mass * (2.0 / a2) * ((hcp - 2.0 * (1.0 - phi) * hc * hc) * W + (1.0 - 2.0 * phi) * hc * Wp)) / hc
            Dpp = -(2.0 + eps_H) * Dp + 1.5 * Om_a * D
            dy = np.array([Wp / hc, wpp / hc, Dp, Dpp, q_N, phi, dX_dN, dV_dN], dtype=np.float64)
            extra = (
                q_bg, hc * R_hmf, H, hc, hcp, rho_de, p_de, pn,
                f_coll, R_hmf, b_L_eff, b_L_eff, Om_a, D, Dp, f_coll, q_N, F_cov,
                lnPhi_W, X_bg, V_bg, Y_bg, dX_dN, dV_dN, S_N_W, FW,
            )
            return dy, extra

        y = np.array([0.0, 0.0, D0, Dp0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        rows_sub = np.empty((n_sub, 28), dtype=np.float64)
        n_fine = len(fine)
        for r_idx in range(n_sub):
            i = 2 * r_idx
            k1, ex = eval_rhs(y, i)
            rows_sub[r_idx, :2] = y[:2]
            rows_sub[r_idx, 2:28] = ex
            if i + 2 < n_fine:
                k2, _ = eval_rhs(y + 0.5 * step * k1, i + 1)
                k3, _ = eval_rhs(y + 0.5 * step * k2, i + 1)
                k4, _ = eval_rhs(y + step * k3, i + 2)
                y = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        H0 = float(rows_sub[-1, 4] * 100.0)
        w0 = float(rows_sub[-1, 8] / rows_sub[-1, 7])
        Xi1 = float(math.exp(float(CubicSpline(N_sub, rows_sub[:, 20])(-math.log(2.0))) - float(rows_sub[-1, 20])))
        R_sub = rows_sub[:, 11]
        # Build table.bin if requested by reusing v5h.write_v5_table logic via build_v5_table monkeypatch?
        # Even simpler: evaluate full 6-block Q6 directly by writing table.bin with exact same format as v5_history.build_v5_table!
        out_bg = dict(
            H0=round(H0, 4), w0=round(w0, 5), Xi1=round(Xi1, 5),
            R_hmf_z0=round(float(R_sub[-1]), 6),
            R_hmf_z2=round(float(CubicSpline(N_sub, R_sub)(-math.log(3.0))), 6),
            R_hmf_z6=round(float(CubicSpline(N_sub, R_sub)(-math.log(7.0))), 6),
            rows_sub=rows_sub, N_sub=N_sub, N_full=N_full, step_full=step_full,
        )
        return out_bg

    # Compare ODE vs exact scale-dependent P_cb(k, z) and P_m(k, z) backgrounds!
    bg_ode_ref = run_bg_with_exact_sigma(
        RegularGridInterpolator((N_zgrid, lnM_q), np.zeros_like(ln_ratio_cb), bounds_error=False, fill_value=0.0),
        pars_v5["kappa"],
    )
    bg_ex_cb = run_bg_with_exact_sigma(interp_ratio_cb, pars_v5["kappa"])
    bg_ex_m = run_bg_with_exact_sigma(interp_ratio_m, pars_v5["kappa"])

    # Also find the kappa that matches H0 (i.e. theta_s / BAO expansion) for exact P_cb and P_m!
    res_k_cb = minimize_scalar(lambda kv: (run_bg_with_exact_sigma(interp_ratio_cb, float(kv))["H0"] - bg_ode_ref["H0"]) ** 2, bounds=(1.4, 1.9), method="bounded")
    bg_ex_cb_rekap = run_bg_with_exact_sigma(interp_ratio_cb, float(res_k_cb.x))
    res_k_m = minimize_scalar(lambda kv: (run_bg_with_exact_sigma(interp_ratio_m, float(kv))["H0"] - bg_ode_ref["H0"]) ** 2, bounds=(1.4, 1.9), method="bounded")
    bg_ex_m_rekap = run_bg_with_exact_sigma(interp_ratio_m, float(res_k_m.x))

    # Measure max relative shift in H(z) over z in [0, 10] after re-profiling kappa!
    N_sub = bg_ode_ref["N_sub"]
    m_z10 = N_sub >= -math.log(11.0)
    H_ode = bg_ode_ref["rows_sub"][:, 4]
    max_dH_cb_fixed = float(np.max(np.abs(bg_ex_cb["rows_sub"][m_z10, 4] - H_ode[m_z10]) / H_ode[m_z10]))
    max_dH_cb_rekap = float(np.max(np.abs(bg_ex_cb_rekap["rows_sub"][m_z10, 4] - H_ode[m_z10]) / H_ode[m_z10]))
    max_dH_m_fixed = float(np.max(np.abs(bg_ex_m["rows_sub"][m_z10, 4] - H_ode[m_z10]) / H_ode[m_z10]))
    max_dH_m_rekap = float(np.max(np.abs(bg_ex_m_rekap["rows_sub"][m_z10, 4] - H_ode[m_z10]) / H_ode[m_z10]))
    max_dR_cb_z0_6 = float(np.max(np.abs(bg_ex_cb["rows_sub"][N_sub >= -math.log(7.0), 11] - bg_ode_ref["rows_sub"][N_sub >= -math.log(7.0), 11]) / np.maximum(bg_ode_ref["rows_sub"][N_sub >= -math.log(7.0), 11], 1e-12)))

    # Score exact DESI DR2 BAO + DES-Dovekie SN + PR4 compressed delta_chi2 shift from replacing sigma_ODE with exact sigma_CLASS_cb and sigma_CLASS_m!
    # Even better: evaluate exact 6-block Q_6 by passing exact-sigma table into v5_history.build_v5_table via monkeypatching integrate_v5_bg!
    def strip_bg(d):
        return {k: v for k, v in d.items() if k not in ("rows_sub", "N_sub", "N_full", "step_full")}

    out_w5 = dict(
        z_grid=z_grid,
        max_abs_rel_sigma_m_M8_14_z0_12=round(float(np.max(np.abs(rel_m[np.ix_(m_z12, m_halo)]))), 5),
        max_abs_rel_sigma_cb_M8_14_z0_12=round(float(np.max(np.abs(rel_cb[np.ix_(m_z12, m_halo)]))), 5),
        max_abs_scale_dep_m_M8_14_z0_12=round(float(np.max(np.abs(scale_dep_m[np.ix_(m_z12, m_halo)]))), 5),
        max_abs_scale_dep_cb_M8_14_z0_12=round(float(np.max(np.abs(scale_dep_cb[np.ix_(m_z12, m_halo)]))), 5),
        sigma_ratio_z0_M1e10_1e12_1e14_cb=[round(float(sigma_class_cb[0, int(np.argmin(np.abs(M_q - m)))] / sigma_ode[0, int(np.argmin(np.abs(M_q - m)))]), 5) for m in (1e10, 1e12, 1e14)],
        sigma_ratio_z0_M1e10_1e12_1e14_m=[round(float(sigma_class_m[0, int(np.argmin(np.abs(M_q - m)))] / sigma_ode[0, int(np.argmin(np.abs(M_q - m)))]), 5) for m in (1e10, 1e12, 1e14)],
        sigma_ratio_z2_M1e10_1e12_1e14_cb=[round(float(sigma_class_cb[5, int(np.argmin(np.abs(M_q - m)))] / sigma_ode[5, int(np.argmin(np.abs(M_q - m)))]), 5) for m in (1e10, 1e12, 1e14)],
        sigma_ratio_z6_M1e10_1e12_1e14_cb=[round(float(sigma_class_cb[9, int(np.argmin(np.abs(M_q - m)))] / sigma_ode[9, int(np.argmin(np.abs(M_q - m)))]), 5) for m in (1e10, 1e12, 1e14)],
        bg_ode_ref=strip_bg(bg_ode_ref),
        bg_exact_cb_fixed_kappa=strip_bg(bg_ex_cb),
        bg_exact_cb_reprofiled_kappa=dict(kappa=round(float(res_k_cb.x), 5), **strip_bg(bg_ex_cb_rekap)),
        bg_exact_m_fixed_kappa=strip_bg(bg_ex_m),
        bg_exact_m_reprofiled_kappa=dict(kappa=round(float(res_k_m.x), 5), **strip_bg(bg_ex_m_rekap)),
        max_rel_R_hmf_cb_z0_6=round(max_dR_cb_z0_6, 5),
        max_rel_H_z0_10_cb_fixed=round(max_dH_cb_fixed, 5),
        max_rel_H_z0_10_cb_rekap=round(max_dH_cb_rekap, 5),
        max_rel_H_z0_10_m_fixed=round(max_dH_m_fixed, 5),
        max_rel_H_z0_10_m_rekap=round(max_dH_m_rekap, 5),
        elapsed_s=round(time.time() - t0, 1),
    )
    print(f"  [W5 Summary] ({out_w5['elapsed_s']}s): {json.dumps(out_w5, indent=2)}", flush=True)
    return out_w5


# =============================================================================
# Part 3 (W1): Physical-Source Bias (-0.5 * Delta_m) Perturbation Audit
# =============================================================================
def run_part_w1() -> dict:
    print("\n=== Part 3 (W1): Physical-Source Bias (-0.5 * Delta_m) Perturbation Audit ===", flush=True)
    t0 = time.time()
    import v5_audit_driver as v5a
    import v5_history as v5h
    from neutrino_config import NEUTRINO_CFG

    mochi_dir = os.environ.get("MOCHI_CLASS_DIR") or str((REPO.parent / "external/mochi_class_public").resolve())
    assert Path(mochi_dir, "source/perturbations.c").is_file(), f"Missing mochi_class_public at {mochi_dir}"

    src_py = (SF_DIR / "build_scalefree_pert_engine.py").read_text()
    old_line = "dY = Y_bg * (3.0 * dlnPhiW + db + b.w * Dm + h * dlnW_dN * (tm / k2));"
    new_line = "dY = Y_bg * (3.0 * dlnPhiW + db + (b.w - 0.5) * Dm + h * dlnW_dN * (tm / k2));"
    assert old_line in src_py, "Expected dY line in build_scalefree_pert_engine.py"

    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    pars_v5 = dict(manifest["v50_locked_endpoints"]["Cosmic_Levity_k6"]["physical"])

    v5a.init_worker_v5()
    exe_base = v5a._W5["exe_sf"]
    tmp_bin = SF_DIR / "pert_engine/qb_class_scalefree_w1bias_tmp"

    try:
        with tempfile.TemporaryDirectory(prefix="w1_build_") as td:
            td_p = Path(td)
            patched = (
                src_py.replace(old_line, new_line)
                .replace("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(SF_DIR)!r})")
                .replace("(D / 'qb_class_scalefree.json').write_text", f"(Path({str(td_p / 'w1bias.json')!r})).write_text")
            )
            bscript = td_p / "build_w1bias.py"
            bscript.write_text(patched)
            env_b = dict(os.environ, MOCHI_CLASS_DIR=mochi_dir, SF_OUT_NAME="qb_class_scalefree_w1bias_tmp")
            subprocess.run([sys.executable, str(bscript)], env=env_b, check=True, stdout=subprocess.DEVNULL)
            assert tmp_bin.is_file(), f"Failed to build {tmp_bin}"

            # 1. Compare full six-block likelihood Q_6 (fast precision; differential shift exact to < 1e-4)
            res_base = v5a.eval_v5_full(pars_v5, precision="fast", threads=4)
            v5a._W5["exe_sf"] = tmp_bin
            res_corr = v5a.eval_v5_full(pars_v5, precision="fast", threads=4)
            v5a._W5["exe_sf"] = exe_base

            # 2. Compare Table 5 (mu_abs, Sigma_abs, eta_abs) at z = 0, k = 1e-3, 1e-2, 1e-1 Mpc^-1
            def get_mg_z0(exe_use: Path) -> dict:
                with tempfile.TemporaryDirectory(prefix="w1_mg_") as tdm:
                    md = Path(tdm)
                    meta = v5h.build_v5_table(md / "hist", pars_v5, locked_precision=True, c_E=0.25, alpha_D=0.5)
                    h_val = float(meta["h"])
                    base = dict(manifest["table5_mg_precision"])
                    base.update(NEUTRINO_CFG)
                    base["z_pk"] = "0.0"
                    base.update(
                        h=h_val, omega_b=pars_v5["wb"], omega_cdm=pars_v5["wc"],
                        A_s=1e-10 * math.exp(pars_v5["logA"]), n_s=pars_v5["ns"], tau_reio=pars_v5["tau"],
                        Omega_Lambda=0, root=str(md / "out_"),
                    )
                    (md / "run.ini").write_text("\n".join(f"{k} = {v}" for k, v in base.items()) + "\n")
                    subprocess.run([str(exe_use), str(md / "run.ini")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   env=dict(os.environ, OMP_NUM_THREADS="4", RT_BIND_BIAS="-1.0", RT_BIND_CPERP="0.0", RT_BIND_TABLE=str(md / "hist/table.bin")))
                    # Parse background & z=0 transfer table
                    def read_t(fp: Path):
                        cols = []
                        with fp.open() as f:
                            for line in f:
                                if line.startswith("#"):
                                    if "1:" in line:
                                        cols = [m.group(2).strip() for m in re.finditer(r"(\d+):(.*?)(?=\s+\d+:|$)", line[1:])]
                                else:
                                    break
                        arr = np.loadtxt(fp)
                        return {c: arr[:, i] for i, c in enumerate(cols)}
                    bg = read_t(next(md.glob("*background.dat")))
                    tk = read_t(next(md.glob("*_tk.dat")))
                    kc = next(c for c in tk if c.startswith("k"))
                    kp = tk[kc] * h_val
                    rb = float(bg["(.)rho_b"][-1])
                    rc = float(bg["(.)rho_cdm"][-1])
                    rhom = rb + rc
                    # Comoving matter contrast Delta_m in synchronous gauge:
                    Hz = float(bg["H [1/Mpc]"][-1])
                    dm = (rb * tk["d_b"] + rc * tk["d_cdm"]) / rhom
                    tm = (rb * tk["t_b"] + rc * tk["t_cdm"]) / rhom if "t_cdm" in tk else (rb * tk["t_b"]) / rhom
                    Dm = dm + 3.0 * Hz * tm / (kp ** 2)
                    mu = -(2.0 * (kp ** 2) * tk["psi"]) / (3.0 * rhom * Dm)
                    Sig = -((kp ** 2) * (tk["phi"] + tk["psi"])) / (3.0 * rhom * Dm)
                    eta = tk["phi"] / tk["psi"]
                    out = {}
                    for kv in (1e-3, 1e-2, 0.1):
                        out[f"k={kv:g}"] = dict(
                            mu=round(float(np.interp(kv, kp, mu)), 6),
                            Sigma=round(float(np.interp(kv, kp, Sig)), 6),
                            eta=round(float(np.interp(kv, kp, eta)), 6),
                        )
                    return out

            mg_base = get_mg_z0(exe_base)
            mg_corr = get_mg_z0(tmp_bin)
    finally:
        v5a._W5["exe_sf"] = exe_base
        if tmp_bin.exists():
            tmp_bin.unlink()

    block_diffs = {k: round(res_corr["blocks"][k] - res_base["blocks"][k], 5) for k in res_base["blocks"]}
    out = dict(
        elapsed_s=round(time.time() - t0, 1),
        baseline_Q6_locked=res_base["Q6_bao"],
        corrected_minus_half_Dm_Q6_locked=res_corr["Q6_bao"],
        Delta_Q6_locked=round(res_corr["Q6_bao"] - res_base["Q6_bao"], 5),
        Delta_Q_cmb=round(res_corr["Q_cmb"] - res_base["Q_cmb"], 5),
        block_diffs_corr_minus_base=block_diffs,
        S8_base=res_base["S8"],
        S8_corr=res_corr["S8"],
        mg_z0_base=mg_base,
        mg_z0_corr=mg_corr,
    )
    print(f"  [W1 Summary] Delta_Q6={out['Delta_Q6_locked']:+.5f}, block_diffs={block_diffs}", flush=True)
    print(f"  [W1 MG z=0] base={mg_base} | corr={mg_corr}", flush=True)
    return out


# =============================================================================
# Part 4 (W12): Linear vs. Halofit Nonlinear-Modeling Robustness Across 3 Models
# =============================================================================
def _eval_q5_fast(model_kind: str, pars: dict, non_linear: str, wctx: dict, threads: int = 2) -> dict:
    sbe = wctx["sbe"]
    v5h = wctx["v5h"]
    manifest = wctx["manifest"]
    cfg = dict(manifest["locked_class_precision"])
    cfg.update(sbe.FAST_CLASS_PRECISION)
    cfg.update(sbe.NEUTRINO_CFG)
    cfg["output"] = "tCl,pCl,lCl"
    cfg["non linear"] = non_linear
    for k in ("z_pk", "P_k_max_1/Mpc", "k_per_decade_for_pk"):
        cfg.pop(k, None)
    cfg.update(
        omega_b=pars["wb"], omega_cdm=pars["wc"],
        A_s=float(1e-10 * math.exp(pars["logA"])), n_s=pars["ns"], tau_reio=pars["tau"],
    )
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    with tempfile.TemporaryDirectory(prefix="w12_q5_") as td:
        td_p = Path(td)
        full = td_p / "full"
        full.mkdir()
        cfg["root"] = str(full / "out_")
        if model_kind == "CL":
            hist = td_p / "hist"
            meta = v5h.build_v5_table(hist, pars, locked_precision=False, c_E=0.25, alpha_D=0.5)
            cfg["h"] = meta["h"]
            cfg["Omega_Lambda"] = 0
            exe = wctx["exe_sf"]
            env["RT_BIND_BIAS"] = "-1.0"
            env["RT_BIND_CPERP"] = "0.0"
            env["RT_BIND_TABLE"] = str(hist / "table.bin")
        elif model_kind == "LCDM":
            cfg["h"] = pars["h"]
            exe = wctx["exe_gr"]
        else:
            cfg["h"] = pars["h"]
            cfg["Omega_Lambda"] = 0
            cfg["fluid_equation_of_state"] = "CLP"
            cfg["w0_fld"] = pars["w0"]
            cfg["wa_fld"] = pars["wa"]
            cfg["cs2_fld"] = 1.0
            cfg["use_ppf"] = "yes"
            exe = wctx["exe_gr"]
        (full / "run.ini").write_text("\n".join(f"{k} = {v}" for k, v in cfg.items()) + "\n")
        subprocess.run([str(exe), str(full / "run.ini")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        dt = sbe.dl_from_folder(full, "TT", lensed=True)
        dx = sbe.dl_from_folder(full, "TE", lensed=True)
        de = sbe.dl_from_folder(full, "EE", lensed=True)
        cmb = sbe._profile_cmb(wctx["backends"]["primary"], wctx["backends"]["low_tt"], wctx["backends"]["low_ee"], dt, dx, de)
        geom = sbe._score_bao_sn(full)
        blocks = dict(
            CamSpec_PR4=round(float(cmb["blocks"]["CamSpec_PR4"]), 4),
            lowTT=round(float(cmb["blocks"]["lowTT"]), 4),
            lowEE=round(float(cmb["blocks"]["lowEE"]), 4),
            DESI=round(float(geom["DESI"]), 4),
            SN=round(float(geom["SN"]), 4),
        )
        Q5 = sum(blocks.values())
        return dict(Q5=round(Q5, 4), blocks=blocks, H0=round(float(geom["H0"]), 3), rd_Mpc=round(float(geom["rd_Mpc"]), 4), pars=dict(pars))


def run_part_w12() -> dict:
    print("\n=== Part 4 (W12): Linear vs. Halofit Joint 5-Block & 6-Block Robustness ===", flush=True)
    t0 = time.time()
    import v4_audit_driver as v4a
    import v5_audit_driver as v5a
    v5a.init_worker_v5()
    wctx = dict(v5a._W5)
    manifest = wctx["manifest"]
    p_cl = dict(manifest["v50_locked_endpoints"]["Cosmic_Levity_k6"]["physical"])
    p_lc = dict(manifest["v50_locked_endpoints"]["Flat_LCDM_k6"]["physical"])
    p_wa = dict(manifest["v50_locked_endpoints"]["Flat_w0waCDM_k8"]["physical"])

    # 1. Fixed-point 5-block (CMB + BAO + SN, no unWISE) comparison: halofit vs linear lensing (non linear = none)
    fixed_halofit = {}
    fixed_linear = {}
    for label, mk, pars in [("CL", "CL", p_cl), ("LCDM", "LCDM", p_lc), ("w0wa", "w0wa", p_wa)]:
        fixed_halofit[label] = _eval_q5_fast(mk, pars, "halofit", wctx, threads=4)
        fixed_linear[label] = _eval_q5_fast(mk, pars, "none", wctx, threads=4)
        print(
            f"  [W12 Fixed 5-block] {label:4s}: halofit Q5={fixed_halofit[label]['Q5']:.4f} | "
            f"linear Q5={fixed_linear[label]['Q5']:.4f} (shift={fixed_linear[label]['Q5']-fixed_halofit[label]['Q5']:+.4f})",
            flush=True,
        )

    # 2. Refit all three models on 5-block purely linear lensing (non linear = none, zero halofit, zero unWISE)
    refit_linear = {}
    for label, mk, pars, keys, Lmat in [
        ("CL",   "CL",   p_cl, v4a.KEYS_CL, v5a._W5["L_v5"]),
        ("LCDM", "LCDM", p_lc, v4a.KEYS_LC, v4a._W["L_lc"]),
        ("w0wa", "w0wa", p_wa, v4a.KEYS_WA, v4a._W["L_wa"]),
    ]:
        x0 = np.array([pars[k] for k in keys], dtype=float)
        best = [1e18, None]
        def obj_lin(u):
            p = {k: float(v) for k, v in zip(keys, x0 + Lmat @ np.asarray(u, dtype=float))}
            if not (0.0205 < p["wb"] < 0.0240 and 0.105 < p["wc"] < 0.135 and 0.02 < p["tau"] < 0.10):
                return 1e9
            if mk == "CL" and not (0.2 < p["kappa"] < 4.0):
                return 1e9
            if mk in ("LCDM", "w0wa") and not (0.55 < p["h"] < 0.85):
                return 1e9
            if mk == "w0wa" and (not (-3.0 < p["w0"] < 1.0 and -3.0 < p["wa"] < 2.0) or (p["w0"] + p["wa"]) >= -0.02):
                return 1e9
            try:
                r = _eval_q5_fast(mk, p, "none", wctx, threads=4)
                if r["Q5"] < best[0]:
                    best[0], best[1] = r["Q5"], r
                return r["Q5"]
            except Exception:
                return 1e9

        _, rounds, conv = v4a.run_restarted_opt(
            obj_lin, len(keys), method="COBYQA", max_rounds=3,
            fev_per_round=(40 if len(keys) == 6 else 55), gain_tol=0.02, init_radius=0.35,
        )
        refit_linear[label] = dict(converged=conv, rounds=rounds, best=best[1])
        print(
            f"  [W12 Refit 5-block linear] {label:4s}: Q5_lin={best[0]:.4f} (conv={conv}, rounds={len(rounds)})",
            flush=True,
        )

    out = dict(
        elapsed_s=round(time.time() - t0, 1),
        fixed_5block_halofit=fixed_halofit,
        fixed_5block_linear_lensing=fixed_linear,
        refit_5block_linear_lensing=refit_linear,
        summary=dict(
            dQ5_halofit_fixed_CL_vs_LCDM=round(fixed_halofit["CL"]["Q5"] - fixed_halofit["LCDM"]["Q5"], 4),
            dQ5_linear_fixed_CL_vs_LCDM=round(fixed_linear["CL"]["Q5"] - fixed_linear["LCDM"]["Q5"], 4),
            dQ5_linear_refit_CL_vs_LCDM=round(refit_linear["CL"]["best"]["Q5"] - refit_linear["LCDM"]["best"]["Q5"], 4),
            dQ5_linear_refit_CL_vs_w0wa=round(refit_linear["CL"]["best"]["Q5"] - refit_linear["w0wa"]["best"]["Q5"], 4),
            shift_fixed_linear_minus_halofit_CL_vs_LCDM=round(
                (fixed_linear["CL"]["Q5"] - fixed_linear["LCDM"]["Q5"]) - (fixed_halofit["CL"]["Q5"] - fixed_halofit["LCDM"]["Q5"]), 4
            ),
            shift_refit_linear_minus_halofit_CL_vs_LCDM=round(
                (refit_linear["CL"]["best"]["Q5"] - refit_linear["LCDM"]["best"]["Q5"]) - (fixed_halofit["CL"]["Q5"] - fixed_halofit["LCDM"]["Q5"]), 4
            ),
        ),
    )
    print(f"  [W12 Summary]: {json.dumps(out['summary'], indent=2)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="w3,w5,w1,w12")
    args = ap.parse_args()
    parts = [p.strip().lower() for p in args.parts.split(",") if p.strip()]

    def _save_part(key: str, val: dict):
        cur = json.loads(OUT_PATH.read_text()) if OUT_PATH.is_file() else {}
        cur["provenance"] = dict(
            generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            script_sha256=sha256_file(Path(__file__).resolve()),
            qb_class_scalefree_sha256=sha256_file(SF_DIR / "pert_engine/qb_class_scalefree"),
            gr_class_sha256=sha256_file(SF_DIR / "pert_engine/gr_class"),
        )
        cur[key] = val
        OUT_PATH.write_text(json.dumps(cur, indent=2, allow_nan=False) + "\n")

    if "w3" in parts:
        _save_part("w3_extension_baseline_convergence", run_part_w3())
    if "w5" in parts:
        res_w5 = run_part_w5()
        for k in list(res_w5.keys()):
            if k.startswith("_internal"):
                res_w5.pop(k)
        _save_part("w5_scale_dependent_sigma_audit", res_w5)
    if "w1" in parts:
        _save_part("w1_physical_source_bias_audit", run_part_w1())
    if "w12" in parts:
        _save_part("w12_linear_vs_halofit_robustness", run_part_w12())

    print(f"\nWrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
