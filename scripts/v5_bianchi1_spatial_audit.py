#!/usr/bin/env python3
"""Exact Nonlinear Axisymmetric Bianchi I Spatial-Vector Analysis & Covariant c_perp Stabilization
for Cosmic Levity v5.0 (addressing Jiajun Zhou's Bianchi I spatial-mode analysis).

Self-contained (zero external scratch dependencies):
  1. Verifies exact nonlinear Bianchi I covariant identities & BOTH positive-shear rational fixed
     points at c_perp = 0 (stable big-rip singularity node at sigma/H = 5/9 & saddle at sigma/H = 1/2).
  2. Computes exact proper-time big-rip singularity times H_0 * t_s (and Gyr) for B_0/H_0 seeds at c_perp = 0.
  3. Integrates early-universe linear spatial-mode growth b(z) = B(z)/H(z) from z = 1100 to z = 0
     on the live v5.0 background (with the galaxy-formation source active) across c_perp in [0, 1].
  4. Maps the exact nonlinear basin-of-attraction boundary B_0/H_0 (for sigma_0 = 0 and sigma_0 = 0.5)
     across c_perp in {0.00, 0.30, 0.35, 0.50, 0.75, 1.00}.
  5. Evaluates the native fixed-sign CLASS 6-block likelihood & z = 0 (mu, Sigma, eta) across
     c_perp in {0.00, 0.25, 0.50, 0.75, 1.00} on the certified single binary.

Writes: receipts/V50_K6_BIANCHI1_SPATIAL_AUDIT.json
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

REPO = Path(__file__).resolve().parent.parent
SF_DIR = REPO / "native_class/k5_scalefree"
RECEIPTS = REPO / "receipts"
for _p in (str(REPO), str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans"), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v5_history as v5h


def verify_exact_identities(c_E: float = 0.25) -> dict:
    """Verify exact covariant Bianchi I identity dC/dt = 0 and BOTH positive-shear rational
    fixed points at c_E = 1/4, c_perp = 0."""
    rng = np.random.default_rng(20261208)
    max_dc = 0.0
    for _ in range(50):
        H = rng.uniform(0.5, 2.5)
        sig = rng.uniform(-0.4, 0.4) * H
        A0 = rng.uniform(-0.8, 0.8) * H
        B = rng.uniform(-1.5, 1.5) * H
        q = rng.uniform(0.1, 3.0) * H * H
        rm = rng.uniform(0.0, 2.0) * H * H
        c_perp = rng.uniform(0.0, 1.0)
        Adot0 = 0.5 * (3.0 * H * H - 3.0 * sig * sig - rm - 3.0 * q + 2.0 * B * B)
        H1, H2 = H - 2.0 * sig, H + sig
        p1 = -(3.0 * q + 2.0 * H1 * A0 + 2.0 * A0 * A0)
        p2 = -(3.0 * q + 2.0 * H2 * A0 + 2.0 * A0 * A0 - 2.0 * B * B)
        Hdot = -0.5 * (3.0 * H * H + 3.0 * sig * sig + (p1 + 2.0 * p2) / 3.0)
        sigdot = -(3.0 * H + 2.0 * A0) * sig + (2.0 / 3.0) * B * B
        Bdot = (((1.0 - c_E) * H1 - 3.0 * c_perp * H + 2.0 * A0) / (1.0 + c_E)) * B
        qdot = 3.0 * A0 * q
        rmdot = -3.0 * H * rm
        rho_eff = 3.0 * q + 2.0 * Adot0 - 2.0 * B * B
        Addot0 = 0.5 * (-3.0 * qdot + 4.0 * B * Bdot - 3.0 * H * rho_eff - H1 * p1 - 2.0 * H2 * p2)
        dC_dt = abs(6.0 * H * Hdot - (6.0 * sig * sigdot + rmdot + 3.0 * qdot + 2.0 * Addot0 - 4.0 * B * Bdot))
        max_dc = max(max_dc, dC_dt)
    assert max_dc < 1e-12, f"Bianchi identity residual too large: {max_dc}"

    def check_fp(sig_fp, dM_fp, B2_fp, y_fp, eps_fp):
        H1_fp = 1.0 - 2.0 * sig_fp
        res_B = abs((((1.0 - c_E) * H1_fp + 2.0 * dM_fp) / (1.0 + c_E)) - eps_fp)
        res_sig = abs((-(3.0 + 2.0 * dM_fp) * sig_fp + (2.0 / 3.0) * B2_fp) - eps_fp * sig_fp)
        res_fried = abs(3.0 - (3.0 * sig_fp**2 + y_fp + 2.0 * eps_fp * dM_fp - 2.0 * B2_fp))
        res_ray = abs((-3.0 * sig_fp**2 - (eps_fp * dM_fp - dM_fp) + dM_fp**2 + B2_fp / 3.0) - eps_fp)
        res_q = abs(3.0 * dM_fp - 2.0 * eps_fp)
        return max(res_B, res_sig, res_fried, res_ray, res_q)

    # Fixed point 1 (stable node in e-folds -> finite-time big-rip singularity H = 1/(t_s - t))
    res1 = check_fp(5.0 / 9.0, 2.0 / 3.0, 40.0 / 9.0, 260.0 / 27.0, 1.0)
    assert res1 < 1e-14, f"Fixed point 1 residual: {res1}"
    # Fixed point 2 (rational positive-shear saddle, eps_H = 0)
    res2 = check_fp(0.5, 0.0, 9.0 / 4.0, 27.0 / 4.0, 0.0)
    assert res2 < 1e-14, f"Fixed point 2 residual: {res2}"

    return dict(
        max_bianchi_identity_err=max_dc,
        exact_anisotropic_hair_fixed_point_cE025=dict(
            stability="stable_node_finite_time_big_rip_singularity",
            sigma_over_H="5/9",
            sigma_over_H_num=round(5.0 / 9.0, 8),
            delta_M="2/3",
            delta_M_num=round(2.0 / 3.0, 8),
            B_over_H="2*sqrt(10)/3",
            B_over_H_num=round(math.sqrt(40.0 / 9.0), 8),
            H1_over_H="-1/9",
            H2_over_H="14/9",
            eps_H_Hdot_over_H2="+1",
            three_q_over_H2="260/27",
            max_algebraic_residual=res1,
        ),
        second_rational_fixed_point_saddle_cE025=dict(
            stability="saddle_one_unstable_mode",
            sigma_over_H="1/2",
            delta_M="0",
            B_over_H="3/2",
            H1_over_H="0",
            H2_over_H="3/2",
            eps_H_Hdot_over_H2="0",
            three_q_over_H2="27/4",
            max_algebraic_residual=res2,
        ),
    )


def integrate_bianchi1(
    init: dict,
    sig0_H0: float,
    B0_H0: float,
    c_E: float = 0.25,
    c_perp: float = 0.0,
    N_end: float = 25.0,
    t_max: float = 400.0,
    stop_on_blowup: bool = False,
) -> dict:
    """Integrate the exact nonlinear axisymmetric Bianchi I ODE system in proper time (H_0 * t)."""
    H0 = 1.0
    Om0, dM0, q0_H02 = float(init["Om0"]), float(init["dM0"]), float(init["q0_over_H02"])
    sig0, B0, A0_0 = sig0_H0 * H0, B0_H0 * H0, dM0 * H0
    rm0, q0 = 3.0 * Om0, q0_H02
    Adot0_0 = 0.5 * (3.0 - 3.0 * sig0**2 - rm0 - 3.0 * q0 + 2.0 * B0**2)
    y0 = np.array([0.0, H0, sig0, A0_0, Adot0_0, B0, q0, rm0], dtype=np.float64)

    def rhs(t, y):
        N, H, sig, A0, Adot0, B, q, rm = y
        H1, H2 = H - 2.0 * sig, H + sig
        p1 = -(3.0 * q + 2.0 * H1 * A0 + 2.0 * A0 * A0)
        p2 = -(3.0 * q + 2.0 * H2 * A0 + 2.0 * A0 * A0 - 2.0 * B * B)
        Hdot = -0.5 * (3.0 * H * H + 3.0 * sig * sig + (p1 + 2.0 * p2) / 3.0)
        sigdot = -(3.0 * H + 2.0 * A0) * sig + (2.0 / 3.0) * B * B
        Bdot = (((1.0 - c_E) * H1 - 3.0 * c_perp * H + 2.0 * A0) / (1.0 + c_E)) * B
        qdot = 3.0 * A0 * q
        rmdot = -3.0 * H * rm
        rho_eff = 3.0 * q + 2.0 * Adot0 - 2.0 * B * B
        Addot0 = 0.5 * (-3.0 * qdot + 4.0 * B * Bdot - 3.0 * H * rho_eff - H1 * p1 - 2.0 * H2 * p2)
        return [H, Hdot, sigdot, Adot0, Addot0, Bdot, qdot, rmdot]

    def ev_Nend(t, y): return y[0] - N_end
    ev_Nend.terminal = True; ev_Nend.direction = 1

    def ev_recollapse(t, y): return y[1] - 1e-7
    ev_recollapse.terminal = True; ev_recollapse.direction = -1

    def ev_blowup(t, y): return y[1] - 1e6
    ev_blowup.terminal = True; ev_blowup.direction = 1

    events = [ev_recollapse, ev_blowup] if stop_on_blowup else [ev_Nend, ev_recollapse, ev_blowup]
    step_cap = np.inf if t_max > 500.0 else 0.25
    sol = solve_ivp(rhs, (0.0, t_max), y0, method="Radau", rtol=1e-10, atol=1e-12, events=events, max_step=step_cap)
    N_arr, H_arr, sig_arr, A0_arr, Adot0_arr, B_arr, q_arr, rm_arr = sol.y
    C_res = np.abs(3.0 * H_arr**2 - (3.0 * sig_arr**2 + rm_arr + 3.0 * q_arr + 2.0 * Adot0_arr - 2.0 * B_arr**2)) / np.maximum(3.0 * H_arr**2, 1e-12)
    sig_H = sig_arr / np.maximum(H_arr, 1e-12)
    B_H = B_arr / np.maximum(H_arr, 1e-12)
    dM_arr = A0_arr / np.maximum(H_arr, 1e-12)

    recollapsed = len(sol.t_events[0 if stop_on_blowup else 1]) > 0
    blew_up = len(sol.t_events[1 if stop_on_blowup else 2]) > 0
    if recollapsed:
        outcome = "recollapse"
    elif blew_up or (abs(sig_H[-1] - 5.0 / 9.0) < 0.05 and abs(B_H[-1] - math.sqrt(40.0 / 9.0)) < 0.2):
        outcome = "big_rip_singularity"
    elif abs(sig_H[-1]) < 1e-2 and abs(B_H[-1]) < 1e-2 and abs(dM_arr[-1]) < 1e-2 and H_arr[-1] > 1e-7:
        outcome = "de_Sitter"
    else:
        outcome = "evolving"

    # Estimate finite-time singularity proper time t_s = t_end + 1/H_end when on Hdot = H^2 branch
    t_end = float(sol.t[-1])
    t_sing_est = (t_end + 1.0 / float(H_arr[-1])) if outcome == "big_rip_singularity" else (t_end if recollapsed else None)

    return dict(
        c_E=c_E, c_perp=c_perp,
        r_plus_deSitter=round((1.0 - c_E - 3.0 * c_perp) / (1.0 + c_E), 4),
        sig0_H0=sig0_H0, B0_H0=B0_H0,
        outcome=outcome,
        H0_t_end=round(t_end, 4),
        H0_t_sing_est=round(t_sing_est, 4) if t_sing_est is not None else None,
        N_end=round(float(N_arr[-1]), 4),
        H_end_over_H0=float(H_arr[-1]),
        sig_over_H_end=round(float(sig_H[-1]), 6),
        B_over_H_end=round(float(B_H[-1]), 6),
        dM_end=round(float(dM_arr[-1]), 6),
        H1_over_H_end=round(float(1.0 - 2.0 * sig_H[-1]), 6),
        min_shear_damping_3_plus_2dM=round(float(np.min(3.0 + 2.0 * dM_arr)), 5),
        max_friedmann_err=float(np.max(C_res)),
    )


def compute_early_universe_growth(pars_v5: dict, c_E: float = 0.25) -> dict:
    """Integrate exact linear spatial-mode ratio b = B/H from z = 1100 to z = 0 on the live v5.0
    background (source active!) using:
      d(ln b)/dN = [(1 - c_E) - 3 c_perp + 2 delta_M(N)] / (1 + c_E) - eps_H(N).
    Also reports analytical radiation-era (eps_H = -2) and matter-era (eps_H = -3/2) growth exponents."""
    N_bg, rows_bg, _ = v5h.integrate_v5_bg(pars_v5, cw_wff=v5h.CW_VIR, locked_precision=False)
    W_bg, hc_bg, hcp_bg = rows_bg[:, 0], rows_bg[:, 5], rows_bg[:, 6]
    dM_bg = v5h.M2_REF * W_bg / (3.0 * hc_bg)
    eps_H = hcp_bg / (hc_bg ** 2) - 1.0
    m = N_bg >= -math.log(1101.0)
    N_m, dM_m, eps_m = N_bg[m], dM_bg[m], eps_H[m]
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

    out = {}
    for cp in (0.00, 0.25, 0.50, 0.75, 1.00):
        slope_rad = ((1.0 - c_E) - 3.0 * cp) / (1.0 + c_E) + 2.0
        slope_mat = ((1.0 - c_E) - 3.0 * cp) / (1.0 + c_E) + 1.5
        slope_ds  = ((1.0 - c_E) - 3.0 * cp) / (1.0 + c_E)
        dlnb_dN = ((1.0 - c_E) - 3.0 * cp + 2.0 * dM_m) / (1.0 + c_E) - eps_m
        ln_ratio_1100 = float(_trapz(dlnb_dN, N_m))
        out[f"c_perp={cp:.2f}"] = dict(
            c_perp=cp,
            dlnb_dN_radiation=round(slope_rad, 4),
            dlnb_dN_matter=round(slope_mat, 4),
            dlnb_dN_deSitter=round(slope_ds, 4),
            b0_over_b_z1100=float(math.exp(ln_ratio_1100)),
            log10_growth_z1100_to_0=round(ln_ratio_1100 / math.log(10.0), 3),
        )
    return out


def compute_basin_boundaries(init: dict, c_E: float = 0.25) -> dict:
    """Bisect critical initial seed B_0/H_0 separating genuine isotropic de Sitter relaxation
    from finite-time recollapse using long-horizon integrations (t_max = 25,000 H_0^-1) and
    requiring outcome == 'de_Sitter' (not merely 'not recollapsed'). Also maps signed-shear
    boundaries at c_perp = 0.50 and c_perp = 0.00 big-rip/recollapse edges."""
    out = {}
    t_long = 25000.0
    for cp in (0.30, 0.35, 0.50, 0.75, 1.00):
        lo, hi = 0.5, 4.0
        n_req = 70.0 if cp <= 0.35 else 30.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            r = integrate_bianchi1(init, 0.0, mid, c_E=c_E, c_perp=cp, N_end=n_req, t_max=t_long)
            if r["outcome"] == "de_Sitter":
                lo = mid
            else:
                hi = mid
        out[f"c_perp={cp:.2f}_sig0=0"] = round(0.5 * (lo + hi), 3)

    # Signed-shear basin boundaries at c_perp = 0.50
    for s0, tag in ((+0.50, "+0.50"), (-0.50, "-0.50"), (+0.25, "+0.25"), (-0.25, "-0.25")):
        lo, hi = 0.05, 3.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            r = integrate_bianchi1(init, s0, mid, c_E=c_E, c_perp=0.50, N_end=25.0, t_max=t_long)
            if r["outcome"] == "de_Sitter":
                lo = mid
            else:
                hi = mid
        out[f"c_perp=0.50_sig0={tag}"] = round(0.5 * (lo + hi), 3)
    # Keep legacy key pointing to positive shear (+0.50)
    out["c_perp=0.50_sig0=0.50"] = out["c_perp=0.50_sig0=+0.50"]

    # At c_perp = 0: critical B_0/H_0 separating finite-time big-rip from recollapse across sigma_0/H_0 >= 0
    for s0 in (0.0, 0.10, 0.20, 0.30):
        lo, hi = 0.1, 2.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            r = integrate_bianchi1(init, s0, mid, c_E=c_E, c_perp=0.0, N_end=25.0, t_max=1000.0, stop_on_blowup=True)
            if r["outcome"] == "big_rip_singularity":
                lo = mid
            else:
                hi = mid
        key = "c_perp=0.00_sig0=0_bigrip_vs_recollapse" if s0 == 0.0 else f"c_perp=0.00_sig0=+{s0:.2f}_bigrip_vs_recollapse"
        out[key] = round(0.5 * (lo + hi), 3)
    return out


def compute_hinf_audit(init: dict, c_E: float = 0.25) -> dict:
    """Record asymptotic de Sitter Hubble rate H_inf / H_0 across seeds inside the c_perp = 0.50 basin
    (demonstrating strong seed dependence and charge erasure near the basin boundary)."""
    seeds = [
        ("FLRW_0_0",               0.00, 0.00, 0.00),
        ("cp050_sig0_B1p00",       0.00, 1.00, 0.50),
        ("cp050_sig0_B1p50",       0.00, 1.50, 0.50),
        ("cp050_sig0_B1p95",       0.00, 1.95, 0.50),
        ("cp050_sig0_B2p00",       0.00, 2.00, 0.50),
        ("cp000_sigp0p50_B0",     +0.50, 0.00, 0.00),
        ("cp050_sigp0p50_B0p50",  +0.50, 0.50, 0.50),
        ("cp050_sigp0p50_B0p80",  +0.50, 0.80, 0.50),
    ]
    out = {}
    for tag, s0, b0, cp in seeds:
        r = integrate_bianchi1(init, s0, b0, c_E=c_E, c_perp=cp, N_end=25.0, t_max=25000.0)
        out[tag] = dict(
            sig0_H0=s0, B0_H0=b0, c_perp=cp,
            outcome=r["outcome"],
            H_inf_over_H0=round(float(r["H_end_over_H0"]), 6),
            H0_t_end=r["H0_t_end"],
            sig_over_H_end=r["sig_over_H_end"],
            B_over_H_end=r["B_over_H_end"],
        )
    return out


def run_class_cperp_scan(pars_v5: dict) -> dict:
    """Directly run the fixed-sign qb_class_scalefree binary across c_perp in {0, 0.25, 0.50, 0.75, 1.00}
    recording exact 6-block Q6 and z = 0 (mu, Sigma, eta)."""
    import v5_audit_driver as v5a
    from neutrino_config import NEUTRINO_CFG
    v5a.init_worker_v5()
    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"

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

    out = {}
    for cp in (0.00, 0.25, 0.50, 0.75, 1.00):
        old_env = os.environ.get("RT_BIND_CPERP")
        if cp == 0.0:
            os.environ.pop("RT_BIND_CPERP", None)
        else:
            os.environ["RT_BIND_CPERP"] = f"{cp:.6f}"
        try:
            r6 = v5a.eval_v5_full(pars_v5, precision="fast", c_E=0.25, alpha_D=0.5, threads=4)
            # Also compute exact z=0 (mu, Sigma, eta)
            with tempfile.TemporaryDirectory(prefix=f"v5cp_{cp:.2f}_") as td:
                td_p = Path(td)
                hd, md = td_p / "hist", td_p / "run"
                md.mkdir()
                meta = v5h.build_v5_table(hd, pars_v5, cw_wff=v5h.CW_VIR, locked_precision=True, c_E=0.25, alpha_D=0.5)
                h_val = float(meta["h"])
                cfg = dict(manifest["table5_mg_precision"])
                cfg.update(NEUTRINO_CFG)
                cfg["z_pk"] = "0.0"
                cfg.update(h=h_val, Omega_Lambda=0, omega_b=pars_v5["wb"], omega_cdm=pars_v5["wc"],
                           A_s=1e-10 * math.exp(pars_v5["logA"]), n_s=pars_v5["ns"], tau_reio=pars_v5["tau"])
                (md / "run.ini").write_text("\n".join([f'root = {md / "out_"}'] + [f"{k} = {v}" for k, v in cfg.items()]) + "\n")
                env = dict(os.environ, OMP_NUM_THREADS="4", RT_BIND_BIAS="-1.0", RT_BIND_TABLE=str(hd / "table.bin"))
                subprocess.run([str(exe_sf), str(md / "run.ini")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
                bg = read_tbl(next(md.glob("*background.dat")))
                tk = read_tbl(next(md.glob("*tk.dat")))
                zr = bg["z"][::-1]
                kc = next(c for c in tk if c.startswith("k"))
                kp = tk[kc] * h_val
                hz = float(np.interp(0.0, zr, bg["H [1/Mpc]"][::-1]))
                rb = float(np.interp(0.0, zr, bg["(.)rho_b"][::-1]))
                rc = float(np.interp(0.0, zr, bg["(.)rho_cdm"][::-1]))
                rnu = float(np.interp(0.0, zr, bg["(.)rho_ncdm[0]"][::-1]))
                pnu = float(np.interp(0.0, zr, bg["(.)p_ncdm[0]"][::-1]))
                rm = rb + rc + rnu
                Dm = (rc * tk["d_cdm"] + rb * (tk["d_b"] + 3 * hz * tk["t_b"] / (kp ** 2)) + rnu * tk["d_ncdm[0]"] + 3 * hz * (rnu + pnu) * tk["t_ncdm[0]"] / (kp ** 2)) / rm
                lnk = np.log(kp)
                sp_phi, sp_psi, sp_Dm = CubicSpline(lnk, tk["phi"]), CubicSpline(lnk, tk["psi"]), CubicSpline(lnk, Dm)
                sgn = -1.0 if float(-(0.1 ** 2) * sp_psi(math.log(0.1)) / (1.5 * rm * sp_Dm(math.log(0.1)))) < 0 else 1.0
                mg = {}
                for kt in (0.001, 0.003, 0.01, 0.05, 0.1, 0.2):
                    lk = math.log(kt)
                    ph, ps, dm = float(sp_phi(lk)), float(sp_psi(lk)), float(sp_Dm(lk))
                    den = 1.5 * rm * dm
                    mu = sgn * (-(kt ** 2) * ps / den)
                    sig = sgn * (-(kt ** 2) * (ph + ps) / (2.0 * den))
                    mg[f"k={kt}"] = dict(mu=round(mu, 6), Sigma=round(sig, 6), eta=round(ph / ps, 6))
        finally:
            if old_env is None:
                os.environ.pop("RT_BIND_CPERP", None)
            else:
                os.environ["RT_BIND_CPERP"] = old_env

        out[f"c_perp={cp:.2f}"] = dict(
            c_perp=cp,
            RT_BIND_CPERP=f"{cp:.6f}",
            r_plus_deSitter=round((0.75 - 3.0 * cp) / 1.25, 4),
            Q6=round(float(r6["Q6_bao"]), 4),
            lowTT=round(float(r6["blocks"]["lowTT"]), 4),
            CamSpec_PR4=round(float(r6["blocks"]["CamSpec_PR4"]), 4),
            lowEE=round(float(r6["blocks"]["lowEE"]), 4),
            ThreeXTwoACTPlanck=round(float(r6["blocks"]["ThreeXTwoACTPlanck"]), 4),
            DESI=round(float(r6["blocks"]["DESI"]), 4),
            SN=round(float(r6["blocks"]["SN"]), 4),
            S8=round(float(r6["S8"]), 4),
            mg_z0=mg,
        )
        print(f"  [CLASS c_perp={cp:.2f}] Q6={out[f'c_perp={cp:.2f}']['Q6']:.3f} | lowTT={out[f'c_perp={cp:.2f}']['lowTT']:.3f} | mu(1e-3)={mg['k=0.001']['mu']:.4f} | mu(0.1)={mg['k=0.1']['mu']:.6f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Cosmic Levity v5.0 Nonlinear Bianchi I & c_perp Audit.")
    ap.add_argument("--skip-class", action="store_true", help="Skip native CLASS 6-block c_perp scan.")
    ap.add_argument("--reuse-class", action="store_true", help="Reuse certified class_6block_cperp_scan from existing receipt.")
    args = ap.parse_args()

    ident = verify_exact_identities(c_E=0.25)
    c5 = json.loads((RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").read_text())
    p5 = c5["physical"]
    H0_kms = float(c5["canonical_locked"]["locked_result"]["H0"])
    h0 = H0_kms / 100.0
    t_H_Gyr = 977.792 / H0_kms
    Om0 = (p5["wb"] + p5["wc"] + 0.06 / 93.14) / (h0 * h0)
    _, rows5, _ = v5h.integrate_v5_bg(p5, cw_wff=v5h.CW_VIR, locked_precision=False)
    dM0 = float(v5h.M2_REF * rows5[-1, 0] / (3.0 * rows5[-1, 5]))
    q0_over_H02 = float(rows5[-1, 2] / (rows5[-1, 4] ** 2))
    init = dict(Om0=round(Om0, 6), dM0=round(dM0, 6), q0_over_H02=round(q0_over_H02, 6), H0_kms=round(H0_kms, 3), t_H_Gyr=round(t_H_Gyr, 3))

    cases = [
        ("FLRW_baseline",               0.00, 0.00, 0.00),
        ("Temporal_BianchiI_sig010",    0.10, 0.00, 0.00),
        ("Temporal_BianchiI_sig050",    0.50, 0.00, 0.00),
        ("Minimal_cp000_B1e5",          0.00, 1e-5, 0.00),
        ("Minimal_cp000_B1e3",          0.00, 1e-3, 0.00),
        ("Minimal_cp000_B010",          0.00, 0.10, 0.00),
        ("Minimal_cp000_B200_recol",    0.00, 2.00, 0.00),
        ("Minimal_cp000_sig05_B05_rec", 0.50, 0.50, 0.00),
        ("Damped_cp030_B010",           0.00, 0.10, 0.30),
        ("Damped_cp050_B1e5",           0.00, 1e-5, 0.50),
        ("Damped_cp050_B010",           0.00, 0.10, 0.50),
        ("Damped_cp050_sig05_B05",      0.50, 0.50, 0.50),
        ("Damped_cp050_B250_recol",     0.00, 2.50, 0.50),
        ("Damped_cp100_sig05_B05",      0.50, 0.50, 1.00),
    ]
    trajectories = {tag: integrate_bianchi1(init, s0, b0, c_E=0.25, c_perp=cp, N_end=25.0) for tag, s0, b0, cp in cases}

    # Exact proper-time big-rip singularity table at c_perp = 0, sigma_0 = 0
    sing_table = {}
    for b0 in (1e-8, 1e-5, 1e-3, 1e-1, 0.5):
        r = integrate_bianchi1(init, 0.0, b0, c_E=0.25, c_perp=0.0, t_max=500.0, stop_on_blowup=True)
        ts = r["H0_t_sing_est"]
        sing_table[f"B0={b0:g}"] = dict(B0_H0=b0, outcome=r["outcome"], H0_t_s=ts, t_s_Gyr=round(ts * t_H_Gyr, 1) if ts else None)

    early_growth = compute_early_universe_growth(p5, c_E=0.25)
    basins = compute_basin_boundaries(init, c_E=0.25)
    hinf_audit = compute_hinf_audit(init, c_E=0.25)
    out_p = RECEIPTS / "V50_K6_BIANCHI1_SPATIAL_AUDIT.json"
    if args.reuse_class and out_p.is_file():
        class_scan = json.loads(out_p.read_text()).get("class_6block_cperp_scan")
    else:
        class_scan = None if args.skip_class else run_class_cperp_scan(p5)

    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"
    payload = dict(
        provenance=dict(
            generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            v5_history_sha256=hashlib.sha256((SF_DIR / "v5_history.py").read_bytes()).hexdigest(),
            qb_class_scalefree_sha256=hashlib.sha256(exe_sf.read_bytes()).hexdigest() if exe_sf.is_file() else None,
            basin_horizon_H0_t_max=25000.0,
        ),
        v5_z0_initial_state=init,
        exact_analytic_identities=ident,
        big_rip_singularity_times_cp0=sing_table,
        early_universe_linear_growth_z1100_to_0=early_growth,
        basin_boundaries_critical_B0_over_H0=basins,
        de_sitter_H_inf_audit=hinf_audit,
        nonlinear_bianchi1_trajectories=trajectories,
        class_6block_cperp_scan=class_scan,
    )
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved complete nonlinear Bianchi I + c_perp audit -> {out_p}")
    print("  Big-rip times (c_perp=0):", {k: f"{v['H0_t_s']} ({v['t_s_Gyr']} Gyr)" for k, v in sing_table.items()})
    print("  Basin boundaries (t_max=25,000):", basins)
    print("  Asymptotic H_inf/H_0 audit:", {k: (v["outcome"], v["H_inf_over_H0"]) for k, v in hinf_audit.items()})


if __name__ == "__main__":
    main()
