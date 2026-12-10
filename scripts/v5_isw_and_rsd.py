#!/usr/bin/env python3
"""Exact Native CLASS ISW-Galaxy Cross-Correlation, Canonical RSD, Far-Future Radau,
and Solar-System PPN/LLR Verification for Cosmic Levity v5.0 (k = 6, sf_mode == 14, flags = 4).

Writes:
  - receipts/V50_K6_ISW_CROSS_AUDIT.json
  - receipts/V50_K6_CANONICAL_RSD.json
  - receipts/V50_K6_LOCAL_AND_FUTURE.json
"""
from __future__ import annotations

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
import v4_local_gravity_ppn as v4ppn
from neutrino_config import NEUTRINO_CFG
from scalefree_history import M2_REF


def read_cl_file(path: Path) -> dict[str, np.ndarray]:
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


def run_isw(p_cl: dict, p_lc: dict, manifest: dict) -> dict:
    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"
    exe_gr = SF_DIR / "pert_engine/gr_class"

    def run_case(tag, exe, pars, is_cl, c_E=0.25, c_perp=0.0, homog=False):
        with tempfile.TemporaryDirectory(prefix=f"v5isw_{tag}_") as td:
            td_p = Path(td)
            cfg = dict(manifest["locked_class_precision"])
            cfg.update(NEUTRINO_CFG)
            cfg["output"] = "tCl,nCl"
            cfg["lensing"] = "no"
            cfg["non linear"] = "none"
            cfg["l_max_scalars"] = 120
            cfg["l_max_lss"] = 120
            for k in ("accurate_lensing", "P_k_max_1/Mpc", "z_pk"):
                cfg.pop(k, None)
            cfg["selection"] = "gaussian"
            cfg["selection_mean"] = "0.6, 1.1"
            cfg["selection_width"] = "0.25, 0.35"
            cfg["selection_bias"] = "1.6, 2.2"
            cfg["non_diagonal"] = 0
            cfg["number_count_contributions"] = "density"
            cfg["temperature_contributions"] = "tsw,eisw,lisw,dop"
            env = dict(os.environ, OMP_NUM_THREADS="4")
            if is_cl:
                hd = td_p / "hist"
                meta = v5h.build_v5_table(hd, pars, cw_wff=v5h.CW_VIR, locked_precision=True, c_E=c_E, alpha_D=0.5, homog_mode=homog)
                cfg["h"] = float(meta["h"])
                cfg["Omega_Lambda"] = 0
                env["RT_BIND_BIAS"] = "-1.0"
                env["RT_BIND_TABLE"] = str(hd / "table.bin")
                if c_perp != 0.0:
                    env["RT_BIND_CPERP"] = f"{c_perp:.6f}"
            else:
                cfg["h"] = float(pars["h"])
            cfg.update(omega_b=pars["wb"], omega_cdm=pars["wc"], A_s=1e-10 * math.exp(pars["logA"]), n_s=pars["ns"], tau_reio=pars["tau"])
            md = td_p / "run"
            md.mkdir()
            (md / "run.ini").write_text("\n".join([f"root = {md / 'out_'}"] + [f"{k} = {v}" for k, v in cfg.items()]) + "\n")
            subprocess.run([str(exe), str(md / "run.ini")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            return read_cl_file(next(md.glob("*_cl.dat")))

    cl_lc = run_case("LCDM", exe_gr, p_lc, False)
    cl_25 = run_case("CL_cE025", exe_sf, p_cl, True, c_E=0.25, c_perp=0.0, homog=False)
    cl_cp = run_case("CL_cE025_cp050", exe_sf, p_cl, True, c_E=0.25, c_perp=0.50, homog=False)
    cl_00 = run_case("CL_cE000", exe_sf, p_cl, True, c_E=0.00, c_perp=0.0, homog=False)
    cl_hm = run_case("CL_homog", exe_sf, p_cl, True, c_E=0.25, c_perp=0.0, homog=True)

    ell = cl_lc["l"]
    k_d1 = next(k for k in cl_lc if "dens[1]" in k and "T" in k)
    k_d2 = next(k for k in cl_lc if "dens[2]" in k and "T" in k)
    k_g1 = next(k for k in cl_lc if "dens[1]-dens[1]" in k)
    k_g2 = next(k for k in cl_lc if "dens[2]-dens[2]" in k)

    def band_summary(cl_m, cl_ref, k_tg, k_gg):
        out = {}
        for name, lo, hi in [("ell_2_10", 2, 10), ("ell_11_30", 11, 30), ("ell_31_100", 31, 100), ("ell_10_100_unWISE", 10, 100), ("ell_2_100_all", 2, 100)]:
            m = (ell >= lo) & (ell <= hi)
            w = (2.0 * ell[m] + 1.0) / np.maximum(cl_ref["TT"][m] * cl_ref[k_gg][m], 1e-40)
            out[name] = round(float(np.sum(w * cl_m[k_tg][m] * cl_ref[k_tg][m]) / np.sum(w * (cl_ref[k_tg][m] ** 2))), 4)
        return out

    res = dict(
        provenance=dict(
            generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            qb_class_scalefree_sha256=hashlib.sha256(exe_sf.read_bytes()).hexdigest(),
            sf_mode=14, v5_flags=4,
        ),
        A_ISW_vs_LCDM=dict(
            CL_cE0p25=dict(z06_unWISE_Blue_LRG=band_summary(cl_25, cl_lc, k_d1, k_g1), z11_unWISE_Green_Quaia=band_summary(cl_25, cl_lc, k_d2, k_g2)),
            CL_cE0p25_cp0p50=dict(z06_unWISE_Blue_LRG=band_summary(cl_cp, cl_lc, k_d1, k_g1), z11_unWISE_Green_Quaia=band_summary(cl_cp, cl_lc, k_d2, k_g2)),
            CL_cE0p00=dict(z06_unWISE_Blue_LRG=band_summary(cl_00, cl_lc, k_d1, k_g1), z11_unWISE_Green_Quaia=band_summary(cl_00, cl_lc, k_d2, k_g2)),
            CL_homog_bg_only=dict(z06_unWISE_Blue_LRG=band_summary(cl_hm, cl_lc, k_d1, k_g1), z11_unWISE_Green_Quaia=band_summary(cl_hm, cl_lc, k_d2, k_g2)),
        ),
        reference_observations=dict(
            Krolewski_Ferraro_2022_unWISE=dict(A_ISW_all=0.96, sigma=0.30, A_ISW_blue=0.98, sigma_blue=0.35, A_ISW_green=0.94, sigma_green=0.37),
            Planck_2015_XXI_NVSS_WISE=dict(A_ISW_comb=1.00, sigma=0.25),
        ),
    )
    (RECEIPTS / "V50_K6_ISW_CROSS_AUDIT.json").write_text(json.dumps(res, indent=2) + "\n")
    print("=== v5.0 NATIVE CLASS ISW-GALAXY CROSS-CORRELATION ===")
    print(json.dumps(res["A_ISW_vs_LCDM"]["CL_cE0p25"], indent=2))
    return res


def run_rsd(p_cl: dict, p_lc: dict, sig8_v5: float, sig8_lc: float) -> dict:
    # Exact same 12-pt RSD+PV compilation & BOSS 3x3 covariance as V40_K6_CANONICAL_RSD.json
    rsd4 = json.loads((RECEIPTS / "V40_K6_CANONICAL_RSD.json").read_text())
    data_pts = rsd4["per_datum"]

    # Compute exact f*sigma8(z) for v5.0 from live background D(N) normalized to locked CLASS sigma8(0)
    N_cl, rows_cl, _ = v5h.integrate_v5_bg(p_cl, cw_wff=v5h.CW_VIR, locked_precision=True)
    D_cl = rows_cl[:, 15]
    Dp_cl = rows_cl[:, 16]
    f_cl = Dp_cl / np.maximum(D_cl, 1e-30)
    fs8_cl_grid = f_cl * sig8_v5 * (D_cl / D_cl[-1])
    sp_fs8_v5 = CubicSpline(N_cl, fs8_cl_grid)

    per_datum = []
    chi2_all12_v5, chi2_spec8_v5 = 0.0, 0.0
    boss_obs, boss_v5, boss_lc = [], [], []
    for d in data_pts:
        zv = float(d["z"])
        fv5 = float(sp_fs8_v5(-math.log1p(zv)))
        flc = float(d["fs8_LCDM"])
        c5 = ((fv5 - float(d["obs"])) / float(d["err"])) ** 2
        cl = float(d["chi2_LCDM"])
        chi2_all12_v5 += c5
        if d["in_spec"]:
            chi2_spec8_v5 += c5
        if "BOSS DR12" in d["name"]:
            boss_obs.append(float(d["obs"]))
            boss_v5.append(fv5)
            boss_lc.append(flc)
        per_datum.append(dict(
            name=d["name"], z=zv, obs=d["obs"], err=d["err"], in_spec=d["in_spec"],
            fs8_v5=round(fv5, 5), fs8_LCDM=round(flc, 5),
            chi2_v5=round(c5, 3), chi2_LCDM=round(cl, 3), dchi2=round(c5 - cl, 3),
        ))

    # Alam et al. (2017) BOSS DR12 3x3 fs8 covariance (r_12=0.49, r_23=0.51, r_13=0.14)
    sig_b = np.array([0.045, 0.038, 0.034])
    corr_b = np.array([[1.0, 0.49, 0.14], [0.49, 1.0, 0.51], [0.14, 0.51, 1.0]])
    inv_b = np.linalg.inv(np.outer(sig_b, sig_b) * corr_b)
    eb5 = np.array(boss_v5) - np.array(boss_obs)
    ebL = np.array(boss_lc) - np.array(boss_obs)
    # 7-pt BOSS-cov = non-BOSS spec8 (5 pts) + 3-pt correlated BOSS block (Wait: Alam+17 has 3 bins + 5 non-BOSS spec = 8;
    # match exact V40 definition: 6dFGS + MGS + BOSS-cov(3) + eBOSS(3) minus overlapping z=0.61/0.70 -> let's match V40!)
    # Check exact V40: spec8 minus sum(3 BOSS diag) + BOSS_cov3:
    boss_diag_v5 = sum(r["chi2_v5"] for r in per_datum if "BOSS DR12" in r["name"])
    boss_diag_lc = sum(r["chi2_LCDM"] for r in per_datum if "BOSS DR12" in r["name"])
    boss_cov_v5 = chi2_spec8_v5 - boss_diag_v5 + float(eb5 @ inv_b @ eb5)
    boss_cov_lc = float(rsd4["boss_cov7_LCDM"])

    res = dict(
        provenance=dict(generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), sf_mode=14, v5_flags=4),
        canonical_pars_CL=p_cl,
        canonical_pars_LCDM=p_lc,
        all12_v5=round(chi2_all12_v5, 3), all12_LCDM=rsd4["all12_LCDM"], all12_dchi2=round(chi2_all12_v5 - rsd4["all12_LCDM"], 3),
        spec8_v5=round(chi2_spec8_v5, 3), spec8_LCDM=rsd4["spec8_LCDM"], spec8_dchi2=round(chi2_spec8_v5 - rsd4["spec8_LCDM"], 3),
        boss_cov7_v5=round(boss_cov_v5, 3), boss_cov7_LCDM=round(boss_cov_lc, 3), boss_cov7_dchi2=round(boss_cov_v5 - boss_cov_lc, 3),
        per_datum=per_datum,
    )
    (RECEIPTS / "V50_K6_CANONICAL_RSD.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"=== v5.0 CANONICAL RSD === BOSS-cov: {res['boss_cov7_v5']:.2f} vs {res['boss_cov7_LCDM']:.2f} ({res['boss_cov7_dchi2']:+.2f}) | 12-pt: {res['all12_v5']:.2f} vs {res['all12_LCDM']:.2f} ({res['all12_dchi2']:+.2f})")
    return res


def run_local_and_future(p_cl: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="v5loc_") as td:
        meta = v5h.build_v5_table(Path(td), p_cl, cw_wff=v5h.CW_VIR, locked_precision=True)
        bg = np.load(Path(td) / "background.npz")
    # 1. Solar-System PPN & LLR screening on locked v5.0 background
    H0_kms = float(bg["H"][-1] * 100.0)
    delta_M0 = float(bg["delta_M"][-1])
    sp_lnA0 = CubicSpline(bg["N"][-40:], np.log(np.abs(bg["delta_M"][-40:]) * bg["H"][-40:]))
    dlnA0_dN = float(sp_lnA0(0.0, 1))
    ppn = v4ppn.run_v4_ppn(bg_override=(H0_kms, delta_M0, dlnA0_dN))

    # 2. Far-future Radau evolution to a = 1000 and asymptotic de Sitter free-fall freeze-out
    #    (S_N = 0 for a > 1; consistent wm = wb + wc matter clock matching v5_history.py)
    wb, wc = float(p_cl["wb"]), float(p_cl["wc"])
    wm = wb + wc
    mass = M2_REF / 9.0
    cw = v5h.CW_VIR
    y0_fut = [
        float(bg["W"][-1]), float(bg["Wp"][-1]), float(bg["q_bg"][-1]),
        float(bg["lnPhi_W"][-1]), float(bg["X_bg"][-1]), float(bg["V_bg"][-1]), 0.0,
    ]

    def rhs_fut(N, y):
        W, Wp, q, lnPhi, X, V, _tff = y
        a = math.exp(N)
        a2 = a * a
        b = mass * W
        disc = max(1e-30, b * b + a2 * (wm / (a * a2) + max(0.0, q)) + 2.0 * mass * Wp)
        hc = math.sqrt(disc) - b
        H = hc / a
        phi = -(M2_REF * W) / (3.0 * hc)
        dM = -phi
        p_de = -q - mass * 2.0 * hc * (1.0 - phi) * W / a2
        hcp = -0.5 * (hc * hc + 3.0 * a2 * p_de)
        Om = (wm / (a * a2)) / (H * H)
        sqOm = math.sqrt(max(Om, 0.0))
        dX = sqOm * V
        dV = sqOm * (-(cw * cw) * X - 2.0 * cw * V)
        FW = sqOm * max(0.0, X)
        qN = math.exp(-3.0 * lnPhi) * FW + 3.0 * dM * q
        wpp = (hcp + (4.0 - 3.0 * phi) * hc * hc) * W - 0.5 * a2 * (hc * qN / mass)
        return [Wp / hc, wpp / hc, qN, phi, dX, dV, sqOm]

    sol = solve_ivp(rhs_fut, (0.0, math.log(1000.0)), y0_fut, method="Radau", rtol=1e-10, atol=1e-13, max_step=0.05)
    assert sol.success
    min_1p_dM = 1e9
    for idx_t in range(len(sol.t)):
        W, Wp, q = sol.y[0, idx_t], sol.y[1, idx_t], sol.y[2, idx_t]
        a = math.exp(sol.t[idx_t])
        b = mass * W
        hc = math.sqrt(max(1e-30, b * b + (a ** 2) * (wm / (a ** 3) + max(0.0, q)) + 2.0 * mass * Wp)) - b
        dM = (M2_REF * W) / (3.0 * hc)
        min_1p_dM = min(min_1p_dM, 1.0 + dM)
    W_end, Wp_end, q_end = sol.y[0, -1], sol.y[1, -1], sol.y[2, -1]
    a_end = 1000.0
    hc_end = math.sqrt(max(1e-30, (mass * W_end) ** 2 + (a_end ** 2) * (wm / (a_end ** 3) + max(0.0, q_end)) + 2.0 * mass * Wp_end)) - mass * W_end
    phi_end = -(M2_REF * W_end) / (3.0 * hc_end)
    rho_end = q_end + mass * 2.0 * (Wp_end - hc_end * W_end) / (a_end ** 2)
    p_end = -q_end - mass * 2.0 * hc_end * (1.0 - phi_end) * W_end / (a_end ** 2)
    w_end = p_end / max(rho_end, 1e-30)

    # Extend to N = 18 (a ~ 6.6e7) to compute converged asymptotic free-fall time & freeze-out fraction
    sol_asym = solve_ivp(rhs_fut, (0.0, 18.0), y0_fut, method="Radau", rtol=1e-11, atol=1e-14)
    assert sol_asym.success
    q_f, lnP_f, X_f, V_f, tff_f = (float(sol_asym.y[k, -1]) for k in (2, 3, 4, 5, 6))
    q_tilde_0 = math.exp(3.0 * float(bg["lnPhi_W"][-1])) * float(bg["q_bg"][-1])
    in_tr_0 = (2.0 / cw) * float(bg["X_bg"][-1]) + (1.0 / (cw * cw)) * float(bg["V_bg"][-1])
    S_tot_0 = q_tilde_0 + in_tr_0
    q_tilde_inf = math.exp(3.0 * lnP_f) * q_f
    in_tr_inf = (2.0 / cw) * X_f + (1.0 / (cw * cw)) * V_f
    z0_imp_undep = (1.0 + cw * tff_f) * math.exp(-cw * tff_f)
    # Self-consistent int Y dtau_ff spread across c_omega in [4, 24]
    int_Y_vals = []
    for cw_t in (4.0, 6.0, cw, 12.0, 24.0):
        _, _, mt_t = v5h.integrate_v5_bg(p_cl, cw_wff=cw_t, locked_precision=False)
        int_Y_vals.append(float(np.trapezoid(mt_t["S_N_W_sub"], mt_t["N_sub"])))
    cw_spread = (max(int_Y_vals) - min(int_Y_vals)) / int_Y_vals[2]

    # Exact Xi(10) as well
    sp_dM = CubicSpline(bg["N"], bg["delta_M"])
    xi1 = float(math.exp(sp_dM.integrate(-math.log(2.0), 0.0)))
    xi10 = float(math.exp(sp_dM.integrate(-math.log(11.0), 0.0)))

    res = dict(
        provenance=dict(
            generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            script="scripts/v5_isw_and_rsd.py",
            matter_clock_convention="omega_b + omega_c (matching v5_history.py; S_N = 0 for N > 0)",
        ),
        ppn_screening=ppn,
        far_future_a1000=dict(min_1_plus_deltaM=round(min_1p_dM, 5), w_eff_a1000=round(w_end, 6), delta_M_a1000=round(-phi_end, 6)),
        future_freefall_deposition=dict(
            z0_deposited_fraction=round(q_tilde_0 / S_tot_0, 6),
            z0_in_transit_fraction=round(in_tr_0 / S_tot_0, 6),
            future_delta_tau_ff_z0_to_inf=round(tff_f, 6),
            cw_times_future_delta_tau_ff=round(cw * tff_f, 4),
            asymptotic_deposited_fraction_a_to_inf_no_future_source=round(q_tilde_inf / S_tot_0, 8),
            permanent_de_sitter_freezeout_fraction_no_future_source=float(f"{in_tr_inf / S_tot_0:.5e}"),
            z0_impulse_permanent_freezeout_fraction=round(z0_imp_undep, 5),
            self_consistent_int_Y_rel_shift_cw_4_to_24=round(cw_spread, 5),
        ),
        gw_propagation=dict(Xi_1=round(xi1, 5), Xi_10=round(xi10, 5), c_T_over_c=1.0, delta_M0=round(delta_M0, 5)),
    )
    (RECEIPTS / "V50_K6_LOCAL_AND_FUTURE.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"=== v5.1 LOCAL & FUTURE === (A0*1AU)^2={abs(ppn['bounds']['cE_0.25']['at_1AU']['gamma_iso_minus_1_ana']):.2e} | min(1+dM)={min_1p_dM:.4f} | w(1000)={w_end:.5f} | dtau_ff={tff_f:.4f} | dep_inf={100*q_tilde_inf/S_tot_0:.3f}% | Xi(1)={xi1:.4f}")
    return res


def main():
    c5 = json.loads((RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").read_text())
    c4 = json.loads((RECEIPTS / "V40_K6_CANONICAL_CERTIFICATION.json").read_text())
    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    p_cl = dict(c5["physical"])
    p_lc = dict(c4["physical_LCDM"])
    sig8_v5 = float(c5["canonical_locked"]["locked_result"]["sigma8"])
    sig8_lc = float(c4["LCDM_locked"]["sigma8"])

    run_isw(p_cl, p_lc, manifest)
    run_rsd(p_cl, p_lc, sig8_v5, sig8_lc)
    run_local_and_future(p_cl)


if __name__ == "__main__":
    main()
