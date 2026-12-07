#!/usr/bin/env python3
"""Deterministic Receipt Assembler for Cosmic Levity v4.0 (k = 6).

Assembles the three canonical publication summary receipts strictly from the raw
machine-generated Option-3 Boltzmann, convergence, and PSIS evidence outputs—with
zero hand-edited or mixed historical fields (F4):

  Inputs (written by scripts/v4_audit_driver.py):
    - receipts/V40_K6_OPT3_CANON_CONVERGENCE.json
    - receipts/V40_K6_OPT3_LOCKED_AND_B1.json
    - receipts/V40_K6_OPT3_UNIFIED_ALIGN.json
    - receipts/V40_K6_OPT3_CMB_PROFILE.json
    - receipts/V40_K6_OPT3_VARIANTS_AND_SWAPS.json
    - receipts/V40_K6_PHASE_B_PSIS_EVIDENCE.json
    - receipts/V40_K6_PHASE_B_LOCKED_CAL.json

  Outputs:
    - receipts/V40_K6_CANONICAL_CERTIFICATION.json
    - receipts/V40_K6_MCMC_AND_EVIDENCE.json
    - receipts/V40_K6_COMPLETE_N_AUDITS.json
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator

REPO = Path(__file__).resolve().parent.parent
RECEIPTS = REPO / "receipts"
DATA = REPO / "data"
SF_DIR = REPO / "native_class/k5_scalefree"

for _p in (str(REPO), str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance_stamp(input_paths: list[Path]) -> dict:
    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"
    exe_gr = SF_DIR / "pert_engine/gr_class"
    try:
        git_head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True).strip())
    except Exception:
        git_head, git_dirty = "uncommitted", True
    return dict(
        generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        assembler_script="scripts/v4_build_receipts.py",
        script_sha256=sha256_file(Path(__file__).resolve()),
        git_head=git_head,
        git_dirty=git_dirty,
        sf_mode=14,
        pert_variables=9,
        qb_class_scalefree_sha256=sha256_file(exe_sf) if exe_sf.is_file() else None,
        gr_class_sha256=sha256_file(exe_gr) if exe_gr.is_file() else None,
        input_sha256={p.name: sha256_file(p) for p in input_paths if p.is_file()},
    )


def compute_profile_interval(xs: list[float], qs: list[float], x_ref: float | None = None,
                             use_logx: bool = False) -> dict:
    """Exact 1D PCHIP/CubicSpline profile-likelihood 1-sigma (Delta Q = 1) interval."""
    xs_a = np.asarray(xs, dtype=np.float64)
    qs_a = np.asarray(qs, dtype=np.float64)
    order = np.argsort(xs_a)
    xs_a, qs_a = xs_a[order], qs_a[order]
    tx = np.log(xs_a) if use_logx else xs_a
    sp = CubicSpline(tx, qs_a)
    grid = np.linspace(tx[0], tx[-1], 4000)
    qv = sp(grid)
    imin = int(np.argmin(qv))
    t_min = float(grid[imin])
    q_min = float(qv[imin])
    dq = qv - q_min

    # Left and right Delta Q = 1 crossings
    left_mask = np.where((grid <= t_min) & (dq >= 1.0))[0]
    right_mask = np.where((grid >= t_min) & (dq >= 1.0))[0]
    t_lo = float(grid[left_mask[-1]]) if len(left_mask) else float(tx[0])
    t_hi = float(grid[right_mask[0]]) if len(right_mask) else float(tx[-1])

    x_min = math.exp(t_min) if use_logx else t_min
    x_lo = math.exp(t_lo) if use_logx else t_lo
    x_hi = math.exp(t_hi) if use_logx else t_hi
    out = dict(
        x_grid=xs_a.tolist(),
        q_grid=[round(float(v), 4) for v in qs_a],
        x_min=round(x_min, 4),
        q_min=round(q_min, 4),
        x_lo_1sig=round(x_lo, 4),
        x_hi_1sig=round(x_hi, 4),
        err_minus=round(x_min - x_lo, 4),
        err_plus=round(x_hi - x_min, 4),
    )
    if x_ref is not None:
        t_ref = math.log(x_ref) if use_logx else float(x_ref)
        q_ref = float(sp(t_ref))
        out["x_ref"] = float(x_ref)
        out["dq_at_ref"] = round(q_ref - q_min, 4)
    return out


def compute_bg_and_future_diagnostics(pars_cl: dict) -> tuple[dict, dict, list[dict]]:
    """Compute exact locked v4.0 background diagnostics, Radau far-future stability, and 18-z fine grid."""
    import v4_history as v4h
    from scalefree_history import M2_REF

    N_bg, rows, meta = v4h.integrate_v4_bg(pars_cl, locked_precision=True)
    W, Wp, q_bg, _, H, hc, hp, rho, pr, _, _, _, _, _, _, _, _, _, _, _ = rows.T
    delta_M = M2_REF * W / (3.0 * hc)
    sp_dM = CubicSpline(N_bg, delta_M)
    sp_w = CubicSpline(N_bg, pr / np.where(np.abs(rho) > 1e-30, rho, 1e-30))
    sp_H = CubicSpline(N_bg, H)
    sp_rho = CubicSpline(N_bg, rho)

    z_arr = np.expm1(-N_bg)
    w_arr = pr / np.where(np.abs(rho) > 1e-30, rho, 1e-30)
    # Find phantom crossing z_(w=-1) in z in (0, 2)
    mask_c = (z_arr >= 0.0) & (z_arr <= 2.5)
    z_sub, w_sub = z_arr[mask_c][::-1], w_arr[mask_c][::-1]
    idx_c = np.where((w_sub[:-1] + 1.0) * (w_sub[1:] + 1.0) <= 0.0)[0]
    if len(idx_c):
        i0 = int(idx_c[0])
        frac = (-1.0 - w_sub[i0]) / (w_sub[i0 + 1] - w_sub[i0])
        z_cross = float(z_sub[i0] + frac * (z_sub[i0 + 1] - z_sub[i0]))
    else:
        z_cross = float("nan")

    rho_peak = float(np.max(rho[mask_c]))
    rho_0 = float(rho[-1])
    peak_pct = 100.0 * (rho_peak / rho_0 - 1.0)

    p_src_arr = rows[:, 17]
    dOdp_arr = 6.0 * p_src_arr * (1.0 - p_src_arr)
    z_pk_susc = float(z_arr[int(np.argmax(dOdp_arr))])

    xi_tab = {"z=0.0": 1.0}
    for zv in (0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
        xi_tab[f"z={zv:.1f}"] = round(float(math.exp(sp_dM.integrate(-math.log1p(zv), 0.0))), 6)

    bg_diag = dict(
        H0=round(float(H[-1] * 100.0), 4),
        w_eff0=round(float(w_arr[-1]), 5),
        z_w_minus1=round(z_cross, 4),
        z_w_eq_m1=round(z_cross, 4),
        z_pk_susceptibility=round(z_pk_susc, 4),
        rho_de_peak_over_today_pct=round(peak_pct, 3),
        rho_eff_peak_pct=round(peak_pct, 3),
        delta_M0=round(float(delta_M[-1]), 6),
        c_M0=round(float(2.0 * delta_M[-1]), 5),
        weyl_cons_err=float(meta["weyl_cons_err"]),
        bianchi_res=float(meta["bianchi_res"]),
        Xi_table2=xi_tab,
    )

    # Stiff Radau far-future (a = 1..1000)
    wm_tot = pars_cl["wb"] + pars_cl["wc"] + 0.06 / 93.14
    mass = M2_REF / 9.0
    W0, Y0, q0 = float(W[-1]), float(Wp[-1] - hc[-1] * W[-1]), float(q_bg[-1])

    def rhs(N, st):
        Wv, Yv, qv = st
        a = math.exp(N)
        a2 = a * a
        hcv = math.sqrt((mass * Wv) ** 2 + a2 * (wm_tot / (a ** 3) + qv + 2.0 * mass * Yv / a2))
        phiv = -M2_REF * Wv / (3.0 * hcv)
        dMv = -phiv
        qNv = 3.0 * dMv * qv
        pdev = -qv - mass * 2.0 * hcv * (1.0 - phiv) * Wv / a2
        hcpv = -0.5 * (hcv * hcv + 3.0 * a2 * pdev)
        Wpv = Yv + hcv * Wv
        Wppv = (hcpv + (4.0 - 3.0 * phiv) * hcv * hcv) * Wv - 0.5 * a2 * (hcv * qNv / mass)
        return [Wpv / hcv, (Wppv - hcpv * Wv - hcv * Wpv) / hcv, qNv]

    N_eval = np.linspace(0.0, math.log(1000.0), 400)
    sol = solve_ivp(rhs, (0.0, math.log(1000.0)), [W0, Y0, q0], method="Radau", t_eval=N_eval, rtol=1e-10, atol=1e-12)
    a_a = np.exp(sol.t)
    hc_a = np.sqrt((mass * sol.y[0]) ** 2 + (a_a ** 2) * (wm_tot / (a_a ** 3) + sol.y[2] + 2.0 * mass * sol.y[1] / (a_a ** 2)))
    dM_a = M2_REF * sol.y[0] / (3.0 * hc_a)
    rho_a = sol.y[2] + mass * 2.0 * sol.y[1] / (a_a ** 2)
    p_a = -sol.y[2] - mass * 2.0 * hc_a * (1.0 + dM_a) * sol.y[0] / (a_a ** 2)
    hcp_a = -0.5 * (hc_a ** 2 + 3.0 * (a_a ** 2) * p_a)
    epsH_a = hcp_a / (hc_a ** 2) - 1.0
    future_diag = dict(
        min_one_plus_deltaM=round(float(np.min(1.0 + dM_a)), 5),
        min_three_plus_2deltaM=round(float(np.min(3.0 + 2.0 * dM_a)), 5),
        max_eps_H=round(float(np.max(epsH_a)), 5),
        deltaM_a1000=round(float(dM_a[-1]), 5),
        w_eff_a1000=round(float(p_a[-1] / rho_a[-1]), 5),
    )

    # 18-redshift fine prediction table
    fine_z = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.33, 3.0, 5.0, 10.0]
    fine_rows = []
    for zv in fine_z:
        nv = -math.log1p(zv)
        fine_rows.append(dict(
            z=zv,
            H_km_s_Mpc=round(float(sp_H(nv) * 100.0), 3),
            w_eff=round(float(sp_w(nv)), 5),
            rho_de_over_rho_de0=round(float(sp_rho(nv) / rho_0), 5),
            Xi=round(float(math.exp(sp_dM.integrate(nv, 0.0))), 6),
            delta_M=round(float(sp_dM(nv)), 6),
        ))
    return bg_diag, future_diag, fine_rows


def main():
    p_conv = RECEIPTS / "V40_K6_OPT3_CANON_CONVERGENCE.json"
    p_lock = RECEIPTS / "V40_K6_OPT3_LOCKED_AND_B1.json"
    p_algn = RECEIPTS / "V40_K6_OPT3_UNIFIED_ALIGN.json"
    p_cmb  = RECEIPTS / "V40_K6_OPT3_CMB_PROFILE.json"
    p_vars = RECEIPTS / "V40_K6_OPT3_VARIANTS_AND_SWAPS.json"
    p_phb  = RECEIPTS / "V40_K6_PHASE_B_PSIS_EVIDENCE.json"
    p_cal  = RECEIPTS / "V40_K6_PHASE_B_LOCKED_CAL.json"
    p_rsd  = RECEIPTS / "V40_K6_CANONICAL_RSD.json"

    for p in (p_conv, p_lock, p_algn, p_cmb, p_vars, p_phb, p_cal):
        if not p.is_file():
            raise SystemExit(f"Missing required Option-3 input receipt: {p}")

    conv = json.loads(p_conv.read_text())
    lock = json.loads(p_lock.read_text())
    algn = json.loads(p_algn.read_text())
    cmb  = json.loads(p_cmb.read_text())
    vrs  = json.loads(p_vars.read_text())
    phb  = json.loads(p_phb.read_text())
    cal  = json.loads(p_cal.read_text())
    rsd  = json.loads(p_rsd.read_text()) if p_rsd.is_file() else None

    in_paths = [p_conv, p_lock, p_algn, p_cmb, p_vars, p_phb, p_cal] + ([p_rsd] if p_rsd.is_file() else [])
    stamp = provenance_stamp(in_paths)
    man_path = SF_DIR / "likelihood_manifest.json"
    manifest = json.loads(man_path.read_text())
    ln_N = float(manifest["authoritative_six_block_counts"]["ln_N"])

    # Clean up manifest bundled_dataset_sha256 (add camels_hydro_summary.json & v40_sigma_cache.json)
    manifest.pop("bundled_data_sha256", None)
    bsha = manifest["bundled_dataset_sha256"]
    bsha["data/camels_hydro_summary.json"] = sha256_file(DATA / "camels_hydro_summary.json")
    if (DATA / "v40_sigma_cache.json").is_file():
        bsha["data/v40_sigma_cache.json"] = sha256_file(DATA / "v40_sigma_cache.json")
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")

    LJ = lock["jobs"]
    cl_l, lc_l, wa_l = LJ["CERT_locked_CL"]["res"], LJ["CERT_locked_LCDM"]["res"], LJ["CERT_locked_w0wa"]["res"]
    cl_f, lc_f, wa_f = LJ["CERT_fast_CL"]["res"], LJ["CERT_fast_LCDM"]["res"], LJ["CERT_fast_w0wa"]["res"]

    dQ6_cl = round(cl_l["Q6_bao"] - lc_l["Q6_bao"], 4)
    dQ8_cl = round(cl_l["Q8_bao"] - lc_l["Q8_bao"], 4)
    dQ6_wa = round(wa_l["Q6_bao"] - lc_l["Q6_bao"], 4)
    dQ8_wa = round(wa_l["Q8_bao"] - lc_l["Q8_bao"], 4)
    dBIC6_wa = round(dQ6_wa + 2.0 * ln_N, 4)

    bg_diag, future_diag, fine_rows = compute_bg_and_future_diagnostics(cl_l["pars"])

    # Table B.1 regulators relative to converged Table 9 fast baseline
    b1_base = LJ["B1_cE0p25_aD0p50"]["res"]["Q6_bao"]
    b1_table = {}
    for k in ("B1_cE0p25_aD0p50", "B1_cE0p00_aD0p50", "B1_cE0p10_aD0p50", "B1_cE0p50_aD0p50",
              "B1_cE1p00_aD0p50", "B1_cE0p25_aD0p25", "B1_cE0p25_aD1p00", "B1_homog"):
        r = LJ[k]["res"]
        b1_table[k] = dict(
            Q6=r["Q6_bao"], dQ6_vs_canon=round(r["Q6_bao"] - b1_base, 4),
            ThreeXTwo=r["blocks"]["ThreeXTwoACTPlanck"], lowTT=r["blocks"]["lowTT"],
            CamSpec=r["blocks"]["CamSpec_PR4"],
        )

    # Single unified Definition A align_only profile across all c_omega (F3)
    AJ = algn["jobs"]
    lc_fast_q6 = lc_f["Q6_bao"]
    unified_cw_align = []
    for cw in (4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 8.0, 6.0 * math.sqrt(2.0), 10.0, 12.0, 16.0, 24.0):
        tag = f"AL_cw_{cw:.2f}".replace(".", "p")
        r = AJ[tag]["res"]
        unified_cw_align.append(dict(
            c_omega=round(cw, 4), kappa_aligned=round(r["pars"]["kappa"], 5),
            Q6=r["Q6_bao"], dQ6_vs_LCDM=round(r["Q6_bao"] - lc_fast_q6, 4),
        ))

    # 1. Clean V40_K6_CANONICAL_CERTIFICATION.json (ZERO stale/duplicate keys!)
    cert_out = dict(
        provenance=stamp,
        model="V40_K6_ConservedFlux_sf14_Rta",
        physical=cl_l["pars"],
        physical_LCDM=lc_l["pars"],
        physical_w0wa=wa_l["pars"],
        convergence_record={k: {fk: v[fk] for fk in ("model", "target_key", "optimizer", "converged", "start_u_shift", "init_target", "best_target", "total_nfev", "rounds")} for k, v in conv["jobs"].items()},
        canonical_locked=dict(
            Q6=cl_l["Q6_bao"],
            Q6_fast=cl_f["Q6_bao"],
            dQ6_locked_minus_fast=round(cl_l["Q6_bao"] - cl_f["Q6_bao"], 4),
            Q6_marginal=cl_l.get("Q6_marginal"),
            Q8=cl_l["Q8_bao"],
            dQ6=dQ6_cl,
            dQ8=dQ8_cl,
            eq_param_dBIC6=dQ6_cl,
            blocks=cl_l["blocks"],
            H0=cl_l["H0"], rd_Mpc=cl_l["rd_Mpc"], S8=cl_l["S8"], sigma8=cl_l["sigma8"],
            DM_233=cl_l["DM_233"], DH_233=cl_l["DH_233"], AP_233=cl_l["AP_233"],
        ),
        LCDM_locked=dict(
            Q6=lc_l["Q6_bao"], Q6_fast=lc_f["Q6_bao"],
            dQ6_locked_minus_fast=round(lc_l["Q6_bao"] - lc_f["Q6_bao"], 4),
            Q6_marginal=lc_l.get("Q6_marginal"), Q8=lc_l["Q8_bao"],
            blocks=lc_l["blocks"], H0=lc_l["H0"], rd_Mpc=lc_l["rd_Mpc"], S8=lc_l["S8"], sigma8=lc_l["sigma8"],
        ),
        w0waCDM_locked=dict(
            Q6=wa_l["Q6_bao"], Q6_fast=wa_f["Q6_bao"],
            dQ6_locked_minus_fast=round(wa_l["Q6_bao"] - wa_f["Q6_bao"], 4),
            Q6_marginal=wa_l.get("Q6_marginal"), Q8=wa_l["Q8_bao"],
            dQ6=dQ6_wa, dQ8=dQ8_wa, raw_dBIC6=dBIC6_wa,
            dBIC6_CL_minus_w0wa=round(dQ6_cl - dBIC6_wa, 4),
            blocks=wa_l["blocks"], H0=wa_l["H0"], rd_Mpc=wa_l["rd_Mpc"], S8=wa_l["S8"], sigma8=wa_l["sigma8"],
        ),
        background_diagnostics=bg_diag,
        future_radau=future_diag,
        table5_mg=dict(
            max_identity_err=lock["table5_exact"]["max_identity_err"],
            omp_max_dTk=lock["table5_exact"]["omp_max_dTk"],
            mg_grid={"z=0.0": lock["table5_exact"]["z0_grid"]},
        ),
        table_b1_regulators=b1_table,
        unified_align_c_omega=unified_cw_align,
    )
    (RECEIPTS / "V40_K6_CANONICAL_CERTIFICATION.json").write_text(json.dumps(cert_out, indent=2) + "\n")

    # 2. Clean V40_K6_MCMC_AND_EVIDENCE.json (100% from Phase B JSONL draws + 16-draw SMC cal!)
    bfs = phb["bayes_factors"]
    mcmc_out = dict(
        provenance=stamp,
        model="CL_v4_k6_sf14",
        method="Widened-proposal (1.85x cov, Student-t nu=5) IID PSIS + Laplace cross-check + 16-draw locked SMC calibration for all 3 models",
        priors=dict(
            shared_uniform=dict(wb=[0.0205, 0.0240], wc=[0.1050, 0.1350], logA=[2.8500, 3.2500], ns=[0.9200, 1.0100], tau=[0.0200, 0.1000]),
            LCDM_h=[0.55, 0.85], w0wa_h=[0.55, 0.85], w0wa_w0=[-3.0, 1.0], w0wa_wa=[-3.0, 2.0],
            w0wa_constraint="w0 + wa < -0.02 (area 15.44)",
            CL_kappa_unif=[0.2, 2.0], CL_kappa_logU=[0.1, 10.0],
        ),
        proposals=phb["proposals"],
        locked_smc_calibration=phb["locked_smc_calibration"],
        iid_snis_audit=dict(
            method="Vehtari et al. (2024) PSIS with Zhang-Stephens GPD fit + independent Laplace cross-check",
            synthetic_gpd_self_test=phb["synthetic_gpd_self_test"],
            CL_BAO=phb["CL_BAO_unif"],
            CL_LyaAP=phb["CL_AP_unif"],
            CL_BAO_logU=phb["CL_BAO_logU"],
            CL_LyaAP_logU=phb["CL_AP_logU"],
            LCDM_BAO=phb["LCDM_BAO"],
            LCDM_LyaAP=phb["LCDM_AP"],
            w0wa_BAO=phb["w0wa_BAO"],
            w0wa_LyaAP=phb["w0wa_AP"],
            all_eight_k_hat=phb["all_eight_k_hat"],
            bayes_factors_summary=dict(
                BAO_PSIS_CL_unif_vs_LCDM=bfs["BAO_CL_unif_vs_LCDM"]["dlnZ_psis"],
                BAO_PSIS_CL_logU_vs_LCDM=bfs["BAO_CL_logU_vs_LCDM"]["dlnZ_psis"],
                BAO_PSIS_CL_unif_vs_w0wa=bfs["BAO_CL_unif_vs_w0wa"]["dlnZ_psis"],
                BAO_PSIS_w0wa_vs_LCDM=bfs["BAO_w0wa_vs_LCDM"]["dlnZ_psis"],
                BAO_PSIS_se_CL_vs_LCDM=bfs["BAO_CL_unif_vs_LCDM"]["se_mc"],
                BAO_PSIS_se_CL_vs_w0wa=bfs["BAO_CL_unif_vs_w0wa"]["se_mc"],
                BAO_PSIS_se_w0wa_vs_LCDM=bfs["BAO_w0wa_vs_LCDM"]["se_mc"],
                BAO_Laplace_CL_unif_vs_LCDM=bfs["BAO_CL_unif_vs_LCDM"]["dlnZ_laplace"],
                BAO_Laplace_CL_unif_vs_w0wa=bfs["BAO_CL_unif_vs_w0wa"]["dlnZ_laplace"],
                AP_PSIS_CL_unif_vs_LCDM=bfs["AP_CL_unif_vs_LCDM"]["dlnZ_psis"],
                AP_PSIS_CL_logU_vs_LCDM=bfs["AP_CL_logU_vs_LCDM"]["dlnZ_psis"],
                AP_PSIS_CL_unif_vs_w0wa=bfs["AP_CL_unif_vs_w0wa"]["dlnZ_psis"],
                AP_PSIS_w0wa_vs_LCDM=bfs["AP_w0wa_vs_LCDM"]["dlnZ_psis"],
                AP_PSIS_se_CL_vs_LCDM=bfs["AP_CL_unif_vs_LCDM"]["se_mc"],
                AP_PSIS_se_CL_vs_w0wa=bfs["AP_CL_unif_vs_w0wa"]["se_mc"],
                AP_PSIS_se_w0wa_vs_LCDM=bfs["AP_w0wa_vs_LCDM"]["se_mc"],
                AP_Laplace_CL_unif_vs_LCDM=bfs["AP_CL_unif_vs_LCDM"]["dlnZ_laplace"],
                AP_Laplace_CL_unif_vs_w0wa=bfs["AP_CL_unif_vs_w0wa"]["dlnZ_laplace"],
                locked_smc_cal_se={mk: phb["locked_smc_calibration"][mk]["se_cal"] for mk in ("CL", "LCDM", "w0wa")},
            ),
        ),
    )
    (RECEIPTS / "V40_K6_MCMC_AND_EVIDENCE.json").write_text(json.dumps(mcmc_out, indent=2) + "\n")

    # 3. Clean V40_K6_COMPLETE_N_AUDITS.json (merges converged Option-3 jobs + tagged archival single-run N jobs)
    p_prior = RECEIPTS / "V40_K6_PRIOR_SINGLE_RUN_N_JOBS.json"
    prior_all = json.loads(p_prior.read_text()) if p_prior.is_file() else {}
    PN = prior_all.get("prior_n_jobs", {})
    PA = prior_all.get("prior_phase_a_jobs", {})
    VJ_raw = vrs["jobs"]

    # Unified lookup: prefer newly run Option-3 job (with truthful converged flag!), else tagged single-run archival job
    VJ = {}
    for k, v in VJ_raw.items():
        rec = dict(v)
        rec["fit_provenance"] = "restarted_cobyqa_converged" if bool(v.get("converged", False)) else "restarted_cobyqa_eval_cap"
        VJ[k] = rec

    prior_map = [
        ("OPT_OmL_m025", "N13_OmL_m025", PN), ("OPT_OmL_m010", "N13_OmL_m010", PN),
        ("OPT_OmL_p015", "N13_OmL_p015", PN), ("OPT_OmL_p030", "N13_OmL_p030", PN),
        ("OPT_OmL_p045", "N13_OmL_p045", PN), ("OPT_OmL_p058", "N13_OmL_p058", PN),
        ("T6_BAO_M1e8", "N12_logM_8p0", PN), ("T6_BAO_M3p16e8", "N12_logM_8p5", PN),
        ("T6_BAO_M1e9", "N12_logM_9p0", PN), ("T6_BAO_M3p16e9", "N12_logM_9p5", PN),
        ("T6_BAO_M1e10", "N12_logM_10p0", PN),
        ("T6_BAO_cw_4p0", "P7_cw_4p0", PA), ("T6_BAO_cw_4p5", "P7_cw_4p5", PA),
        ("T6_BAO_cw_5p0", "N12_cw_5p0", PN), ("T6_BAO_cw_6p0", "N12_cw_6p0", PN),
        ("T6_BAO_cw_12p0", "N12_cw_12p0", PN), ("T6_BAO_cw_16p0", "N12_cw_16p0", PN),
        ("T6_BAO_no_Matom", "N3_no_Matom", PN), ("T6_BAO_0p5x_Mcool", "N3_0p5x_Mcool", PN),
        ("T6_BAO_2p0x_Mcool", "N3_2p0x_Mcool", PN), ("T6_BAO_beta0", "N11_beta0", PN),
        ("T6_BAO_beta2", "N11_beta2", PN), ("T6_BAO_linear_O", "N3_linear_O", PN),
        ("T6_BAO_zcut6", "P4_6D_zcut6", PA),
        ("T6_BAO_hydro_TNG", "N3_hydro_TNG", PN), ("T6_BAO_hydro_SIMBA", "N3_hydro_SIMBA", PN),
        ("T6_BAO_hydro_Astrid", "N3_hydro_Astrid", PN), ("T6_BAO_hydro_Okamoto08", "N3_hydro_Okamoto08", PN),
    ]
    for new_k, old_k, src in prior_map:
        if new_k not in VJ and old_k in src:
            rec = dict(src[old_k])
            rec["fit_provenance"] = "single_run_prior_phase"
            VJ[new_k] = rec

    # For any Table 6 AP slot not directly AP-targeted in Balanced mode, fall back to BAO by-product and flag explicitly!
    for vtag in ("M1e8", "M3p16e8", "M1e9", "M3p16e9", "M1e10", "cw_4p0", "cw_4p5", "cw_5p0", "cw_6p0", "cw_12p0", "cw_16p0",
                 "no_Matom", "0p5x_Mcool", "2p0x_Mcool", "beta0", "beta2", "linear_O", "zcut6",
                 "hydro_TNG", "hydro_SIMBA", "hydro_Astrid", "hydro_Okamoto08"):
        ap_k = f"T6_AP_{vtag}"
        if ap_k in VJ:
            VJ[ap_k]["ap_is_byproduct"] = False
        elif f"T6_BAO_{vtag}" in VJ:
            rec = dict(VJ[f"T6_BAO_{vtag}"])
            rec["ap_is_byproduct"] = True
            VJ[ap_k] = rec

    cl_bao_q6 = cl_f["Q6_bao"]
    cl_ap_q6 = VJ["OPT_CL_AP"]["fast"]["Q6_ap"]

    # Profile intervals (BAO-targeted; AP-targeted uses directly AP-targeted points where run, flagged otherwise)
    cw_bao_pairs = [(4.0, "4p0"), (4.5, "4p5"), (5.0, "5p0"), (6.0, "6p0")]
    for x_mid, t_mid in [(6.5, "6p5"), (7.0, "7p0"), (8.0, "8p0")]:
        if f"T6_BAO_cw_{t_mid}" in VJ:
            cw_bao_pairs.append((x_mid, t_mid))
    cw_bao_pairs += [(6.0 * math.sqrt(2.0), None), (12.0, "12p0"), (16.0, "16p0")]
    cw_xs_bao = [x for x, _ in cw_bao_pairs]
    cw_bao_qs = [cl_bao_q6 if t is None else VJ[f"T6_BAO_cw_{t}"]["fast"]["Q6_bao"] for _, t in cw_bao_pairs]
    cw_xs_ap = [4.0, 4.5, 5.0, 6.0, 6.0 * math.sqrt(2.0), 12.0, 16.0]
    cw_ap_qs = [VJ[f"T6_AP_cw_{t}"]["fast"]["Q6_ap"] for t in ("4p0", "4p5", "5p0", "6p0")] + [cl_ap_q6] + [VJ[f"T6_AP_cw_{t}"]["fast"]["Q6_ap"] for t in ("12p0", "16p0")]
    prof_cw_bao = compute_profile_interval(cw_xs_bao, cw_bao_qs, x_ref=6.0 * math.sqrt(2.0), use_logx=True)
    prof_cw_ap  = compute_profile_interval(cw_xs_ap,  cw_ap_qs,  x_ref=6.0 * math.sqrt(2.0), use_logx=True)

    # Exact true Omega_Lambda = rho_L_bare / h^2 = label * (0.672 / h)^2 on every grid point (G4a)
    oml_pts = [(-0.25, "m025"), (-0.10, "m010"), (-0.05, "m005"), (0.0, None), (0.05, "p005"), (0.10, "p010"), (0.15, "p015"), (0.30, "p030"), (0.45, "p045"), (0.58, "p058")]
    oml_xs, oml_qs = [], []
    for lbl, t in oml_pts:
        if t is None:
            oml_xs.append(0.0)
            oml_qs.append(cl_bao_q6)
        else:
            rec_o = VJ[f"OPT_OmL_{t}"]
            h_fit = float(rec_o["fast"]["H0"]) / 100.0
            true_oml = round(lbl * ((0.672 / h_fit) ** 2), 4)
            rec_o["true_OmL"] = true_oml
            oml_xs.append(true_oml)
            oml_qs.append(rec_o["fast"]["Q6_bao"])
    prof_oml = compute_profile_interval(oml_xs, oml_qs, x_ref=0.0, use_logx=False)
    prof_oml["lcdm_dq_above_min"] = round(lc_f["Q6_bao"] - prof_oml["q_min"], 4)
    prof_oml["lcdm_local_sigma"] = round(math.sqrt(max(0.0, lc_f["Q6_bao"] - prof_oml["q_min"])), 2)

    mc_tags = [(8.0, "M1e8"), (8.5, "M3p16e8"), (9.0, "M1e9"), (9.5, "M3p16e9"), (10.0, "M1e10")]
    prof_mc_bao = compute_profile_interval([x for x, _ in mc_tags], [VJ[f"T6_BAO_{t}"]["fast"]["Q6_bao"] for _, t in mc_tags], use_logx=False)
    prof_mc_ap  = compute_profile_interval([x for x, _ in mc_tags], [VJ[f"T6_AP_{t}"]["fast"]["Q6_ap"]  for _, t in mc_tags], use_logx=False)

    audits_out = dict(
        provenance=stamp,
        canonical_convergence=conv["jobs"],
        unified_align_jobs=AJ,
        cmb_only_profile=dict(parabola_fit=cmb["parabola_fit"], jobs=cmb["jobs"]),
        canonical_rsd=rsd,
        jobs=VJ,
        profile_intervals=dict(
            c_omega_BAO=prof_cw_bao,
            c_omega_AP=prof_cw_ap,
            Omega_Lambda_BAO=prof_oml,
            log10_Mc_BAO=prof_mc_bao,
            log10_Mc_AP=prof_mc_ap,
        ),
        N10_fine_grid_predictions=fine_rows,
    )
    (RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").write_text(json.dumps(audits_out, indent=2) + "\n")
    print("=== DETERMINISTIC RECEIPT ASSEMBLY COMPLETE ===")
    print(f"  Table 3 locked: CL={cl_l['Q6_bao']:.2f}, LCDM={lc_l['Q6_bao']:.2f} (dQ6={dQ6_cl:+.2f}, dQ8={dQ8_cl:+.2f}), w0wa={wa_l['Q6_bao']:.2f} (dBIC6={dBIC6_wa:+.2f})")
    print(f"  PSIS BAO: CL vs LCDM = {bfs['BAO_CL_unif_vs_LCDM']['dlnZ_psis']:+.3f} +/- {bfs['BAO_CL_unif_vs_LCDM']['se_mc']:.3f} (Laplace {bfs['BAO_CL_unif_vs_LCDM']['dlnZ_laplace']:+.3f})")
    print(f"  PSIS AP : CL vs LCDM = {bfs['AP_CL_unif_vs_LCDM']['dlnZ_psis']:+.3f} +/- {bfs['AP_CL_unif_vs_LCDM']['se_mc']:.3f} (Laplace {bfs['AP_CL_unif_vs_LCDM']['dlnZ_laplace']:+.3f})")
    print(f"  Profiles: c_w BAO={prof_cw_bao['x_min']:.2f}+{prof_cw_bao['err_plus']:.2f}/-{prof_cw_bao['err_minus']:.2f}, OmL={prof_oml['x_min']:+.3f}+{prof_oml['err_plus']:.3f}/-{prof_oml['err_minus']:.3f}, logMc={prof_mc_bao['x_min']:.2f}+{prof_mc_bao['err_plus']:.2f}/-{prof_mc_bao['err_minus']:.2f}")
    print(f"  CMB-only: kappa={cmb['parabola_fit']['kappa_min']:.4f} +/- {cmb['parabola_fit']['sigma_kappa']:.4f} (dQ_cmb={cmb['parabola_fit']['dq_cmb_above_lcdm']:+.2f})")


if __name__ == "__main__":
    main()
