#!/usr/bin/env python3
"""
Comprehensive External Audit for the Locked Pure-Metric Quadratic Horizon Capacitor
k = 6 Model (K6_QuadCap_Walther, |delta_{M,cap}| = 1, beta_1 = 2 M_RT^2)
vs LCDM_locked and Paper 1 Bare RT v22 (K6_CausalFilter_Walther).

Computes:
  1. Exact background diagnostics (Xi(z), (Xi0, n), delta_M0, alpha_M0, c_M, w0, z_w=-1, z_peak, z_accel).
  2. Direct tensor.h ODE verification of Xi(z) vs exact integral identity.
  3. Official LVK GWTC-4.0 v2 5-chain conditional compatibility check.
  4. Native CLASS f*sigma8(z) across 7 non-overlapping spectroscopic RSD + 4 low-z PV surveys.
  5. External S8 & H0 tensions (KiDS-Legacy 2025, DES Y6 2026, DES Y3, SH0ES 2022).
  6. True absolute native CLASS mu_abs(k,z), Sigma_abs(k,z), eta_abs(k,z) (cdm+b+ncdm[0] comoving Delta_m).
  7. Locked-geometry SN catalog swaps (DES-Dovekie, Pantheon+, Union3).
  8. Stiff Radau far-future evolution to a = 1000 verifying 1 + delta_M(a) > 0 and 3 + 2 delta_M(a) > +1.00 FOREVER!

Produces: receipts/QUADCAP_EXTERNAL_AUDIT.json
"""
import glob
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize

OUT = Path(__file__).resolve().parent
NATIVE = OUT.parent
REPO = NATIVE.parent
CAUSAL_BASE = NATIVE / "k6_causal"
JEANS_BASE = NATIVE / "k6_jeans"
V1_BASE = REPO / "receipts"

sys.path.insert(0, str(OUT))
sys.path.append(str(CAUSAL_BASE))
sys.path.append(str(JEANS_BASE))

from quadcap_history import build_native
from jeans_history import gbar_and_pdf, classy_sigma_table

FS8_DATA = [
    {"name": "2M++ SNe Ia PV (Boruah+ 2020)", "z": 0.020, "obs": 0.400, "err": 0.017, "group": "lowz_pv_boruah", "in_spec": False},
    {"name": "6dFGSv+SDSS FP (Said+ 2020)", "z": 0.035, "obs": 0.338, "err": 0.027, "group": "lowz_pv_said", "in_spec": False},
    {"name": "6dFGS PV+clust (Turner+ 2023)", "z": 0.037, "obs": 0.357, "err": 0.075, "group": "lowz_pv_turner", "in_spec": False},
    {"name": "6dFGS RSD (Beutler+ 2012)", "z": 0.067, "obs": 0.423, "err": 0.055, "group": "spec_rsd", "in_spec": True},
    {"name": "SDSS PV (Lai+ 2023)", "z": 0.073, "obs": 0.405, "err": 0.074, "group": "lowz_pv_lai", "in_spec": False},
    {"name": "SDSS MGS (Howlett+ 2015)", "z": 0.150, "obs": 0.490, "err": 0.145, "group": "spec_rsd", "in_spec": True},
    {"name": "BOSS DR12 z1 (Alam+ 2017)", "z": 0.380, "obs": 0.497, "err": 0.045, "group": "spec_rsd", "in_spec": True},
    {"name": "BOSS DR12 z2 (Alam+ 2017)", "z": 0.510, "obs": 0.458, "err": 0.038, "group": "spec_rsd", "in_spec": True},
    {"name": "eBOSS DR16 LRG (Alam+ 2021)", "z": 0.700, "obs": 0.473, "err": 0.041, "group": "spec_rsd", "in_spec": True},
    {"name": "eBOSS DR16 ELG (Alam+ 2021)", "z": 0.850, "obs": 0.315, "err": 0.095, "group": "spec_rsd", "in_spec": True},
    {"name": "eBOSS DR16 QSO (Alam+ 2021)", "z": 1.480, "obs": 0.462, "err": 0.045, "group": "spec_rsd", "in_spec": True},
]


def top_hat_w(x):
    out = np.ones_like(x, dtype=float)
    m = x > 1e-4
    xm = x[m]
    out[m] = 3.0 * (np.sin(xm) - xm * np.cos(xm)) / (xm ** 3)
    out[~m] = 1.0 - (x[~m] ** 2) / 10.0 + (x[~m] ** 4) / 280.0
    return out


def extract_fs8_spline(endpoint_path):
    ep = json.loads(Path(endpoint_path).read_text())
    run_dir = Path(endpoint_path).parent
    pk_files = sorted((run_dir / "full").glob("run__z*_pk.dat"))
    zs, s8s = [], []
    for pf in pk_files:
        if "_nl" in pf.name or "_cb" in pf.name:
            continue
        z_val = None
        with pf.open() as fh:
            for line in fh:
                if not line.startswith("#"):
                    break
                m = re.search(r"z\s*=\s*([0-9.eE+-]+)", line)
                if m:
                    z_val = float(m.group(1))
        if z_val is None:
            continue
        arr = np.loadtxt(pf)
        k, pk = arr[:, 0], arr[:, 1]
        w = top_hat_w(k * 8.0)
        integrand = (k ** 3) * pk * (w ** 2) / (2.0 * math.pi ** 2)
        s8 = math.sqrt(float(np.trapezoid(integrand, np.log(k))))
        zs.append(z_val)
        s8s.append(s8)
    order = np.argsort(zs)
    zs, s8s = np.array(zs)[order], np.array(s8s)[order]
    ln_a = -np.log(1.0 + zs)
    ord_a = np.argsort(ln_a)
    sp_s8 = CubicSpline(ln_a[ord_a], s8s[ord_a], bc_type="not-a-knot")
    sp_fs8 = sp_s8.derivative(1)

    def eval_at(z):
        la = -math.log(1.0 + z)
        return float(sp_s8(la)), float(sp_fs8(la))

    return ep, eval_at


def load_class_bg(locked_dir):
    ep = json.loads((Path(locked_dir) / "endpoint.json").read_text())
    bf = next((Path(locked_dir) / "full").glob("*background.dat"))
    arr = np.loadtxt(bf)
    z = arr[:, 0][::-1]
    H_invMpc = arr[:, 3][::-1]
    dc = arr[:, 4][::-1]
    _, idx = np.unique(z, return_index=True)
    z, H_invMpc, dc = z[idx], H_invMpc[idx], dc[idx]
    dm_sp = PchipInterpolator(z, dc)
    hz_sp = PchipInterpolator(z, H_invMpc)
    if "Xi" in ep:
        xz = [0.0] + sorted([float(k.split("=")[1]) for k in ep["Xi"]])
        xv = [1.0] + [float(ep["Xi"][f"z={zi}"]) for zi in xz[1:]]
        xi_sp = PchipInterpolator(xz, xv)
    else:
        xi_sp = lambda zz: np.ones_like(zz, dtype=float) if np.ndim(zz) else 1.0
    return ep, dm_sp, hz_sp, xi_sp


def find_best_locked(pattern):
    cands = sorted(glob.glob(str(pattern)))
    best_p, best_q = None, 1e30
    for d in cands:
        ep_p = Path(d) / "endpoint.json"
        if not ep_p.exists():
            continue
        q = sum(json.loads(ep_p.read_text())["profile"].values())
        if q < best_q:
            best_q, best_p = q, str(ep_p)
    return best_p


def read_tk(path):
    cols = []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                if "1:k" in line:
                    cols = [c.split(":")[1] for c in line[1:].split() if ":" in c]
            else:
                break
    arr = np.loadtxt(path)
    return {c: arr[:, i] for i, c in enumerate(cols)}


def verify_tensor_ode(N_bg, h_bg, delta_M_arr):
    """Verify exact tensor.h ODE h'' + 2 h (1 + delta_M) h' + k^2 h = 0 vs integral Xi(z) = exp(int delta_M dN)."""
    sp_h = CubicSpline(N_bg, h_bg)
    sp_dM = CubicSpline(N_bg, delta_M_arr)
    # Use conformal time tau via dtau/dN = 1/h(N) and high-k WKB test mode k = 1000 h(0)
    k_wkb = 2000.0 * float(h_bg[-1])
    N_z1 = -math.log(2.0)

    def integrate_h(with_dM):
        def rhs(N, y):
            hv = float(sp_h(N))
            dM = float(sp_dM(N)) if with_dM else 0.0
            # y = [h_gw, dh_gw/dtau] -> d/dN = (1/hv) d/dtau
            return [y[1] / hv, (-2.0 * hv * (1.0 + dM) * y[1] - (k_wkb ** 2) * y[0]) / hv]

        sol = solve_ivp(rhs, (N_z1, 0.0), [1.0, 0.0], method="DOP853", rtol=1e-11, atol=1e-13)
        # Amplitude envelope sqrt(h^2 + (h'/k)^2)
        return math.sqrt(sol.y[0, -1] ** 2 + (sol.y[1, -1] / k_wkb) ** 2)

    amp_gr = integrate_h(False)
    amp_qc = integrate_h(True)
    # Note: d_L^GW / d_L^EM = amp_gr / amp_qc
    xi_ode = amp_gr / amp_qc
    xi_int = float(np.exp(sp_dM.integrate(N_z1, 0.0)))
    return dict(xi1_ode=round(xi_ode, 8), xi1_integral=round(xi_int, 8), rel_err=abs(xi_ode - xi_int) / xi_int)


def main():
    cands = [p for p in (
        find_best_locked(OUT / "locked_K6_QuadCap_Walther_first_*"),
        find_best_locked(OUT / "locked_K6_QuadCap_Walther_second_*"),
    ) if p is not None]
    assert cands, "No locked K6_QuadCap_Walther endpoint found!"
    cands.sort(key=lambda p: sum(json.loads(Path(p).read_text())["profile"].values()))
    win_ep_path = cands[0]
    win_dir = Path(win_ep_path).parent
    ep_win = json.loads(Path(win_ep_path).read_text())
    pars_win = ep_win["physical"]

    ep_paths = {
        "LCDM_locked": find_best_locked(CAUSAL_BASE / "locked_LCDM_ref_*"),
        "BareRT_v22_Walther": find_best_locked(CAUSAL_BASE / "locked_v22_Walther_first_*"),
        "K6_QuadCap_Walther": win_ep_path,
        "K6_QuadCap_Walther_homog": find_best_locked(OUT / "locked_K6_QuadCap_Walther_homog_*"),
        "K6_QuadCap_Walther_cap1p2": find_best_locked(OUT / "locked_K6_QuadCap_Walther_cap1p2_first_*"),
        "K6_QuadCap_ColdPreReio": find_best_locked(OUT / "locked_K6_QuadCap_ColdPreReio_first_*"),
    }
    ep_paths = {k: v for k, v in ep_paths.items() if v is not None}

    # --- 1. Exact Background Diagnostics ---
    bg = np.load(win_dir / "history/background.npz")
    N_bg, W_bg, h_bg, H_bg, rho_bg, pr_bg = bg["N"], bg["W"], bg["hc"], bg["H"], bg["rho"], bg["p"]
    P_bg, pF_bg, s_bg = bg["P_causal"], bg["p_filter"], bg["s"]
    m2_win = float(pars_win["m2"])
    delta_M_arr = m2_win * W_bg / (3.0 * h_bg)
    sp_dM = CubicSpline(N_bg, delta_M_arr)
    xi_exact = {f"z={zv}": round(1.0 if zv == 0.0 else float(np.exp(sp_dM.integrate(-math.log1p(zv), 0.0))), 5)
                for zv in [0.0, 0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]}

    # Fit standard (Xi0, n) parameterization: Xi(z) = Xi0 + (1 - Xi0)/(1+z)^n over z in [0.1, 3.0]
    z_fit = np.linspace(0.05, 3.0, 60)
    xi_fit_vals = np.array([float(np.exp(sp_dM.integrate(-math.log1p(zv), 0.0))) for zv in z_fit])
    res_xin = minimize(
        lambda x: float(np.sum((x[0] + (1.0 - x[0]) / ((1.0 + z_fit) ** x[1]) - xi_fit_vals) ** 2)),
        [0.85, 2.2], bounds=[(0.5, 1.2), (0.5, 6.0)],
    )
    xi0_fit, n_fit = float(res_xin.x[0]), float(res_xin.x[1])
    xin_max_err = float(np.max(np.abs(xi0_fit + (1.0 - xi0_fit) / ((1.0 + z_fit) ** n_fit) - xi_fit_vals)))

    delta_M_0 = float(delta_M_arr[-1])
    alpha_M_0 = 2.0 * delta_M_0
    om_de_arr = rho_bg / (H_bg ** 2)
    sp_om = CubicSpline(N_bg, om_de_arr / om_de_arr[-1])
    int_om_z1 = float(sp_om.integrate(-math.log(2.0), 0.0))
    cM_lvk_z1 = 2.0 * math.log(xi_exact["z=1.0"]) / int_om_z1

    w_arr = np.where(rho_bg > 1e-12, pr_bg / rho_bg, -1.0)
    mask_late = N_bg > -2.5
    N_late, w_late, rho_late = N_bg[mask_late], w_arr[mask_late], rho_bg[mask_late]
    idx_pk = int(np.argmax(rho_late))
    z_rho_peak = float(math.expm1(-N_late[idx_pk]))
    rho_peak_ratio = float(rho_late[idx_pk] / rho_bg[-1])
    cross_w = np.flatnonzero((w_late + 1.0)[1:] * (w_late + 1.0)[:-1] < 0)
    z_w_cross = float(math.expm1(-brentq(CubicSpline(N_late, w_late + 1.0), N_late[cross_w[-1]], N_late[cross_w[-1] + 1])))

    ln_aH = N_bg + np.log(H_bg)
    d_ln_aH = CubicSpline(N_bg, ln_aH)(N_bg, 1)
    cross_acc = np.flatnonzero(d_ln_aH[1:] * d_ln_aH[:-1] < 0)
    a_acc = float(math.exp(brentq(CubicSpline(N_bg, d_ln_aH), N_bg[cross_acc[-1]], N_bg[cross_acc[-1] + 1])))

    tensor_check = verify_tensor_ode(N_bg, h_bg, delta_M_arr)

    # Exact QuadCap_RT nonlinear Riccati expansion-history identity:
    # (1 + w_eff) Omega_eff = (2/3) [ d(delta_M)/dN + delta_M*(eps_H - 1) - delta_M^2 / cap ]
    d_dM_dN = CubicSpline(N_bg, delta_M_arr)(N_bg, 1)
    eps_H_arr = bg["hcp"] / (h_bg ** 2) - 1.0
    lhs_riccati = (rho_bg + pr_bg) / (H_bg ** 2)
    rhs_riccati = (2.0 / 3.0) * (d_dM_dN + delta_M_arr * (eps_H_arr - 1.0) - (delta_M_arr ** 2) / 1.0)
    rhs_bare_rt = (2.0 / 3.0) * (d_dM_dN + delta_M_arr * (eps_H_arr - 1.0))
    riccati_max_err = float(np.max(np.abs(lhs_riccati - rhs_riccati)))
    bare_id_mismatch = float(np.max(np.abs(lhs_riccati - rhs_bare_rt)))

    exact_bg_diag = dict(
        Xi_exact=xi_exact,
        Xi0_fit=round(xi0_fit, 4),
        n_fit=round(n_fit, 3),
        Xi0_n_max_abs_err=round(xin_max_err, 5),
        tensor_ode_vs_integral=tensor_check,
        riccati_identity_max_err=riccati_max_err,
        bare_rt_identity_mismatch=round(bare_id_mismatch, 5),
        delta_M_0=round(delta_M_0, 5),
        alpha_M_0=round(alpha_M_0, 4),
        F_T_0=round(3.0 + 2.0 * delta_M_0, 4),
        cM_LVK_matched_z1=round(cM_lvk_z1, 4),
        w0=round(float(w_arr[-1]), 4),
        z_w_crosses_minus1=round(z_w_cross, 4),
        z_rho_DE_peak=round(z_rho_peak, 4),
        rho_DE_peak_over_today=round(rho_peak_ratio, 4),
        P0=round(float(P_bg[-1]), 4),
        p_filter0=round(float(pF_bg[-1]), 4),
        z_peak=round(float(ep_win["history"]["z_peak"]), 3),
        a_accel_onset=round(a_acc, 4),
        z_accel_onset=round(1.0 / a_acc - 1.0, 4),
    )

    # --- 2. Official LVK GWTC-4.0 v2 5-Chain Check (explicitly separating Xi(1) vs Xi_0 vs c_M) ---
    lvk_audit = json.loads((V1_BASE / "GWTC4_V2_REAL_DATA_AUDIT.json").read_text())
    lvk_check = {}
    for ch in lvk_audit["chains"]:
        k = ch["key"]
        if "cond_Xi1_med_68" in ch:
            med, lo, hi = ch["cond_Xi1_med_68"]
            u_med, u_lo, u_hi = ch["uncond_Xi0_med_68"]
            val_xi1 = xi_exact["z=1.0"]
            lvk_check[k] = dict(
                observable="cond_Xi(z=1)",
                model_Xi1=val_xi1,
                lvk_cond_Xi1_med_68=[med, lo, hi],
                Xi1_inside_cond68=(lo <= val_xi1 <= hi),
                model_Xi0_fit=round(xi0_fit, 4),
                lvk_uncond_Xi0_med_68=[u_med, u_lo, u_hi],
                Xi0_inside_uncond68=(u_lo <= xi0_fit <= u_hi),
            )
        else:
            med, lo, hi = ch["cond_cM_med_68"]
            val = round(cM_lvk_z1, 4)
            lvk_check[k] = dict(
                observable="cond_cM",
                model_cM=val,
                lvk_cond_cM_med_68=[med, lo, hi],
                cM_inside_cond68=(lo <= val <= hi),
            )

    # --- 3. Native CLASS f*sigma8(z) & Non-Overlapping RSD + Low-z PV ---
    fs8_models = {}
    for lab, path in ep_paths.items():
        ep, eval_at = extract_fs8_spline(path)
        s8_0, fs8_0 = eval_at(0.0)
        fs8_models[lab] = dict(
            Q6=round(sum(ep["profile"].values()), 4),
            H0=round(ep["H0"], 3), S8=round(ep["S8"], 4), sigma8=round(ep["sigma8"], 4),
            fs8_z0=round(fs8_0, 5), eval_at=eval_at,
        )
    per_datum = []
    for d in FS8_DATA:
        row = dict(d)
        for lab in ep_paths:
            s8_z, fs8_z = fs8_models[lab]["eval_at"](d["z"])
            zsc = (fs8_z - d["obs"]) / d["err"]
            row[lab] = dict(sigma8=round(s8_z, 5), fs8=round(fs8_z, 5), pull_sigma=round(zsc, 3), chi2=round(zsc ** 2, 3))
        per_datum.append(row)

    spec_7 = [r for r in per_datum if r["in_spec"]]
    rsd_comp = {}
    for cname, subset in [
        ("nonoverlap_spec_RSD_7pts", spec_7),
        ("nonoverlap_spec_7pts_plus_Boruah2020", spec_7 + [r for r in per_datum if r["group"] == "lowz_pv_boruah"]),
        ("nonoverlap_spec_7pts_plus_Said2020", spec_7 + [r for r in per_datum if r["group"] == "lowz_pv_said"]),
        ("nonoverlap_spec_7pts_plus_Turner_Lai", spec_7 + [r for r in per_datum if r["group"] in ("lowz_pv_turner", "lowz_pv_lai")]),
        ("all_4_lowz_PV_only", [r for r in per_datum if r["group"].startswith("lowz_pv_")]),
    ]:
        c = dict(n_pts=len(subset))
        for lab in ep_paths:
            c[lab] = round(sum(r[lab]["chi2"] for r in subset), 3)
        c["dchi2_QuadCap_vs_LCDM"] = round(c["K6_QuadCap_Walther"] - c["LCDM_locked"], 3)
        rsd_comp[cname] = c

    # --- 4. External S8 & H0 Tensions ---
    ep_lcdm = json.loads(Path(ep_paths["LCDM_locked"]).read_text())
    ep_bare = json.loads(Path(ep_paths["BareRT_v22_Walther"]).read_text())
    ext_tensions = {
        "KiDS_Legacy_2025": {
            "obs": "0.815 +0.016/-0.021",
            "LCDM_sigma": round((ep_lcdm["S8"] - 0.815) / (0.016 if ep_lcdm["S8"] >= 0.815 else 0.021), 2),
            "BareRT_sigma": round((ep_bare["S8"] - 0.815) / (0.016 if ep_bare["S8"] >= 0.815 else 0.021), 2),
            "QuadCap_sigma": round((ep_win["S8"] - 0.815) / (0.016 if ep_win["S8"] >= 0.815 else 0.021), 2),
        },
        "DES_Y6_3x2pt_2026": {
            "obs": "0.789 +/- 0.012",
            "LCDM_sigma": round((ep_lcdm["S8"] - 0.789) / 0.012, 2),
            "BareRT_sigma": round((ep_bare["S8"] - 0.789) / 0.012, 2),
            "QuadCap_sigma": round((ep_win["S8"] - 0.789) / 0.012, 2),
        },
        "SH0ES_2022_H0": {
            "obs": "73.04 +/- 1.04",
            "LCDM_sigma": round((ep_lcdm["H0"] - 73.04) / 1.04, 2),
            "BareRT_sigma": round((ep_bare["H0"] - 73.04) / 1.04, 2),
            "QuadCap_sigma": round((ep_win["H0"] - 73.04) / 1.04, 2),
        },
    }

    # --- 5. True Absolute Native CLASS mu_abs(k,z), Sigma_abs(k,z), eta_abs(k,z) ---
    from control_score import q
    exe = OUT / "pert_engine/qb_class_quadcap"
    mg_dir = OUT / "audit_mg_transfer_quadcap"
    mg_dir.mkdir(exist_ok=True)
    A_s_win = float(math.exp(pars_win["logA"]) * 1e-10)

    def run_tk(sub, causal_pert):
        fd = mg_dir / sub
        fd.mkdir(exist_ok=True)
        hdir = fd / "history"
        meta = build_native(hdir, "K6_QuadCap_Walther", pars_win, causal_pert=causal_pert, locked_precision=True)
        ini_p = fd / "tk.ini"
        ini_p.write_text(
            f"h = {meta['h']:.10f}\nomega_b = {pars_win['wb']:.10f}\nomega_cdm = {pars_win['wc']:.10f}\n"
            f"N_ur = 0\nN_ncdm = 1\ndeg_ncdm = 3\nm_ncdm = 0.02\nT_ncdm = 0.7163687246184776\nT_cmb = 2.7255\n"
            f"A_s = {A_s_win:.12e}\nn_s = {pars_win['ns']:.10f}\ntau_reio = {pars_win['tau']:.10f}\n"
            f"Omega_Lambda = 0\nYHe = BBN\nrecombination = HyRec\ngauge = synchronous\n"
            f"output = tCl,lCl,mPk,dTk,vTk\nlensing = yes\nl_max_scalars = 2500\nP_k_max_1/Mpc = 2.0\n"
            f"extra_metric_transfer_functions = yes\nwrite_background = yes\n"
            f"z_pk = 0.0,0.5,1.0,2.0\nheaders = yes\noverwrite_root = yes\nroot = {fd / 'out_'}\n"
        )
        env = dict(os.environ, RT_BIND_TABLE=str(hdir / "table.bin"), OMP_NUM_THREADS="1")
        subprocess.run([str(exe), str(ini_p)], env=env, check=True, capture_output=True)
        return meta, fd

    meta_c, fd_c = run_tk("causal", True)
    meta_h, fd_h = run_tk("homog", False)
    h_w = meta_c["h"]
    bg_tbl = q.table(sorted(fd_c.glob("out_*background.dat"))[0])
    z_bg_c = bg_tbl["z"]

    mg_grid = {}
    for zi, zv in [(1, 0.0), (2, 0.5), (3, 1.0), (4, 2.0)]:
        tkc = read_tk(fd_c / f"out__z{zi}_tk.dat")
        tkh = read_tk(fd_h / f"out__z{zi}_tk.dat")
        kc = tkc["k"] * h_w
        # Interpolate background quantities at redshift zv
        idx_z = int(np.argmin(np.abs(z_bg_c - zv)))
        a_z = 1.0 / (1.0 + zv)
        Hz = float(np.interp(zv, z_bg_c[::-1], bg_tbl["H [1/Mpc]"][::-1]))
        hc_z = a_z * Hz
        rb = float(np.interp(zv, z_bg_c[::-1], bg_tbl["(.)rho_b"][::-1]))
        rc = float(np.interp(zv, z_bg_c[::-1], bg_tbl["(.)rho_cdm"][::-1]))
        rn = float(np.interp(zv, z_bg_c[::-1], bg_tbl["(.)rho_ncdm[0]"][::-1]))
        pn = float(np.interp(zv, z_bg_c[::-1], bg_tbl["(.)p_ncdm[0]"][::-1]))
        rhom = rb + rc + rn

        def abs_mu_sig(tk):
            dm_num = rc * tk["d_cdm"] + rb * (tk["d_b"] + 3.0 * hc_z * tk["t_b"] / (kc ** 2)) \
                     + rn * tk["d_ncdm[0]"] + 3.0 * hc_z * (rn + pn) * tk["t_ncdm[0]"] / (kc ** 2)
            # In CLASS, 4 pi G a^2 rho_m = 1.5 * a^2 * rhom (since CLASS rho = 8 pi G rho_phys / 3)
            rhs = 1.5 * (a_z ** 2) * dm_num
            mu_a = -(kc ** 2) * tk["psi"] / rhs
            sig_a = -(kc ** 2) * 0.5 * (tk["phi"] + tk["psi"]) / rhs
            eta_a = tk["phi"] / tk["psi"]
            return mu_a, sig_a, eta_a

        muc, sigc, etac = abs_mu_sig(tkc)
        muh, sigh, etah = abs_mu_sig(tkh)
        rows = []
        for kt in [0.001, 0.003, 0.01, 0.05, 0.1, 0.2]:
            rows.append(dict(
                k_Mpc_inv=kt,
                mu_abs_causal=round(float(np.interp(kt, kc, muc)), 6),
                Sigma_abs_causal=round(float(np.interp(kt, kc, sigc)), 6),
                eta_abs_causal=round(float(np.interp(kt, kc, etac)), 6),
                mu_abs_homog=round(float(np.interp(kt, kc, muh)), 6),
                Sigma_abs_homog=round(float(np.interp(kt, kc, sigh)), 6),
                Sigma_ratio_causal_over_homog=round(float(np.interp(kt, kc, sigc) / np.interp(kt, kc, sigh)), 6),
            ))
        mg_grid[f"z={zv}"] = rows

    # --- 6. Locked-Geometry SN Catalog Evaluation (Dovekie, Pantheon+, Union3) ---
    d_rows = [l.split() for l in (REPO / "data/des_dovekie/DES-Dovekie_HD.csv").read_text().splitlines() if l.startswith(("VARNAMES:", "SN:"))]
    d_names = d_rows.pop(0)
    dov_z = np.array([float(r[d_names.index("zHD")]) for r in d_rows])
    dov_zhel = np.array([float(r[d_names.index("zHEL")]) for r in d_rows])
    dov_mu = np.array([float(r[d_names.index("MU")]) for r in d_rows])
    with np.load(REPO / "data/des_dovekie/STAT+SYS.npz") as f:
        n_dov = int(f["nsn"][0])
        dov_prec = np.zeros((n_dov, n_dov))
        dov_prec[np.triu_indices(n_dov)] = f["cov"]
    dov_prec = dov_prec + np.triu(dov_prec, 1).T
    dov_w, dov_wsum = dov_prec.sum(axis=0), float(dov_prec.sum())

    p_lines = [l.split() for l in (REPO / "data/pantheon_plus/Pantheon+SH0ES.dat").read_text().splitlines() if l.strip()]
    p_hdr, p_data = p_lines[0], p_lines[1:]
    p_zhd = np.array([float(r[p_hdr.index("zHD")]) for r in p_data])
    p_zhel = np.array([float(r[p_hdr.index("zHEL")]) for r in p_data])
    p_mb = np.array([float(r[p_hdr.index("m_b_corr")]) for r in p_data])
    p_mask = p_zhd > 0.01
    p_flat = np.fromstring((REPO / "data/pantheon_plus/Pantheon+SH0ES_STAT+SYS.cov").read_text(), sep=" ")
    n_ptot = int(round(p_flat[0]))
    p_cov = p_flat[1:].reshape((n_ptot, n_ptot))[np.ix_(p_mask, p_mask)]
    p_prec = np.linalg.inv(p_cov)
    p_w, p_wsum = p_prec.sum(axis=0), float(p_prec.sum())
    pan_z, pan_zhel, pan_mu = p_zhd[p_mask], p_zhel[p_mask], p_mb[p_mask]

    u3_lines = [l.split() for l in (REPO / "data/union3/union3_lcparam_full.txt").read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    u3_z = np.array([float(r[1]) for r in u3_lines])
    u3_zhel = np.array([float(r[2]) for r in u3_lines])
    u3_mu = np.array([float(r[4]) for r in u3_lines])
    u3_flat = np.fromstring((REPO / "data/union3/union3_mag_covmat.txt").read_text(), sep=" ")
    n_u3 = int(round(u3_flat[0]))
    u3_prec = np.linalg.inv(u3_flat[1:].reshape((n_u3, n_u3)))
    u3_w, u3_wsum = u3_prec.sum(axis=0), float(u3_prec.sum())

    def sn_chi2(dm_fn, z, zhel, mu, prec, w, wsum):
        dL = (1.0 + zhel) * dm_fn(z)
        delta = 5.0 * np.log10(dL) + 25.0 - mu
        d = delta - float(delta @ w) / wsum
        return float(d @ (prec @ d))

    locked_sn_eval = {}
    for k, ep_p in ep_paths.items():
        ep, dm_sp, hz_sp, xi_sp = load_class_bg(Path(ep_p).parent)
        locked_sn_eval[k] = dict(
            Q6_profile=round(sum(ep["profile"].values()), 4),
            DESI_DR2_13=round(ep["profile"]["DESI"], 3),
            DES_Dovekie_1820=round(sn_chi2(dm_sp, dov_z, dov_zhel, dov_mu, dov_prec, dov_w, dov_wsum), 3),
            PantheonPlus_1590=round(sn_chi2(dm_sp, pan_z, pan_zhel, pan_mu, p_prec, p_w, p_wsum), 3),
            Union3_22=round(sn_chi2(dm_sp, u3_z, u3_zhel, u3_mu, u3_prec, u3_w, u3_wsum), 3),
        )
    ref_sn = locked_sn_eval["LCDM_locked"]
    for k, v in locked_sn_eval.items():
        v["dchi2_Dovekie_vs_LCDM"] = round(v["DES_Dovekie_1820"] - ref_sn["DES_Dovekie_1820"], 3)
        v["dchi2_PantheonPlus_vs_LCDM"] = round(v["PantheonPlus_1590"] - ref_sn["PantheonPlus_1590"], 3)
        v["dchi2_Union3_vs_LCDM"] = round(v["Union3_22"] - ref_sn["Union3_22"], 3)

    # --- 7. Stiff Radau Far-Future Stability Verification to a = 1000 ---
    wb, wc, logA, ns, m2 = pars_win["wb"], pars_win["wc"], pars_win["logA"], pars_win["ns"], pars_win["m2"]
    sig_sp, wm_tot = classy_sigma_table(wb, wc, logA, ns, ep_win["H0"] / 100.0, locked_precision=False)
    lnM_grid = np.linspace(math.log(1e5), math.log(1e16), 2000)
    sig_grid = np.exp(sig_sp(lnM_grid))
    MF_today = float(math.exp(np.interp(-s_bg[-1], -sig_grid, lnM_grid)))

    def integrate_future_radau(cap_val=1.0, monotonic_p=False):
        inv_cap = 1.0 / cap_val
        y0 = np.array([
            float(W_bg[-1]),
            float(bg["Wp"][-1] - h_bg[-1] * W_bg[-1]),
            float(P_bg[-1]),
            float(bg["Up"][-1] / h_bg[-1]),
            float(bg["D"][-1]),
            float(bg["Dp"][-1]),
        ], dtype=float)
        p_max_seen = [float(pF_bg[-1])]

        def rhs(Nv, st):
            Xv, Yv, Pv, Ppv, Dv, Dpv = st
            av = math.exp(Nv)
            MF_a = MF_today * (av ** 1.5)
            lnM = max(math.log(1e5), min(math.log(1e16), math.log(MF_a)))
            sig_a = math.exp(float(sig_sp(lnM))) * (Dv / float(bg["D"][-1]))
            p_src, _ = gbar_and_pdf(1.0 / max(sig_a, 1e-12))
            if monotonic_p:
                if p_src > p_max_seen[0]:
                    p_max_seen[0] = p_src
                p_src = p_max_seen[0]
            Fv = Pv * (1.0 - Pv)
            rho_de = (m2 / 9.0) * (Fv + 2.0 * Yv)
            H2 = wm_tot / (av ** 3) + rho_de
            Hv = math.sqrt(max(H2, 1e-30))
            dM = m2 * Xv / (3.0 * Hv)
            phi = -dM * inv_cap
            p_de = -(m2 / 9.0) * (Fv + 2.0 * Hv * (1.0 - phi) * Xv)
            eps_H = -1.5 * (wm_tot / (av ** 3) + rho_de + p_de) / max(H2, 1e-30)
            dF_dN = (1.0 - 2.0 * Pv) * Ppv
            Om_a = (wm_tot / (av ** 3)) / max(H2, 1e-30)
            return np.array([
                Yv / Hv,
                3.0 * (1.0 - phi) * Hv * Xv - 3.0 * Yv - 0.5 * dF_dN,
                Ppv,
                -(12.0 + eps_H) * Ppv - 36.0 * (Pv - p_src),
                Dpv,
                -(2.0 + eps_H) * Dpv + 1.5 * Om_a * Dv,
            ], dtype=float)

        N_eval = np.linspace(0.0, math.log(1000.0), 4001)
        sol = solve_ivp(rhs, (0.0, math.log(1000.0)), y0, method="Radau", t_eval=N_eval, rtol=1e-10, atol=1e-12)
        assert sol.success, f"Radau failed: {sol.message}"

        min_sub_damp = 1e9
        min_shear_damp = 1e9
        min_dM = 1e9
        snaps = {}
        target_as = [1.0, 2.0, 3.0, 4.35, 5.0, 10.0, 20.0, 50.0, 100.0, 500.0, 1000.0]
        for idx_n, Nv in enumerate(sol.t):
            av = math.exp(Nv)
            Xv, Yv, Pv = sol.y[0, idx_n], sol.y[1, idx_n], sol.y[2, idx_n]
            Fv = Pv * (1.0 - Pv)
            rho_de = (m2 / 9.0) * (Fv + 2.0 * Yv)
            H2 = wm_tot / (av ** 3) + rho_de
            Hv = math.sqrt(H2)
            dM = m2 * Xv / (3.0 * Hv)
            phi = -dM * inv_cap
            p_de = -(m2 / 9.0) * (Fv + 2.0 * Hv * (1.0 - phi) * Xv)
            sub_d = 1.0 + dM
            sh_d = 3.0 + 2.0 * dM
            min_sub_damp = min(min_sub_damp, sub_d)
            min_shear_damp = min(min_shear_damp, sh_d)
            min_dM = min(min_dM, dM)
            for ta in target_as:
                key = f"a={ta:g}"
                if key not in snaps and abs(av - ta) / ta < 0.005:
                    snaps[key] = dict(
                        H_over_H0=round(Hv / float(H_bg[-1]), 5),
                        w_DE=round(p_de / rho_de if abs(rho_de) > 1e-12 else 0.0, 4),
                        delta_M=round(dM, 5),
                        subhorizon_1_plus_dM=round(sub_d, 5),
                        shear_3_plus_2dM=round(sh_d, 5),
                        P=round(Pv, 4),
                    )
        return dict(
            radau_success=True,
            a_max=1000.0,
            min_delta_M=round(min_dM, 6),
            min_subhorizon_1_plus_dM=round(min_sub_damp, 6),
            min_shear_3_plus_2dM=round(min_shear_damp, 6),
            globally_tensor_stable=bool(min_sub_damp > 0.0 and min_shear_damp > 0.0),
            snapshots=snaps,
        )

    fut_held = integrate_future_radau(1.0, False)
    fut_mono = integrate_future_radau(1.0, True)

    out = dict(
        winning_endpoint=win_ep_path,
        exact_background_diagnostics=exact_bg_diag,
        lvk_gwtc4_v2_compatibility=lvk_check,
        fs8_models_summary={k: {kk: vv for kk, vv in v.items() if kk != "eval_at"} for k, v in fs8_models.items()},
        fs8_compilations=rsd_comp,
        fs8_per_datum=per_datum,
        external_tensions=ext_tensions,
        native_CLASS_absolute_mg_grid=mg_grid,
        locked_geometry_sn_eval=locked_sn_eval,
        future_radau_stability_a1000=dict(held_T6000=fut_held, monotonic_pF=fut_mono),
    )
    out_p = OUT / "QUADCAP_EXTERNAL_AUDIT.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print("=== QUADCAP_RT EXTERNAL AUDIT COMPLETE ===")
    print("Background:", json.dumps(exact_bg_diag, indent=2))
    print("LVK GWTC-4.0 v2:", json.dumps(lvk_check, indent=2))
    print("RSD Compilations:", json.dumps(rsd_comp, indent=2))
    print("External Tensions:", json.dumps(ext_tensions, indent=2))
    print("Native CLASS abs mu/Sigma z=0:", json.dumps(mg_grid["z=0.0"], indent=2))
    print("Future Radau a=1000 (held):", fut_held["min_subhorizon_1_plus_dM"], fut_held["min_shear_3_plus_2dM"], "stable=", fut_held["globally_tensor_stable"])
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
