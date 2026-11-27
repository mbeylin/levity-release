#!/usr/bin/env python3
"""
Comprehensive External Audit for the Locked Fully Causal Covariant k = 6 Cattaneo Filtering-Mass Model
(K6_CausalFilter_Walther) vs LCDM, K6_Jeans_Walther (Homog & Local dQ), and k = 7 Benchmarks.

Produces: btg_levity_p2_k6_causal/K6_CAUSAL_EXTERNAL_AUDIT.json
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
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
JEANS_BASE = ROOT / "btg_levity_p2_k6_jeans"
WEYL_BASE = ROOT / "btg_levity_p2_weyl_q6"
BT_BASE = ROOT / "btg_levity_v6_branchT"
V1_BASE = ROOT / "btg_nl_zero_lambda_v1"

sys.path.insert(0, str(OUT))
sys.path.append(str(JEANS_BASE))

from causal_history import trajectory, build_native
from jeans_history import gbar_and_pdf, classy_sigma_table

C_H100 = 2997.92458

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
    zs = np.array(zs)[order]
    s8s = np.array(s8s)[order]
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


def main():
    # 1. Identify winning locked K6_CausalFilter_Walther and all benchmarks
    causal_win_ep = find_best_locked(OUT / "locked_K6_CausalFilter_Walther_first_*")
    causal_sec_ep = find_best_locked(OUT / "locked_K6_CausalFilter_Walther_second_*")
    cands = [p for p in (causal_win_ep, causal_sec_ep) if p is not None]
    cands.sort(key=lambda p: sum(json.loads(Path(p).read_text())["profile"].values()))
    win_ep_path = cands[0]
    win_dir = Path(win_ep_path).parent
    ep_win = json.loads(Path(win_ep_path).read_text())

    ep_paths = {
        "LCDM_locked": find_best_locked(OUT / "locked_LCDM_ref_*") or find_best_locked(JEANS_BASE / "locked_LCDM_ref_*"),
        "K6_CausalFilter_Walther": win_ep_path,
        "K6_CausalFilter_Walther_homog": find_best_locked(OUT / "locked_K6_CausalFilter_Walther_homog_*"),
        "K6_CausalFilter_Walther_nodTheta": find_best_locked(OUT / "locked_K6_CausalFilter_Walther_nodTheta_*"),
        "K6_Jeans_Walther_Homog": find_best_locked(JEANS_BASE / "locked_K6_Jeans_Walther_second_*"),
        "K6_Jeans_Walther_Local_dQ": find_best_locked(JEANS_BASE / "locked_K6_Jeans_Walther_localdQ_opt_*"),
    }
    ep_paths = {k: v for k, v in ep_paths.items() if v is not None}

    # --- 1. Exact Background Diagnostics ---
    bg = np.load(win_dir / "history/background.npz")
    N_bg, W_bg, h_bg, H_bg, rho_bg, pr_bg = bg["N"], bg["W"], bg["hc"], bg["H"], bg["rho"], bg["p"]
    P_bg, pF_bg, s_bg = bg["P_causal"], bg["p_filter"], bg["s"]
    m2_win = float(ep_win["physical"]["m2"])

    delta_M_arr = m2_win * W_bg / (3.0 * h_bg)
    sp_dM = CubicSpline(N_bg, delta_M_arr)
    xi_exact = {f"z={zv}": round(1.0 if zv == 0.0 else float(np.exp(sp_dM.integrate(-math.log1p(zv), 0.0))), 5)
                for zv in [0.0, 0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]}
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

    sp_s = CubicSpline(N_bg, s_bg)
    sigma_at_zpk = float(sp_s(-math.log1p(ep_win["history"]["z_peak"])))
    cross_s1 = np.flatnonzero((s_bg - 1.0)[1:] * (s_bg - 1.0)[:-1] < 0)
    z_sigma_eq_1 = float(math.expm1(-brentq(CubicSpline(N_bg, s_bg - 1.0), N_bg[cross_s1[-1]], N_bg[cross_s1[-1] + 1])))

    ln_aH = N_bg + np.log(H_bg)
    d_ln_aH = CubicSpline(N_bg, ln_aH)(N_bg, 1)
    cross_acc = np.flatnonzero(d_ln_aH[1:] * d_ln_aH[:-1] < 0)
    a_acc = float(math.exp(brentq(CubicSpline(N_bg, d_ln_aH), N_bg[cross_acc[-1]], N_bg[cross_acc[-1] + 1])))

    exact_bg_diag = dict(
        Xi_exact=xi_exact,
        delta_M_0=round(delta_M_0, 5),
        alpha_M_0=round(alpha_M_0, 4),
        cM_LVK_matched_z1=round(cM_lvk_z1, 4),
        w0=round(float(w_arr[-1]), 4),
        z_w_crosses_minus1=round(z_w_cross, 4),
        z_rho_DE_peak=round(z_rho_peak, 4),
        rho_DE_peak_over_today=round(rho_peak_ratio, 4),
        P0=round(float(P_bg[-1]), 4),
        p_filter0=round(float(pF_bg[-1]), 4),
        overshoot=float(ep_win["history"]["overshoot"]),
        z_peak=round(float(ep_win["history"]["z_peak"]), 3),
        sigma_at_z_pk=round(sigma_at_zpk, 4),
        z_where_sigma_eq_1=round(z_sigma_eq_1, 3),
        a_accel_onset=round(a_acc, 4),
        z_accel_onset=round(1.0 / a_acc - 1.0, 4),
    )

    # --- 2. Exact Native CLASS f*sigma8(z) & Non-Overlapping RSD + Low-z PV ---
    fs8_models = {}
    for lab, path in ep_paths.items():
        ep, eval_at = extract_fs8_spline(path)
        s8_0, fs8_0 = eval_at(0.0)
        fs8_models[lab] = dict(
            Q6=round(sum(ep["profile"].values()), 4),
            H0=round(ep["H0"], 3),
            S8=round(ep["S8"], 4),
            sigma8=round(ep["sigma8"], 4),
            fs8_z0=round(fs8_0, 5),
            eval_at=eval_at,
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
        c["dchi2_Causal_vs_LCDM"] = round(c["K6_CausalFilter_Walther"] - c["LCDM_locked"], 3)
        if "K6_Jeans_Walther_Local_dQ" in c:
            c["dchi2_Causal_vs_LocaldQ"] = round(c["K6_CausalFilter_Walther"] - c["K6_Jeans_Walther_Local_dQ"], 3)
        rsd_comp[cname] = c

    # --- 3. External S8 & H0 Tensions ---
    ep_lcdm = json.loads(Path(ep_paths["LCDM_locked"]).read_text())
    ext_tensions = {
        "KiDS_Legacy_2025": {
            "obs": "0.815 +0.016/-0.021",
            "LCDM_sigma": round((ep_lcdm["S8"] - 0.815) / (0.016 if ep_lcdm["S8"] >= 0.815 else 0.021), 2),
            "Causal_sigma": round((ep_win["S8"] - 0.815) / (0.016 if ep_win["S8"] >= 0.815 else 0.021), 2),
        },
        "DES_Y6_3x2pt_2026": {
            "obs": "0.789 +/- 0.012 (arXiv:2601.14559)",
            "LCDM_sigma": round((ep_lcdm["S8"] - 0.789) / 0.012, 2),
            "Causal_sigma": round((ep_win["S8"] - 0.789) / 0.012, 2),
        },
        "DES_Y3_3x2pt_2022": {
            "obs": "0.776 +/- 0.017",
            "LCDM_sigma": round((ep_lcdm["S8"] - 0.776) / 0.017, 2),
            "Causal_sigma": round((ep_win["S8"] - 0.776) / 0.017, 2),
        },
        "SH0ES_2022_H0": {
            "obs": "73.04 +/- 1.04",
            "LCDM_sigma": round((ep_lcdm["H0"] - 73.04) / 1.04, 2),
            "Causal_sigma": round((ep_win["H0"] - 73.04) / 1.04, 2),
        },
    }

    # --- 4. Exact Direct Native CLASS mu(k,z), Sigma(k,z), eta(k,z) at Winning Locked Parameters ---
    exe = OUT / "pert_engine/qb_class_k6causal"
    mg_dir = OUT / "audit_mg_transfer"
    mg_dir.mkdir(exist_ok=True)
    pars_win = ep_win["physical"]
    A_s_win = float(math.exp(pars_win["logA"]) * 1e-10)

    def run_tk(sub, causal_pert):
        fd = mg_dir / sub
        fd.mkdir(exist_ok=True)
        hdir = fd / "history"
        meta = build_native(hdir, "K6_CausalFilter_Walther", pars_win, causal_pert=causal_pert, locked_precision=True)
        ini_p = fd / "tk.ini"
        ini_p.write_text(
            f"h = {meta['h']:.10f}\nomega_b = {pars_win['wb']:.10f}\nomega_cdm = {pars_win['wc']:.10f}\n"
            f"N_ur = 0\nN_ncdm = 1\ndeg_ncdm = 3\nm_ncdm = 0.02\nT_ncdm = 0.7163687246184776\nT_cmb = 2.7255\n"
            f"A_s = {A_s_win:.12e}\nn_s = {pars_win['ns']:.10f}\ntau_reio = {pars_win['tau']:.10f}\n"
            f"Omega_Lambda = 0\nYHe = BBN\nrecombination = HyRec\ngauge = synchronous\n"
            f"output = tCl,lCl,mPk,dTk\nlensing = yes\nl_max_scalars = 2500\nP_k_max_1/Mpc = 2.0\n"
            f"z_pk = 0.0,0.5,1.0,2.0\nheaders = yes\noverwrite_root = yes\nroot = {fd / 'out_'}\n"
        )
        env = dict(os.environ, RT_BIND_TABLE=str(hdir / "table.bin"), OMP_NUM_THREADS="1")
        subprocess.run([str(exe), str(ini_p)], env=env, check=True, capture_output=True)
        return meta, fd

    meta_c, fd_c = run_tk("causal", True)
    meta_h, fd_h = run_tk("homog", False)
    h_w = meta_c["h"]
    mg_grid = {}
    for zi, zlab in [(1, "z=0.0"), (2, "z=0.5"), (3, "z=1.0"), (4, "z=2.0")]:
        tkc = read_tk(fd_c / f"out__z{zi}_tk.dat")
        tkh = read_tk(fd_h / f"out__z{zi}_tk.dat")
        kc, kh = tkc["k"] * h_w, tkh["k"] * h_w
        rows = []
        for kt in [0.001, 0.003, 0.01, 0.05, 0.1, 0.2]:
            dm_c = float(np.interp(kt, kc, tkc["d_tot"]))
            dm_h = float(np.interp(kt, kh, tkh["d_tot"]))
            psi_c = float(np.interp(kt, kc, tkc["psi"]))
            psi_h = float(np.interp(kt, kh, tkh["psi"]))
            phi_c = float(np.interp(kt, kc, tkc["phi"]))
            phi_h = float(np.interp(kt, kh, tkh["phi"]))
            mu_r = (psi_c / dm_c) / (psi_h / dm_h)
            sig_r = ((phi_c + psi_c) / dm_c) / ((phi_h + psi_h) / dm_h)
            eta_r = (phi_c / psi_c) / (phi_h / psi_h)
            rows.append(dict(k_Mpc_inv=kt, mu=round(mu_r, 6), Sigma=round(sig_r, 6), eta_ratio=round(eta_r, 6), dm_ratio=round(dm_c / dm_h, 6)))
        mg_grid[zlab] = rows

    # --- 5. Locked-Geometry SN Catalog Evaluation & Equal-k 3-Block SN Swaps ---
    audit_v1 = json.loads((V1_BASE / "UNIFIED_SINGLE_PIPELINE_AUDIT.json").read_text())
    CAL_R, CAL_LA = float(audit_v1["calibration"]["CAL_R"]), float(audit_v1["calibration"]["CAL_LA"])
    CMB_MEAN = np.array([1.7502, 301.471, 0.02236])
    CMB_SIG = np.array([0.0046, 0.090, 0.00015])
    CMB_CORR = np.array([[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]])
    CMB_INV = np.linalg.inv(CMB_CORR * np.outer(CMB_SIG, CMB_SIG))
    meta_ds = json.loads((ROOT / "btg_p3_forward_dynamics_v1/STAGE_A_RESULTS.json").read_text())["metadata"]["datasets"]
    desi_obs = np.loadtxt(meta_ds[1], dtype=str)
    desi_inv = np.linalg.inv(np.loadtxt(meta_ds[2]))
    d_rows = [l.split() for l in Path(meta_ds[3]).read_text().splitlines() if l.startswith(("VARNAMES:", "SN:"))]
    d_names = d_rows.pop(0)
    dov_z = np.array([float(r[d_names.index("zHD")]) for r in d_rows])
    dov_zhel = np.array([float(r[d_names.index("zHEL")]) for r in d_rows])
    dov_mu = np.array([float(r[d_names.index("MU")]) for r in d_rows])
    with np.load(meta_ds[4]) as f:
        n_dov = int(f["nsn"][0])
        dov_prec = np.zeros((n_dov, n_dov))
        dov_prec[np.triu_indices(n_dov)] = f["cov"]
    dov_prec = dov_prec + np.triu(dov_prec, 1).T
    dov_w, dov_wsum = dov_prec.sum(axis=0), float(dov_prec.sum())

    p_lines = [l.split() for l in (ROOT / "Pantheon+SH0ES.dat").read_text().splitlines() if l.strip()]
    p_hdr, p_data = p_lines[0], p_lines[1:]
    p_zhd = np.array([float(r[p_hdr.index("zHD")]) for r in p_data])
    p_zhel = np.array([float(r[p_hdr.index("zHEL")]) for r in p_data])
    p_mb = np.array([float(r[p_hdr.index("m_b_corr")]) for r in p_data])
    p_mask = p_zhd > 0.01
    p_flat = np.fromstring((ROOT / "Pantheon+SH0ES_STAT+SYS.cov").read_text(), sep=" ")
    n_ptot = int(round(p_flat[0]))
    p_cov = p_flat[1:].reshape((n_ptot, n_ptot))[np.ix_(p_mask, p_mask)]
    p_prec = np.linalg.inv(p_cov)
    p_w, p_wsum = p_prec.sum(axis=0), float(p_prec.sum())
    pan_z, pan_zhel, pan_mu = p_zhd[p_mask], p_zhel[p_mask], p_mb[p_mask]

    u3_lines = [l.split() for l in (V1_BASE / "siren_data/union3_lcparam_full.txt").read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    u3_z = np.array([float(r[1]) for r in u3_lines])
    u3_zhel = np.array([float(r[2]) for r in u3_lines])
    u3_mu = np.array([float(r[4]) for r in u3_lines])
    u3_flat = np.fromstring((V1_BASE / "siren_data/union3_mag_covmat.txt").read_text(), sep=" ")
    n_u3 = int(round(u3_flat[0]))
    u3_prec = np.linalg.inv(u3_flat[1:].reshape((n_u3, n_u3)))
    u3_w, u3_wsum = u3_prec.sum(axis=0), float(u3_prec.sum())

    def sn_chi2(dm_fn, z, zhel, mu, prec, w, wsum):
        dL = (1.0 + zhel) * dm_fn(z)
        delta = 5.0 * np.log10(dL) + 25.0 - mu
        d = delta - float(delta @ w) / wsum
        return float(d @ (prec @ d))

    bench_dirs = {
        "LCDM_locked": str(Path(ep_paths["LCDM_locked"]).parent),
        "K6_CausalFilter_Walther": str(win_dir),
        "K6_Jeans_Walther_Homog": str(Path(ep_paths["K6_Jeans_Walther_Homog"]).parent),
        "Branch_T_locked": str(Path(find_best_locked(BT_BASE / "locked_first_*")).parent),
        "Weyl_T_locked": str(Path(find_best_locked(WEYL_BASE / "locked_Weyl_T_b1p8_*")).parent),
        "Clock_a2_locked": str(Path(find_best_locked(WEYL_BASE / "locked_Clock_a2_z1e4_*")).parent),
    }
    loaded = {k: load_class_bg(d) for k, d in bench_dirs.items()}

    locked_sn_eval = {}
    for k, (ep, dm_sp, hz_sp, xi_sp) in loaded.items():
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

    # Next-Gen Discriminators (StageIV_Geo, LISA, ET, SpecS5)
    bao_bins = [0.3, 0.5, 0.7, 0.9, 1.1, 1.4, 1.7, 2.0, 2.5]
    sn_bins = [0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0]
    lisa_bins = [1.0, 2.0, 3.0]
    et_bins = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]

    def pair_chi2(truth_key, test_key, tier):
        epT, dmT, hzT, xiT = loaded[truth_key]
        epM, dmM, hzM, xiM = loaded[test_key]
        rdT, rdM = epT["rd"], epM["rd"]
        sDM = 0.0025 if tier == "SpecS5" else 0.004
        sDH = 0.0045 if tier == "SpecS5" else 0.007
        c_bao = sum(
            ((float(dmM(zb)) / rdM) / (float(dmT(zb)) / rdT) - 1.0) ** 2 / (sDM ** 2)
            + (((1.0 / float(hzM(zb))) / rdM) / ((1.0 / float(hzT(zb))) / rdT) - 1.0) ** 2 / (sDH ** 2)
            for zb in bao_bins
        )
        dmu = np.array([5.0 * math.log10(float(dmM(zb)) / float(dmT(zb))) for zb in sn_bins])
        c_sn = float(np.sum(((dmu - np.mean(dmu)) / 0.005) ** 2))
        c_gw = 0.0
        if tier == "LISA":
            c_gw = sum(((float(xiM(zs)) * float(dmM(zs))) / (float(xiT(zs)) * float(dmT(zs))) - 1.0) ** 2 / (0.015 ** 2) for zs in lisa_bins)
        elif tier in ("ET", "SpecS5"):
            c_gw = sum(((float(xiM(zs)) * float(dmM(zs))) / (float(xiT(zs)) * float(dmT(zs))) - 1.0) ** 2 / (0.005 ** 2) for zs in et_bins)
        tot = c_bao + c_sn + c_gw
        return dict(total_dchi2=round(tot, 2), sigma=round(math.sqrt(tot), 2), BAO=round(c_bao, 2), Roman_SN=round(c_sn, 2), GW_Sirens=round(c_gw, 2))

    nextgen = {
        f"K6_CausalFilter_vs_{tgt}": {tier: pair_chi2("K6_CausalFilter_Walther", tgt, tier) for tier in ("StageIV_Geo", "LISA", "ET", "SpecS5")}
        for tgt in ("LCDM_locked", "K6_Jeans_Walther_Homog", "Branch_T_locked", "Weyl_T_locked", "Clock_a2_locked")
    }

    # --- 6. Far-Future Evolution (a = 1 .. 400) of Locked K6_CausalFilter_Walther ---
    wb, wc, logA, ns, m2 = pars_win["wb"], pars_win["wc"], pars_win["logA"], pars_win["ns"], pars_win["m2"]
    sig_sp, wm_tot = classy_sigma_table(wb, wc, logA, ns, ep_win["H0"] / 100.0, locked_precision=False)
    N_fut = np.linspace(0.0, math.log(400.0), 4001)
    dN_f = float(N_fut[1] - N_fut[0])
    # Exact Gnedin M_F(a) at a=1 from locked background (s0 = sigma(M_F(0), z=0))
    # For a > 1 with held T0=6000 K, M_J(a) ~ a^1.5 and M_F(a) integrates k_F^{-2}(a) ~ a^1.5 asymptotically -> M_F(a) grows smoothly as M_F(1)*a^1.5
    # Find M_F(a=1) from s_bg[-1]:
    lnM_grid = np.linspace(math.log(1e5), math.log(1e16), 2000)
    sig_grid = np.exp(sig_sp(lnM_grid))
    MF_today = float(math.exp(np.interp(-s_bg[-1], -sig_grid, lnM_grid)))

    def integrate_future(monotonic_p=False):
        # Exact cancellation-free O(1) variables: X = W/a, Y = (Wp - hc*W)/a^2, P, Pp, D, Dp
        y = np.array([
            float(W_bg[-1]),
            float(bg["Wp"][-1] - h_bg[-1] * W_bg[-1]),
            float(P_bg[-1]),
            float(bg["Up"][-1] / h_bg[-1]),
            float(bg["D"][-1]),
            float(bg["Dp"][-1]),
        ], dtype=float)
        p_hi = float(pF_bg[-1])
        dN = 0.002
        a_acc_end, a_turn, P_peak, a_P_peak = None, None, float(y[2]), 1.0
        snaps = {}

        def rhs(st, av, p_hi_in):
            Xv, Yv, Pv, Ppv, Dv, Dpv = st
            MF_a = MF_today * (av ** 1.5)
            lnM = max(math.log(1e5), min(math.log(1e16), math.log(MF_a)))
            sig_a = math.exp(float(sig_sp(lnM))) * (Dv / float(bg["D"][-1]))
            p_src, _ = gbar_and_pdf(1.0 / max(sig_a, 1e-12))
            if monotonic_p:
                p_src = max(p_src, p_hi_in)
            Fv = Pv * (1.0 - Pv)
            rho_de = (m2 / 9.0) * (Fv + 2.0 * Yv)
            H2 = wm_tot / (av ** 3) + rho_de
            if H2 <= 0.0:
                return None, None
            Hv = math.sqrt(H2)
            p_de = -(m2 / 9.0) * (Fv + 2.0 * Hv * Xv)
            eps_H = -1.5 * (wm_tot / (av ** 3) + rho_de + p_de) / H2
            dF_dN = (1.0 - 2.0 * Pv) * Ppv
            Om_a = (wm_tot / (av ** 3)) / H2
            return np.array([
                Yv / Hv,
                3.0 * Hv * Xv - 3.0 * Yv - 0.5 * dF_dN,
                Ppv,
                -(12.0 + eps_H) * Ppv - 36.0 * (Pv - p_src),
                Dpv,
                -(2.0 + eps_H) * Dpv + 1.5 * Om_a * Dv,
            ], dtype=float), (Hv, eps_H, p_src, rho_de, p_de)

        for step in range(3000):
            Nv = step * dN
            av = math.exp(Nv)
            k1, info = rhs(y, av, p_hi)
            if k1 is None:
                a_turn = av
                break
            Hv, eps_H, p_src, rho_de, p_de = info
            if monotonic_p:
                p_hi = max(p_hi, p_src)
            if y[2] > P_peak:
                P_peak, a_P_peak = float(y[2]), av
            if (1.0 + eps_H) <= 0.0 and a_acc_end is None:
                a_acc_end = av
            for sa in (1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0):
                if abs(av - sa) / sa < 0.003 and f"a={sa:g}" not in snaps:
                    snaps[f"a={sa:g}"] = dict(
                        P=round(float(y[2]), 4), p_F=round(float(p_src), 4),
                        chi=round(float(4.0 * y[2] * (1.0 - y[2])), 4),
                        H_over_H0=round(float(Hv / float(H_bg[-1])), 5),
                        w_DE=round(float(p_de / rho_de) if abs(rho_de) > 1e-12 else 0.0, 4),
                        accel=bool(1.0 + eps_H > 0.0),
                    )
            k2, _ = rhs(y + 0.5 * dN * k1, math.exp(Nv + 0.5 * dN), p_hi)
            if k2 is None:
                a_turn = av
                break
            k3, _ = rhs(y + 0.5 * dN * k2, math.exp(Nv + 0.5 * dN), p_hi)
            if k3 is None:
                a_turn = av
                break
            k4, _ = rhs(y + dN * k3, math.exp(Nv + dN), p_hi)
            if k4 is None:
                a_turn = av
                break
            y = y + (dN / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return dict(
            a_accel_end=round(a_acc_end, 2) if a_acc_end else ">400",
            a_turnaround=round(a_turn, 2) if a_turn else ">400",
            P_peak=round(P_peak, 4),
            a_at_P_peak=round(a_P_peak, 2),
            snapshots=snaps,
        )

    fut_held = integrate_future(False)
    fut_mono = integrate_future(True)

    out = dict(
        winning_endpoint=win_ep_path,
        exact_background_diagnostics=exact_bg_diag,
        fs8_models_summary={k: {kk: vv for kk, vv in v.items() if kk != "eval_at"} for k, v in fs8_models.items()},
        fs8_compilations=rsd_comp,
        fs8_per_datum=per_datum,
        external_tensions=ext_tensions,
        native_CLASS_mg_grid=mg_grid,
        locked_geometry_sn_eval=locked_sn_eval,
        nextgen_discriminators=nextgen,
        future_evolution=dict(held_T6000=fut_held, monotonic_pF=fut_mono),
    )
    out_p = OUT / "K6_CAUSAL_EXTERNAL_AUDIT.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print("=== K6 CAUSAL EXTERNAL AUDIT COMPLETE ===")
    print("Background:", json.dumps(exact_bg_diag, indent=2))
    print("\nRSD Compilations:")
    for k, v in rsd_comp.items():
        print(f"  {k:38s}: LCDM={v['LCDM_locked']:6.2f}  Causal={v['K6_CausalFilter_Walther']:6.2f} (d={v['dchi2_Causal_vs_LCDM']:+6.2f})")
    print("\nExternal Tensions:", json.dumps(ext_tensions, indent=2))
    print("\nNative CLASS mu(k, z=0):", mg_grid["z=0.0"])
    print("\nFuture (held T=6000K):", fut_held["a_accel_end"], "turnaround=", fut_held["a_turnaround"], "P_peak=", fut_held["P_peak"])
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
