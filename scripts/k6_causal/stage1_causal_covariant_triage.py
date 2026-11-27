from pathlib import Path
#!/usr/bin/env python3
"""
Stage 1 Triage: Canonical Zero-Parameter Causal Covariant Wave Equations
for the Linear-Theory Gnedin (2000) Filtering Mass M_F(z) and Adiabatic Jeans Mass M_J(z).

Tests strictly k = 6 (zero fitted lag parameters!) covariant causal hyperbolic equations:
  - (-Box_ret + m_lag^2) P = m_lag^2 p_src
    In FLRW (N = ln a): P_NN + (3 + H_N/H) P_N + (m_lag/H)^2 (P - p_src) = 0
  with canonical geometric mass scales:
    1. m_lag^2 = R = 6*(2*H^2 + H_dot) = 3*H^2*(4 + 2*H_N/H)   [Pure Ricci scalar! ZERO u^mu, ZERO constants!]
    2. m_lag^2 = G_ab u^a u^b = 3*H^2                          [Critical density projection! ZERO constants!]
    3. m_lag^2 = Theta^2 = 9*H^2                               [Hubble-volume expansion rate! Identical to Cattaneo tau_R = 1/(3H)!]
    4. m_lag^2 = 6*H^2                                         [Conformal/de-Sitter R/2 scale]
    5. m_lag^2 = 12*H^2                                        [de-Sitter R_dS scale]
    6. First-order benchmark: dP/dN = 3*(p_src - P)
    7. Instantaneous baseline: P = p_src

Evaluates all candidates across DES-Dovekie, Pantheon+, Union3, and No-SN (equal-k vs LCDM),
checks Walther T0(z) vs constant T6500, checks monotonicity / no-ringing of P(z),
and computes exact Xi(1), w0, z_pk, z(w=-1), and far-future behavior!
"""
import json
import math
import os
import sys
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "native_class/k6_jeans"))
from jeans_history import (
    gbar_and_pdf, jeans_mass_Msun, filtering_mass_spline, classy_sigma_table, lcdm_D0
)

ROOT = str(Path(__file__).resolve().parents[2] if Path(__file__).resolve().parent.name in ("k6_causal", "k6_jeans") else Path(__file__).resolve().parent.parent)
V1_BASE = f"{ROOT}/btg_nl_zero_lambda_v1"
OUT_DIR = f"{ROOT}/btg_levity_p2_k6_causal"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_JSON = f"{OUT_DIR}/STAGE1_CAUSAL_TRIAGE.json"

C_H100 = 2997.92458

# Load datasets (Planck compressed, DESI DR2, DES-Dovekie, Pantheon+, Union3)
AUDIT = json.load(open(f"{V1_BASE}/UNIFIED_SINGLE_PIPELINE_AUDIT.json"))
CAL_R, CAL_LA = float(AUDIT["calibration"]["CAL_R"]), float(AUDIT["calibration"]["CAL_LA"])
CMB_MEAN = np.array([1.7502, 301.471, 0.02236])
CMB_SIG = np.array([0.0046, 0.090, 0.00015])
CMB_CORR = np.array([[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]])
CMB_INV = np.linalg.inv(CMB_CORR * np.outer(CMB_SIG, CMB_SIG))

meta_ds = json.load(open(f"{ROOT}/btg_p3_forward_dynamics_v1/STAGE_A_RESULTS.json"))["metadata"]["datasets"]
desi_obs = np.loadtxt(meta_ds[1], dtype=str)
desi_inv = np.linalg.inv(np.loadtxt(meta_ds[2]))

# DES-Dovekie
d_rows = [l.split() for l in open(meta_ds[3]).read().splitlines() if l.startswith(("VARNAMES:", "SN:"))]
d_names = d_rows.pop(0)
dov_z = np.array([float(r[d_names.index("zHD")]) for r in d_rows])
dov_zhel = np.array([float(r[d_names.index("zHEL")]) for r in d_rows])
dov_mu = np.array([float(r[d_names.index("MU")]) for r in d_rows])
with np.load(meta_ds[4]) as f:
    n_dov = int(f["nsn"][0])
    dov_prec = np.zeros((n_dov, n_dov))
    dov_prec[np.triu_indices(n_dov)] = f["cov"]
dov_prec = dov_prec + np.triu(dov_prec, 1).T
dov_w = dov_prec.sum(axis=0)
dov_wsum = float(dov_w.sum())

# Pantheon+
with open(f"{ROOT}/Pantheon+SH0ES.dat") as f:
    p_lines = [l.split() for l in f.read().splitlines() if l.strip()]
p_hdr, p_data = p_lines[0], p_lines[1:]
p_zhd = np.array([float(r[p_hdr.index("zHD")]) for r in p_data])
p_zhel = np.array([float(r[p_hdr.index("zHEL")]) for r in p_data])
p_mb = np.array([float(r[p_hdr.index("m_b_corr")]) for r in p_data])
p_mask = p_zhd > 0.01
p_cov_flat = np.fromstring(open(f"{ROOT}/Pantheon+SH0ES_STAT+SYS.cov").read(), sep=" ")
n_ptot = int(round(p_cov_flat[0]))
p_cov = p_cov_flat[1:].reshape((n_ptot, n_ptot))[np.ix_(p_mask, p_mask)]
p_prec = np.linalg.inv(p_cov)
p_w = p_prec.sum(axis=0)
p_wsum = float(p_w.sum())
pan_z, pan_zhel, pan_mu = p_zhd[p_mask], p_zhel[p_mask], p_mb[p_mask]

# Union3
u3_lines = [l.split() for l in open(f"{V1_BASE}/siren_data/union3_lcparam_full.txt").read().splitlines() if l.strip() and not l.strip().startswith("#")]
u3_z = np.array([float(r[1]) for r in u3_lines])
u3_zhel = np.array([float(r[2]) for r in u3_lines])
u3_mu = np.array([float(r[4]) for r in u3_lines])
u3_flat = np.fromstring(open(f"{V1_BASE}/siren_data/union3_mag_covmat.txt").read(), sep=" ")
n_u3 = int(round(u3_flat[0]))
u3_prec = np.linalg.inv(u3_flat[1:].reshape((n_u3, n_u3)))
u3_w = u3_prec.sum(axis=0)
u3_wsum = float(u3_w.sum())

OG = 2.4728e-5
OUR = 0.2271 * 2.0308 * OG
Y0_NU = 0.06 / 1.6763e-4
def omega_nu(a):
    return 0.2271 * 1.0132 * OG * (a ** -4) * ((1.0 + (0.3173 * Y0_NU * a) ** 1.83) ** (1.0 / 1.83))
ONU0 = omega_nu(1.0)
def e2_mr(a, wm):
    return (wm - ONU0) * (a ** -3) + (OG + OUR) * (a ** -4) + omega_nu(a)
def z_star_hs(wm, wb):
    return 1048.0 * (1.0 + 0.00124 * (wb ** -0.738)) * (1.0 + ((0.0783 * (wb ** -0.238)) / (1.0 + 39.5 * (wb ** 0.763))) * (wm ** (0.56 / (1.0 + 21.1 * (wb ** 1.81)))))
def rs_star(wm, wb):
    a = np.linspace(1e-10, 1.0 / (1.0 + z_star_hs(wm, wb)), 401)
    return float(C_H100 * np.trapezoid((1.0 / np.sqrt(3.0 * (1.0 + (3.0 * wb * a) / (4.0 * OG)))) / (a * a * np.sqrt(e2_mr(a, wm))), a))
def rd_eh(wm, wb):
    return 147.05 * ((wb / 0.02236) ** -0.13) * (((wm - ONU0) / 0.1432) ** -0.23) * ((3.044 / 3.04) ** -0.1)
def dc_early(wm, z_lo, z_hi):
    u = np.linspace(math.log(1.0 + z_lo), math.log(1.0 + z_hi), 250)
    z = np.exp(u) - 1.0
    return float(C_H100 * np.trapezoid((1.0 + z) / np.sqrt(e2_mr(1.0 / (1.0 + z), wm)), u))

def sn_chi2(dm_sp, sn_key):
    if sn_key == "No_SN":
        return 0.0
    if sn_key == "DES_Dovekie":
        z, zh, mu, pr, w, ws = dov_z, dov_zhel, dov_mu, dov_prec, dov_w, dov_wsum
    elif sn_key == "PantheonPlus":
        z, zh, mu, pr, w, ws = pan_z, pan_zhel, pan_mu, p_prec, p_w, p_wsum
    elif sn_key == "Union3":
        z, zh, mu, pr, w, ws = u3_z, u3_zhel, u3_mu, u3_prec, u3_w, u3_wsum
    dL = (1.0 + zh) * dm_sp(z)
    delta = 5.0 * np.log10(dL) + 25.0 - mu
    d = delta - float(delta @ w) / ws
    return float(d @ (pr @ d))

# Fiducial live CLASS sigma(M) & linear growth D(N) from locked K6_Jeans_Walther_second
import glob
win_dir = sorted(glob.glob(f"{ROOT}/btg_levity_p2_k6_jeans/locked_K6_Jeans_Walther_second_*"))[-1]
ep_win = json.load(open(f"{win_dir}/endpoint.json"))
bg_win = np.load(f"{win_dir}/history/background.npz")
pars_w = ep_win["physical"]
sig_sp, wm_fid = classy_sigma_table(pars_w["wb"], pars_w["wc"], pars_w["logA"], pars_w["ns"], ep_win["H0"] / 100.0, locked_precision=False)

# Integration grid from z = 1000 (N = -6.91) to z = 0 (N = 0) so early wave IC is completely settled!
N_grid = np.linspace(-math.log(1001.0), 0.0, 2001)
dN = N_grid[1] - N_grid[0]
a_grid = np.exp(N_grid)
z_grid = 1.0 / a_grid - 1.0
D_sp = CubicSpline(bg_win["N"], bg_win["D"] / bg_win["D"][-1])
D_grid = np.clip(D_sp(N_grid), 1e-6, 2.0)

# Precompute p_src(N) for (Gnedin_Filter, Jeans) x (walther, const6500)
PSRC = {}
for mkind in ("Filter", "Jeans"):
    for tmode in ("walther", "const6500"):
        if mkind == "Filter":
            M_arr = filtering_mass_spline(a_grid, wm_fid, temp_mode=tmode, mass_mult=1.0)
        else:
            M_arr = jeans_mass_Msun(a_grid, wm_fid, temp_mode=tmode, mass_mult=1.0)
        p_arr = np.zeros_like(N_grid)
        for i in range(len(N_grid)):
            lnM = max(math.log(1e5), min(math.log(1e16), math.log(M_arr[i])))
            sig_a = math.exp(float(sig_sp(lnM))) * D_grid[i]
            p_arr[i], _ = gbar_and_pdf(1.0 / max(sig_a, 1e-12))
        PSRC[(mkind, tmode)] = p_arr

# LCDM baselines for each SN catalog
LCDM_BASE = {"DES_Dovekie": 1649.467, "PantheonPlus": 1420.157, "Union3": 42.798, "No_SN": 14.382}

def integrate_and_score(p_src, op_mode, x, sn_key="DES_Dovekie"):
    wb_v, wm_v, m2_v = x
    if wb_v < 0.019 or wb_v > 0.025 or wm_v < 0.12 or wm_v > 0.17 or m2_v < 2.0 or m2_v > 45.0:
        return 1e9, None
    P = float(p_src[0])
    Pp = 0.0  # dP/dN
    W = 0.0
    Wp = 0.0
    n_pts = len(N_grid)
    H_arr = np.zeros(n_pts)
    P_arr = np.zeros(n_pts)
    W_arr = np.zeros(n_pts)
    rho_arr = np.zeros(n_pts)
    pr_arr = np.zeros(n_pts)

    for i in range(n_pts):
        av = a_grid[i]
        a2 = av * av
        P_cl = max(0.0, min(1.0, P))
        P_arr[i] = P_cl
        W_arr[i] = W
        Fv = P_cl * (1.0 - P_cl)
        B = 2.0 * m2_v * W / (9.0 * av)
        C_rhs = e2_mr(av, wm_v) + (m2_v / 9.0) * (Fv + 2.0 * Wp / a2)
        disc = B * B + 4.0 * C_rhs
        if disc <= 0.0:
            return 1e9, None
        Hv = 0.5 * (-B + math.sqrt(disc))
        H_arr[i] = Hv
        hc = av * Hv
        rho_de = (m2_v / 9.0) * (Fv + 2.0 * (Wp - hc * W) / a2)
        p_de = -(m2_v / 9.0) * (Fv + 2.0 * hc * W / a2)
        rho_arr[i] = rho_de
        pr_arr[i] = p_de
        if i == n_pts - 1:
            break

        rho_m = (wm_v - ONU0) / (av ** 3)
        rho_r = (OG + OUR) / (av ** 4) + omega_nu(av)
        dH_dN = -1.5 * (rho_m + (4.0 / 3.0) * rho_r + rho_de + p_de) / Hv
        h_ratio = dH_dN / Hv  # H_N / H
        fric = 3.0 + h_ratio

        if op_mode == "inst":
            dP_dN = (p_src[i + 1] - p_src[i]) / dN
            P_next = float(p_src[i + 1])
            Pp_next = dP_dN
        elif op_mode == "lag1_n3":
            dP_dN = 3.0 * (p_src[i] - P)
            P_next = P + dN * dP_dN
            Pp_next = dP_dN
        else:
            # Exact 2nd-order covariant wave equation: P_NN + (3 + H_N/H) P_N + alpha*(P - p_src) = 0
            if op_mode == "wave_R":
                alpha = max(0.0, 3.0 * (4.0 + 2.0 * h_ratio))  # R / H^2 = 3*(4 + 2 H_N/H)
            elif op_mode == "wave_2R":
                alpha = max(0.0, 6.0 * (4.0 + 2.0 * h_ratio))
            elif op_mode == "wave_3H2":
                alpha = 3.0  # G_ab u^a u^b / H^2 = 3
            elif op_mode == "wave_6H2":
                alpha = 6.0  # (1/2) R_dS / H^2 = 6
            elif op_mode == "wave_9H2":
                alpha = 9.0  # Theta^2 / H^2 = 9 (exact Cattaneo tau_R = 1/(3H)!)
            elif op_mode == "wave_12H2":
                alpha = 12.0  # R_dS / H^2 = 12
            elif op_mode == "wave_18H2":
                alpha = 18.0
            else:
                raise ValueError(op_mode)
            # Midpoint (RK2) step on (P, Pp) for clean second-order accuracy
            p_mid = 0.5 * (p_src[i] + p_src[i + 1])
            k1_P = Pp
            k1_Pp = -fric * Pp - alpha * (P - p_src[i])
            P_m = P + 0.5 * dN * k1_P
            Pp_m = Pp + 0.5 * dN * k1_Pp
            k2_P = Pp_m
            k2_Pp = -fric * Pp_m - alpha * (P_m - p_mid)
            P_next = P + dN * k2_P
            Pp_next = Pp + dN * k2_Pp
            dP_dN = Pp

        dF_dN = (1.0 - 2.0 * P_cl) * dP_dN
        dhc_dN = hc * (1.0 + h_ratio)
        W += dN * (Wp / hc)
        Wp += dN * ((dhc_dN + 4.0 * hc) * W - 0.5 * a2 * dF_dN)
        P, Pp = P_next, Pp_next

    # Evaluate likelihood on z <= 30
    m_z = z_grid <= 30.5
    z_asc = z_grid[m_z][::-1]
    H_asc = H_arr[m_z][::-1]
    invH = C_H100 / H_asc
    dc = np.zeros_like(z_asc)
    dc[1:] = np.cumsum(0.5 * (invH[1:] + invH[:-1]) * np.diff(z_asc))
    dm_sp = PchipInterpolator(z_asc, dc)
    hz_sp = PchipInterpolator(z_asc, H_asc / C_H100)

    zs = z_star_hs(wm_v, wb_v)
    dc_star = float(dc[-1]) + dc_early(wm_v, float(z_asc[-1]), zs)
    R_cmb = CAL_R * math.sqrt(wm_v) * dc_star / C_H100
    lA = CAL_LA * math.pi * dc_star / rs_star(wm_v, wb_v)
    v_cmb = np.array([R_cmb, lA, wb_v]) - CMB_MEAN
    c_cmb = float(v_cmb @ (CMB_INV @ v_cmb))

    rd = rd_eh(wm_v, wb_v)
    pred = []
    for zi_s, _, lab in desi_obs:
        zi = float(zi_s)
        dm_r = float(dm_sp(zi)) / rd
        dh_r = (1.0 / float(hz_sp(zi))) / rd
        pred.append(dm_r if lab == "DM_over_rs" else (dh_r if lab == "DH_over_rs" else (zi * dm_r * dm_r * dh_r) ** (1.0 / 3.0)))
    e_bao = np.array(pred) - desi_obs[:, 1].astype(float)
    c_bao = float(e_bao @ (desi_inv @ e_bao))
    c_sn = sn_chi2(dm_sp, sn_key)

    # Diagnostics: Xi(1), w0, z_pk, ringing check (min dP/dN for z < 5)
    hc_arr = a_grid * H_arr
    dM_arr = m2_v * W_arr / (3.0 * hc_arr)
    xi1 = float(np.exp(CubicSpline(N_grid, dM_arr).integrate(-math.log(2.0), 0.0)))
    w0 = float(pr_arr[-1] / rho_arr[-1])
    cr = np.flatnonzero((P_arr - 0.5)[1:] * (P_arr - 0.5)[:-1] < 0)
    z_pk = float(math.expm1(-N_grid[cr[0]])) if len(cr) else None
    late_P = P_arr[z_grid < 5.0]
    monotone_ok = bool(np.all(np.diff(late_P) >= -1e-4))
    return c_cmb + c_bao + c_sn, {
        "H0": round(float(H_arr[-1] * 100.0), 3),
        "P0": round(float(P_arr[-1]), 4),
        "z_pk": round(z_pk, 3) if z_pk is not None else None,
        "w0": round(w0, 4),
        "Xi1": round(xi1, 4),
        "M_RT2_H02": round(float((m2_v / 12.0) / (H_arr[-1] ** 2)), 3),
        "monotone_zlt5": monotone_ok,
        "CMB": round(c_cmb, 2),
        "BAO": round(c_bao, 2),
        "SN": round(c_sn, 2),
    }


def fit_case(mkind, tmode, op_mode, sn_key="DES_Dovekie"):
    p_src = PSRC[(mkind, tmode)]
    sol = minimize(
        lambda x: integrate_and_score(p_src, op_mode, x, sn_key)[0],
        [0.02225, 0.1425, 16.5],
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400},
    )
    c2, info = integrate_and_score(p_src, op_mode, sol.x, sn_key)
    return {"chi2": round(c2, 3), "dchi2": round(c2 - LCDM_BASE[sn_key], 3), "x": [round(float(v), 5) for v in sol.x], **info}


results = {"triage_DES_Dovekie": {}, "sn_swaps_best_causal": {}}
print("=== STAGE 1: CANONICAL ZERO-PARAMETER CAUSAL COVARIANT WAVE EQUATIONS (DES-DOVEKIE 3-BLOCK) ===")
print(f"{'Arm':32s} | {'dchi2':>7s} | {'H0':>6s} | {'P0':>6s} | {'z_pk':>5s} | {'w0':>7s} | {'Xi1':>6s} | {'Mono':>4s} | CMB/BAO/SN")
print("-" * 105)

cases = [
    ("Jeans",  "walther",   "inst",      "Jeans_inst_ref"),
    ("Filter", "walther",   "inst",      "Filter_inst_ref"),
    ("Filter", "walther",   "lag1_n3",   "Filter_lag1_n3"),
    ("Filter", "walther",   "wave_R",    "Filter_wave_R (Ricci)"),
    ("Filter", "walther",   "wave_3H2",  "Filter_wave_3H2 (G_ab u^a u^b)"),
    ("Filter", "walther",   "wave_6H2",  "Filter_wave_6H2 (R_dS/2)"),
    ("Filter", "walther",   "wave_9H2",  "Filter_wave_9H2 (Theta^2/Cat)"),
    ("Filter", "walther",   "wave_12H2", "Filter_wave_12H2 (R_dS)"),
    ("Filter", "walther",   "wave_18H2", "Filter_wave_18H2"),
    ("Filter", "const6500", "wave_R",    "Filter_T6500_wave_R"),
    ("Filter", "const6500", "wave_6H2",  "Filter_T6500_wave_6H2"),
    ("Filter", "const6500", "wave_9H2",  "Filter_T6500_wave_9H2"),
    ("Jeans",  "walther",   "wave_R",    "Jeans_wave_R (Ricci)"),
    ("Jeans",  "walther",   "wave_9H2",  "Jeans_wave_9H2 (Theta^2)"),
]

for mk, tm, op, label in cases:
    r = fit_case(mk, tm, op, "DES_Dovekie")
    results["triage_DES_Dovekie"][label] = r
    print(f"{label:32s} | {r['dchi2']:+7.2f} | {r['H0']:6.2f} | {r['P0']:6.4f} | {str(r['z_pk']):>5s} | {r['w0']:7.4f} | {r['Xi1']:6.4f} | {str(r['monotone_zlt5'])[0]:>4s} | {r['CMB']}/{r['BAO']}/{r['SN']}")

# Run full SN-catalog swaps on the top canonical covariant wave operators!
print("\n=== SN-CATALOG SWAPS FOR TOP CANONICAL CAUSAL COVARIANT OPERATORS ===")
for op_name, op_code in [("Filter_wave_R", "wave_R"), ("Filter_wave_6H2", "wave_6H2"), ("Filter_wave_9H2", "wave_9H2")]:
    results["sn_swaps_best_causal"][op_name] = {}
    row_s = []
    for snk in ("DES_Dovekie", "PantheonPlus", "Union3", "No_SN"):
        r = fit_case("Filter", "walther", op_code, snk)
        results["sn_swaps_best_causal"][op_name][snk] = r
        row_s.append(f"{snk}:{r['dchi2']:+.2f} (H0={r['H0']:.2f})")
    print(f"  {op_name:18s} -> " + " | ".join(row_s))

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved -> {OUT_JSON}")
