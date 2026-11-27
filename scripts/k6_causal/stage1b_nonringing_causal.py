from pathlib import Path
#!/usr/bin/env python3
"""
Stage 1B: Strictly Causal, Non-Ringing (Overdamped / Massless-Wave) Covariant PDEs
for the Exact Linear-Theory Gnedin (2000) Filtering Mass M_F(z) and Adiabatic Jeans M_J(z).

Tests exact zero-parameter covariant hyperbolic equations that:
  (i)  have light-cone characteristic speed c (-Box_ret principal symbol),
  (ii) suppress sub-horizon perturbations by (H/k)^2 -> mu = 1 + O(1e-5) automatically,
  (iii) NEVER overshoot / ring (critically damped or massless rate-sourced)!

Candidates:
  1. Massless_Rate_Exact: -Box_ret P = (3H + H_dot/H) * p_dot
       FLRW: P_NN + (3 + H_N/H) P_N = (3 + H_N/H) p_N
       (Exact velocity EMA: ZERO restoring oscillator, ZERO overshoot, P -> p exactly in ANY a(t)!)
  2. Massless_Rate_2x: -Box_ret P = 2*(3H + H_dot/H) * p_dot (check lag scale)
  3. CritDamped_Theta: (-Box_ret + Theta D + Theta^2) P = Theta^2 p   [Theta = 3H]
       FLRW: P_NN + (6 + H_N/H) P_N + 9 (P - p) = 0  (damping ratio zeta ~ 0.75-1.0)
  4. Overdamped_2Theta: (-Box_ret + 2*Theta D + Theta^2) P = Theta^2 p
       FLRW: P_NN + (9 + H_N/H) P_N + 9 (P - p) = 0  (zeta ~ 1.25-1.4, strictly overdamped)
  5. Cattaneo_eps (tau_R = 1/(3H), speed v = c/sqrt(eps) or c):
       Exact covariant Cattaneo with eps=1/9: (-Box_ret/9 + Theta D + Theta^2) P = Theta^2 p
       Wait: keep strictly causal (speed = c, coeff of -Box_ret = 1):
       (-Box_ret + 3*Theta D + 3*Theta^2) P = 3*Theta^2 p -> FLRW: P_NN + (12 + H_N/H) P_N + 27 (P - p) = 0
       (effective rate 27/10.5 ~ 2.6, zeta = 10.5/(2*5.2) = 1.01 CRITICALLY DAMPED!)
  6. Pure-Ricci Critically Damped: (-Box_ret + sqrt(4R) D + R) P = R p (or 3*Theta D + R)
  7. Reference: Filter_lag1_n3 (1st-order dP/dN = 3(p - P)) and Jeans_inst_ref.
"""
import glob
import json
import math
import os
import sys
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "native_class/k6_jeans"))
from jeans_history import (
    gbar_and_pdf, jeans_mass_Msun, filtering_mass_spline, classy_sigma_table
)

ROOT = str(Path(__file__).resolve().parents[2] if Path(__file__).resolve().parent.name in ("k6_causal", "k6_jeans") else Path(__file__).resolve().parent.parent)
V1_BASE = f"{ROOT}/btg_nl_zero_lambda_v1"
OUT_DIR = f"{ROOT}/btg_levity_p2_k6_causal"
OUT_JSON = f"{OUT_DIR}/STAGE1B_NONRINGING_CAUSAL.json"
C_H100 = 2997.92458

AUDIT = json.load(open(f"{V1_BASE}/UNIFIED_SINGLE_PIPELINE_AUDIT.json"))
CAL_R, CAL_LA = float(AUDIT["calibration"]["CAL_R"]), float(AUDIT["calibration"]["CAL_LA"])
CMB_MEAN = np.array([1.7502, 301.471, 0.02236])
CMB_SIG = np.array([0.0046, 0.090, 0.00015])
CMB_CORR = np.array([[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]])
CMB_INV = np.linalg.inv(CMB_CORR * np.outer(CMB_SIG, CMB_SIG))
meta_ds = json.load(open(f"{ROOT}/btg_p3_forward_dynamics_v1/STAGE_A_RESULTS.json"))["metadata"]["datasets"]
desi_obs = np.loadtxt(meta_ds[1], dtype=str)
desi_inv = np.linalg.inv(np.loadtxt(meta_ds[2]))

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

with open(f"{ROOT}/Pantheon+SH0ES.dat") as f:
    p_lines = [l.split() for l in f.read().splitlines() if l.strip()]
p_hdr, p_data = p_lines[0], p_lines[1:]
p_zhd = np.array([float(r[p_hdr.index("zHD")]) for r in p_data])
p_zhel = np.array([float(r[p_hdr.index("zHEL")]) for r in p_data])
p_mb = np.array([float(r[p_hdr.index("m_b_corr")]) for r in p_data])
p_mask = p_zhd > 0.01
p_cov_flat = np.fromstring(open(f"{ROOT}/Pantheon+SH0ES_STAT+SYS.cov").read(), sep=" ")
n_ptot = int(round(p_cov_flat[0]))
p_prec = np.linalg.inv(p_cov_flat[1:].reshape((n_ptot, n_ptot))[np.ix_(p_mask, p_mask)])
p_w = p_prec.sum(axis=0)
p_wsum = float(p_w.sum())
pan_z, pan_zhel, pan_mu = p_zhd[p_mask], p_zhel[p_mask], p_mb[p_mask]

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

win_dir = sorted(glob.glob(f"{ROOT}/btg_levity_p2_k6_jeans/locked_K6_Jeans_Walther_second_*"))[-1]
ep_win = json.load(open(f"{win_dir}/endpoint.json"))
bg_win = np.load(f"{win_dir}/history/background.npz")
pars_w = ep_win["physical"]
sig_sp, wm_fid = classy_sigma_table(pars_w["wb"], pars_w["wc"], pars_w["logA"], pars_w["ns"], ep_win["H0"] / 100.0, locked_precision=False)

N_grid = np.linspace(-math.log(1001.0), 0.0, 2001)
dN = N_grid[1] - N_grid[0]
a_grid = np.exp(N_grid)
z_grid = 1.0 / a_grid - 1.0
D_sp = CubicSpline(bg_win["N"], bg_win["D"] / bg_win["D"][-1])
D_grid = np.clip(D_sp(N_grid), 1e-6, 2.0)

PSRC = {}
DPSRC = {}
for mkind in ("Filter", "Jeans"):
    for tmode in ("walther", "const6500"):
        M_arr = filtering_mass_spline(a_grid, wm_fid, temp_mode=tmode, mass_mult=1.0) if mkind == "Filter" else jeans_mass_Msun(a_grid, wm_fid, temp_mode=tmode, mass_mult=1.0)
        p_arr = np.zeros_like(N_grid)
        for i in range(len(N_grid)):
            lnM = max(math.log(1e5), min(math.log(1e16), math.log(M_arr[i])))
            sig_a = math.exp(float(sig_sp(lnM))) * D_grid[i]
            p_arr[i], _ = gbar_and_pdf(1.0 / max(sig_a, 1e-12))
        PSRC[(mkind, tmode)] = p_arr
        DPSRC[(mkind, tmode)] = CubicSpline(N_grid, p_arr)(N_grid, 1)

LCDM_BASE = {"DES_Dovekie": 1649.467, "PantheonPlus": 1420.157, "Union3": 42.798, "No_SN": 14.382}

def eval_op(p_src, dp_src, op_mode, x, sn_key="DES_Dovekie"):
    wb_v, wm_v, m2_v = x
    if wb_v < 0.019 or wb_v > 0.025 or wm_v < 0.12 or wm_v > 0.17 or m2_v < 2.0 or m2_v > 45.0:
        return 1e9, None
    P = float(p_src[0])
    Pp = 0.0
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
        h_ratio = dH_dN / Hv
        fric = 3.0 + h_ratio

        if op_mode == "massless_rate_exact":
            # -Box_ret P = (3H + H_dot/H) p_dot => P_NN + fric*P_N = fric*p_N
            # RK2 on Pp: dPp/dN = fric*(dp_src - Pp)
            dp_mid = 0.5 * (dp_src[i] + dp_src[i + 1])
            k1_P, k1_Pp = Pp, fric * (dp_src[i] - Pp)
            k2_P, k2_Pp = Pp + 0.5 * dN * k1_Pp, fric * (dp_mid - (Pp + 0.5 * dN * k1_Pp))
            P_next = P + dN * k2_P
            Pp_next = Pp + dN * k2_Pp
            dP_dN = Pp
        elif op_mode == "massless_rate_3H":
            # -Box_ret P = (3H + H_dot/H)? Wait: -Box_ret P + Theta D P = ... => P_NN + (6+H_N/H) P_N = (6+H_N/H) p_N
            f2 = 6.0 + h_ratio
            dp_mid = 0.5 * (dp_src[i] + dp_src[i + 1])
            k1_P, k1_Pp = Pp, f2 * (dp_src[i] - Pp)
            k2_P, k2_Pp = Pp + 0.5 * dN * k1_Pp, f2 * (dp_mid - (Pp + 0.5 * dN * k1_Pp))
            P_next = P + dN * k2_P
            Pp_next = Pp + dN * k2_Pp
            dP_dN = Pp
        elif op_mode in ("crit_Theta", "over_2Theta", "crit_3Theta", "crit_6H"):
            # (-Box_ret + c1*H*D + c2*H^2) P = c2*H^2 p_src
            if op_mode == "crit_Theta":
                c1, c2 = 3.0, 9.0       # (-Box + Theta D + Theta^2) P = Theta^2 p
            elif op_mode == "over_2Theta":
                c1, c2 = 6.0, 9.0       # (-Box + 2 Theta D + Theta^2) P = Theta^2 p
            elif op_mode == "crit_3Theta":
                c1, c2 = 9.0, 27.0      # (-Box + 3 Theta D + 3 Theta^2) P = 3 Theta^2 p (zeta ~ 1.01!)
            elif op_mode == "crit_6H":
                c1, c2 = 6.0, 18.0      # (-Box + 2 Theta D + 2 Theta^2) P = 2 Theta^2 p
            tot_f = fric + c1
            p_mid = 0.5 * (p_src[i] + p_src[i + 1])
            k1_P, k1_Pp = Pp, -tot_f * Pp - c2 * (P - p_src[i])
            P_m, Pp_m = P + 0.5 * dN * k1_P, Pp + 0.5 * dN * k1_Pp
            k2_P, k2_Pp = Pp_m, -tot_f * Pp_m - c2 * (P_m - p_mid)
            P_next = P + dN * k2_P
            Pp_next = Pp + dN * k2_Pp
            dP_dN = Pp
        elif op_mode == "lag1_n3":
            dP_dN = 3.0 * (p_src[i] - P)
            P_next = P + dN * dP_dN
            Pp_next = dP_dN
        else:
            raise ValueError(op_mode)

        dF_dN = (1.0 - 2.0 * P_cl) * dP_dN
        dhc_dN = hc * (1.0 + h_ratio)
        W += dN * (Wp / hc)
        Wp += dN * ((dhc_dN + 4.0 * hc) * W - 0.5 * a2 * dF_dN)
        P, Pp = P_next, Pp_next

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

    hc_arr = a_grid * H_arr
    dM_arr = m2_v * W_arr / (3.0 * hc_arr)
    xi1 = float(np.exp(CubicSpline(N_grid, dM_arr).integrate(-math.log(2.0), 0.0)))
    w0 = float(pr_arr[-1] / rho_arr[-1])
    cr = np.flatnonzero((P_arr - 0.5)[1:] * (P_arr - 0.5)[:-1] < 0)
    z_pk = float(math.expm1(-N_grid[cr[0]])) if len(cr) else None
    overshoot = float(np.max(P_arr - p_src))
    return c_cmb + c_bao + c_sn, {
        "H0": round(float(H_arr[-1] * 100.0), 3),
        "P0": round(float(P_arr[-1]), 4),
        "p_src0": round(float(p_src[-1]), 4),
        "overshoot": round(overshoot, 5),
        "z_pk": round(z_pk, 3) if z_pk is not None else None,
        "w0": round(w0, 4),
        "Xi1": round(xi1, 4),
        "CMB": round(c_cmb, 2),
        "BAO": round(c_bao, 2),
        "SN": round(c_sn, 2),
    }

def fit_case(mkind, tmode, op_mode, sn_key="DES_Dovekie"):
    p_src, dp_src = PSRC[(mkind, tmode)], DPSRC[(mkind, tmode)]
    sol = minimize(lambda x: eval_op(p_src, dp_src, op_mode, x, sn_key)[0], [0.02225, 0.1425, 16.5], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400})
    c2, info = eval_op(p_src, dp_src, op_mode, sol.x, sn_key)
    return {"chi2": round(c2, 3), "dchi2": round(c2 - LCDM_BASE[sn_key], 3), "x": [round(float(v), 5) for v in sol.x], **info}

print("=== STAGE 1B: STRICTLY CAUSAL, NON-RINGING COVARIANT PDEs (DES-DOVEKIE 3-BLOCK) ===")
print(f"{'Arm':34s} | {'dchi2':>7s} | {'H0':>6s} | {'P0':>6s} | {'Over':>7s} | {'z_pk':>5s} | {'w0':>7s} | {'Xi1':>6s} | CMB/BAO/SN")
print("-" * 112)
out = {"triage": {}, "sn_swaps": {}}
cases = [
    ("Filter", "walther",   "lag1_n3",             "Filter_lag1_n3 (1st-order ref)"),
    ("Filter", "walther",   "massless_rate_exact", "Filter_MasslessRate (-Box P=f*p')"),
    ("Filter", "walther",   "massless_rate_3H",    "Filter_MasslessRate_Theta"),
    ("Filter", "walther",   "crit_Theta",          "Filter_CritDamp (-Box+ThD+Th^2)"),
    ("Filter", "walther",   "over_2Theta",         "Filter_OverDamp (-Box+2ThD+Th^2)"),
    ("Filter", "walther",   "crit_6H",             "Filter_Crit2Th (-Box+2ThD+2Th^2)"),
    ("Filter", "walther",   "crit_3Theta",         "Filter_Crit3Th (-Box+3ThD+3Th^2)"),
    ("Filter", "const6500", "massless_rate_exact", "Filter_T6500_MasslessRate"),
    ("Filter", "const6500", "crit_3Theta",         "Filter_T6500_Crit3Th"),
    ("Filter", "const6500", "crit_6H",             "Filter_T6500_Crit2Th"),
    ("Jeans",  "walther",   "massless_rate_exact", "Jeans_MasslessRate"),
    ("Jeans",  "walther",   "crit_3Theta",         "Jeans_Crit3Th"),
]
for mk, tm, op, label in cases:
    r = fit_case(mk, tm, op, "DES_Dovekie")
    out["triage"][label] = r
    print(f"{label:34s} | {r['dchi2']:+7.2f} | {r['H0']:6.2f} | {r['P0']:6.4f} | {r['overshoot']:+7.4f} | {str(r['z_pk']):>5s} | {r['w0']:7.4f} | {r['Xi1']:6.4f} | {r['CMB']}/{r['BAO']}/{r['SN']}")

print("\n=== SN-CATALOG SWAPS FOR WINNING NON-RINGING CAUSAL COVARIANT OPERATORS ===")
for op_name, op_code in [("Filter_MasslessRate", "massless_rate_exact"), ("Filter_Crit3Th", "crit_3Theta"), ("Filter_Crit2Th", "crit_6H")]:
    out["sn_swaps"][op_name] = {}
    s = []
    for snk in ("DES_Dovekie", "PantheonPlus", "Union3", "No_SN"):
        r = fit_case("Filter", "walther", op_code, snk)
        out["sn_swaps"][op_name][snk] = r
        s.append(f"{snk}:{r['dchi2']:+.2f} (H0={r['H0']:.2f})")
    print(f"  {op_name:22s} -> " + " | ".join(s))

with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved -> {OUT_JSON}")
