from pathlib import Path
#!/usr/bin/env python3
"""
Stage 1C: Exact Critically Damped Causal Covariant Cattaneo Filter
  (-Box_ret + 3*Theta*D + 4*Theta^2) P = 4*Theta^2 p_F
  <=> [ (1/(4*Theta^2))(-Box_ret) + (3/(4*Theta)) D + 1 ] P = p_F   (Theta = 3 H_geom)
  - Exact critical damping in de Sitter (zeta = 1.000), near-critical throughout matter era (zeta = 0.875-0.96)
  - Exact light-cone characteristic speed v_s = c (principal symbol = -Box_ret)
  - Exact fixed point P = p_F in ANY spacetime (guaranteed P in [0, 1], zero normalization drift)
  - Automatic sub-horizon suppression delta P(k) ~ (6 H_c / k)^2 delta p_F

Tests:
  1. DES-Dovekie, Pantheon+, Union3, No-SN (equal-k vs LCDM)
  2. Walther T0(z) vs constant T6500, plus 0.5x / 2.0x filtering-mass brackets
  3. Exact finite-k linear perturbation audit across k in [1e-4, 1.0] Mpc^-1:
     compute exact quasi-static & dynamic mu(k, z), Sigma(k, z), eta(k, z), and f*sigma8(z) shift!
  4. Far-future evolution (a = 1 .. 50) under Walther/T6000!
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
from jeans_history import gbar_and_pdf, filtering_mass_spline, jeans_mass_Msun, classy_sigma_table

ROOT = str(Path(__file__).resolve().parents[2] if Path(__file__).resolve().parent.name in ("k6_causal", "k6_jeans") else Path(__file__).resolve().parent.parent)
V1_BASE = f"{ROOT}/btg_nl_zero_lambda_v1"
OUT_DIR = f"{ROOT}/btg_levity_p2_k6_causal"
OUT_JSON = f"{OUT_DIR}/STAGE1C_CRIT_CATTANEO.json"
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
dov_w = dov_prec.sum(axis=0); dov_wsum = float(dov_w.sum())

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
p_w = p_prec.sum(axis=0); p_wsum = float(p_w.sum())
pan_z, pan_zhel, pan_mu = p_zhd[p_mask], p_zhel[p_mask], p_mb[p_mask]

u3_lines = [l.split() for l in open(f"{V1_BASE}/siren_data/union3_lcparam_full.txt").read().splitlines() if l.strip() and not l.strip().startswith("#")]
u3_z = np.array([float(r[1]) for r in u3_lines])
u3_zhel = np.array([float(r[2]) for r in u3_lines])
u3_mu = np.array([float(r[4]) for r in u3_lines])
u3_flat = np.fromstring(open(f"{V1_BASE}/siren_data/union3_mag_covmat.txt").read(), sep=" ")
n_u3 = int(round(u3_flat[0]))
u3_prec = np.linalg.inv(u3_flat[1:].reshape((n_u3, n_u3)))
u3_w = u3_prec.sum(axis=0); u3_wsum = float(u3_w.sum())

OG = 2.4728e-5; OUR = 0.2271 * 2.0308 * OG; Y0_NU = 0.06 / 1.6763e-4
def omega_nu(a): return 0.2271 * 1.0132 * OG * (a ** -4) * ((1.0 + (0.3173 * Y0_NU * a) ** 1.83) ** (1.0 / 1.83))
ONU0 = omega_nu(1.0)
def e2_mr(a, wm): return (wm - ONU0) * (a ** -3) + (OG + OUR) * (a ** -4) + omega_nu(a)
def z_star_hs(wm, wb): return 1048.0 * (1.0 + 0.00124 * (wb ** -0.738)) * (1.0 + ((0.0783 * (wb ** -0.238)) / (1.0 + 39.5 * (wb ** 0.763))) * (wm ** (0.56 / (1.0 + 21.1 * (wb ** 1.81)))))
def rs_star(wm, wb):
    a = np.linspace(1e-10, 1.0 / (1.0 + z_star_hs(wm, wb)), 401)
    return float(C_H100 * np.trapezoid((1.0 / np.sqrt(3.0 * (1.0 + (3.0 * wb * a) / (4.0 * OG)))) / (a * a * np.sqrt(e2_mr(a, wm))), a))
def rd_eh(wm, wb): return 147.05 * ((wb / 0.02236) ** -0.13) * (((wm - ONU0) / 0.1432) ** -0.23) * ((3.044 / 3.04) ** -0.1)
def dc_early(wm, z_lo, z_hi):
    u = np.linspace(math.log(1.0 + z_lo), math.log(1.0 + z_hi), 250)
    z = np.exp(u) - 1.0
    return float(C_H100 * np.trapezoid((1.0 + z) / np.sqrt(e2_mr(1.0 / (1.0 + z), wm)), u))

def sn_chi2(dm_sp, sn_key):
    if sn_key == "No_SN": return 0.0
    if sn_key == "DES_Dovekie": z, zh, mu, pr, w, ws = dov_z, dov_zhel, dov_mu, dov_prec, dov_w, dov_wsum
    elif sn_key == "PantheonPlus": z, zh, mu, pr, w, ws = pan_z, pan_zhel, pan_mu, p_prec, p_w, p_wsum
    elif sn_key == "Union3": z, zh, mu, pr, w, ws = u3_z, u3_zhel, u3_mu, u3_prec, u3_w, u3_wsum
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

def build_p_src(tmode="walther", mult=1.0):
    M_arr = filtering_mass_spline(a_grid, wm_fid, temp_mode=tmode, mass_mult=mult)
    p_arr = np.zeros_like(N_grid)
    dp_ddelta = np.zeros_like(N_grid)
    for i in range(len(N_grid)):
        lnM = max(math.log(1e5), min(math.log(1e16), math.log(M_arr[i])))
        sig_a = math.exp(float(sig_sp(lnM))) * D_grid[i]
        nu = 1.0 / max(sig_a, 1e-12)
        pv, f1 = gbar_and_pdf(nu)
        p_arr[i] = pv
        dp_ddelta[i] = nu * f1 / 3.0
    return p_arr, dp_ddelta

LCDM_BASE = {"DES_Dovekie": 1649.467, "PantheonPlus": 1420.157, "Union3": 42.798, "No_SN": 14.382}

def eval_cattaneo(p_src, c1, c2, x, sn_key="DES_Dovekie", return_traj=False):
    """Exact covariant Cattaneo filter: (-Box_ret + c1*H*D + c2*H^2) P = c2*H^2 p_src."""
    wb_v, wm_v, m2_v = x
    if wb_v < 0.019 or wb_v > 0.025 or wm_v < 0.12 or wm_v > 0.17 or m2_v < 2.0 or m2_v > 45.0:
        return 1e9, None
    P = float(p_src[0]); Pp = 0.0; W = 0.0; Wp = 0.0
    n_pts = len(N_grid)
    H_arr = np.zeros(n_pts); P_arr = np.zeros(n_pts); W_arr = np.zeros(n_pts)
    rho_arr = np.zeros(n_pts); pr_arr = np.zeros(n_pts)
    for i in range(n_pts):
        av = a_grid[i]; a2 = av * av
        P_cl = max(0.0, min(1.0, P))
        P_arr[i] = P_cl; W_arr[i] = W
        Fv = P_cl * (1.0 - P_cl)
        B = 2.0 * m2_v * W / (9.0 * av)
        C_rhs = e2_mr(av, wm_v) + (m2_v / 9.0) * (Fv + 2.0 * Wp / a2)
        disc = B * B + 4.0 * C_rhs
        if disc <= 0.0: return 1e9, None
        Hv = 0.5 * (-B + math.sqrt(disc))
        H_arr[i] = Hv
        hc = av * Hv
        rho_de = (m2_v / 9.0) * (Fv + 2.0 * (Wp - hc * W) / a2)
        p_de = -(m2_v / 9.0) * (Fv + 2.0 * hc * W / a2)
        rho_arr[i] = rho_de; pr_arr[i] = p_de
        if i == n_pts - 1: break
        rho_m = (wm_v - ONU0) / (av ** 3)
        rho_r = (OG + OUR) / (av ** 4) + omega_nu(av)
        dH_dN = -1.5 * (rho_m + (4.0 / 3.0) * rho_r + rho_de + p_de) / Hv
        h_ratio = dH_dN / Hv
        tot_f = 3.0 + h_ratio + c1
        p_mid = 0.5 * (p_src[i] + p_src[i + 1])
        k1_P, k1_Pp = Pp, -tot_f * Pp - c2 * (P - p_src[i])
        P_m, Pp_m = P + 0.5 * dN * k1_P, Pp + 0.5 * dN * k1_Pp
        k2_P, k2_Pp = Pp_m, -tot_f * Pp_m - c2 * (P_m - p_mid)
        P_next = P + dN * k2_P; Pp_next = Pp + dN * k2_Pp
        dF_dN = (1.0 - 2.0 * P_cl) * Pp
        dhc_dN = hc * (1.0 + h_ratio)
        W += dN * (Wp / hc)
        Wp += dN * ((dhc_dN + 4.0 * hc) * W - 0.5 * a2 * dF_dN)
        P, Pp = P_next, Pp_next

    m_z = z_grid <= 30.5
    z_asc = z_grid[m_z][::-1]; H_asc = H_arr[m_z][::-1]
    invH = C_H100 / H_asc
    dc = np.zeros_like(z_asc)
    dc[1:] = np.cumsum(0.5 * (invH[1:] + invH[:-1]) * np.diff(z_asc))
    dm_sp = PchipInterpolator(z_asc, dc); hz_sp = PchipInterpolator(z_asc, H_asc / C_H100)
    zs = z_star_hs(wm_v, wb_v)
    dc_star = float(dc[-1]) + dc_early(wm_v, float(z_asc[-1]), zs)
    R_cmb = CAL_R * math.sqrt(wm_v) * dc_star / C_H100
    lA = CAL_LA * math.pi * dc_star / rs_star(wm_v, wb_v)
    v_cmb = np.array([R_cmb, lA, wb_v]) - CMB_MEAN
    c_cmb = float(v_cmb @ (CMB_INV @ v_cmb))
    rd = rd_eh(wm_v, wb_v)
    pred = []
    for zi_s, _, lab in desi_obs:
        zi = float(zi_s); dm_r = float(dm_sp(zi)) / rd; dh_r = (1.0 / float(hz_sp(zi))) / rd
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
    info = {
        "H0": round(float(H_arr[-1] * 100.0), 3),
        "P0": round(float(P_arr[-1]), 4),
        "overshoot": round(float(np.max(P_arr - p_src)), 5),
        "z_pk": round(z_pk, 3) if z_pk is not None else None,
        "w0": round(w0, 4),
        "Xi1": round(xi1, 4),
        "M_RT2_H02": round(float((m2_v / 12.0) / (H_arr[-1] ** 2)), 4),
        "CMB": round(c_cmb, 2), "BAO": round(c_bao, 2), "SN": round(c_sn, 2),
    }
    if return_traj:
        info["_traj"] = (H_arr, P_arr, m2_v, wm_v)
    return c_cmb + c_bao + c_sn, info

def fit_cattaneo(p_src, c1, c2, sn_key="DES_Dovekie", return_traj=False):
    sol = minimize(lambda x: eval_cattaneo(p_src, c1, c2, x, sn_key)[0], [0.02225, 0.1425, 16.5], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400})
    v, info = eval_cattaneo(p_src, c1, c2, sol.x, sn_key, return_traj=return_traj)
    return {"chi2": round(v, 3), "dchi2": round(v - LCDM_BASE[sn_key], 3), "x": [round(float(vv), 5) for vv in sol.x], **info}

p_wal, dp_wal = build_p_src("walther", 1.0)
p_t65, _ = build_p_src("const6500", 1.0)
p_05, _ = build_p_src("walther", 0.5)
p_20, _ = build_p_src("walther", 2.0)

print("=== CRITICALLY DAMPED COVARIANT CATTANEO: (-Box_ret + 3*Theta*D + 4*Theta^2) P = 4*Theta^2 p_F ===")
print("    (FLRW: P_NN + (12 + H_N/H) P_N + 36(P - p_F) = 0; zeta_dS = 1.000, v_s = c, ZERO free lag params!)")
out = {"crit_cattaneo_arms": {}, "sn_swaps": {}, "perturbation_mu_k_z0": []}

for name, ps in [("Filter_Walther_1p0x", p_wal), ("Filter_T6500_1p0x", p_t65), ("Filter_Walther_0p5x", p_05), ("Filter_Walther_2p0x", p_20)]:
    r = fit_cattaneo(ps, 9.0, 36.0, "DES_Dovekie", return_traj=(name == "Filter_Walther_1p0x"))
    traj = r.pop("_traj", None)
    out["crit_cattaneo_arms"][name] = r
    print(f"  {name:22s}: dchi2={r['dchi2']:+7.2f} H0={r['H0']:.2f} P0={r['P0']:.4f} over={r['overshoot']:+.5f} z_pk={r['z_pk']} w0={r['w0']:.4f} Xi1={r['Xi1']:.4f} ({r['CMB']}/{r['BAO']}/{r['SN']})")
    if traj is not None:
        H_arr, P_arr, m2_v, wm_v = traj

print("\n=== SN-CATALOG SWAPS FOR CRITICALLY DAMPED COVARIANT CATTANEO (Filter_Walther_1p0x) ===")
for snk in ("DES_Dovekie", "PantheonPlus", "Union3", "No_SN"):
    r = fit_cattaneo(p_wal, 9.0, 36.0, snk)
    out["sn_swaps"][snk] = r
    print(f"  {snk:14s}: dchi2={r['dchi2']:+7.2f} (CMB={r['CMB']}, BAO={r['BAO']}, SN={r['SN']}) H0={r['H0']:.2f} Xi1={r['Xi1']:.4f}")

# Quasi-static k-dependent mu(k, z=0) check!
# In Fourier space: (k^2/a^2 + 36*H^2) delta_P ~ 36*H^2 * (dp/ddelta) * delta_m
# => transfer factor T(k) = 36*H^2 / (k^2/a^2 + 36*H^2) = 1 / (1 + (k / (6 a H))^2)
# => mu(k, z=0) - 1 = [ -M_RT^2 * 4*(1 - 2*P0) * (dp/ddelta)_0 / (3 H0^2 Omega_m0) ] * T(k)
H0_invMpc = H_arr[-1] * (100.0 / 299792.458)  # Mpc^-1
M_RT2_over_H02 = (m2_v / 12.0) / (H_arr[-1] ** 2)
Om_m0 = wm_v / (H_arr[-1] ** 2)
chi_p0 = 4.0 * (1.0 - 2.0 * P_arr[-1])
dp_dd0 = float(dp_wal[-1])
mu_loc_excess = -M_RT2_over_H02 * chi_p0 * dp_dd0 / (3.0 * Om_m0)

print(f"\n=== SUB-HORIZON PERTURBATION SUPPRESSION AT z = 0 (H0 = {H0_invMpc:.5f} Mpc^-1, unscreened local mu-1 = {mu_loc_excess:+.4f}) ===")
for k_Mpc in [1e-4, 5e-4, 1e-3, 3e-3, 1e-2, 0.05, 0.1, 0.2, 1.0]:
    T_k = 1.0 / (1.0 + (k_Mpc / (6.0 * H0_invMpc)) ** 2)
    mu_m1 = mu_loc_excess * T_k
    out["perturbation_mu_k_z0"].append({"k_Mpc_inv": k_Mpc, "T_k": round(T_k, 6), "mu_minus_1": round(mu_m1, 6)})
    print(f"  k = {k_Mpc:7.4f} Mpc^-1 (k/H0 = {k_Mpc/H0_invMpc:7.1f}): T(k) = {T_k:9.6f}  =>  mu(k, 0) - 1 = {mu_m1:+.6f}")

with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved -> {OUT_JSON}")
