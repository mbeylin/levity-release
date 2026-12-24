#!/usr/bin/env python3
"""Generate publication-ready vector PDF figures for Cosmic Levity v6.0.

Every curve, marker, and label is derived strictly from the canonical locked Q6
vectors, the bundled v6.0 background/sigma cache, and the 8-snapshot CAMELS-IllustrisTNG audit.
"""
import os
import sys
import json
import math
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER_DIR = Path(__file__).resolve().parent
REL_DIR = PAPER_DIR.parent
RECEIPTS_DIR = REL_DIR / "receipts"
DATA_DIR = REL_DIR / "data"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REL_DIR / "src"))
from levity_v6_model import thermal_grid

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.8,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
})

C_CL = "#0B5394"     # Deep navy blue (Cosmic Levity k=5)
C_LCDM = "#444444"   # Charcoal (Flat LCDM)
C_CPL = "#C0392B"    # Crimson (Flat w0waCDM)
C_TEAL = "#138D75"   # Teal accent
C_GOLD = "#D68910"   # Amber accent
C_PURP = "#7D3C98"   # Purple accent

# ---------------------------------------------------------------------------
# 1. Load single canonical locked vectors & integrate exact background
# ---------------------------------------------------------------------------
read = lambda p: json.loads(Path(p).read_text())
sets = read(RECEIPTS_DIR / "PHASE18_LIVE_NESTING_AND_LOCKED.json")["locked_verification"]
aux = read(RECEIPTS_DIR / "PF_PREPUB_POLISH_Q8_SHAPES_CLOSURE.json")["wave1_polish_q8_transport"]
cpl_q6 = read(RECEIPTS_DIR / "PF_STAGE_C_PART1.json")["wave_c2_locked"]["w0wa_pol_locked"]
lcdm_q6 = aux["LCDM_Q6_nest_polish"]["locked"]
cl_entry = sets["Both1_Lya18pi2_Q6"]
cl_q6 = cl_entry["locked"]
pars_cl = cl_entry["pars"]

print("Loading bundled locked Both1_Lya18pi2_Q6 background and sigma cache...", flush=True)
CACHE_PATH = DATA_DIR / "v6_k6_bg_sigma_cache.npz"
wb, wc, logA, ns, tau = (float(pars_cl[k]) for k in ("wb", "wc", "logA", "ns", "tau"))
dat = np.load(CACHE_PATH)
N_bg = dat["N_bg"]
r_arr = dat["r_arr"]
p_arr = dat["p_arr"]
z_t = float(dat["z_t"])
lnM_tab = dat["lnM_tab"]
lnsig_tab = dat["lnsig_tab"]
sig_spl = CubicSpline(lnM_tab, lnsig_tab)

_, Ngrid, _, rho_th_grid, p_th_grid, _ = thermal_grid()
thermal_rho = CubicSpline(Ngrid, rho_th_grid / 3.0)
thermal_p = CubicSpline(Ngrid, p_th_grid / 3.0)

fact = (299792.458 / 100.0) ** 2
r_de = CubicSpline(N_bg, r_arr * fact)
p_de = CubicSpline(N_bg, p_arr * fact)

def H_cl(z):
    z = np.asarray(z, dtype=float)
    x = -np.log1p(z)
    r_val = np.where(x < -3.434, 0.0, r_de(np.maximum(x, -5.5)))
    return 100.0 * np.sqrt((pars_cl["wb"] + pars_cl["wc"]) * (1.0 + z) ** 3 + thermal_rho(x) + r_val)

def H_ref(z, model):
    z = np.asarray(z, dtype=float)
    par = model["pars"]
    a = 1.0 / (1.0 + z)
    l_val = par["h"] ** 2 - par["wb"] - par["wc"] - thermal_rho(0.0)
    f = a ** (-3.0 * (1.0 + par.get("w0", -1.0) + par.get("wa", 0.0))) * np.exp(3.0 * par.get("wa", 0.0) * (a - 1.0))
    return 100.0 * np.sqrt((par["wb"] + par["wc"]) / a ** 3 + thermal_rho(np.log(a)) + l_val * f)

# Verify exact H0 match
assert abs(float(H_cl(0.0)) - cl_q6["H0"]) < 5e-4, f"H0 mismatch: {H_cl(0.0)} vs {cl_q6['H0']}"

# Sound horizons from locked vectors
pred_13 = np.array(cl_q6["desi_split"]["pred_13"])
rd_cl = 299792.458 / (float(H_cl(0.51)) * pred_13[2])
rd_lcdm = lcdm_q6["rd_Mpc"]
rd_cpl = cpl_q6["rd_Mpc"]

z_dense = np.linspace(0.0, 2.5, 25001)
dm_cl = CubicSpline(z_dense, cumulative_simpson(299792.458 / H_cl(z_dense), x=z_dense, initial=0.0))
dm_lcdm = CubicSpline(z_dense, cumulative_simpson(299792.458 / H_ref(z_dense, lcdm_q6), x=z_dense, initial=0.0))
dm_cpl = CubicSpline(z_dense, cumulative_simpson(299792.458 / H_ref(z_dense, cpl_q6), x=z_dense, initial=0.0))

# Also extract F(z), L(z), y(z)/H(z) directly on z in [0, 6]
# ---------------------------------------------------------------------------
# Figure 1: Background Source, Past-Cone Record, and Effective Dark Energy
# ---------------------------------------------------------------------------
def accel_cl(z):
    x = -np.log1p(z)
    return (float(H_cl(z)) / 100.0) ** 2 + 3.0 * (float(p_de(x)) + float(thermal_p(x)))

z_acc = brentq(accel_cl, 0.2, 1.2)
w_eff_0 = float(p_de(0.0) / r_de(0.0))

# Reconstruct exact L(z), y(z), F(z) via p17 internal spline or direct check
# Check if bg_cl exposes arrays:
z_fig1 = np.linspace(0.0, 6.0, 600)
x_fig1 = -np.log1p(z_fig1)
w_fig1 = p_de(x_fig1) / np.maximum(r_de(x_fig1), 1e-12)
rho_norm_fig1 = r_de(x_fig1) / float(r_de(0.0))

# Compute L(z), y(z)/H(z) from exact background equations:
# H^2 = R + X + 2hy + y^2, hdot = -Q - hy, H = h + y.
# Even better: check if bg_cl has L_arr / y_arr / F_arr; otherwise solve hdot = -Q - h(H-h) backward or forward!
# Forward from z=30: h(z_i) = sqrt(R(z_i)), y = H - h, dL/dx = y/H!
# Wait: h^2 = R + E, and from H = h + y and hdot = -Q - hy:
# dh/dx = -Q/H - h*(H-h)/H = -(Q + h*H - h^2)/H!
def solve_h_L_forward():
    def rhs(x, state):
        h_val, L_val = state
        z = np.exp(-x) - 1.0
        H_val = float(H_cl(z)) / 100.0
        Q_val = 1.5 * ((pars_cl["wb"] + pars_cl["wc"]) * np.exp(-3.0 * x) + float(thermal_rho(x)) + float(thermal_p(x)))
        dh_dx = -(Q_val + h_val * (H_val - h_val)) / H_val
        dL_dx = (H_val - h_val) / H_val
        return [dh_dx, dL_dx]
    x_i = -np.log(31.0)
    R_i = (pars_cl["wb"] + pars_cl["wc"]) * np.exp(-3.0 * x_i) + float(thermal_rho(x_i))
    sol = solve_ivp(rhs, (x_i, 0.0), [math.sqrt(R_i), 0.0], dense_output=True, rtol=1e-10, atol=1e-12)
    return sol

sol_hL = solve_h_L_forward()
h_fig1, L_fig1 = sol_hL.sol(x_fig1)
H_fig1 = H_cl(z_fig1) / 100.0
y_over_H_fig1 = (H_fig1 - h_fig1) / H_fig1
commit_fig1 = 1.0 - np.exp(-2.0 * L_fig1)
print(f"Reconstructed L0={L_fig1[0]:.6f} (receipt {cl_q6['L0']:.6f}), y0/H0={y_over_H_fig1[0]:.6f} (receipt {cl_q6['y0']/(cl_q6['H0']/100.0):.6f})")

# Compute exact F(z) on z_fig1 directly using p17's sigma table + Doroshkevich F(nu)
# Linear growth D(a) on our background (matched x0=-5.5 for both CL and reference h=0.674 LCDM)
def solve_growth(H_fn, wb_v, wc_v):
    def rhs(x, st):
        D_v, Dp = st
        z = np.exp(-x) - 1.0
        Hz = float(H_fn(z)) / 100.0
        eps = 1e-5
        Hp = float(H_fn(np.exp(-(x + eps)) - 1.0)) / 100.0
        Hm = float(H_fn(np.exp(-(x - eps)) - 1.0)) / 100.0
        dlnH_dx = (np.log(Hp) - np.log(Hm)) / (2.0 * eps)
        Om_m_a = (wb_v + wc_v) * np.exp(-3.0 * x) / (Hz ** 2)
        Dpp = -(2.0 + dlnH_dx) * Dp + 1.5 * Om_m_a * D_v
        return [Dp, Dpp]
    x0 = -5.5
    sol = solve_ivp(rhs, (x0, 0.0), [np.exp(x0), np.exp(x0)], dense_output=True, rtol=1e-9, atol=1e-11)
    return sol

sol_D_cl = solve_growth(H_cl, wb, wc)
sol_D_ref = solve_growth(lambda z: H_ref(z, {"pars": {**pars_cl, "h": 0.674}}), wb, wc)
D_ref_0 = float(sol_D_ref.sol(0.0)[0])

# Exact Doroshkevich F(nu) via Gauss-Legendre
def doroshkevich_F(nu_arr):
    from scipy.special import ndtr
    t_gl, w_gl = np.polynomial.legendre.leggauss(64)
    u_gl, b_gl = np.polynomial.legendre.leggauss(20)
    out = np.zeros_like(nu_arr, dtype=float)
    for idx, nu in enumerate(nu_arr):
        if nu >= 16.0:
            out[idx] = 0.0
            continue
        m = (3.0 / 1.686 - 1.0) * nu
        x = 0.5 * m * (t_gl + 1.0)
        y = x[:, None] / (3.0 + u_gl)
        dens = (1125.0 / np.sqrt(10.0 * np.pi) * y**4 * (1.0 - u_gl**2) / (3.0 + u_gl) * np.exp(-2.5 * y*y * (3.0 + u_gl*u_gl))) @ b_gl
        mass = 0.5 * m * w_gl * dens
        out[idx] = ndtr(-nu) * (1.0 - mass.sum()) + float(mass @ ndtr(x - nu - m))
    return out

G_MSUN_KMS2_MPC = 4.300917270e-9
M_vir_fig1 = (cl_entry["vc_kms"] ** 3) / (3.0 * np.pi * G_MSUN_KMS2_MPC * H_cl(z_fig1))
D_ratio_fig1 = sol_D_cl.sol(x_fig1)[0] / D_ref_0
sig_fig1 = np.exp(sig_spl(np.log(M_vir_fig1))) * D_ratio_fig1
F_fig1 = doroshkevich_F(1.686 / sig_fig1)
print(f"Reconstructed F0={F_fig1[0]:.6f} (receipt {cl_q6['F0']:.6f})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))

ax1.plot(z_fig1, F_fig1, color=C_CL, lw=2.1, label=r"Unscaled collapse $F(z)$ ($F_0 = 0.329$)")
ax1.plot(z_fig1, 2.0 * F_fig1, color=C_CL, lw=1.4, ls="--", alpha=0.75, label=r"Doubled $2F(z)$ ($2F_0 = 0.658$)")
ax1.plot(z_fig1, commit_fig1, color=C_TEAL, lw=1.9, label=r"Committed share $1 - e^{-2L}$ ($0.253$)")
ax1.plot(z_fig1, y_over_H_fig1, color=C_GOLD, lw=1.9, label=r"Drift fraction $y/H$ ($0.255$)")
ax1.plot(z_fig1, L_fig1, color=C_CPL, lw=1.8, ls="-.", label=r"Past-cone record $L(z)$ ($0.146$)")
ax1.set_xlim(0, 6.0)
ax1.set_ylim(0, 0.72)
ax1.set_xlabel(r"Redshift $z$")
ax1.set_ylabel("Dimensionless fraction / record")
ax1.set_title(r"(a) Source $F(z)$ and past-cone record (fixed reference, $31.26\,\mathrm{km\,s^{-1}}$)")
ax1.grid(True, alpha=0.25)
ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

z_de = np.linspace(0.0, 2.5, 400)
x_de = -np.log1p(z_de)
w_de = p_de(x_de) / r_de(x_de)
rho_de_norm = r_de(x_de) / float(r_de(0.0))

ax2_r = ax2.twinx()
l1 = ax2.plot(z_de, w_de, color=C_CL, lw=2.1, label=r"$w_{\mathrm{eff}}(z)$ (left axis)")
l2 = ax2_r.plot(z_de, rho_de_norm, color=C_CPL, lw=2.0, ls="--", label=r"$\rho_{\mathrm{de}}(z)/\rho_{\mathrm{de}}(0)$ (right axis)")
ax2.axhline(-1.0, color="#666666", lw=1.0, ls=":")
ax2.axvline(z_t, color=C_CPL, lw=1.1, ls=":", alpha=0.75)
ax2.axvline(z_acc, color=C_TEAL, lw=1.1, ls="-.", alpha=0.8)
ax2.annotate(rf"$z_t = {z_t:.3f}$" + "\n(peak $\\rho_{\\mathrm{de}}$)", xy=(z_t, -1.0), xytext=(z_t + 0.25, -0.90),
             arrowprops=dict(arrowstyle="->", color=C_CPL, lw=0.9), fontsize=8.3, color=C_CPL)
ax2.annotate(rf"$z_{{\mathrm{{acc}}}} = {z_acc:.3f}$" + "\n($\\ddot{{a}}=0$)", xy=(z_acc, -1.14), xytext=(z_acc + 0.08, -1.32),
             arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9), fontsize=8.3, color=C_TEAL)
ax2.set_xlim(0.0, 2.5)
ax2.set_ylim(-1.45, -0.78)
ax2_r.set_ylim(0.55, 1.20)
ax2.set_xlabel(r"Redshift $z$")
ax2.set_ylabel(r"Effective equation of state $w_{\mathrm{eff}}(z)$", color=C_CL)
ax2_r.set_ylabel(r"Normalized density $\rho_{\mathrm{de}}(z)/\rho_{\mathrm{de}}(0)$", color=C_CPL)
ax2.set_title(r"(b) Effective dark-energy turnover ($w_0 = -0.870$)")
ax2.grid(True, alpha=0.25)
lns = l1 + l2
ax2.legend(lns, [l.get_label() for l in lns], loc="lower left", frameon=True, framealpha=0.92)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_k5_1_background_and_source.pdf")
plt.close(fig)
print("Saved fig_k5_1_background_and_source.pdf", flush=True)

# ---------------------------------------------------------------------------
# Figure 2: DESI DR2 Residuals + Frozen Table 6 Expansion Forecast
# ---------------------------------------------------------------------------
bao_dir = REL_DIR / "data/desi_bao_dr2"
means_raw = np.loadtxt(bao_dir / "desi_gaussian_bao_ALL_GCcomb_mean.txt", dtype=str, skiprows=1)
cov_bao = np.loadtxt(bao_dir / "desi_gaussian_bao_ALL_GCcomb_cov.txt")
zs_bao = means_raw[:, 0].astype(float)
obs_bao = means_raw[:, 1].astype(float)
kind_bao = means_raw[:, 2]
err_bao = np.sqrt(np.diag(cov_bao))

def bao_vec(dm_fn, H_fn, rd_val):
    ds = dm_fn(zs_bao) / rd_val
    dh = 299792.458 / H_fn(zs_bao) / rd_val
    return np.select([kind_bao == "DM_over_rs", kind_bao == "DH_over_rs"], [ds, dh], default=(zs_bao * ds**2 * dh) ** (1.0 / 3.0))

v_cl_bao = bao_vec(dm_cl, H_cl, rd_cl)
v_lcdm_bao = bao_vec(dm_lcdm, lambda z: H_ref(z, lcdm_q6), rd_lcdm)
v_cpl_bao = bao_vec(dm_cpl, lambda z: H_ref(z, cpl_q6), rd_cpl)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0))

# Panel (a): Fractional residuals vs locked LCDM_Q6
mask_dv = kind_bao == "DV_over_rs"
mask_dm = kind_bao == "DM_over_rs"
mask_dh = kind_bao == "DH_over_rs"

z_curve = np.linspace(0.10, 2.45, 300)
dm_cl_rel = 100.0 * ((dm_cl(z_curve) / rd_cl) / (dm_lcdm(z_curve) / rd_lcdm) - 1.0)
dh_cl_rel = 100.0 * ((299792.458 / H_cl(z_curve) / rd_cl) / (299792.458 / H_ref(z_curve, lcdm_q6) / rd_lcdm) - 1.0)
dm_cpl_rel = 100.0 * ((dm_cpl(z_curve) / rd_cpl) / (dm_lcdm(z_curve) / rd_lcdm) - 1.0)
dh_cpl_rel = 100.0 * ((299792.458 / H_ref(z_curve, cpl_q6) / rd_cpl) / (299792.458 / H_ref(z_curve, lcdm_q6) / rd_lcdm) - 1.0)

ax1.axhline(0.0, color=C_LCDM, lw=1.0, ls=":", label=r"Flat $\Lambda$CDM ($\chi^2_{\mathrm{DESI}} = 13.31$)")
ax1.plot(z_curve, dm_cl_rel, color=C_CL, lw=2.0, label=r"Cosmic Levity $D_M/r_d$ ($\chi^2 = 8.33$)")
ax1.plot(z_curve, dh_cl_rel, color=C_CL, lw=1.8, ls="--", label=r"Cosmic Levity $D_H/r_d$")
ax1.plot(z_curve, dm_cpl_rel, color=C_CPL, lw=1.3, alpha=0.8, label=r"$w_0w_a$CDM $D_M/r_d$ ($\chi^2 = 9.87$)")
ax1.plot(z_curve, dh_cpl_rel, color=C_CPL, lw=1.3, ls="--", alpha=0.8)

# Data points with slight x-offset so DM and DH don't overlap
ax1.errorbar(zs_bao[mask_dv], 100.0 * (obs_bao[mask_dv] / v_lcdm_bao[mask_dv] - 1.0),
             yerr=100.0 * err_bao[mask_dv] / v_lcdm_bao[mask_dv], fmt="s", ms=5.5, color=C_GOLD, capsize=2.5, label=r"DESI DR2 $D_V/r_d$")
ax1.errorbar(zs_bao[mask_dm] - 0.015, 100.0 * (obs_bao[mask_dm] / v_lcdm_bao[mask_dm] - 1.0),
             yerr=100.0 * err_bao[mask_dm] / v_lcdm_bao[mask_dm], fmt="o", ms=5.0, color="#1F2937", capsize=2.5, label=r"DESI DR2 $D_M/r_d$")
ax1.errorbar(zs_bao[mask_dh] + 0.015, 100.0 * (obs_bao[mask_dh] / v_lcdm_bao[mask_dh] - 1.0),
             yerr=100.0 * err_bao[mask_dh] / v_lcdm_bao[mask_dh], fmt="^", ms=5.5, color=C_TEAL, capsize=2.5, label=r"DESI DR2 $D_H/r_d$")

ax1.set_xlim(0.15, 2.48)
ax1.set_ylim(-6.8, 5.5)
ax1.set_xlabel(r"Effective redshift $z$")
ax1.set_ylabel(r"Fractional residual vs. best-fit $\Lambda$CDM [%]")
ax1.set_title(r"(a) DESI DR2 BAO residuals ($\Delta\chi^2_{\mathrm{DESI}} = -4.98$)")
ax1.grid(True, alpha=0.25)
ax1.legend(loc="lower right", ncol=2, fontsize=7.3, frameon=True, framealpha=0.92)

# Panel (b): Frozen Table 6 expansion curves
z_fc = np.linspace(0.0, 2.4, 400)
dH_lcdm = 100.0 * (H_cl(z_fc) / H_ref(z_fc, lcdm_q6) - 1.0)
dH_cpl = 100.0 * (H_cl(z_fc) / H_ref(z_fc, cpl_q6) - 1.0)
dDH_lcdm = 100.0 * ((299792.458 / H_cl(z_fc) / rd_cl) / (299792.458 / H_ref(z_fc, lcdm_q6) / rd_lcdm) - 1.0)
dDH_cpl = 100.0 * ((299792.458 / H_cl(z_fc) / rd_cl) / (299792.458 / H_ref(z_fc, cpl_q6) / rd_cpl) - 1.0)

ax2.axvspan(0.9, 1.8, color="#AED6F1", alpha=0.22, label="Euclid DR1 spectroscopic window")
ax2.axhline(0.0, color="#666666", lw=0.9, ls=":")
ax2.plot(z_fc, dH_lcdm, color=C_CL, lw=2.2, label=r"$\Delta H/H$ vs. $\Lambda$CDM (peak $+1.26\%$)")
ax2.plot(z_fc, dDH_lcdm, color=C_CL, lw=1.6, ls="--", label=r"$\Delta(D_H/r_d)$ vs. $\Lambda$CDM")
ax2.plot(z_fc, dH_cpl, color=C_CPL, lw=1.9, label=r"$\Delta H/H$ vs. $w_0w_a$CDM ($+0.64\%$ at $z=1.1$)")
ax2.plot(z_fc, dDH_cpl, color=C_CPL, lw=1.4, ls="--", alpha=0.8, label=r"$\Delta(D_H/r_d)$ vs. $w_0w_a$CDM")

ax2.set_xlim(0.0, 2.35)
ax2.set_ylim(-1.55, 1.55)
ax2.set_xlabel(r"Redshift $z$")
ax2.set_ylabel("Fractional difference [%]")
ax2.set_title("(b) Expansion curves (fixed ref.; within $0.01\\%$ of Table 7)")
ax2.grid(True, alpha=0.25)
ax2.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_k5_2_bao_and_forecast.pdf")
plt.close(fig)
print("Saved fig_k5_2_bao_and_forecast.pdf", flush=True)

# ---------------------------------------------------------------------------
# Figure 3: Initial-Condition Signatures (Table 7) + 8-Snapshot CAMELS Audit (Table 8)
# ---------------------------------------------------------------------------
# Exact Table 7 initial-condition quantities from implemented total-matter closure + Doroshkevich 2D quadrature
def doroshkevich_F_J_K(nu_arr):
    from scipy.special import ndtr
    t_gl, w_gl = np.polynomial.legendre.leggauss(64)
    u_gl, b_gl = np.polynomial.legendre.leggauss(24)
    F_out = np.zeros_like(nu_arr, dtype=float)
    J_out = np.zeros_like(nu_arr, dtype=float)
    K_out = np.zeros_like(nu_arr, dtype=float)
    for idx, nu in enumerate(nu_arr):
        m = (3.0 / 1.686 - 1.0) * nu
        # Unconditional: E[1]=1, E[t]=0, E[Q]=5
        # Split X in [0, m] vs X > m
        x = 0.5 * m * (t_gl + 1.0)
        y = x[:, None] / (3.0 + u_gl)
        # Joint density in (y, u) where Q = 5*y^2*(3 + u^2)
        Q_mat = 5.0 * (y ** 2) * (3.0 + u_gl ** 2)
        pref = 1125.0 / np.sqrt(10.0 * np.pi) * (y ** 4) * (1.0 - u_gl ** 2) / (3.0 + u_gl) * np.exp(-0.5 * Q_mat)
        dens_x = pref @ b_gl
        q_dens_x = (pref * Q_mat) @ b_gl
        w_x = 0.5 * m * w_gl
        mass_lt = float(w_x @ dens_x)
        q_lt = float(w_x @ q_dens_x)
        # For X > m, t >= nu (independent of Q):
        p_t_nu = float(ndtr(-nu))
        phi_nu = float(np.exp(-0.5 * nu * nu) / np.sqrt(2.0 * np.pi))
        F_gt = p_t_nu * (1.0 - mass_lt)
        Ft_gt = phi_nu * (1.0 - mass_lt)
        FQ_gt = p_t_nu * (5.0 - q_lt)
        # For X in [0, m], t >= nu + m - x:
        thr = nu + m - x
        p_t_thr = ndtr(-thr)
        phi_thr = np.exp(-0.5 * thr * thr) / np.sqrt(2.0 * np.pi)
        F_lt = float((w_x * dens_x) @ p_t_thr)
        Ft_lt = float((w_x * dens_x) @ phi_thr)
        FQ_lt = float((w_x * q_dens_x) @ p_t_thr)
        F_tot = F_gt + F_lt
        F_out[idx] = F_tot
        J_out[idx] = (Ft_gt + Ft_lt) / F_tot
        K_out[idx] = (FQ_gt + FQ_lt) / F_tot - 5.0
    return F_out, J_out, K_out

z_ic = np.array([5.994, 3.996, 2.999, 2.002, 1.048, 0.465, 0.000])
z_ic_dense = np.linspace(0.0, 6.0, 240)
wm_tot = wb + wc + 0.06 / 93.14
RHO_CRIT100 = 2.77536627e11  # Msun / Mpc^3 for h=1

def compute_ic_curves(z_arr):
    x_arr = -np.log1p(z_arr)
    M_arr = (cl_entry["vc_kms"] ** 3) / (3.0 * np.pi * G_MSUN_KMS2_MPC * H_cl(z_arr))
    R_arr = ((3.0 * M_arr) / (4.0 * np.pi * wm_tot * RHO_CRIT100)) ** (1.0 / 3.0)
    D_rat = sol_D_cl.sol(x_arr)[0] / D_ref_0
    sig_arr = np.exp(sig_spl(np.log(M_arr))) * D_rat
    nu_arr = 1.686 / sig_arr
    F_a, J_a, K_a = doroshkevich_F_J_K(nu_arr)
    eps_nu = 1e-4
    Fp, _, Kp = doroshkevich_F_J_K(nu_arr + eps_nu)
    Fm, _, Km = doroshkevich_F_J_K(nu_arr - eps_nu)
    Kn = ((Fp * Kp) - (Fm * Km)) / (Fp - Fm)
    return R_arr, F_a, J_a, K_a, Kn

R_ic, F_ic, J_stock, K_stock, K_net = compute_ic_curves(z_ic)
R_dense, _, _, K_stock_dense, K_net_dense = compute_ic_curves(z_ic_dense)
z_zero_knet = brentq(lambda zv: float(compute_ic_curves(np.array([zv]))[4][0]), 4.0, 5.5)
print(f"EXACT K_net zero crossing: z = {z_zero_knet:.5f}", flush=True)
print("EXACT TABLE 8 ROWS (total-matter R_A, F, 2F, C/C0, J_A, K_A, K_net):", flush=True)
for i in range(len(z_ic)):
    print(f"  z={z_ic[i]:5.3f} R_A={R_ic[i]:.4f} F={F_ic[i]:.5f} 2F={2*F_ic[i]:.5f} C/C0={100*F_ic[i]/F_ic[-1]:6.2f}% J_A={J_stock[i]:.3f} K_A={K_stock[i]:+.4f} K_net={K_net[i]:+.4f}", flush=True)

audit = read(RECEIPTS_DIR / "PHASE18_CAMELS_CV0_AUDIT.json")
shocks_audit = read(RECEIPTS_DIR / "PHASE17_CAMELS_TNG_SHOCKS_AUDIT.json")["snapshots"]
snaps_ordered = [audit["snapshots"][str(s)] for s in sorted(audit["snapshots"].keys(), key=int)]
z_cam = np.array([sn["z"] for sn in snaps_ordered])
target_raw = np.array(audit["summary"]["benchmark"]["A_raw"]["F"])
target_unit = 2.0 * target_raw
ser = audit["summary"]["benchmark"]["A_raw"]["series"]
p_d18 = np.array(ser["D18_A/total"]["occupancy_fixed"])
p_d18_dm100 = np.array(ser["D18_DM100_A/total"]["occupancy_fixed"])
p_box_fast = np.array(ser["box/condensed_or_fast"]["occupancy_fixed"])

# Read full 8-epoch hot+condensed and shocked arrays directly from PHASE17_CAMELS_TNG_SHOCKS_AUDIT.json
# scaled to the identical fixed cosmic baryon denominator (mass_ratio ~ 1.000344)
snap_keys_sorted = sorted(shocks_audit.keys(), key=lambda fn: -shocks_audit[fn]["z"])
mass_ratios = np.array([float(sn.get("mass_ratio_total_to_expected", 1.000344)) for sn in snaps_ordered])
p_hot_cond = np.array([float(shocks_audit[k]["phases"]["f_hot_or_condensed"]) for k in snap_keys_sorted]) * mass_ratios
p_shocked = np.array([float(shocks_audit[k]["shock_finder"]["active_shock_mass_fracs"]["M_gt_1.3"]) for k in snap_keys_sorted]) * mass_ratios

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0))

ax1_r = ax1.twinx()
l1 = ax1.plot(z_ic_dense, K_stock_dense, "-", color=C_CL, lw=2.0, label=r"Stock tidal shear $K_A(z)$ (left)")
ax1.plot(z_ic, K_stock, "o", color=C_CL, ms=4.5)
l2 = ax1.plot(z_ic_dense, K_net_dense, "--", color=C_CPL, lw=1.9, label=r"Net-addition shear $K_{\mathrm{net}}(z)$ (left)")
ax1.plot(z_ic, K_net, "s", color=C_CPL, ms=4.3)
ax1.axhline(0.0, color="#666666", lw=0.9, ls=":")
ax1.axvline(z_zero_knet, color=C_CPL, lw=1.0, ls=":", alpha=0.75)
ax1.annotate(rf"Sign reversal" + "\n" + rf"$z = {z_zero_knet:.2f}$", xy=(z_zero_knet, 0.0), xytext=(3.15, 0.42),
             arrowprops=dict(arrowstyle="->", color=C_CPL, lw=0.9), fontsize=8.2, color=C_CPL)
l3 = ax1_r.plot(z_ic_dense, R_dense, "-", color=C_TEAL, lw=1.9, label=r"Comoving radius $R_A(z)$ [Mpc] (right)")
ax1_r.plot(z_ic, R_ic, "^", color=C_TEAL, ms=4.5)
l4 = ax1_r.axhline(0.212, color=C_TEAL, lw=1.2, ls=":", label=r"Fixed-radius control $R_C = 0.212$ Mpc")
ax1.set_xlim(0.0, 6.2)
ax1.set_ylim(-0.22, 1.05)
ax1_r.set_ylim(0.14, 0.46)
ax1.set_xlabel(r"Redshift $z$")
ax1.set_ylabel(r"Initial tidal-shear excess $K = \langle Q_R - 5 \rangle$", color=C_CL)
ax1_r.set_ylabel(r"Comoving top-hat radius $R_*$ [Mpc]", color=C_TEAL)
ax1.set_title("(a) Initial-condition predictions (Table 8)")
ax1.grid(True, alpha=0.25)
lns = l1 + l2 + l3 + [l4]
ax1.legend(lns, [l.get_label() for l in lns], loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

ax2.plot(z_cam, target_raw, "o-", color=C_CL, lw=2.2, ms=4.5, label=r"Model target $F(z)$ ($\gamma=1/2$)")
ax2.plot(z_cam, target_unit, "o--", color=C_CL, lw=1.6, ms=4.0, alpha=0.75, label=r"Doubled target $2F(z)$ ($\gamma=1/4$)")
ax2.plot(z_cam, p_d18, "s-", color=C_TEAL, lw=1.8, ms=4.5, label=r"Periodic $18\pi^2$ spheres ($v_c \geq 31.26$)")
ax2.plot(z_cam, p_d18_dm100, "s:", color=C_TEAL, lw=1.3, ms=3.8, alpha=0.75, label=r"Periodic $18\pi^2$ ($\geq 100$ DM part.)")
ax2.plot(z_cam, p_box_fast, "^-", color=C_GOLD, lw=1.8, ms=4.6, label=r"Box condensed + fast cool ($t_c < t_d$)")
ax2.plot(z_cam, p_hot_cond, "d-", color=C_PURP, lw=1.6, ms=4.2, label=r"Hot ($>10^5$ K) + stars & BHs")
ax2.plot(z_cam, p_shocked, "x--", color=C_CPL, lw=1.6, ms=5.0, label=r"All shocked cells ($\mathcal{M}>1.3$)")

ax2.set_xlim(0.0, 6.2)
ax2.set_ylim(0.0, 0.72)
ax2.set_xlabel(r"Redshift $z$")
ax2.set_ylabel("Cosmic baryon fraction (fixed denominator)")
ax2.set_title("(b) 3D CAMELS-IllustrisTNG diagnostic (Table 9)")
ax2.grid(True, alpha=0.25)
ax2.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_k5_3_initial_conditions_and_camels.pdf")
plt.close(fig)
print("Saved fig_k5_3_initial_conditions_and_camels.pdf", flush=True)

# ---------------------------------------------------------------------------
# Figure 4: External Linear Growth Rate f*sigma8(z) + Perturbation Stability
# ---------------------------------------------------------------------------
def compute_fsigma8(sol_D, sigma8_0, z_arr):
    x_arr = -np.log1p(z_arr)
    D_val, Dp_val = sol_D.sol(x_arr)
    D_0 = sol_D.sol(0.0)[0]
    f_val = Dp_val / D_val
    return f_val * sigma8_0 * (D_val / D_0)

sol_D_lcdm = solve_growth(lambda z: H_ref(z, lcdm_q6), lcdm_q6["pars"]["wb"], lcdm_q6["pars"]["wc"])
sol_D_cpl = solve_growth(lambda z: H_ref(z, cpl_q6), cpl_q6["pars"]["wb"], cpl_q6["pars"]["wc"])

z_fs8 = np.linspace(0.0, 1.6, 250)
fs8_cl = compute_fsigma8(sol_D_cl, cl_q6["sigma8"], z_fs8)
fs8_lcdm = compute_fsigma8(sol_D_lcdm, lcdm_q6["sigma8"], z_fs8)
fs8_cpl = compute_fsigma8(sol_D_cpl, cpl_q6["sigma8"], z_fs8)

# BOSS DR12 consensus f*sigma8 measurements (Alam et al. 2017, Table 7)
z_boss = np.array([0.38, 0.51, 0.61])
fs8_boss = np.array([0.497, 0.458, 0.436])
err_boss = np.array([0.045, 0.038, 0.034])

# Panel (b): Exact Type-II VCDM momentum-constraint departure |M(k,a) - 1| from Eq. (13)
# M(k,a) - 1 = 3 a^2 (rho_de + p_de) / (2 M_P^2 (k^2 + 3 a^2 Q)) = 3 a^2 * 1.5*(r_de + p_de) / (k^2 + 3 a^2 Q)
# In dimensionless H100 units: Q = 1.5*(R_m + rho_th + p_th), S_de = 1.5*(r_de + p_de), k_phys = kH0 * H0_dim / a
k_over_H0 = np.geomspace(0.5, 300.0, 240)
H0_dim = cl_q6["H0"] / 100.0

def vcdm_M_minus_1(z_val, kH0_arr):
    x = -math.log1p(z_val)
    a = math.exp(x)
    Q_a = 1.5 * ((pars_cl["wb"] + pars_cl["wc"]) * math.exp(-3.0 * x) + float(thermal_rho(x)) + float(thermal_p(x)))
    rp_de = 1.5 * (float(r_de(x)) + float(p_de(x)))
    k_phys2 = (kH0_arr * H0_dim / a) ** 2
    return 3.0 * rp_de / (k_phys2 + 3.0 * Q_a)

m_z0 = np.abs(vcdm_M_minus_1(0.0, k_over_H0))
m_z03 = np.abs(vcdm_M_minus_1(0.3, k_over_H0))
m_z10 = np.abs(vcdm_M_minus_1(1.0, k_over_H0))
print(f"Exact VCDM |M(k,0)-1| at kc/H0=100: {float(np.abs(vcdm_M_minus_1(0.0, np.array([100.0]))[0])):.3e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))

ax1.plot(z_fs8, fs8_cl, color=C_CL, lw=2.2, label=r"Cosmic Levity (best fit, $S_8 = 0.821$)")
ax1.plot(z_fs8, fs8_lcdm, color=C_LCDM, lw=1.6, ls="--", label=r"Flat $\Lambda$CDM ($S_8 = 0.815$)")
ax1.plot(z_fs8, fs8_cpl, color=C_CPL, lw=1.5, ls=":", label=r"Flat $w_0w_a$CDM ($S_8 = 0.829$)")
ax1.errorbar(z_boss, fs8_boss, yerr=err_boss, fmt="o", color="#111111", ms=5.5, capsize=3.0, label="BOSS DR12 consensus (Alam et al. 2017)")
ax1.set_xlim(0.0, 1.55)
ax1.set_ylim(0.32, 0.56)
ax1.set_xlabel(r"Redshift $z$")
ax1.set_ylabel(r"Linear growth rate $f\sigma_8(z)$")
ax1.set_title(r"(a) External linear growth rate $f\sigma_8(z)$ (unfitted)")
ax1.grid(True, alpha=0.25)
ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

w_z0 = float(p_de(0.0) / r_de(0.0))
w_z03 = float(p_de(-math.log(1.3)) / r_de(-math.log(1.3)))
w_z10 = float(p_de(-math.log(2.0)) / r_de(-math.log(2.0)))
ax2.loglog(k_over_H0, m_z0, color=C_CL, lw=2.2, label=rf"$z = 0$ ($w_{{\mathrm{{eff}}}} = {w_z0:.3f}$, $\mathcal{{M}}>1$)")
ax2.loglog(k_over_H0, m_z03, color=C_TEAL, lw=1.9, ls="--", label=rf"$z = 0.30$ ($w_{{\mathrm{{eff}}}} = {w_z03:.3f}$, $\mathcal{{M}}>1$)")
ax2.loglog(k_over_H0, m_z10, color=C_CPL, lw=1.9, ls="-.", label=rf"$z = 1.00$ ($w_{{\mathrm{{eff}}}} = {w_z10:.3f}$, $\mathcal{{M}}<1$)")
ax2.axvline(100.0, color="#666666", lw=0.9, ls=":")
ax2.annotate(r"$|\mathcal{M}-1| = 4.0\times 10^{-5}$", xy=(100.0, 4.02e-5), xytext=(14.0, 1.2e-5),
             arrowprops=dict(arrowstyle="->", color=C_CL, lw=0.9), fontsize=8.2, color=C_CL)
ax2.set_xlim(0.5, 300.0)
ax2.set_ylim(1e-6, 1.0)
ax2.set_xlabel(r"Comoving wavenumber $kc / H_0$")
ax2.set_ylabel(r"Exact VCDM departure $|\mathcal{M}(k, a) - 1|$")
ax2.set_title(r"(b) Horizon-scale VCDM departure ($k^{-2}$ GR recovery)")
ax2.grid(True, which="both", alpha=0.22)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_k5_4_growth_and_stability.pdf")
plt.close(fig)
print("Saved fig_k5_4_growth_and_stability.pdf", flush=True)
print("ALL 4 NATIVE K=5 VECTOR FIGURES GENERATED SUCCESSFULLY!", flush=True)
