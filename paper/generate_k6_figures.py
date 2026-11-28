#!/usr/bin/env python3
"""
Generate three publication-ready PRD-style figures (PNG + vector PDF) for
"Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation"
directly from locked native CLASS outputs, using clean canonical scientific labels:
  1. fig_k6_1_web_and_expansion.{png,pdf}
  2. fig_k6_2_sirens_and_brackets.{png,pdf}
  3. fig_k6_3_rsd_and_closures.{png,pdf}
"""
import glob
import json
import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAUSAL_DIR = os.path.join(REPO, "native_class", "k6_causal")
JEANS_DIR = os.path.join(REPO, "native_class", "k6_jeans")
P2_DIR = os.path.join(REPO, "receipts")
OUT_DIR = os.path.join(REPO, "paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 11.5,
    "legend.fontsize": 8.4,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "axes.linewidth": 0.9,
    "lines.linewidth": 2.0,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

C_NAVY = "#1d4ed8"
C_TEAL = "#0f766e"
C_ORANGE = "#c2410c"
C_CRIMSON = "#be123c"
C_SLATE = "#475569"
C_INDIGO = "#4338ca"
C_GOLD = "#b45309"

ext = json.load(open(f"{CAUSAL_DIR}/K6_CAUSAL_EXTERNAL_AUDIT.json"))
snf = json.load(open(f"{P2_DIR}/K6_SN_SWAPS_AND_FORECASTS.json"))


def load_bg_npz(base_dir, pattern):
    d = sorted(glob.glob(f"{base_dir}/{pattern}"))[-1]
    ep = json.load(open(f"{d}/endpoint.json"))
    bg = np.load(f"{d}/history/background.npz")
    return ep, bg


ep_cw, bg_cw = load_bg_npz(CAUSAL_DIR, "locked_K6_CausalFilter_Walther_first_*")
ep_c05, bg_c05 = load_bg_npz(CAUSAL_DIR, "locked_K6_CausalFilter_0p5x_first_*")
ep_c20, bg_c20 = load_bg_npz(CAUSAL_DIR, "locked_K6_CausalFilter_2p0x_first_*")
ep_jw, bg_jw = load_bg_npz(JEANS_DIR, "locked_K6_Jeans_Walther_second_*")

# ===========================================================================
# FIGURE 1: Baryon-Filtering Cosmic-Web Transition & Expansion History
# ===========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.4), constrained_layout=True)

N_c = bg_cw["N"]
z_c = np.expm1(-N_c)
m_c = z_c <= 6.0
z_cp = z_c[m_c]
P_c = bg_cw["P_causal"][m_c]
pF_c = bg_cw["p_filter"][m_c]
chi_c = 4.0 * bg_cw["F"][m_c]
chi_inst_F = 4.0 * pF_c * (1.0 - pF_c)

ax1.plot(z_cp, pF_c, color=C_ORANGE, lw=1.7, ls="--", label=r"Linear filtering fraction $p_F(z)$ ($z_{\rm pk}=1.75$)")
ax1.plot(z_cp, P_c, color=C_NAVY, lw=2.4, label=r"Causal order field $P(z)$ ($P_0=0.705$)")
ax1.plot(z_cp, chi_c, color=C_TEAL, lw=2.4, label=r"Susceptibility $\chi(P)=4P(1-P)$ ($z_{\rm pk}=1.04$)")
ax1.plot(z_cp, chi_inst_F, color=C_GOLD, lw=1.5, ls=":", label=r"Instantaneous $\chi(p_F)$ (no causal lag)")
ax1.axvline(1.040, color=C_TEAL, lw=1.0, ls="-.", alpha=0.65)
ax1.axhline(0.5, color="#94a3b8", lw=0.8, ls="--")
ax1.annotate(r"$z_{\rm pk}=1.04$ (zero overshoot)", xy=(1.040, 1.00), xytext=(0.08, 1.06),
             fontsize=8.3, color=C_TEAL, arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
ax1.annotate(r"$P_0=0.705$" "\n" r"($p_F=0.750$)", xy=(0.0, 0.705), xytext=(0.32, 0.25),
             fontsize=8.4, color=C_NAVY, arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0))
ax1.set_xlim(0.0, 5.5)
ax1.set_ylim(0.0, 1.15)
ax1.set_xlabel("Redshift $z$")
ax1.set_ylabel(r"Collapse Fields $p_F(z), P(z)$ and $\chi$")
ax1.grid(alpha=0.25)
ax1.legend(loc="upper right", frameon=True, framealpha=0.93)

# Right panel: w_DE(z) and rho_DE(z)/rho_DE(0)
m_r = z_c <= 2.4
z_r = z_c[m_r]
rho_c = bg_cw["rho"][m_r]
pr_c = bg_cw["p"][m_r]
w_de = pr_c / np.maximum(rho_c, 1e-12)
rho_norm = rho_c / bg_cw["rho"][-1]

ax2.plot(z_r, w_de, color=C_NAVY, lw=2.4, label=r"$w_{\rm eff}(z)$ (Causal Filtering model)")
ax2.axhline(-1.0, color=C_SLATE, lw=1.0, ls="--", label=r"Flat $\Lambda$CDM ($w=-1$)")
ax2.axvline(0.5133, color=C_CRIMSON, lw=1.0, ls="-.", alpha=0.65)
ax2.set_xlim(0.0, 2.2)
ax2.set_ylim(-1.34, -0.82)
ax2.set_xlabel("Redshift $z$")
ax2.set_ylabel(r"Effective Equation of State $w_{\rm eff}(z)$", color=C_NAVY)
ax2.tick_params(axis="y", labelcolor=C_NAVY)
ax2.grid(alpha=0.25)

ax2b = ax2.twinx()
ax2b.plot(z_r, rho_norm, color=C_CRIMSON, lw=2.2, ls="-", label=r"$\rho_{\rm eff}(z)/\rho_{\rm eff}(0)$")
ax2b.set_ylim(0.45, 1.18)
ax2b.set_ylabel(r"Normalized Relaxation Density $\rho_{\rm eff}(z)/\rho_{\rm eff}(0)$", color=C_CRIMSON)
ax2b.tick_params(axis="y", labelcolor=C_CRIMSON)
ax2b.annotate(r"Peak $+7.88\%$ & $w_{\rm eff}=-1$" "\n" r"at $z=0.513$", xy=(0.5133, 1.0788), xytext=(0.88, 1.10),
              fontsize=8.3, color=C_CRIMSON, arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.0))

l1, lb1 = ax2.get_legend_handles_labels()
l2, lb2 = ax2b.get_legend_handles_labels()
ax2.legend(l1 + l2, lb1 + lb2, loc="lower left", frameon=True, framealpha=0.93)

for ext_fmt in ("png", "pdf"):
    fig.savefig(f"{OUT_DIR}/fig_k6_1_web_and_expansion.{ext_fmt}", bbox_inches="tight")
plt.close(fig)

# ===========================================================================
# FIGURE 2: Standard-Siren Ratio Xi(z) & Locked Six-Block Evidence Ladder
# ===========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)


def xi_curve(ep, bg, z_pts):
    m2 = float(ep["physical"]["m2"])
    sp = CubicSpline(bg["N"], m2 * bg["W"] / (3.0 * bg["hc"]))
    return np.array([1.0 if z == 0 else math.exp(float(sp.integrate(-math.log1p(z), 0.0))) for z in z_pts])


z_xi = np.linspace(0.0, 3.0, 121)
xi_cw = xi_curve(ep_cw, bg_cw, z_xi)
xi_c05 = xi_curve(ep_c05, bg_c05, z_xi)
xi_c20 = xi_curve(ep_c20, bg_c20, z_xi)
xi_jw = xi_curve(ep_jw, bg_jw, z_xi)

xt = snf["xi_comparison_table"]
z_tb = np.array([r["z"] for r in xt])
xi_bt = np.array([r["Branch_T_locked"] for r in xt])
xi_wt = np.array([r["Weyl_T_locked"] for r in xt])

ax1.fill_between(z_xi, np.minimum(xi_c05, xi_c20), np.maximum(xi_c05, xi_c20), color=C_NAVY, alpha=0.14,
                 label=r"Causal Filtering $0.5\times$–$2.0\times M_F$ band")
ax1.plot(z_xi, xi_cw, color=C_NAVY, lw=2.5, label=r"Causal Filtering ($k=6$, $\Xi(1)=0.873$)")
ax1.plot(z_xi, xi_jw, color=C_ORANGE, lw=1.6, ls=":", label=r"Instantaneous Jeans ($k=6$, $\Xi(1)=0.872$)")
ax1.plot(z_tb, xi_bt, color=C_TEAL, lw=1.6, ls="--", label=r"Baryon-heat benchmark ($k=7$, $0.865$)")
ax1.plot(z_tb, xi_wt, color=C_INDIGO, lw=1.5, ls="-.", label=r"Weyl-curvature benchmark ($k=7$, $0.883$)")
ax1.axhline(1.0, color=C_SLATE, lw=1.1, ls="-", label=r"General Relativity / $\Lambda$CDM ($\Xi=1$)")

ax1.errorbar([1.0], [0.8729], yerr=[0.025], fmt="o", color=C_CRIMSON, ms=5.5, capsize=4, lw=1.7, zorder=6,
             label=r"LISA+EM forecast ($1$–$4\%$ on $\Xi_0$)")
ax1.errorbar([2.0], [0.8545], yerr=[0.008], fmt="s", color="#15803d", ms=5.5, capsize=4, lw=1.7, zorder=6,
             label=r"ET+EM forecast ($0.8\%$ on $\Xi_0$)")

ax1.set_xlim(0.0, 3.0)
ax1.set_ylim(0.825, 1.022)
ax1.set_xlabel("Redshift $z$")
ax1.set_ylabel(r"GW/EM Distance Ratio $\Xi(z) = d_L^{\rm GW}/d_L^{\rm EM}$")
ax1.grid(alpha=0.25)
ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=7.6, frameon=True, framealpha=0.94)

labels = [
    r"Causal Filtering (baseline, $k=6$)",
    r"Constant $T_0 = 6500\,\mathrm{K}$ ($k=6$)",
    r"Instantaneous Jeans ($k=6$)",
    r"Scale bracket $0.5\times\,M_F$ ($k=6$)",
    r"Shannon entropy kernel ($k=6$)",
    r"Scale bracket $2.0\times\,M_F$ ($k=6$)",
    r"Instantaneous Filtering ($k=6$)",
    r"Power-law clock ($k=7$)",
    r"Weyl curvature ($k=7$)",
    r"Radiative baryon heat ($k=7$)",
    r"$w_0 w_a$CDM / CPL ($k=8$)",
    r"Minimal RT gravity ($k=6$)",
]
vals_bic = [-13.52, -13.48, -13.23, -12.74, -12.68, -11.86, -6.54, -4.14, -3.98, -3.03, +5.46, +7.38]
colors = [C_NAVY, "#2563eb", "#0284c7", "#3b82f6", "#60a5fa", "#93c5fd", C_ORANGE, C_SLATE, C_INDIGO, C_TEAL, C_CRIMSON, "#991b1b"]
y_pos = np.arange(len(labels))

ax2.barh(y_pos, vals_bic, color=colors, height=0.64, alpha=0.88, edgecolor="none")
ax2.axvline(0.0, color="#0f172a", lw=1.0)
ax2.plot([-9.04, -9.04], [-0.30, 0.30], color="#facc15", lw=3.8, solid_capstyle="round", zorder=6)
ax2.plot([-9.04, -5.20], [0, 0], color="#facc15", lw=3.8, solid_capstyle="round", zorder=5,
         label=r"64-model menu ($-9.04$) to $2\ln 64$ ($-5.20$)")
ax2.set_yticks(y_pos)
ax2.set_yticklabels(labels, fontsize=8.4)
ax2.invert_yaxis()
ax2.set_xlabel(r"Six-Block $\Delta\mathrm{BIC}_6$ vs. Flat $\Lambda$CDM")
ax2.set_xlim(-17.0, 10.6)
ax2.grid(axis="x", alpha=0.25)
for y, v in zip(y_pos, vals_bic):
    ha = "right" if v < 0 else "left"
    dx = -0.35 if v < 0 else 0.35
    ax2.text(v + dx, y, f"{v:+.2f}", va="center", ha=ha, fontsize=8.0, color="#0f172a",
             fontweight="bold" if y == 0 else "normal")
ax2.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.93)

for ext_fmt in ("png", "pdf"):
    fig.savefig(f"{OUT_DIR}/fig_k6_2_sirens_and_brackets.{ext_fmt}", bbox_inches="tight")
plt.close(fig)

# ===========================================================================
# FIGURE 3: External Linear Growth Rate f*sigma8(z) & Causal Scale-Dependent mu(k,z)
# ===========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.4), constrained_layout=True)

sys.path.insert(0, CAUSAL_DIR)
from audit_k6_causal_external import extract_fs8_spline

_, eval_lcdm = extract_fs8_spline(sorted(glob.glob(f"{CAUSAL_DIR}/locked_LCDM_ref_*/endpoint.json"))[-1])
_, eval_causal = extract_fs8_spline(sorted(glob.glob(f"{CAUSAL_DIR}/locked_K6_CausalFilter_Walther_first_*/endpoint.json"))[-1])
_, eval_loc = extract_fs8_spline(sorted(glob.glob(f"{JEANS_DIR}/locked_K6_Jeans_Walther_localdQ_opt_*/endpoint.json"))[-1])

z_grid = np.linspace(0.0, 1.60, 161)
f_l = np.array([eval_lcdm(z)[1] for z in z_grid])
f_c = np.array([eval_causal(z)[1] for z in z_grid])
f_loc = np.array([eval_loc(z)[1] for z in z_grid])

ax1.plot(z_grid, f_l, color=C_SLATE, lw=2.0, ls="--", label=r"Flat $\Lambda$CDM")
ax1.plot(z_grid, f_c, color=C_NAVY, lw=2.4, label=r"Causal Filtering (live $\delta P + \delta\Theta$)")
ax1.plot(z_grid, f_loc, color=C_CRIMSON, lw=2.1, ls="-.", label=r"Instantaneous local coupling ($\mu(0)=1.53$)")

spec_pts = [r for r in ext["fs8_per_datum"] if r["in_spec"]]
pv_2m = [r for r in ext["fs8_per_datum"] if r["group"] in ("lowz_pv_boruah", "lowz_pv_said")]
pv_cor = [r for r in ext["fs8_per_datum"] if r["group"] in ("lowz_pv_turner", "lowz_pv_lai")]

ax1.errorbar([r["z"] for r in spec_pts], [r["obs"] for r in spec_pts], yerr=[r["err"] for r in spec_pts],
             fmt="o", color="#0f172a", ms=5.0, capsize=3, lw=1.2, label="Non-overlapping spec. RSD (7 pts)")
ax1.errorbar([r["z"] for r in pv_2m], [r["obs"] for r in pv_2m], yerr=[r["err"] for r in pv_2m],
             fmt="D", color=C_ORANGE, ms=5.5, capsize=3, lw=1.4, label="2M++ PV (Boruah+20, Said+20)")
ax1.errorbar([r["z"] for r in pv_cor], [r["obs"] for r in pv_cor], yerr=[r["err"] for r in pv_cor],
             fmt="^", color=C_TEAL, ms=5.5, capsize=3, lw=1.2, label="PV correl. (Turner+23, Lai+23)")

ax1.set_xlim(-0.04, 1.65)
ax1.set_ylim(0.22, 0.60)
ax1.set_xlabel("Redshift $z$")
ax1.set_ylabel(r"Linear Growth Rate $f\sigma_8(z)$")
ax1.grid(alpha=0.25)
ax1.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.95)

# Right panel: TRUE ABSOLUTE Boltzmann |mu_abs(k, z) - 1| and |Sigma_abs(k, z) - 1| (cdm+b+ncdm, validated 1.000000 on GR)
v22_mg = json.load(open(f"{CAUSAL_DIR}/V22_GAUGE_AND_MG_AUDIT.json"))
mg = v22_mg["test2_absolute_mu_sigma_and_qs"]["grid"]
k_vals = np.array([r["k_Mpc_inv"] for r in mg["z=0.0"]])
mu0_abs = np.array([abs(r["mu_abs_causal"] - 1.0) for r in mg["z=0.0"]])
sig0_abs = np.array([max(1e-6, abs(r["Sigma_abs_causal"] - 1.0)) for r in mg["z=0.0"]])
mu0_hom = np.array([max(1e-6, abs(r["mu_abs_homog"] - 1.0)) for r in mg["z=0.0"]])
mu05_rat = np.array([abs(r["mu_ratio_causal_over_homog"] - 1.0) for r in mg["z=0.5"]])
mu20_rat = np.array([abs(r["mu_ratio_causal_over_homog"] - 1.0) for r in mg["z=2.0"]])

ax2.loglog(k_vals, mu0_abs, "o-", color=C_NAVY, lw=2.3, ms=5.5, label=r"$|\mu_{\rm abs}(k, 0) - 1|$ (full causal)")
ax2.loglog(k_vals, sig0_abs, "s--", color=C_TEAL, lw=2.0, ms=5.0, label=r"$|\Sigma_{\rm abs}(k, 0) - 1|$ (RT metric aux.)")
ax2.loglog(k_vals, mu0_hom, "v:", color="#64748b", lw=1.5, ms=4.5, label=r"$|\mu_{\rm abs}^{\rm homog}(k, 0) - 1|$ ($\delta P \equiv 0$)")
ax2.loglog(k_vals, mu05_rat, "^-.", color=C_INDIGO, lw=1.7, ms=4.8, label=r"$|\mu/\mu_{\rm hom} - 1|$ ($z = 0.5$)")
ax2.loglog(k_vals, mu20_rat, "d:", color=C_ORANGE, lw=1.6, ms=4.8, label=r"$|\mu/\mu_{\rm hom} - 1|$ ($z = 2.0$, sign-flip)")

k_ref = np.logspace(-2.0, -0.65, 50)
ax2.loglog(k_ref, mu0_abs[4] * (0.1 / k_ref) ** 2, color="#94a3b8", lw=1.1, ls="--", label=r"Causal $(6\mathcal{H}/k)^2 \propto k^{-2}$")
ax2.axhline(0.533, color=C_CRIMSON, lw=1.5, ls="-.", alpha=0.85, label=r"Instantaneous local ($|\mu(0)-1|=0.533$)")
ax2.axvspan(0.05, 0.25, color="#e2e8f0", alpha=0.45, zorder=0)
ax2.text(0.115, 2.8e-2, "Galaxy RSD &\nLensing scales\n($|\\mu_{\\rm abs}-1|=6.2\\times 10^{-5}$\n$|\\Sigma_{\\rm abs}-1|=3\\times 10^{-6}$)", ha="center", va="center",
         fontsize=7.4, color="#1e293b", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.92))

ax2.set_xlim(8e-4, 0.25)
ax2.set_ylim(1e-6, 1.2)
ax2.set_xlabel(r"Comoving Wavenumber $k\ [\mathrm{Mpc}^{-1}]$")
ax2.set_ylabel(r"Absolute Deviation $|\mu_{\rm abs} - 1|,\ |\Sigma_{\rm abs} - 1|$")
ax2.grid(True, which="both", alpha=0.22)
ax2.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.94)

for ext_fmt in ("png", "pdf"):
    fig.savefig(f"{OUT_DIR}/fig_k6_3_rsd_and_closures.{ext_fmt}", bbox_inches="tight")
plt.close(fig)

# ===========================================================================
# FIGURE 4 (Auditor Diagnostic): DESI DR2 BAO Residuals & Multi-Block + Low-l CMB Audit
# ===========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.45), constrained_layout=True)

# Left panel: Direct DESI DR2 13-point BAO fractional residuals relative to flat LCDM
meta_ds = json.load(open(f"{ROOT}/btg_p3_forward_dynamics_v1/STAGE_A_RESULTS.json"))["metadata"]["datasets"]
desi_obs = np.loadtxt(meta_ds[1], dtype=str)
desi_cov = np.loadtxt(meta_ds[2])
desi_err = np.sqrt(np.diag(desi_cov))
ep_lcdm = json.load(open(sorted(glob.glob(f"{CAUSAL_DIR}/locked_LCDM_ref_*/endpoint.json"))[-1]))

z_bao = desi_obs[:, 0].astype(float)
y_obs = desi_obs[:, 1].astype(float)
lab_bao = desi_obs[:, 2]
p_lcdm = np.array(ep_lcdm["DESI_predictions"], dtype=float)
p_caus = np.array(ep_cw["DESI_predictions"], dtype=float)

# Fractional deviation (%) relative to locked LCDM
res_obs_pct = 100.0 * (y_obs / p_lcdm - 1.0)
res_err_pct = 100.0 * (desi_err / p_lcdm)
res_cau_pct = 100.0 * (p_caus / p_lcdm - 1.0)

m_dm = lab_bao == "DM_over_rs"
m_dh = lab_bao == "DH_over_rs"
m_dv = lab_bao == "DV_over_rs"

ax1.axhline(0.0, color=C_SLATE, lw=1.2, ls="--", label=r"Flat $\Lambda$CDM baseline")
ax1.errorbar(z_bao[m_dm] - 0.018, res_obs_pct[m_dm], yerr=res_err_pct[m_dm], fmt="o", color=C_NAVY, ms=5.5, capsize=3, lw=1.3, label=r"DESI DR2 $D_M/r_d$")
ax1.errorbar(z_bao[m_dh] + 0.018, res_obs_pct[m_dh], yerr=res_err_pct[m_dh], fmt="s", color=C_ORANGE, ms=5.2, capsize=3, lw=1.3, label=r"DESI DR2 $D_H/r_d$")
ax1.errorbar(z_bao[m_dv], res_obs_pct[m_dv], yerr=res_err_pct[m_dv], fmt="D", color=C_TEAL, ms=5.5, capsize=3, lw=1.3, label=r"DESI DR2 $D_V/r_d$")

# Smooth model curves for D_M/r_d and D_H/r_d ratio relative to locked LCDM from background.dat
from audit_k6_causal_external import load_class_bg
_, dm_l, hz_l, _ = load_class_bg(sorted(glob.glob(f"{CAUSAL_DIR}/locked_LCDM_ref_*"))[-1])
_, dm_c, hz_c, _ = load_class_bg(sorted(glob.glob(f"{CAUSAL_DIR}/locked_K6_CausalFilter_Walther_first_*"))[-1])
rd_l, rd_c = ep_lcdm["rd"], ep_cw["rd"]
z_sm = np.linspace(0.20, 2.45, 200)
dm_rat_pct = 100.0 * ((dm_c(z_sm) / rd_c) / (dm_l(z_sm) / rd_l) - 1.0)
dh_rat_pct = 100.0 * (((1.0 / hz_c(z_sm)) / rd_c) / ((1.0 / hz_l(z_sm)) / rd_l) - 1.0)

ax1.plot(z_sm, dm_rat_pct, color=C_NAVY, lw=2.3, label=r"Causal Filtering $D_M/r_d$ ($\Delta\chi^2=-4.52$)")
ax1.plot(z_sm, dh_rat_pct, color=C_ORANGE, lw=2.0, ls="-.", label=r"Causal Filtering $D_H/r_d$")
ax1.set_xlim(0.15, 2.50)
ax1.set_ylim(-5.2, 4.8)
ax1.set_xlabel("Redshift $z$")
ax1.set_ylabel(r"BAO Residual vs. Flat $\Lambda$CDM [%]")
ax1.grid(alpha=0.25)
ax1.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94, ncol=2)

# Right panel: Six-block per-dataset Delta Q_6 breakdown + inset of low-l CMB C_l^TT stability
cert_full = json.load(open(f"{CAUSAL_DIR}/K6_CAUSAL_Q6_CERTIFICATION_SUMMARY.json"))
row_lcdm = next(r for r in cert_full["rows"] if r["label"] == "LCDM_locked")
row_caus = next(r for r in cert_full["rows"] if r["label"] == "K6_CausalFilter_Walther")

blk_keys = ["DESI", "SN", "CamSpec_PR4", "lowEE", "ThreeXTwoACTPlanck", "lowTT"]
blk_names = ["DESI DR2 BAO\n(13 pts)", "DES-Dovekie SN\n(1,820 SNe)", "Planck PR4\nCamSpec (9,915)", "SimAll low-$\\ell$\nEE (28)", "ACT/Planck $\\times$\nunWISE (71)", "Planck low-$\\ell$\nTT (28)"]
dq_vals = [row_caus["blocks_profile"][k] - row_lcdm["blocks_profile"][k] for k in blk_keys]
blk_cols = [C_NAVY if v < 0 else C_CRIMSON for v in dq_vals]

y_b = np.arange(len(blk_keys))
ax2.barh(y_b, dq_vals, color=blk_cols, height=0.58, alpha=0.88)
ax2.axvline(0.0, color="#0f172a", lw=1.0)
ax2.set_yticks(y_b)
ax2.set_yticklabels(blk_names, fontsize=8.4)
ax2.invert_yaxis()
ax2.set_xlim(-5.9, 2.3)
ax2.set_xlabel(r"Per-Block $\Delta Q_6$ (Causal Filtering $-$ Flat $\Lambda$CDM)")
ax2.grid(axis="x", alpha=0.25)
for y, v in zip(y_b, dq_vals):
    ha = "right" if v < 0 else "left"
    dx = -0.15 if v < 0 else 0.15
    ax2.text(v + dx, y, f"{v:+.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold", color="#0f172a")
ax2.text(0.20, 0.25, r"Total: $\Delta Q_6 = -13.52$" "\n" r"($\Delta Q_{6,\rm marg} = -13.59$)", fontsize=8.3,
         color=C_NAVY, fontweight="bold", va="top", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.95))

# Inset: exact low-l CMB C_l^TT fractional shift (live causal vs homog) cleanly in open lower-left space
cl_c = np.loadtxt(f"{CAUSAL_DIR}/audit_mg_transfer/causal/out__cl_lensed.dat")
cl_h = np.loadtxt(f"{CAUSAL_DIR}/audit_mg_transfer/homog/out__cl_lensed.dat")
ell_low = cl_c[:29, 0]
dcl_pct = 100.0 * (cl_c[:29, 1] / cl_h[:29, 1] - 1.0)
ax_in = ax2.inset_axes([0.11, 0.11, 0.38, 0.31])
ax_in.plot(ell_low, dcl_pct, "o-", color=C_TEAL, lw=1.6, ms=2.8)
ax_in.axhline(0.0, color=C_SLATE, lw=0.8, ls="--")
ax_in.set_xlim(1.5, 31)
ax_in.set_ylim(-0.38, 0.50)
ax_in.set_xlabel(r"Multipole $\ell$", fontsize=7.4, labelpad=1)
ax_in.set_ylabel(r"$\Delta C_\ell^{TT}/C_\ell^{TT}$ [%]", fontsize=7.4, labelpad=1)
ax_in.set_title(r"Live $\delta P$ vs. $\delta P\equiv 0$ (max $0.37\%$)", fontsize=7.3, pad=2)
ax_in.tick_params(labelsize=6.9)
ax_in.grid(alpha=0.25)

for ext_fmt in ("png", "pdf"):
    fig.savefig(f"{OUT_DIR}/fig_k6_4_bao_and_blocks.{ext_fmt}", bbox_inches="tight")
plt.close(fig)

# ===========================================================================
# FIGURE 5 (v2.3): Filtering-Mass Brackets & Future Tensor Stabilization (Bare RT vs. QuadCap_RT)
# ===========================================================================
QUADCAP_DIR = f"{ROOT}/btg_levity_p2_quadcap"
ep_qc, bg_qc = load_bg_npz(QUADCAP_DIR, "locked_K6_QuadCap_Walther_second_*")
C_EMERALD = "#059669"

fig = plt.figure(figsize=(11.6, 5.0), constrained_layout=True)
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[1.05, 1.0])
ax1 = fig.add_subplot(gs[:, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[1, 1], sharex=ax2)

# Left panel: Six-block Delta Q_6 across the three tested filtering-mass brackets + variants + QuadCap_RT
m_mults = np.array([0.5, 1.0, 2.0])
q_mults = np.array([-12.7364, -13.5212, -11.8593])
u_log2 = np.log2(m_mults)
poly = np.polyfit(u_log2, q_mults, 2)
u_sm = np.linspace(-1.25, 1.25, 150)
m_sm = 2.0 ** u_sm
ax1.plot(m_sm, np.polyval(poly, u_sm), color=C_NAVY, lw=2.0, ls="--", alpha=0.8, label=r"Quadratic guide through 3 tested brackets")
ax1.scatter(m_mults, q_mults, color=C_NAVY, s=60, zorder=6, label=r"Bare RT brackets ($0.5\times, 1.0\times, 2.0\times M_F$)")
ax1.scatter([1.0], [-13.4831], color=C_ORANGE, marker="D", s=54, zorder=7, label=r"Constant $T_0 \equiv 6500\,\mathrm{K}$ ($\Delta = +0.038$)")
ax1.scatter([1.0], [-12.6782], color=C_TEAL, marker="s", s=48, zorder=6, label=r"Shannon entropy kernel ($\Delta = +0.843$)")
ax1.scatter([1.0], [-11.5787], color=C_EMERALD, marker="*", s=135, zorder=8, edgecolors="#064e3b", linewidths=0.7,
            label=r"$\mathrm{QuadCap\_RT}$ ($|\delta_{M,\rm cap}|=1$, $\Delta Q_6=-11.58$)")
ax1.scatter([1.0], [-12.1160], color=C_INDIGO, marker="^", s=58, zorder=7,
            label=r"$\mathrm{QuadCap\_RT}$ ($|\delta_{M,\rm cap}|=1.2$, $\Delta Q_6=-12.12$)")
ax1.axvline(1.0, color=C_SLATE, lw=1.0, ls="--", alpha=0.7)
ax1.axhline(-13.5212 + 1.0, color="#94a3b8", lw=0.9, ls=":", label=r"$\Delta Q_6 = +1.0$ above $1.0\times M_F$ baseline")
ax1.set_xscale("log")
ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax1.set_xticks([0.5, 1.0, 2.0])
ax1.set_xticklabels([r"$0.5\times\,M_F$", r"$1.0\times\,M_F$" "\n(baseline)", r"$2.0\times\,M_F$"])
ax1.set_xlim(0.42, 2.40)
ax1.set_ylim(-14.10, -9.85)
ax1.set_xlabel(r"Baryon Filtering-Mass Multiplier $M/M_F$")
ax1.set_ylabel(r"Locked Six-Block $\Delta Q_6$ vs. Flat $\Lambda$CDM")
ax1.grid(True, which="both", alpha=0.22)
ax1.legend(loc="upper center", fontsize=7.3, frameon=True, framealpha=0.94)

# Right panels: Stiff implicit (Radau) far-future evolution: Bare RT vs. QuadCap_RT (cap = 1.0, persisting floor)
from scipy.integrate import solve_ivp
sys.path.append(JEANS_DIR)
from jeans_history import gbar_and_pdf, classy_sigma_table


def run_future_radau_model(ep_m, bg_m, inv_cap=0.0, mono=True, a_max=20.0):
    pars_m = ep_m["physical"]
    sig_sp_m, wm_tot_m = classy_sigma_table(pars_m["wb"], pars_m["wc"], pars_m["logA"], pars_m["ns"], ep_m["H0"] / 100.0, locked_precision=False)
    m2_m = pars_m["m2"]
    lnM_g = np.linspace(math.log(1e5), math.log(1e16), 2000)
    MF_0_m = float(math.exp(np.interp(-bg_m["s"][-1], -np.exp(sig_sp_m(lnM_g)), lnM_g)))
    D_today_m = float(bg_m["D"][-1])
    H0_bg_m = float(bg_m["H"][-1])
    y0 = np.array([
        float(bg_m["W"][-1]),
        float(bg_m["Wp"][-1] - bg_m["hc"][-1] * bg_m["W"][-1]),
        float(bg_m["P_causal"][-1]),
        float(bg_m["Up"][-1] / bg_m["hc"][-1]),
        D_today_m,
        float(bg_m["Dp"][-1]),
    ], dtype=float)
    p_max_seen = [float(bg_m["p_filter"][-1])]

    def rhs(N, vec):
        Xv, Yv, Pv, Ppv, Dv, Dpv = vec
        av = math.exp(N)
        lnM = max(math.log(1e5), min(math.log(1e16), math.log(MF_0_m * (av ** 1.5))))
        sig_a = math.exp(float(sig_sp_m(lnM))) * (Dv / D_today_m)
        ps, _ = gbar_and_pdf(1.0 / max(sig_a, 1e-12))
        if mono:
            if ps > p_max_seen[0]:
                p_max_seen[0] = ps
            ps = p_max_seen[0]
        Fv = Pv * (1.0 - Pv)
        rde = (m2_m / 9.0) * (Fv + 2.0 * Yv)
        H2 = max(1e-30, wm_tot_m / (av ** 3) + rde)
        Hv = math.sqrt(H2)
        dM = (m2_m / 3.0) * Xv / Hv
        phi = -dM * inv_cap
        pde = -(m2_m / 9.0) * (Fv + 2.0 * Hv * (1.0 - phi) * Xv)
        epsH = -1.5 * (wm_tot_m / (av ** 3) + rde + pde) / H2
        dFN = (1.0 - 2.0 * Pv) * Ppv
        Oma = (wm_tot_m / (av ** 3)) / H2
        return np.array([
            Yv / Hv, 3.0 * (1.0 - phi) * Hv * Xv - 3.0 * Yv - 0.5 * dFN,
            Ppv, -(12.0 + epsH) * Ppv - 36.0 * (Pv - ps),
            Dpv, -(2.0 + epsH) * Dpv + 1.5 * Oma * Dv,
        ], dtype=float)

    N_ev = np.linspace(0.0, math.log(a_max), 2000)
    sol = solve_ivp(rhs, (0.0, math.log(a_max)), y0, method="Radau", t_eval=N_ev, rtol=1e-11, atol=1e-13)
    a_out = np.exp(sol.t)
    Xv, Yv, Pv = sol.y[0], sol.y[1], sol.y[2]
    Fv = Pv * (1.0 - Pv)
    rde = (m2_m / 9.0) * (Fv + 2.0 * Yv)
    Hv = np.sqrt(wm_tot_m / (a_out ** 3) + rde)
    dM_out = (m2_m / 3.0) * Xv / Hv
    phi_out = -dM_out * inv_cap
    pde = -(m2_m / 9.0) * (Fv + 2.0 * Hv * (1.0 - phi_out) * Xv)
    w_out = pde / rde
    return a_out, Hv / H0_bg_m, w_out, dM_out


a_rt, H_rt, w_rt, dM_rt = run_future_radau_model(ep_cw, bg_cw, inv_cap=0.0, mono=True, a_max=20.0)
a_qc, H_qc, w_qc, dM_qc = run_future_radau_model(ep_qc, bg_qc, inv_cap=1.0, mono=True, a_max=20.0)

# Top-right: Future H(a)/H0 and w_eff(a) for Bare RT vs. QuadCap_RT (cap=1.0, persisting floor)
ax2.semilogx(a_rt, H_rt, color=C_SLATE, lw=1.9, ls="--", label=r"Bare RT $H(a)/H_0$ (EFT valid $a \lesssim 3$)")
ax2.semilogx(a_qc, H_qc, color=C_EMERALD, lw=2.3, label=r"$\mathrm{QuadCap\_RT}$ $H(a)/H_0$ ($\to 0.806$ dS)")
ax2.axvline(2.98, color=C_CRIMSON, lw=1.1, ls="-.", alpha=0.8)
ax2.axvspan(2.98, 20.0, color="#fee2e2", alpha=0.22, zorder=0)
ax2.set_xlim(1.0, 20.0)
ax2.set_ylim(0.10, 1.08)
ax2.set_ylabel(r"$H(a)/H_0$", color="#0f172a")
plt.setp(ax2.get_xticklabels(), visible=False)
ax2.grid(True, which="both", alpha=0.22)

ax2b = ax2.twinx()
ax2b.semilogx(a_qc, w_qc, color=C_NAVY, lw=1.7, ls=":", label=r"$\mathrm{QuadCap\_RT}$ $w_{\rm eff}(a)$")
ax2b.set_ylim(-1.08, -0.78)
ax2b.set_ylabel(r"$w_{\rm eff}(a)$", color=C_NAVY)
ax2b.tick_params(axis="y", labelcolor=C_NAVY)
ax2.text(1.85, 0.25, "Bare RT anti-damping\n($a > 2.98$); stabilized\nby $\\mathrm{QuadCap\\_RT}$", ha="center", va="center",
         fontsize=7.0, color=C_CRIMSON, bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#fecaca", alpha=0.94))

l1, lb1 = ax2.get_legend_handles_labels()
l2, lb2 = ax2b.get_legend_handles_labels()
ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=6.9, frameon=True, framealpha=0.94)

# Bottom-right: Tensor/shear friction factors — Bare RT crossings vs. QuadCap_RT global positivity!
ax3.semilogx(a_rt, 1.0 + dM_rt, color=C_CRIMSON, lw=1.8, ls="--", label=r"Bare RT: $1+\delta_M$ ($=0$ at $a=2.98$)")
ax3.semilogx(a_rt, 3.0 + 2.0 * dM_rt, color=C_ORANGE, lw=1.7, ls=":", label=r"Bare RT: $3+2\delta_M$ ($=0$ at $a=4.35$)")
ax3.semilogx(a_qc, 1.0 + dM_qc, color=C_EMERALD, lw=2.3, label=r"$\mathrm{QuadCap\_RT}$: $1+\delta_M > 0$ ($\to 0^+$)")
ax3.semilogx(a_qc, 3.0 + 2.0 * dM_qc, color=C_NAVY, lw=2.2, label=r"$\mathrm{QuadCap\_RT}$: $3+2\delta_M > +1.00$")
ax3.axhline(0.0, color="#0f172a", lw=1.0, ls="-")
ax3.axhline(1.0, color=C_NAVY, lw=0.8, ls="--", alpha=0.45)
ax3.axvline(2.98, color=C_CRIMSON, lw=1.0, ls="-.", alpha=0.75)
ax3.axvline(4.35, color=C_ORANGE, lw=0.9, ls=":", alpha=0.75)
ax3.axhspan(-5.5, 0.0, color="#fee2e2", alpha=0.35, zorder=0)
ax3.set_xlim(1.0, 20.0)
ax3.set_ylim(-3.5, 2.8)
ax3.set_xlabel("Future Scale Factor $a = 1/(1+z)$")
ax3.set_ylabel(r"Tensor / Shear Friction")
ax3.grid(True, which="both", alpha=0.22)
ax3.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.94, ncol=1)

for ext_fmt in ("png", "pdf"):
    fig.savefig(f"{OUT_DIR}/fig_k6_5_scale_and_future.{ext_fmt}", bbox_inches="tight")
plt.close(fig)

# ===========================================================================
# FIGURE 6 (v2.2): Inverse Source Reconstruction p_{F,req}(z) & Baryon-Specific z_re - Xi(1)
# ===========================================================================
inv_v22 = json.load(open(f"{CAUSAL_DIR}/V22_INVERSE_AND_TIMING.json"))
cl15 = json.load(open(f"{CAUSAL_DIR}/V22_CLAUDE_V15_ADDITIONS.json"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.45), constrained_layout=True)

# Left panel: Expansion-reconstructed p_{F,req}(z) (1sigma & 2sigma bands) vs independent baryonic p_F(z)
inv_d = inv_v22["expansion_data_inversion"]
z_inv = np.array(inv_d["z_eval"])
q50 = np.array(inv_d["pF_req_q50"])
q16 = np.array(inv_d["pF_req_q16"]); q84 = np.array(inv_d["pF_req_q84"])
q025 = np.array(inv_d["pF_req_q025"]); q975 = np.array(inv_d["pF_req_q975"])
pF_bar = np.array(inv_v22["baryon_walther_comparison"]["pF_baryon"])

ax1.fill_between(z_inv, q025, q975, color=C_INDIGO, alpha=0.14, label=r"Expansion-reconstructed $p_{F,\rm req}(z)$ ($2\sigma$)")
ax1.fill_between(z_inv, q16, q84, color=C_INDIGO, alpha=0.30, label=r"Expansion-reconstructed $p_{F,\rm req}(z)$ ($1\sigma$)")
ax1.plot(z_inv, q50, color=C_INDIGO, lw=2.0, ls="--", label=r"Inverse median ($w_0 w_a$CDM, no baryon input)")
ax1.plot(z_inv, pF_bar, color=C_NAVY, lw=2.5, label=r"Independent baryonic $p_F(z)$ (Walther baseline)")
ax1.axhline(0.9203, color=C_SLATE, lw=1.1, ls=":", label=r"Lee–Shandarin ceiling $P(\lambda_1>0)=0.920$")
ax1.axhline(0.5, color="#cbd5e1", lw=0.9, ls="--")
ax1.set_xlim(0.0, 4.0)
ax1.set_ylim(0.0, 1.02)
ax1.set_xlabel("Redshift $z$")
ax1.set_ylabel(r"Ordering Source Fraction $p_F(z)$")
ax1.grid(alpha=0.25)
ax1.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.94)

# Right panel: Baryon-specific Xi(1) vs reionization redshift z_re (with & without Tseliakhovich-Hirata v_bc)
zr_rows = cl15["baryon_zre_scan"]
zre_x = np.array([r["z_re"] for r in zr_rows])
xi_cold = np.array([r["cold_adiabatic"]["Xi1"] for r in zr_rows])
xi_vbc = np.array([r["cold_with_vbc"]["Xi1"] for r in zr_rows])
dc_cold = np.array([r["cold_adiabatic"]["dchi2"] for r in zr_rows])
dc_vbc = np.array([r["cold_with_vbc"]["dchi2"] for r in zr_rows])

ax2.axvspan(7.0, 8.4, color="#fef3c7", alpha=0.7, zorder=0, label=r"Planck $\tau$ band ($z_{\rm re} = 7.7 \pm 0.7$)")
ax2.plot(zre_x, xi_cold, "o-", color=C_CRIMSON, lw=2.3, ms=5.8, label=r"Cold neutral gas ($\mu=1.22$, adiabatic)")
ax2.plot(zre_x, xi_vbc, "s--", color=C_NAVY, lw=2.3, ms=5.5, label=r"Cold gas + streaming $v_{bc}(z)$ (TH10)")
ax2.axhline(0.8729, color=C_TEAL, lw=1.4, ls=":", label=r"Post-reionization floor ($\Xi(1) = 0.8729$)")
ax2.set_xlim(5.2, 31.5)
ax2.set_ylim(0.868, 0.906)
ax2.set_xlabel(r"Reionization Redshift $z_{\rm re}(\tau)$")
ax2.set_ylabel(r"Gravitational-Wave Distance Ratio $\Xi(z = 1)$", color=C_NAVY)
ax2.tick_params(axis="y", labelcolor=C_NAVY)
ax2.grid(alpha=0.25)

ax2b = ax2.twinx()
ax2b.plot(zre_x, dc_cold, "^:", color=C_ORANGE, lw=1.4, ms=4.5, alpha=0.85, label=r"$\Delta\chi^2_3$ (cold)")
ax2b.plot(zre_x, dc_vbc, "d:", color=C_INDIGO, lw=1.4, ms=4.5, alpha=0.85, label=r"$\Delta\chi^2_3$ (cold + $v_{bc}$)")
ax2b.set_ylim(-11.4, -6.8)
ax2b.set_ylabel(r"Three-Block $\Delta\chi^2_3$ vs. Flat $\Lambda$CDM", color=C_ORANGE)
ax2b.tick_params(axis="y", labelcolor=C_ORANGE)

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2b.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0, frameon=True, framealpha=0.94)

for ext_fmt in ("png", "pdf"):
    fig.savefig(f"{OUT_DIR}/fig_k6_6_inverse_and_zre.{ext_fmt}", bbox_inches="tight")
plt.close(fig)

print("Generated all 6 clean PRD-labeled causal k=6 publication figures (PNG + PDF) in", OUT_DIR)
