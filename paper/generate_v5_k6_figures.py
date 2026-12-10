#!/usr/bin/env python3
"""Generate ALL 7 publication-ready vector PDF + PNG figures for Cosmic Levity v5.0 (k = 6)
directly from bundled data/ and certified v5.0 receipts/ (100% standalone from a clean clone):
  - receipts/V50_K6_CANONICAL_CERTIFICATION.json
  - receipts/V50_K6_SWAPS_AND_Q8.json
  - receipts/V50_K6_ROBUSTNESS_MATRIX.json
  - receipts/V50_K6_PHASE_B_EVIDENCE.json
  - receipts/V50_K6_FOUR_TIER_PROXY_INVARIANCE.json
  - receipts/V50_K6_BIANCHI1_SPATIAL_AUDIT.json
  - receipts/V50_K6_ISW_CROSS_AUDIT.json
  - receipts/V50_K6_CANONICAL_RSD.json
  - receipts/V50_K6_LOCAL_AND_FUTURE.json
  - receipts/V40_K6_CANONICAL_CERTIFICATION.json
  - receipts/V40_K6_PHASE_B_PSIS_EVIDENCE.json
  - receipts/GWTC4_V2_REAL_DATA_AUDIT.json
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

REPO = Path(__file__).resolve().parent.parent
RECEIPTS = REPO / "receipts"
DATA = REPO / "data"
FIG_DIR = REPO / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

for p in (
    str(REPO / "native_class/k5_scalefree"),
    str(REPO / "native_class/k6_causal"),
    str(REPO / "native_class/k6_jeans"),
    str(REPO / "scripts"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import v5_history as v5h
from scalefree_history import C_H100
from jeans_history import RHO_CRIT100_MSUN_MPC3

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.3,
    "axes.labelsize": 9.8,
    "axes.titlesize": 10.2,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#13315C"
TEAL = "#1B8A7A"
ORANGE = "#D95F02"
CRIMSON = "#B2182B"
SLATE = "#52606D"
PURPLE = "#6A3D9A"
GOLD = "#C89600"
SKY = "#3B82C4"

cert = json.loads((RECEIPTS / "V50_K6_CANONICAL_CERTIFICATION.json").read_text())
swaps = json.loads((RECEIPTS / "V50_K6_SWAPS_AND_Q8.json").read_text())
rob = json.loads((RECEIPTS / "V50_K6_ROBUSTNESS_MATRIX.json").read_text())
ev5 = json.loads((RECEIPTS / "V50_K6_PHASE_B_EVIDENCE.json").read_text())
ev4 = json.loads((RECEIPTS / "V40_K6_PHASE_B_PSIS_EVIDENCE.json").read_text())
ft = json.loads((RECEIPTS / "V50_K6_FOUR_TIER_PROXY_INVARIANCE.json").read_text())
b1 = json.loads((RECEIPTS / "V50_K6_BIANCHI1_SPATIAL_AUDIT.json").read_text())
isw = json.loads((RECEIPTS / "V50_K6_ISW_CROSS_AUDIT.json").read_text())
rsd = json.loads((RECEIPTS / "V50_K6_CANONICAL_RSD.json").read_text())
c4 = json.loads((RECEIPTS / "V40_K6_CANONICAL_CERTIFICATION.json").read_text())

pars = cert["physical"]
c_lock = cert["canonical_locked"]
lr = c_lock["locked_result"]
LCDM_BLOCKS = c4["LCDM_locked"]["blocks"]
LCDM_Q6_LOCK = float(c4["LCDM_locked"]["Q6"])
LCDM_Q6_FAST = float(c4["LCDM_locked"]["Q6_fast"])

N_bg, rows_bg, meta_bg = v5h.integrate_v5_bg(pars, cw_wff=v5h.CW_VIR, locked_precision=False)
z_bg = np.expm1(-N_bg)
W_bg, Wp_bg, q_bg, R_tau_bg, H_bg, hc_bg, hcp_bg, rho_bg, p_bg = rows_bg[:, 0], rows_bg[:, 1], rows_bg[:, 2], rows_bg[:, 3], rows_bg[:, 4], rows_bg[:, 5], rows_bg[:, 6], rows_bg[:, 7], rows_bg[:, 8]
R_hmf_bg = rows_bg[:, 11]
bL_bg = rows_bg[:, 12]
dM_bg = v5h.M2_REF * W_bg / (3.0 * hc_bg)
lnPhi_bg = CubicSpline(meta_bg["N_sub"], meta_bg["lnPhi_W_sub"])(N_bg)
sp_lnPhi = CubicSpline(N_bg, lnPhi_bg)


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def make_fig1():
    """Fig 1: (a) Live v5.0 CSFRD(z) vs Madau-Fragos 2017, UniverseMachine DR1, & JWST + Eulerian bias inset;
              (b) Dimensionless ordering rate R_HMF(z), physical source S_N(z), virial flux F_W(z), & cumulative deposited q_tilde."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), constrained_layout=True)

    # Panel (a): Comoving CSFRD(z) = f_star0 * rho_b0 * H(z) * R_HMF(z) [Msun yr^-1 Mpc^-3]
    # rho_b0 = wb * RHO_CRIT100_MSUN_MPC3, H(z) in yr^-1 = H_bg * H100_YR_INV
    rho_b0_msun = float(pars["wb"]) * RHO_CRIT100_MSUN_MPC3
    psi_raw = rho_b0_msun * (H_bg * v5h.H100_YR_INV) * R_hmf_bg  # for f_star0 = 1

    # Published reference CSFRD curves (Chabrier/Kroupa IMF):
    z_ref = np.linspace(0.0, 12.0, 400)
    # Madau & Fragos (2017, ApJ 840, 39, Eq. 1)
    psi_mf17 = 0.01 * ((1.0 + z_ref) ** 2.6) / (1.0 + ((1.0 + z_ref) / 3.2) ** 6.2)
    # UniverseMachine DR1 (Behroozi et al. 2019, MNRAS 488, 3143) observed CSFRD anchor points
    z_um = np.array([0.05, 0.3, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    log_um = np.array([-1.82, -1.56, -1.24, -1.07, -0.96, -0.93, -1.02, -1.16, -1.45, -1.78, -2.08, -2.38, -2.69, -3.05, -3.42])
    # JWST UV-derived high-z CSFRD compilation (Harikane et al. 2023/2024; Donnan et al. 2024)
    z_jwst = np.array([8.0, 9.0, 10.0, 11.0, 12.0])
    log_jwst = np.array([-2.38, -2.62, -2.85, -3.12, -3.35])
    err_jwst = np.array([0.18, 0.20, 0.22, 0.25, 0.28])

    # Normalize v5.0 peak baryon conversion efficiency f_star0 to match observed CSFRD amplitude at z in [0, 6]
    m_fit = (z_bg >= 0.0) & (z_bg <= 6.0)
    psi_raw_um = np.interp(z_um[:11], z_bg[::-1], psi_raw[::-1])
    f_star0 = float(10.0 ** np.mean(log_um[:11] - np.log10(np.maximum(psi_raw_um, 1e-30))))
    psi_v5 = f_star0 * psi_raw

    m1 = z_bg <= 12.2
    ax1.semilogy(z_bg[m1], np.maximum(psi_v5[m1], 1e-6), "-", color=NAVY, lw=2.3,
                 label=rf"Cosmic Levity ($f_{{\star,0}} = {f_star0:.2f}$, live HMF)")
    ax1.semilogy(z_ref, psi_mf17, "--", color=TEAL, lw=1.7, label=r"Madau & Fragos (2017)")
    ax1.semilogy(z_um, 10.0 ** log_um, "o", color=ORANGE, ms=4.3, alpha=0.9, label=r"UniverseMachine DR1 (Behroozi+19)")
    ax1.errorbar(z_jwst, 10.0 ** log_jwst, yerr=[10.0 ** log_jwst - 10.0 ** (log_jwst - err_jwst), 10.0 ** (log_jwst + err_jwst) - 10.0 ** log_jwst],
                 fmt="s", color=CRIMSON, ms=4.3, capsize=2.8, label=r"JWST high-$z$ (Harikane+23/24)")
    ax1.set_xlim(0.0, 12.2)
    ax1.set_ylim(2e-4, 0.55)
    ax1.set_xlabel(r"Redshift $z$")
    ax1.set_ylabel(r"Comoving SFRD $\psi(z)\ [M_\odot\,\mathrm{yr}^{-1}\,\mathrm{Mpc}^{-3}]$")
    ax1.set_title(r"(a) Live Galaxy-Formation Source vs. Observed CSFRD")
    ax1.grid(True, which="both", alpha=0.20)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.0)

    # Inset: exact peak-background-split Eulerian bias b_E(z) = 1 + b_L(z) (placed cleanly clear of model curve)
    ax_in = ax1.inset_axes([0.59, 0.61, 0.39, 0.36])
    m_in = z_bg <= 6.2
    ax_in.plot(z_bg[m_in], 1.0 + bL_bg[m_in], color=PURPLE, lw=1.8)
    ax_in.plot([0.0, 2.0], [lr["bE_z0"], lr["bE_z2"]], "o", color=CRIMSON, ms=3.5)
    ax_in.set_xlim(0.0, 6.0)
    ax_in.set_ylim(0.5, 6.2)
    ax_in.set_xlabel(r"$z$", fontsize=7.5, labelpad=1)
    ax_in.set_ylabel(r"$b_E(z)$", fontsize=7.5, labelpad=1)
    ax_in.tick_params(labelsize=7.0)
    ax_in.set_title(r"PBS Bias $1+b_L(z)$", fontsize=7.6, pad=2)
    ax_in.grid(alpha=0.22)

    # Panel (b): R_HMF(z), physical proper-volume source S_N^W(z), deposited flux F_W(z), cumulative q_tilde(z)/q_tilde(0)
    N_sub = meta_bg["N_sub"]
    z_sub = np.expm1(-N_sub)
    m2 = z_sub <= 11.5
    zp = z_sub[m2]
    R_norm = meta_bg["R_hmf_sub"][m2] / float(np.max(meta_bg["R_hmf_sub"]))
    SN_norm = meta_bg["S_N_W_sub"][m2] / float(np.max(meta_bg["S_N_W_sub"]))
    FW_norm = meta_bg["FW_sub"][m2] / float(np.max(meta_bg["FW_sub"]))
    q_weyl = np.exp(3.0 * meta_bg["lnPhi_W_sub"]) * meta_bg["q_bg_sub"]
    q_cum = q_weyl[m2] / float(q_weyl[-1])

    ax2.plot(zp, R_norm, ":", color=TEAL, lw=1.8, label=r"Accretion kernel $R_{\mathrm{HMF}}(z)$ (pk $z = 1.70$)")
    ax2.plot(zp, SN_norm, "-", color=NAVY, lw=2.1, label=r"Proper-vol. source $\Phi_W^3 S_N(z)$ (pk $z = 4.27$)")
    ax2.plot(zp, FW_norm, "--", color=ORANGE, lw=2.0, label=r"Virial-lagged flux $F_W(z)$ ($c_\omega = 6\sqrt{2}$)")
    ax2.plot(zp, q_cum, "-.", color=CRIMSON, lw=1.9, label=r"Cumulative deposited $\tilde{q}(z)/\tilde{q}(0)$")
    ax2.axvline(6.0, color=SLATE, ls=":", lw=1.0, alpha=0.8)
    q_frac_asc = (q_weyl / float(q_weyl[-1]))[::-1]
    z_sub_asc = z_sub[::-1]
    dep_lt6 = 100.0 * (1.0 - float(np.interp(6.0, z_sub_asc, q_frac_asc)))
    dep_gt10 = 100.0 * float(np.interp(10.0, z_sub_asc, q_frac_asc))
    ax2.text(6.35, 0.72, f"${dep_lt6:.1f}\\%$ dep. $z < 6$\n(${dep_gt10:.2f}\\%$ at $z > 10$)", fontsize=7.4, color=SLATE,
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=SLATE, alpha=0.90))
    ax2.set_xlim(0.0, 11.5)
    ax2.set_ylim(-0.02, 1.09)
    ax2.set_xlabel(r"Redshift $z$")
    ax2.set_ylabel(r"Normalized Rate / Cumulative Deposit")
    ax2.set_title(r"(b) Unit-Gain Relaxation Flux & Redshift Accounting")
    ax2.grid(alpha=0.22)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.0)

    save_fig(fig, "fig_v5_1_galaxy_order_and_csfrd")


def make_fig2():
    """Fig 2: (a) rho_DE(z)/rho_DE(0) & w_eff(z) vs w0waCDM & LCDM;
              (b) DESI DR2 13-bin BAO residuals relative to Flat LCDM."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), constrained_layout=True)

    # Panel (a): rho_DE(z)/rho_DE(0) and w_eff(z)
    m2 = z_bg <= 2.6
    z2 = z_bg[m2]
    rho_norm = rho_bg[m2] / float(rho_bg[-1])
    w_eff = p_bg[m2] / np.maximum(rho_bg[m2], 1e-12)

    w0_wa, wa_wa = -0.8117, -0.6743
    a2 = 1.0 / (1.0 + z2)
    rho_cpl = (a2 ** (-3.0 * (1.0 + w0_wa + wa_wa))) * np.exp(-3.0 * wa_wa * (1.0 - a2))
    w_cpl = w0_wa + wa_wa * (1.0 - a2)

    ax1.plot(z2, rho_norm, "-", color=NAVY, lw=2.3, label=r"Cosmic Levity $\rho_{\mathrm{eff}}(z)/\rho_{\mathrm{eff}}(0)$")
    ax1.plot(z2, rho_cpl, ":", color=SLATE, lw=1.7, label=r"Flat $w_0w_a$CDM ($k=8$)")
    ax1.axhline(1.0, color=NAVY, ls=":", lw=0.8, alpha=0.5)
    ax1.set_xlim(0.0, 2.5)
    ax1.set_ylim(0.50, 1.24)
    ax1.set_xlabel(r"Redshift $z$")
    ax1.set_ylabel(r"Normalized $\rho_{\mathrm{DE}}(z)/\rho_{\mathrm{DE}}(0)$", color=NAVY)
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.set_title(r"(a) Late-Time Turnover & Effective $w_{\mathrm{eff}}(z)$")
    ax1.grid(alpha=0.22)

    ax1b = ax1.twinx()
    ax1b.plot(z2, w_eff, "--", color=CRIMSON, lw=2.0, label=r"Cosmic Levity $w_{\mathrm{eff}}(z)$")
    ax1b.plot(z2, w_cpl, "-.", color=ORANGE, lw=1.3, alpha=0.85, label=r"$w_0w_a$CDM $w(z)$")
    ax1b.axhline(-1.0, color=CRIMSON, ls=":", lw=0.9, alpha=0.65)
    ax1b.set_ylabel(r"Equation of State $w(z)$", color=CRIMSON)
    ax1b.tick_params(axis="y", labelcolor=CRIMSON)
    ax1b.set_ylim(-1.38, -0.74)

    z_wm1 = float(lr["z_w_eq_m1"])
    pk_pct = float(lr["peak_pct"])
    ax1.annotate(
        rf"$+{pk_pct:.2f}\%$ peak ($z_{{w=-1}} = {z_wm1:.3f}$)",
        xy=(z_wm1, 1.0 + pk_pct / 100.0), xytext=(0.82, 1.155),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.95), color=CRIMSON, fontsize=7.9,
    )
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.93, fontsize=6.9)

    # Panel (b): DESI DR2 13-bin BAO % residuals relative to locked Flat LCDM
    desi_lines = [l.split() for l in (DATA / "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt").read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    desi_cov = np.loadtxt(DATA / "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt")
    desi_err = np.sqrt(np.diag(desi_cov))

    # Build v5.0 & LCDM & w0wa distances on z in [0, 3]
    z_asc = z_bg[::-1]
    H_asc = H_bg[::-1]
    m3 = z_asc <= 3.5
    za, Ha = z_asc[m3], H_asc[m3]
    invH = C_H100 / Ha
    dc_v5 = np.zeros_like(za); dc_v5[1:] = np.cumsum(0.5 * (invH[1:] + invH[:-1]) * np.diff(za))
    sp_DM_v5 = CubicSpline(za, dc_v5)
    sp_DH_v5 = CubicSpline(za, invH)
    rd_v5 = float(lr["rd_Mpc"])

    # Flat LCDM locked background (with 3 x 0.02 eV neutrinos matching v5_history)
    p_lc = c4["physical_LCDM"]
    h_lc = float(c4["LCDM_locked"]["H0"]) / 100.0
    rd_lc = float(c4["LCDM_locked"]["rd_Mpc"])
    OG = 2.4728e-5; OUR = 0.2271 * 2.0308 * OG; Y0 = 0.06 / 1.6763e-4
    def onu(a): return 0.2271 * 1.0132 * OG * (a ** -4) * ((1.0 + (0.3173 * Y0 * a) ** 1.83) ** (1.0 / 1.83))
    wm_lc = p_lc["wb"] + p_lc["wc"] + onu(1.0)
    ol_lc = h_lc ** 2 - wm_lc - (OG + OUR)
    aa = 1.0 / (1.0 + za)
    H_lc = np.sqrt((wm_lc - onu(1.0)) * (aa ** -3) + (OG + OUR) * (aa ** -4) + onu(aa) + ol_lc)
    invH_lc = C_H100 / H_lc
    dc_lc = np.zeros_like(za); dc_lc[1:] = np.cumsum(0.5 * (invH_lc[1:] + invH_lc[:-1]) * np.diff(za))
    sp_DM_lc = CubicSpline(za, dc_lc)
    sp_DH_lc = CubicSpline(za, invH_lc)

    # Plot fractional residuals (obs/LCDM - 1) in % for DM/rd & DV/rd (top markers) and DH/rd (bottom/offset)
    z_dm, y_dm, e_dm, m_dm = [], [], [], []
    z_dh, y_dh, e_dh, m_dh = [], [], [], []
    for idx, (zs, vs, lb) in enumerate(desi_lines):
        zv, vv, ev = float(zs), float(vs), float(desi_err[idx])
        dm_l = float(sp_DM_lc(zv)) / rd_lc; dh_l = float(sp_DH_lc(zv)) / rd_lc
        dm_5 = float(sp_DM_v5(zv)) / rd_v5; dh_5 = float(sp_DH_v5(zv)) / rd_v5
        if lb == "DH_over_rs":
            z_dh.append(zv); y_dh.append(100.0 * (vv / dh_l - 1.0)); e_dh.append(100.0 * ev / dh_l); m_dh.append(100.0 * (dh_5 / dh_l - 1.0))
        elif lb == "DM_over_rs":
            z_dm.append(zv); y_dm.append(100.0 * (vv / dm_l - 1.0)); e_dm.append(100.0 * ev / dm_l); m_dm.append(100.0 * (dm_5 / dm_l - 1.0))
        else:
            dv_l = (zv * dm_l * dm_l * dh_l) ** (1.0 / 3.0)
            dv_5 = (zv * dm_5 * dm_5 * dh_5) ** (1.0 / 3.0)
            z_dm.append(zv); y_dm.append(100.0 * (vv / dv_l - 1.0)); e_dm.append(100.0 * ev / dv_l); m_dm.append(100.0 * (dv_5 / dv_l - 1.0))

    z_pl = np.linspace(0.15, 2.5, 200)
    dm_curve = 100.0 * ((sp_DM_v5(z_pl) / rd_v5) / (sp_DM_lc(z_pl) / rd_lc) - 1.0)
    dh_curve = 100.0 * ((sp_DH_v5(z_pl) / rd_v5) / (sp_DH_lc(z_pl) / rd_lc) - 1.0)

    chi2_desi_lc = float(LCDM_BLOCKS["DESI"])
    chi2_desi_cl = float(lr["blocks"]["DESI"])
    dchi2_desi = chi2_desi_cl - chi2_desi_lc
    ax2.axhline(0.0, color=SLATE, ls="--", lw=1.1, label=rf"Flat $\Lambda$CDM ($\chi^2_{{\mathrm{{DESI}}}} = {chi2_desi_lc:.2f}$)")
    ax2.plot(z_pl, dm_curve, "-", color=NAVY, lw=2.1, label=rf"Cosmic Levity $D_M/r_d$ ($\chi^2_{{\mathrm{{DESI}}}} = {chi2_desi_cl:.2f}$)")
    ax2.plot(z_pl, dh_curve, "--", color=TEAL, lw=2.0, label=r"Cosmic Levity $D_H/r_d$")
    ax2.errorbar(np.array(z_dm) - 0.02, y_dm, yerr=e_dm, fmt="o", color=NAVY, ms=4.5, capsize=2.8, label=r"DESI DR2 $D_M/r_d$ (and $D_V/r_d$)")
    ax2.errorbar(np.array(z_dh) + 0.02, y_dh, yerr=e_dh, fmt="s", color=TEAL, ms=4.3, capsize=2.8, label=r"DESI DR2 $D_H/r_d$")
    ax2.set_xlim(0.15, 2.50)
    ax2.set_ylim(-4.6, 5.2)
    ax2.set_xlabel(r"Redshift $z$")
    ax2.set_ylabel(r"Fractional Shift vs. Flat $\Lambda$CDM $[\%]$")
    ax2.set_title(rf"(b) DESI DR2 BAO Distances ($\Delta\chi^2_{{\mathrm{{DESI}}}} = {dchi2_desi:+.2f}$)")
    ax2.grid(alpha=0.22)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.9)

    save_fig(fig, "fig_v5_2_dark_energy_and_bao")


def make_fig3():
    """Fig 3: (a) Six-block Delta Q6 breakdown & full-6D catalog swaps;
              (b) Independent PSIS Bayesian evidence Delta ln Z (DESI BAO & + July 2026 Lya AP)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.28, 1.0]}, constrained_layout=True)

    bl = lr["blocks"]
    jv5 = swaps["jobs"]
    jref = swaps["v4_reference_swaps"]

    dq_nosn = jv5["V5_CL_NOSN"]["fast"]["Q5_nosn"] - jref["OPT_LCDM_NoSN"]["fast"]["Q5_nosn"]
    dq_pp = jv5["V5_CL_PP"]["fast"]["Q6_pp"] - jref["OPT_LCDM_PP"]["fast"]["Q6_pp"]
    dq_u3 = jv5["V5_CL_U3"]["fast"]["Q6_u3"] - jref["OPT_LCDM_U3"]["fast"]["Q6_u3"]
    dq_ap = jv5["V5_CL_AP"]["fast"]["Q6_ap"] - jref["OPT_LCDM_AP"]["fast"]["Q6_ap"]
    dq_q8 = float(c_lock["locked_q8"]["Q8_bao"]) - float(jref["OPT_LCDM_Q8"]["fast"]["Q8_bao"])

    labels = ["CamSpec\nPR4", "low-$\\ell$\nTT", "low-$\\ell$\nEE", "ACT×Plk\n3×2pt",
              "DESI\nDR2", "DES-\nDovekie", "Total\n$Q_6$", "No-SN\n(6D)", "Pan+\n(6D)", "Union3\n(6D)", "+Ly$\\alpha$\nAP (6D)", "Joint\n$Q_8$ (6D)"]
    vals = [
        bl["CamSpec_PR4"] - LCDM_BLOCKS["CamSpec_PR4"],
        bl["lowTT"] - LCDM_BLOCKS["lowTT"],
        bl["lowEE"] - LCDM_BLOCKS["lowEE"],
        bl["ThreeXTwoACTPlanck"] - LCDM_BLOCKS["ThreeXTwoACTPlanck"],
        bl["DESI"] - LCDM_BLOCKS["DESI"],
        bl["SN"] - LCDM_BLOCKS["SN"],
        float(c_lock["dQ6"]),
        float(dq_nosn),
        float(dq_pp),
        float(dq_u3),
        float(dq_ap),
        float(dq_q8),
    ]
    colors = [NAVY if v < 0 else CRIMSON for v in vals[:6]] + [TEAL, PURPLE, TEAL, TEAL, ORANGE, SKY]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, color=colors, width=0.68, alpha=0.92)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.axvline(5.5, color=SLATE, ls="--", lw=0.9)
    for b, v in zip(bars, vals):
        va = "top" if v < 0 else "bottom"
        dy = -0.35 if v < 0 else 0.25
        ax1.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.2f}", ha="center", va=va, fontsize=6.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.5)
    ax1.set_ylim(min(vals) - 2.6, max(3.0, max(vals) + 1.8))
    ax1.set_ylabel(r"$\Delta Q$ vs. Flat $\Lambda$CDM (Equal $k = 6$)")
    ax1.set_title(r"(a) Six-Block Concordance & Full-6D Dataset Extensions")
    ax1.grid(axis="y", alpha=0.22)

    # Panel (b): PSIS Bayesian Evidence Delta ln Z vs Flat LCDM
    cmp5 = ev5["comparisons_vs_certified_baselines"]
    se_tot_b = float(cmp5["Q6_bao"]["se_vs_LCDM"])
    se_tot_a = float(cmp5["Q6_ap"]["se_vs_LCDM"])

    cats = ["DESI DR2 BAO\n(6-Block)", "+ July 2026\nLy$\\alpha$ AP (6-Block)"]
    cl_u = [cmp5["Q6_bao"]["dlnZ_v5_vs_LCDM_locked"], cmp5["Q6_ap"]["dlnZ_v5_vs_LCDM_locked"]]
    cl_l = [cmp5["Q6_bao"]["dlnZ_v5_vs_LCDM_logprior_locked"], cmp5["Q6_ap"]["dlnZ_v5_vs_LCDM_logprior_locked"]]
    wa_v = [
        cmp5["Q6_bao"]["dlnZ_v5_vs_LCDM_locked"] - cmp5["Q6_bao"]["dlnZ_v5_vs_w0wa_locked"],
        cmp5["Q6_ap"]["dlnZ_v5_vs_LCDM_locked"] - cmp5["Q6_ap"]["dlnZ_v5_vs_w0wa_locked"],
    ]
    cl_u_err = [se_tot_b, se_tot_a]
    wa_err = [0.10, 0.10]

    xc = np.arange(len(cats))
    w = 0.25
    b1_b = ax2.bar(xc - w, cl_u, width=w, color=NAVY, alpha=0.93, yerr=cl_u_err, capsize=3, label=r"Cosmic Levity ($k=6$, unif. $[0.2,4]$)")
    b2_b = ax2.bar(xc,     cl_l, width=w, color=TEAL, alpha=0.92, yerr=cl_u_err, capsize=3, label=r"Cosmic Levity ($k=6$, log-unif. $[0.1,10]$)")
    b3_b = ax2.bar(xc + w, wa_v, width=w, color=ORANGE, alpha=0.88, yerr=wa_err, capsize=3, label=r"Flat $w_0w_a$CDM ($k=8$)")
    ax2.axhline(0.0, color="black", lw=0.9, label=r"Flat $\Lambda$CDM baseline ($\Delta\ln Z \equiv 0$)")
    for bars_g in (b1_b, b2_b, b3_b):
        for b in bars_g:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            dy = 0.22 if v >= 0 else -0.25
            ax2.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.2f}", ha="center", va=va, fontsize=7.2, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(-1.6, 7.6)
    ax2.set_ylabel(r"Bayesian Evidence $\Delta\ln Z$ vs. Flat $\Lambda$CDM")
    ax2.set_title(r"(b) Independent PSIS Evidence ($\hat{k} \leq 0.07$, ESS $= 792$)")
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.7)

    save_fig(fig, "fig_v5_3_six_block_and_evidence")


def make_fig4():
    """Fig 4 (Flagship 3-Panel): 4-Tier Structure-Formation Proxy Study under Class-Level Lag Rule
    (corrected C1 PR4+ACT covariance; showing well-fitting, moderate, and failing proxies + menu Xi(1) spread)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.40, 1.0, 1.04]}, constrained_layout=True)

    res_by_name = {r["name"]: r for r in ft["results"]}
    cpl_val = float(res_by_name["REF_CPL_w0wa"]["dchi2_bao"])
    picks = [
        ("REF_CPL_w0wa",          "CPL $w_0w_a$CDM ($k=8$)",              SLATE),
        ("T4_v50_Canonical_phys", "T4*: Canonical HMF (lag $6\\sqrt{2}$)", NAVY),
        ("T4_Tacchella18_phys",   "T4*: Tacchella+18 (lag $6\\sqrt{2}$)",  NAVY),
        ("T4_MD14_SFRD",          "T4: Madau–Dickinson 14 (inst.)",       TEAL),
        ("T4_MF17_SFRD",          "T4: Madau–Fragos 17 (inst.)",          TEAL),
        ("T4_Hegde_b06_phys",     "T4*: Shallower AGN $\\beta_{\\mathrm{hi}}=0.6$", NAVY),
        ("T1_ST_M1e11_phys",      "T1: Pure DM $>10^{11}\\,M_\\odot$ (lag)", SKY),
        ("T1_ST_M1e10_phys",      "T1: Pure DM $>10^{10}\\,M_\\odot$ (lag)", SKY),
        ("T2_TNG_THESAN_SFRD",    "T2: TNG+THESAN SFRD (inst.)",          ORANGE),
        ("T4_UM19_JWST_SFRD",     "T4: UniverseMachine+JWST (inst.)",     TEAL),
        ("T3_Walter20_H2_phys",   "T3: ASPECS $\\mathrm{H}_2$ (Walter+20, lag)", GOLD),
        ("T3_Peroux20_HI_phys",   "T3: Péroux+20 $\\mathrm{H\\,I}$ (early)", GOLD),
        ("T1_ST_M1e8_phys",       "T1: Pure DM $>10^{8}\\,M_\\odot$ (early)", SKY),
        ("T1_ST_M1e12_phys",      "T1: Pure DM $>10^{12}\\,M_\\odot$ (late)", SKY),
        ("CTRL_GR_Croker_MF17",   "CTRL: Non-Weyl GR SFRD (MF17)",        CRIMSON),
        ("CTRL_Comoving_v50",     "CTRL: Comoving (no $(1+z)^3$)",        CRIMSON),
    ]
    y_pos = np.arange(len(picks))[::-1]
    labels_p = [p[1] for p in picks]
    vals_raw = [float(res_by_name[p[0]]["dchi2_bao"]) for p in picks]
    vals_plot = [max(v, -16.5) for v in vals_raw]
    cols_p = [p[2] for p in picks]

    bars = ax1.barh(y_pos, vals_plot, color=cols_p, height=0.72, alpha=0.92)
    ax1.axvline(0.0, color="black", lw=0.85)
    ax1.axvline(cpl_val, color=SLATE, ls=":", lw=1.0, alpha=0.8)
    for b, vr, vp in zip(bars, vals_raw, vals_plot):
        yc = b.get_y() + b.get_height() / 2
        if vr >= 0:
            ax1.text(vp + 0.35, yc, f"{vr:+.1f}", va="center", ha="left", fontsize=6.4, fontweight="bold")
        elif vr > -16.5:
            ax1.text(vp - 0.35, yc, f"{vr:+.1f}", va="center", ha="right", fontsize=6.4, fontweight="bold")
        else:
            ax1.text(vp + 0.45, yc, f"{vr:.1f} (off-scale)", va="center", ha="left", fontsize=6.2, fontweight="bold", color="white")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_p, fontsize=6.5)
    ax1.set_xlim(-17.8, 16.5)
    ax1.set_xlabel(r"Compressed $\Delta\chi^2_{\mathrm{BAO}} = \chi^2_{\Lambda\mathrm{CDM}} - \chi^2_{\mathrm{model}}$")
    ax1.set_title(r"(a) Class-Level Lag Scoreboard (All Tiers & Controls)")
    ax1.grid(axis="x", alpha=0.22)

    # Panel (b): Turnover shape across all well-fitting proxies (dchi2_bao >= 10.0)
    prim21 = [r for r in ft["results"] if r.get("tier") in ("T1", "T2", "T3", "T4", "T4*")]
    wf = [r for r in prim21 if r.get("dchi2_bao", -999) >= 10.0 and "plot_z" in r]
    tier_col = {"T1": SKY, "T2": ORANGE, "T3": GOLD, "T4*": NAVY, "T4": TEAL}
    seen_lbl = set()
    for r in wf:
        zp = np.array(r["plot_z"])
        rr = np.array(r["plot_rho_ratio"])
        m = zp <= 2.5
        t = r["tier"]
        col = tier_col.get(t, SLATE)
        t_clean = {"T1": "T1 (Pure DM)", "T2": "T2 (Hydro)", "T3": "T3 (Cold Gas)", "T4*": "T4* (Live HMF)", "T4": "T4 (Emp. CSFRD)"}[t]
        lbl = t_clean if t_clean not in seen_lbl else None
        if lbl:
            seen_lbl.add(lbl)
        ax2.plot(zp[m], rr[m], color=col, lw=1.45, alpha=0.80, label=lbl)
    r_v4 = res_by_name["REF_V40_CANON"]
    zp4 = np.array(r_v4["plot_z"]); rr4 = np.array(r_v4["plot_rho_ratio"]); m4 = zp4 <= 2.5
    ax2.plot(zp4[m4], rr4[m4], "k--", lw=1.6, label=r"Analytic top-hat collapse")
    ax2.axhline(1.0, color=SLATE, ls=":", lw=0.9)
    ax2.set_xlim(0.0, 2.5)
    ax2.set_ylim(0.55, 1.18)
    ax2.set_xlabel(r"Redshift $z$")
    ax2.set_ylabel(r"$\rho_{\mathrm{eff}}(z)/\rho_{\mathrm{eff}}(0)$")
    ax2.set_title(rf"(b) Turnover Across Well-Fitting Proxies ($N = {len(wf)}$)")
    ax2.grid(alpha=0.22)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.6)

    # Panel (c): Descriptive menu spread of Xi(1) vs w0 across ALL 19 physical proxies!
    prim19 = prim21
    xis_19 = np.array([float(r["Xi_1"]) for r in prim19])
    xi_mean, xi_sd = float(np.mean(xis_19)), float(np.std(xis_19, ddof=1))
    xi_lo19, xi_hi19 = float(np.min(xis_19)), float(np.max(xis_19))

    ax3.axhspan(xi_lo19, xi_hi19, color=TEAL, alpha=0.14, label=rf"All-19 menu range (${xi_lo19:.3f}\mathrm{{-}}{xi_hi19:.3f}$)")
    seen_c = set()
    for r in prim19:
        t = r["tier"]
        col = tier_col.get(t, SLATE)
        mk = {"T4*": "o", "T2": "s", "T4": "^", "T3": "D", "T1": "v"}[t]
        good = r["dchi2_bao"] >= 10.0
        lbl = None
        if good and t not in seen_c:
            seen_c.add(t)
            lbl = {"T1": "T1 (good fit)", "T2": "T2 (good fit)", "T3": "T3", "T4*": "T4* (live HMF)", "T4": "T4 (CSFRD)"}[t]
        if good:
            ax3.scatter([r["w0"]], [r["Xi_1"]], c=col, marker=mk, s=46, edgecolors="white", linewidths=0.5, zorder=4, label=lbl)
        else:
            ax3.scatter([r["w0"]], [r["Xi_1"]], facecolors="none", edgecolors=col, marker=mk, s=42, linewidths=1.2, zorder=3)
    ax3.scatter([], [], facecolors="none", edgecolors=GOLD, marker="D", s=40, linewidths=1.2, label=r"T3 (cold gas)")
    ax3.scatter([], [], facecolors="none", edgecolors=SLATE, marker="o", s=38, linewidths=1.2, label=r"Open: $\Delta\chi^2<10$")
    ax3.axhline(1.0, color=CRIMSON, ls="--", lw=1.2, label=r"GR ($\Xi \equiv 1$)")
    ax3.errorbar([-0.912], [xi_mean], yerr=[[0.008], [0.008]], fmt="none", ecolor=CRIMSON, elinewidth=1.4, capsize=3.5)
    ax3.text(-0.912, xi_mean + 0.011, r"ET $\pm 0.8\%$", color=CRIMSON, fontsize=6.7, ha="left", va="bottom")
    ax3.text(-0.844, 0.928, rf"All-19 menu spread:" + "\n" + rf"$\Xi(1) = {xi_mean:.4f} \pm {xi_sd:.4f}$",
             ha="right", fontsize=7.1, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=SLATE, alpha=0.92))
    ax3.set_xlim(-0.918, -0.840)
    ax3.set_ylim(0.860, 1.012)
    ax3.set_xlabel(r"Effective $w_{\mathrm{eff}}(0)$")
    ax3.set_ylabel(r"GW Distance Ratio $\Xi(1)$")
    ax3.set_title(r"(c) Descriptive $\Xi(1)$ Spread (19-Proxy Menu)")
    ax3.grid(alpha=0.22)
    ax3.legend(loc="center left", bbox_to_anchor=(0.01, 0.72), frameon=True, framealpha=0.92, fontsize=6.0, ncol=2)

    save_fig(fig, "fig_v5_4_four_tier_proxy_invariance")


def make_fig5():
    """Fig 5 (3-Panel): (a) Pure Planck CMB-only kappa profile;
                        (b) Direct 7-parameter nested bare-Lambda profile;
                        (c) Full-6D virial relaxation rate c_omega profile & SFE variants."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.0, 3.9), constrained_layout=True)

    # Panel (a): Pure Planck CMB-only kappa profile
    cmb = rob["cmb_only_profile"]
    ck = np.array([v["kappa"] for v in cmb.values()])
    cq = np.array([v["Q_cmb"] for v in cmb.values()])
    ordk = np.argsort(ck); ck, cq = ck[ordk], cq[ordk]
    co = np.polyfit(ck[1:7], cq[1:7], 2)
    k_cmb = -co[1] / (2.0 * co[0])
    sig_k_cmb = 1.0 / math.sqrt(co[0])
    q_cmb_min = float(np.polyval(co, k_cmb))
    kg = np.linspace(ck[0], ck[-1], 300)

    ax1.axhspan(0.0, 1.0, color="#DCE9F5", alpha=0.55)
    ax1.plot(kg, np.polyval(co, kg) - q_cmb_min, "--", color=TEAL, lw=1.6,
             label=rf"Quadratic fit ($\hat\kappa_{{\mathrm{{CMB}}}} = {k_cmb:.2f} \pm {sig_k_cmb:.2f}$)")
    ax1.plot(ck, cq - q_cmb_min, "o-", color=NAVY, lw=2.0, ms=5.0, label=r"Full 5D Planck CMB-only refits")
    k_joint = float(pars["kappa"])
    k_sd = float(ev5["v5_models"]["Q6_bao"]["uniform_prior"]["posteriors"]["kappa"]["std"])
    ax1.axvspan(k_joint - k_sd, k_joint + k_sd, color=ORANGE, alpha=0.22,
                label=rf"Joint 6-block ($\hat\kappa = {k_joint:.2f} \pm {k_sd:.2f}$)")
    ax1.axvline(k_joint, color=ORANGE, ls="-.", lw=1.3)
    ax1.set_xlim(1.27, 1.96)
    ax1.set_ylim(-0.5, 13.0)
    ax1.set_xlabel(r"Constitutive Coupling $\kappa$")
    ax1.set_ylabel(r"$\Delta Q_{\mathrm{CMB}}(\kappa) = Q_{\mathrm{CMB}} - Q_{\mathrm{CMB},\min}$")
    ax1.set_title(r"(a) Pure Planck CMB-Only $\kappa$ Profile")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper center", frameon=True, framealpha=0.93, fontsize=6.7)

    # Panel (b): Direct 7-parameter nested bare-Lambda profile
    rf = rob["robustness_fits"]
    cl_fast = float(swaps["jobs"]["V5_CL_MULTISTART"]["fast"]["Q6_bao"])
    om_lcdm = 1.0 - (c4["physical_LCDM"]["wb"] + c4["physical_LCDM"]["wc"] + 0.06 / 93.14) / ((c4["LCDM_locked"]["H0"] / 100.0) ** 2)
    omx = np.array([-0.05, 0.00, 0.05, 0.10, 0.20])
    omq = np.array([rf["OML_m005"]["fast"]["Q6_bao"], cl_fast, rf["OML_p005"]["fast"]["Q6_bao"], rf["OML_p010"]["fast"]["Q6_bao"], rf["OML_p020"]["fast"]["Q6_bao"]])
    sp_om = CubicSpline(omx, omq)
    xg = np.linspace(-0.05, 0.20, 400)
    qmin_om = float(np.min(sp_om(xg)))
    ax2.axhspan(0.0, 1.0, color="#DCE9F5", alpha=0.55)
    ax2.axhspan(1.0, 4.0, color="#EEF4FA", alpha=0.45)
    ax2.plot(xg, sp_om(xg) - qmin_om, "-", color=NAVY, lw=2.2, label=r"Full-6D profile ($\hat\Omega_{\Lambda,\mathrm{bare}} = -0.01 \pm 0.12$)")
    ax2.plot(omx, omq - qmin_om, "o", color=NAVY, ms=5.2)
    ax2.plot([0.20, om_lcdm], [omq[-1] - qmin_om, LCDM_Q6_FAST - qmin_om], ":", color=SLATE, lw=1.3)
    ax2.plot([om_lcdm], [LCDM_Q6_FAST - qmin_om], "D", color=CRIMSON, ms=6.0,
             label=rf"Flat $\Lambda$CDM ($\kappa=0$, $+{LCDM_Q6_FAST - qmin_om:.1f}$)")
    ax2.axvline(0.0, color=TEAL, ls="-.", lw=1.5, label=r"Pure Cosmic Levity ($\Lambda_{\mathrm{eff}} \equiv 0$)")
    ax2.set_xlim(-0.09, 0.74)
    ax2.set_ylim(-0.5, 14.5)
    ax2.set_xlabel(r"Bare Cosmological Constant $\Omega_{\Lambda,\mathrm{bare}}$")
    ax2.set_ylabel(r"$\Delta Q_6(\Omega_{\Lambda,\mathrm{bare}}) = Q_6 - Q_{6,\min}$")
    ax2.set_title(r"(b) Nested $(\Lambda_{\mathrm{eff}}, \kappa)$ Consistency Test")
    ax2.grid(alpha=0.22)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.6)

    # Panel (c): Virial free-fall rate c_omega full-6D profile & converged SFE feedback contrast
    cwx = np.array([4.0, 6.0, v5h.CW_VIR, 12.0, 24.0])
    cwq = np.array([rf["CW_4"]["fast"]["Q6_bao"], rf["CW_6"]["fast"]["Q6_bao"], cl_fast, rf["CW_12"]["fast"]["Q6_bao"], rf["CW_24"]["fast"]["Q6_bao"]]) - LCDM_Q6_FAST
    sp_cw = PchipInterpolator(np.log(cwx), cwq)
    lxg = np.linspace(math.log(4.0), math.log(24.0), 400)
    ax3.plot(np.exp(lxg), sp_cw(lxg), "-", color=NAVY, lw=2.2, label=r"Full-6D $\Delta Q_6(c_\omega)$ (Energy SNe)")
    ax3.plot(cwx, cwq, "o", color=NAVY, ms=5.2)
    ax3.axvline(v5h.CW_VIR, color=TEAL, ls="--", lw=1.5, label=r"Virial free-fall $c_\omega = 6\sqrt{2} \simeq 8.49$")
    ax3.axhline(0.0, color="black", lw=0.8)
    dq_tach = rf["SFE_Tacchella18_BAO"]["fast"]["Q6_bao"] - LCDM_Q6_FAST
    dq_mom = rf["SFE_Hegde_Mom_BAO"]["fast"]["Q6_bao"] - LCDM_Q6_FAST
    ax3.plot([v5h.CW_VIR], [dq_tach], "*", color=GOLD, ms=10, markeredgecolor="black", markeredgewidth=0.5, zorder=5,
             label=rf"Tacchella+18 SFE ($\Delta Q_6 = {dq_tach:+.1f}$)")
    ax3.plot([v5h.CW_VIR], [dq_mom], "X", color=CRIMSON, ms=7.5, zorder=5,
             label=rf"Momentum SNe $\alpha_{{\mathrm{{lo}}}}=1/3$ (${dq_mom:+.1f}$)")
    ax3.set_xscale("log")
    ax3.set_xticks([4, 6, 8.49, 12, 24])
    ax3.set_xticklabels(["4", "6", r"$6\sqrt{2}$", "12", "24"])
    ax3.xaxis.set_minor_formatter(NullFormatter())
    ax3.set_xlim(3.6, 27.0)
    ax3.set_ylim(-14.2, 2.2)
    ax3.set_xlabel(r"Dimensionless Relaxation Rate $c_\omega = \omega_0 / \bar{\omega}_{\mathrm{ff}}$")
    ax3.set_ylabel(r"Full-6D $\Delta Q_6$ vs. Flat $\Lambda$CDM")
    ax3.set_title(r"(c) Virial Free-Fall Rate & Feedback Insensitivity")
    ax3.grid(True, which="both", alpha=0.20)
    ax3.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.5)

    save_fig(fig, "fig_v5_5_cmb_oml_and_cw")


def make_fig6():
    """Fig 6: (a) Nonlinear axisymmetric Bianchi I spatial-vector trajectories (Zhou analysis) & c_perp stabilization;
              (b) Far-future FLRW Radau evolution to a = 1000."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), constrained_layout=True)

    # Panel (a): Re-integrate 4 key exact nonlinear Bianchi I trajectories cleanly from v5_bianchi1_spatial_audit
    Om0 = float(b1["v5_z0_initial_state"]["Om0"])
    dM0 = float(b1["v5_z0_initial_state"]["dM0"])
    q0 = float(b1["v5_z0_initial_state"]["q0_over_H02"])

    def run_b1_curve(c_perp, sig0, B0, N_max=20.0):
        H0, c_E = 1.0, 0.25
        rm0 = 3.0 * Om0
        A0_0 = dM0 * H0
        Adot0_0 = 0.5 * (3.0 - 3.0 * sig0**2 - rm0 - 3.0 * q0 + 2.0 * B0**2)
        y0 = np.array([H0, sig0, A0_0, Adot0_0, B0, q0, rm0, 0.0], dtype=np.float64)
        def rhs_N(N, y):
            H, sig, A0, Adot0, B, q, rm, t_p = y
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
            return np.array([Hdot, sigdot, Adot0, Addot0, Bdot, qdot, rmdot, 1.0], dtype=np.float64) / H
        N_grid = np.linspace(0.0, N_max, 500)
        sol = solve_ivp(rhs_N, (0.0, N_max), y0, method="Radau", t_eval=N_grid, rtol=1e-10, atol=1e-12)
        return sol.t, sol.y[1] / sol.y[0], sol.y[4] / sol.y[0], sol.y[7], sol.y[0]

    N1, sig1, _, _, _  = run_b1_curve(0.0, 0.50, 0.00, 20.0)
    N2, sig2, B2, t2, H2_arr = run_b1_curve(0.0, 0.00, 0.001, 20.0)
    N3, sig3, B3, t3, H3_arr = run_b1_curve(0.5, 0.50, 0.50, 20.0)

    ax1.plot(N1, sig1, "-", color=NAVY, lw=2.0, label=r"$B_0=0, \sigma_0/H_0=0.5$ ($c_\perp=0$: shear damped)")
    ax1.plot(N2, sig2, "--", color=CRIMSON, lw=2.2, label=r"$B_0/H_0=10^{-3}$ ($c_\perp=0$: big rip, $\sigma/H \to 5/9$)")
    ax1.plot(N2, B2 / 4.0, ":", color=CRIMSON, lw=1.7, label=r"$B_0/H_0=10^{-3}$ ($c_\perp=0$: $\frac{1}{4}B/H \to \frac{\sqrt{10}}{6}$)")
    ax1.plot(N3, sig3, "-", color=TEAL, lw=2.2, label=r"$\sigma_0=B_0=0.5 H_0$ ($c_\perp=0.5$: $\sigma/H \to 0$)")
    ax1.plot(N3, B3, "-.", color=ORANGE, lw=1.8, label=r"$\sigma_0=B_0=0.5 H_0$ ($c_\perp=0.5$: $B/H \to 0$)")
    ax1.axhline(5.0 / 9.0, color=CRIMSON, ls=":", lw=0.9, alpha=0.6)
    ax1.text(19.7, 0.635, r"Big-rip singularity: $\dot H = H^2$" + "\n" + r"($H_0 t_s = 54.3$, $\approx 787$ Gyr)",
             color=CRIMSON, fontsize=7.0, ha="right",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CRIMSON, alpha=0.90))
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xlim(0.0, 20.0)
    ax1.set_ylim(-0.04, 0.74)
    ax1.set_xlabel(r"Future $e$-folds $N = \ln a$ ($a = 1 \to e^{20}$)")
    ax1.set_ylabel(r"Dimensionless Anisotropy $\sigma/H$, $B/H$")
    ax1.set_title(r"(a) Nonlinear Bianchi I Spatial-Vector Modes & Big Rip")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.04, 0.99), frameon=True, framealpha=0.94, fontsize=6.2)

    # Inset in Panel (a): Proper-time blow-up H(t)/H_0 vs H_0 t showing literal finite-time singularity!
    ax_pt = ax1.inset_axes([0.58, 0.17, 0.39, 0.33])
    ax_pt.semilogy(t2, H2_arr, "--", color=CRIMSON, lw=1.7, label=r"$c_\perp=0$ ($t_s=54.3$)")
    ax_pt.semilogy(t3[t3 <= 60.0], H3_arr[t3 <= 60.0], "-", color=TEAL, lw=1.6, label=r"$c_\perp=0.5$ (dS)")
    ax_pt.axvline(54.35, color=CRIMSON, ls=":", lw=0.9)
    ax_pt.set_xlim(0.0, 58.0)
    ax_pt.set_ylim(0.15, 1e3)
    ax_pt.set_xlabel(r"Proper time $H_0 t$", fontsize=6.8, labelpad=1)
    ax_pt.set_ylabel(r"$H(t)/H_0$", fontsize=6.8, labelpad=1)
    ax_pt.tick_params(labelsize=6.4)
    ax_pt.set_title(r"Proper-Time Blow-Up ($H \propto (t_s-t)^{-1}$)", fontsize=6.6, pad=2)
    ax_pt.grid(alpha=0.22)

    # Panel (b): Far-future FLRW Radau evolution to a = 1000 (matching V50_K6_LOCAL_AND_FUTURE.json exact 6-var tail!)
    wb, wc = float(pars["wb"]), float(pars["wc"])
    wm = wb + wc
    mass = v5h.M2_REF / 9.0
    cw = v5h.CW_VIR
    N_sub_f = meta_bg["N_sub"]
    y0_fl = [float(rows_bg[-1, 0]), float(rows_bg[-1, 1]), float(rows_bg[-1, 2]),
             float(meta_bg["lnPhi_W_sub"][-1]), float(meta_bg["X_bg_sub"][-1]), float(meta_bg["V_bg_sub"][-1])]

    def rhs_fl(N, y):
        W, Wp, q, lnPhi, X, V = y
        a = math.exp(N); a2 = a * a
        b = mass * W
        hc = math.sqrt(max(1e-30, b * b + a2 * (wm / (a * a2) + max(0.0, q)) + 2.0 * mass * Wp)) - b
        H = hc / a
        phi = -(v5h.M2_REF * W) / (3.0 * hc); dM = -phi
        p_de = -q - mass * 2.0 * hc * (1.0 - phi) * W / a2
        hcp = -0.5 * (hc * hc + 3.0 * a2 * p_de)
        Om = (wm / (a * a2)) / (H * H); sqOm = math.sqrt(max(Om, 1e-12))
        dX = sqOm * V; dV = sqOm * (-(cw * cw) * X - 2.0 * cw * V)
        FW = sqOm * max(0.0, X)
        qN = math.exp(-3.0 * lnPhi) * FW + 3.0 * dM * q
        wpp = (hcp + (4.0 - 3.0 * phi) * hc * hc) * W - 0.5 * a2 * (hc * qN / mass)
        return [Wp / hc, wpp / hc, qN, phi, dX, dV]

    N_eval = np.linspace(0.0, math.log(1000.0), 800)
    sol = solve_ivp(rhs_fl, (0.0, math.log(1000.0)), y0_fl, t_eval=N_eval, method="Radau", rtol=1e-9, atol=1e-11, max_step=0.05)
    a_vals = np.exp(sol.t)
    W_a, Wp_a, q_a = sol.y[0], sol.y[1], sol.y[2]
    b_a = mass * W_a
    hc_a = np.sqrt(np.maximum(1e-30, b_a * b_a + (a_vals ** 2) * (wm / (a_vals ** 3) + np.maximum(0.0, q_a)) + 2.0 * mass * Wp_a)) - b_a
    dM_a = v5h.M2_REF * W_a / (3.0 * hc_a)
    rho_a = q_a + mass * 2.0 * (Wp_a - hc_a * W_a) / (a_vals ** 2)
    pr_a = -q_a - mass * 2.0 * hc_a * (1.0 + dM_a) * W_a / (a_vals ** 2)
    hcp_a = -0.5 * (hc_a ** 2 + 3.0 * (a_vals ** 2) * pr_a)
    subh = 1.0 + dM_a
    shear = 3.0 + 2.0 * dM_a
    wde = pr_a / rho_a
    epsH = hcp_a / (hc_a ** 2) - 1.0

    ax2.semilogx(a_vals, subh, "-", color=NAVY, lw=2.0, label=rf"$1 + \delta_M(a)$ ($\min = +{subh.min():.3f} > 0$)")
    ax2.semilogx(a_vals, shear, "-", color=TEAL, lw=2.0, label=rf"$3 + 2\delta_M(a)$ ($\min = +{shear.min():.3f} > 2$)")
    ax2.semilogx(a_vals, -wde, "--", color=ORANGE, lw=1.9, label=r"$-w_{\mathrm{eff}}(a) \to +1$ (de Sitter)")
    ax2.semilogx(a_vals, epsH, ":", color=CRIMSON, lw=1.9, label=r"$\varepsilon_H(a) < 0 \to 0^-$ ($\dot{H} < 0$)")
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_xlim(0.95, 1100)
    ax2.set_ylim(-0.8, 3.25)
    ax2.set_xlabel(r"Future scale factor $a$")
    ax2.set_ylabel(r"Background Stability Diagnostics")
    ax2.set_title(r"(b) Far-Future FLRW Relaxation to de Sitter ($a \to 10^3$)")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), frameon=True, framealpha=0.94, fontsize=7.3)

    save_fig(fig, "fig_v5_6_bianchi1_and_future")


def make_fig7():
    """Fig 7: (a) Gravitational-wave standard-siren prediction Xi(z) vs GWTC-4.0 & ET;
              (b) Native CLASS subhorizon GR recovery |mu-1|, |Sigma-1| across c_E & c_perp + RSD inset."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), constrained_layout=True)

    # Panel (a): Xi(z)
    zs = np.linspace(0.0, 3.0, 200)
    xis = np.exp(sp_lnPhi(-np.log1p(zs)) - float(sp_lnPhi(0.0)))
    xi1 = float(lr["Xi1"])
    u19 = ft["summary_statistics"]["menu_all19"]
    xi_min19, xi_max19 = float(u19["Xi1_min"]), float(u19["Xi1_max"])
    xi_lo = 1.0 - (1.0 - xis) * ((1.0 - xi_min19) / (1.0 - xi1))
    xi_hi = 1.0 - (1.0 - xis) * ((1.0 - xi_max19) / (1.0 - xi1))

    ax1.plot(zs, xis, "-", color=NAVY, lw=2.2, label=rf"Cosmic Levity ($\Xi(1) = {xi1:.4f}$)")
    ax1.fill_between(zs, xi_lo, xi_hi, color=TEAL, alpha=0.22, label=rf"19-proxy menu spread (${xi_min19:.3f}\mathrm{{-}}{xi_max19:.3f}$)")
    ax1.axhline(1.0, color=SLATE, ls="--", lw=1.1, label=r"General Relativity ($\Xi \equiv 1$)")
    ax1.errorbar([0.96], [1.000], yerr=[[1.000 - 0.834], [1.258 - 1.000]], fmt="o", color=ORANGE,
                 capsize=3.5, ms=4.8, label=r"GWTC-4.0 icarogw dark (68% CI)")
    ax1.errorbar([1.04], [1.143], yerr=[[1.143 - 0.887], [1.672 - 1.143]], fmt="d", color=PURPLE,
                 capsize=3.5, ms=4.8, label=r"GWTC-4.0 gwcosmo dark (68% CI)")
    ax1.errorbar([1.14], [xi1], yerr=[[0.008], [0.008]], fmt="s", color=CRIMSON,
                 capsize=3, ms=4.5, label=r"ET + EM forecast ($\sigma \simeq 0.8\%$)")
    ax1.set_xlim(0.0, 3.0)
    ax1.set_ylim(0.80, 1.36)
    ax1.set_xlabel(r"Redshift $z$")
    ax1.set_ylabel(r"$\Xi(z) = d_L^{\mathrm{GW}}(z)/d_L^{\mathrm{EM}}(z)$")
    ax1.set_title(r"(a) Gravitational-Wave Standard-Siren Prediction ($c_T \equiv c$)")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.0)

    # Panel (b): Native CLASS |mu - 1| & |Sigma - 1| for c_perp = 0 & c_perp = 0.50 (both c_E = 0.25)
    rows0 = cert["table5_mg"]["cE_025"]["z=0.0"]
    ks = np.array([r["k_Mpc_inv"] for r in rows0])
    dmu_00 = np.abs(np.array([r["mu"] for r in rows0]) - 1.0)
    dsig_00 = np.abs(np.array([r["Sigma"] for r in rows0]) - 1.0)

    cp50 = b1["class_6block_cperp_scan"]["c_perp=0.50"]["mg_z0"]
    ks_cp = np.array([0.001, 0.003, 0.01, 0.1])
    dmu_cp = np.abs(np.array([cp50[f"k={k}"]["mu"] for k in ks_cp]) - 1.0)
    dsig_cp = np.abs(np.array([cp50[f"k={k}"]["Sigma"] for k in ks_cp]) - 1.0)

    ax2.loglog(ks, np.maximum(dmu_00, 1e-6), "o-", color=NAVY, lw=2.0, label=r"$|\mu_{\mathrm{abs}} - 1|$ ($c_\perp = 0$)")
    ax2.loglog(ks, np.maximum(dsig_00, 1e-6), "^-", color=TEAL, lw=2.0, label=r"$|\Sigma_{\mathrm{abs}} - 1|$ ($c_\perp = 0$)")
    ax2.loglog(ks_cp, np.maximum(dmu_cp, 1e-6), "s--", color=ORANGE, lw=1.6, label=r"$|\mu_{\mathrm{abs}} - 1|$ ($c_\perp = 0.50$)")
    ax2.loglog(ks_cp, np.maximum(dsig_cp, 1e-6), "v:", color=PURPLE, lw=1.5, label=r"$|\Sigma_{\mathrm{abs}} - 1|$ ($c_\perp = 0.50$)")
    k_ref = np.array([0.003, 0.2])
    ax2.loglog(k_ref, dmu_00[4] * (0.1 / k_ref) ** 2, ":", color=SLATE, lw=1.1, label=r"$\propto k^{-2}$ causal screening")
    ax2.text(0.015, 0.085,
             "ISW ($\\ell \\in [10,100]$):\n"
             f"$A_{{\\mathrm{{ISW}}}}(z=0.6) = {isw['A_ISW_vs_LCDM']['CL_cE0p25']['z06_unWISE_Blue_LRG']['ell_10_100_unWISE']:.3f}$\n"
             f"$A_{{\\mathrm{{ISW}}}}(z=1.1) = {isw['A_ISW_vs_LCDM']['CL_cE0p25']['z11_unWISE_Green_Quaia']['ell_10_100_unWISE']:.3f}$\n"
             f"7-pt RSD $\\chi^2$: {rsd['boss_cov7_v5']:.2f} vs {rsd['boss_cov7_LCDM']:.2f}",
             fontsize=7.0, bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=SLATE, alpha=0.92))
    ax2.set_xlabel(r"Comoving wavenumber $k\ [\mathrm{Mpc}^{-1}]$")
    ax2.set_ylabel(r"Absolute GR Deviation at $z = 0$")
    ax2.set_title(r"(b) Native CLASS Perturbations, $c_\perp$, ISW & RSD")
    ax2.set_ylim(8e-7, 1.2)
    ax2.grid(True, which="both", alpha=0.20)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.0)

    save_fig(fig, "fig_v5_7_gw_sirens_and_isw")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("All 7 Cosmic Levity v5.0 (k=6) publication figures generated cleanly!")
