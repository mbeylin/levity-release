#!/usr/bin/env python3
"""Generate ALL 7 publication-ready vector PDF + PNG figures for Cosmic Levity v4.0 (k = 6)
directly from the bundled data/ and certified receipts/ (100% standalone from a clean clone):
  - receipts/V40_K6_CANONICAL_CERTIFICATION.json
  - receipts/V40_K6_COMPLETE_N_AUDITS.json
  - receipts/V40_K6_SWAPS_ABLATIONS_AUDIT.json
  - receipts/GWTC4_V2_REAL_DATA_AUDIT.json
  - data/camels_hydro_summary.json
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
RECEIPTS = REPO / "receipts"
DATA = REPO / "data"
FIG_DIR = REPO / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

for p in (
    str(REPO / "native_class/k5_scalefree"),
    str(REPO / "native_class/k6_causal"),
    str(REPO / "native_class/k6_jeans"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import v4_history as v4h
from jeans_history import thermal_grid

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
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

canon = json.loads((RECEIPTS / "V40_K6_CANONICAL_CERTIFICATION.json").read_text())
swaps = json.loads((RECEIPTS / "V40_K6_SWAPS_ABLATIONS_AUDIT.json").read_text())
gwtc4 = json.loads((RECEIPTS / "GWTC4_V2_REAL_DATA_AUDIT.json").read_text())
camels_raw = json.loads((DATA / "camels_hydro_summary.json").read_text())

pars = canon["physical"]
bg_diag = canon["background_diagnostics"]
c_lock = canon["canonical_locked"]
LCDM_BLOCKS = canon["LCDM_locked"]["blocks"]

N_bg, rows_bg, meta_bg = v4h.integrate_v4_bg(pars, cw_wff=v4h.CW_VIR, locked_precision=False)
z_bg = np.expm1(-N_bg)
p_cool = rows_bg[:, 17]
N_cells = 2.0 * rows_bg[:, 19]
rho_bg = rows_bg[:, 7]
p_bg = rows_bg[:, 8]


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0), constrained_layout=True)

    m = z_bg <= 8.5
    z = z_bg[m]
    p_c = p_cool[m]
    dOdp = 6.0 * p_c * (1.0 - p_c)
    nc = N_cells[m]

    ax1.plot(z, p_c, color=NAVY, lw=2.0, label=r"Collapse fraction $p_{\mathrm{cool}}(z)$")
    ax1.plot(z, dOdp / 1.5, "--", color=TEAL, lw=1.9, label=r"Susceptibility $\frac{1}{1.5}\frac{d\mathcal{O}}{dp} = 4p(1-p)$")
    ax1.plot(z, nc, "-.", color=ORANGE, lw=1.8, label=r"Turnaround cell count $\mathcal{N}_{\mathrm{cells}}(z)$")
    z_pk = bg_diag["z_pk_susceptibility"]
    ax1.axvline(z_pk, color=SLATE, ls=":", lw=1.1)
    ax1.text(z_pk + 0.14, 1.33, rf"$z_{{\mathrm{{pk}}}} = {z_pk:.2f}$", color=SLATE, fontsize=8.4)
    ax1.set_xlim(0, 8.0)
    ax1.set_ylim(0, 1.48)
    ax1.set_xlabel(r"Redshift $z$")
    ax1.set_ylabel(r"Dimensionless Ordering & Action Quantities")
    ax1.set_title(r"(a) Baryonic Collapse & Turnaround Action Ratio")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    m2 = z_bg <= 3.0
    z2 = z_bg[m2]
    rho_norm = rho_bg[m2] / float(rho_bg[-1])
    w_eff = np.where(rho_bg[m2] > 1e-12, p_bg[m2] / np.where(rho_bg[m2] > 1e-12, rho_bg[m2], 1.0), -1.0)

    ax2.plot(z2, rho_norm, color=NAVY, lw=2.1, label=r"$\rho_{\mathrm{eff}}(z)/\rho_{\mathrm{eff}}(0)$")
    ax2.axhline(1.0, color=NAVY, ls=":", lw=0.9, alpha=0.6)
    ax2.set_xlim(0, 3.0)
    ax2.set_ylim(0.55, 1.24)
    ax2.set_xlabel(r"Redshift $z$")
    ax2.set_ylabel(r"Normalized $\rho_{\mathrm{eff}}(z)/\rho_{\mathrm{eff}}(0)$", color=NAVY)
    ax2.tick_params(axis="y", labelcolor=NAVY)
    ax2.set_title(r"(b) Late-Time Density Rise & Effective $w_{\mathrm{eff}}(z)$")
    ax2.grid(alpha=0.22)

    ax2b = ax2.twinx()
    ax2b.plot(z2, w_eff, "--", color=CRIMSON, lw=1.9, label=r"$w_{\mathrm{eff}}(z)$")
    ax2b.axhline(-1.0, color=CRIMSON, ls=":", lw=1.0, alpha=0.7)
    ax2b.set_ylabel(r"Effective Equation of State $w_{\mathrm{eff}}(z)$", color=CRIMSON)
    ax2b.tick_params(axis="y", labelcolor=CRIMSON)
    ax2b.set_ylim(-1.32, -0.76)

    z_wm1 = bg_diag["z_w_eq_m1"]
    pk_pct = bg_diag["rho_eff_peak_pct"]
    ax2.annotate(
        rf"$+{pk_pct:.1f}\%$ peak ($z_{{w=-1}} = {z_wm1:.2f}$)",
        xy=(z_wm1, 1.0 + pk_pct / 100.0), xytext=(0.95, 1.155),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9), color=CRIMSON, fontsize=8.1,
    )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    save_fig(fig, "fig_v4_1_web_and_expansion")


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)

    xi_map = bg_diag["Xi_table2"]
    zs = np.array([float(k.split("=")[1]) for k in xi_map.keys()])
    xis = np.array(list(xi_map.values()))
    xi1 = float(xi_map["z=1.0"])
    m = zs <= 3.1
    ax1.plot(zs[m], xis[m], "-", color=NAVY, lw=2.1, label=rf"Cosmic Levity ($\Xi(1) = {xi1:.4f}$)")
    # Model-form band across cw in [6, 16] and hydro suites: 0.8837 - 0.8891
    xi_lo = 1.0 - (1.0 - xis[m]) * ((1.0 - 0.878) / (1.0 - xi1))
    xi_hi = 1.0 - (1.0 - xis[m]) * ((1.0 - 0.890) / (1.0 - xi1))
    ax1.fill_between(zs[m], xi_lo, xi_hi, color=TEAL, alpha=0.25, label=r"Model-form band ($\Xi(1) = 0.878\mathrm{-}0.890$)")
    ax1.axhline(1.0, color=SLATE, ls="--", lw=1.1, label=r"General Relativity ($\Xi \equiv 1$)")

    # Plot BOTH icarogw dark and gwcosmo dark 68% CIs transparently (E10)
    ax1.errorbar([0.96], [1.000], yerr=[[1.000 - 0.834], [1.258 - 1.000]], fmt="o", color=ORANGE,
                 capsize=3.5, ms=4.8, label=r"GWTC-4.0 icarogw dark (68% CI)")
    ax1.errorbar([1.04], [1.143], yerr=[[1.143 - 0.887], [1.672 - 1.143]], fmt="d", color=PURPLE,
                 capsize=3.5, ms=4.8, label=r"GWTC-4.0 gwcosmo dark (68% CI)")
    ax1.errorbar([1.14], [xi1], yerr=[[0.008], [0.008]], fmt="s", color=CRIMSON,
                 capsize=3, ms=4.5, label=r"ET + EM forecast ($\sigma \simeq 0.8\%$)")
    ax1.set_xlim(0, 3.0)
    ax1.set_ylim(0.80, 1.36)
    ax1.set_xlabel(r"Redshift $z$")
    ax1.set_ylabel(r"$\Xi(z) = d_L^{\mathrm{GW}}(z)/d_L^{\mathrm{EM}}(z)$")
    ax1.set_title(r"(a) Gravitational-Wave Standard-Siren Prediction ($c_T \equiv c$)")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    bl = c_lock["blocks"]
    naud = json.loads((RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").read_text())
    J_n = naud["jobs"]
    dq_nosn = J_n["OPT_CL_NoSN"]["fast"]["Q5_nosn"] - J_n["OPT_LCDM_NoSN"]["fast"]["Q5_nosn"]
    dq_pan = J_n["OPT_CL_PP"]["fast"]["Q6_pp"] - J_n["OPT_LCDM_PP"]["fast"]["Q6_pp"]
    dq_u3 = J_n["OPT_CL_U3"]["fast"]["Q6_u3"] - J_n["OPT_LCDM_U3"]["fast"]["Q6_u3"]

    labels = ["CamSpec\nPR4", "low-$\\ell$\nTT", "low-$\\ell$\nEE", "ACT×Plk\n3×2pt",
              "DESI\nDR2", "DES-\nDovekie", "Total\n6-block", "No-SN\n(refit)", "Pan+\n(refit)", "Union3\n(refit)"]
    vals = [
        bl["CamSpec_PR4"] - LCDM_BLOCKS["CamSpec_PR4"],
        bl["lowTT"] - LCDM_BLOCKS["lowTT"],
        bl["lowEE"] - LCDM_BLOCKS["lowEE"],
        bl["ThreeXTwoACTPlanck"] - LCDM_BLOCKS["ThreeXTwoACTPlanck"],
        bl["DESI"] - LCDM_BLOCKS["DESI"],
        bl["SN"] - LCDM_BLOCKS["SN"],
        float(c_lock["dQ6"]),
        float(dq_nosn),
        float(dq_pan),
        float(dq_u3),
    ]
    colors = [NAVY if v < 0 else CRIMSON for v in vals[:6]] + [TEAL, PURPLE, TEAL, TEAL]
    x = np.arange(len(labels))
    bars = ax2.bar(x, vals, color=colors, width=0.68, alpha=0.9)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.axvline(5.5, color=SLATE, ls="--", lw=0.9)
    for b, v in zip(bars, vals):
        va = "top" if v < 0 else "bottom"
        dy = -0.35 if v < 0 else 0.25
        ax2.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.2f}", ha="center", va=va, fontsize=7.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.0)
    ax2.set_ylim(min(vals) - 2.6, max(2.8, max(vals) + 1.8))
    ax2.set_ylabel(r"$\Delta Q$ vs. Flat $\Lambda$CDM (Equal $k = 6$)")
    ax2.set_title(r"(b) Six-Block Concordance & Refitted Catalog Swaps")
    ax2.grid(axis="y", alpha=0.22)

    save_fig(fig, "fig_v4_2_sirens_and_blocks")


def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0), constrained_layout=True)

    naud_r = json.loads((RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").read_text())
    rsd = naud_r.get("canonical_rsd") or swaps["external_rsd"]
    pts = rsd["per_datum"]
    z_spec = [d["z"] for d in pts if d["in_spec"]]
    y_spec = [d["obs"] for d in pts if d["in_spec"]]
    e_spec = [d["err"] for d in pts if d["in_spec"]]
    z_pv = [d["z"] for d in pts if not d["in_spec"]]
    y_pv = [d["obs"] for d in pts if not d["in_spec"]]
    e_pv = [d["err"] for d in pts if not d["in_spec"]]

    z_all = np.array([d["z"] for d in pts])
    ord_z = np.argsort(z_all)
    fs8_lcdm = np.array([d["fs8_LCDM"] for d in pts])[ord_z]
    fs8_v4 = np.array([d["fs8_v4"] for d in pts])[ord_z]

    ax1.plot(z_all[ord_z], fs8_lcdm, "--", color=SLATE, lw=1.6,
             label=rf"Flat $\Lambda$CDM (7-pt BOSS-cov $\chi^2={rsd['boss_cov7_LCDM']:.2f}$)")
    ax1.plot(z_all[ord_z], fs8_v4, "-", color=NAVY, lw=2.0,
             label=rf"Cosmic Levity (7-pt $\chi^2={rsd['boss_cov7_v4']:.2f}$)")
    ax1.errorbar(z_spec, y_spec, yerr=e_spec, fmt="o", color=TEAL, capsize=3, ms=4.8,
                 label=r"Spectroscopic RSD (8 pts; 7-pt BOSS-cov subset)")
    ax1.errorbar(z_pv, y_pv, yerr=e_pv, fmt="^", color=ORANGE, capsize=3, ms=4.8, alpha=0.85,
                 label=r"Low-$z$ peculiar velocities (4 pts)")
    ax1.set_xlim(-0.02, 1.60)
    ax1.set_ylim(0.20, 0.65)
    ax1.set_xlabel(r"Redshift $z$")
    ax1.set_ylabel(r"$f\sigma_8(z)$")
    ax1.set_title(rf"(a) Linear Growth Rate (Full 12-pt $\Delta\chi^2 = {rsd['all12_dchi2']:+.2f}$)")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

    rows0 = canon["table5_mg"]["mg_grid"]["z=0.0"]
    ks = np.array([r["k_Mpc_inv"] for r in rows0])
    dmu25 = np.abs(np.array([r["mu_abs_cE0p25"] for r in rows0]) - 1.0)
    dsig25 = np.abs(np.array([r["Sigma_abs_cE0p25"] for r in rows0]) - 1.0)
    dmu00 = np.abs(np.array([r["mu_abs_cE0p00"] for r in rows0]) - 1.0)
    dsig00 = np.abs(np.array([r["Sigma_abs_cE0p00"] for r in rows0]) - 1.0)

    ax2.loglog(ks, np.maximum(dmu25, 1e-6), "o-", color=NAVY, label=r"$|\mu_{\mathrm{abs}} - 1|$ ($c_E = 0.25$)")
    ax2.loglog(ks, np.maximum(dmu00, 1e-6), "s--", color=ORANGE, lw=1.4, label=r"$|\mu_{\mathrm{abs}} - 1|$ ($c_E = 0.00$)")
    ax2.loglog(ks, np.maximum(dsig25, 1e-6), "^-", color=TEAL, label=r"$|\Sigma_{\mathrm{abs}} - 1|$ ($c_E = 0.25$)")
    ax2.loglog(ks, np.maximum(dsig00, 1e-6), "v:", color=PURPLE, lw=1.3, label=r"$|\Sigma_{\mathrm{abs}} - 1|$ ($c_E = 0.00$)")
    k_ref = np.array([0.003, 0.2])
    ax2.loglog(k_ref, dmu25[4] * (0.1 / k_ref) ** 2, ":", color=SLATE, lw=1.0, label=r"$\propto k^{-2}$ causal screening")
    ax2.set_xlabel(r"Comoving wavenumber $k\ [\mathrm{Mpc}^{-1}]$")
    ax2.set_ylabel(r"Absolute GR Deviation at $z = 0$")
    ax2.set_title(r"(b) Native Linearized Flux Perturbations & GR Recovery")
    ax2.set_ylim(5e-7, 4e-1)
    ax2.grid(True, which="both", alpha=0.2)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)

    save_fig(fig, "fig_v4_3_mg_and_rsd")


def make_fig4():
    """Regenerated Figure 4 (E7 fixed!):
      (a) CAMELS halo retained-gas curves & Okamoto fits from SUITE3_CAMELS_HYDRO_EXTRACTION.json
      (b) M_cool(z) = (M_F^4 + M_atom^4)^1/4 cold pre-reionization + atomic cooling vs Okamoto08 &
          CAMELS-TNG / Astrid / SIMBA with UPDATED repaired k=6 6-block dQ6 numbers!"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), constrained_layout=True)

    suites = camels_raw["highz_CV0_suites"]
    M_grid = np.geomspace(6e8, 3e12, 300)
    def okamoto_fb(M, Mc):
        return (1.0 + (2.0 ** (2.0 / 3.0) - 1.0) * ((Mc / M) ** 2.0)) ** (-1.5)

    picks = [
        ("IllustrisTNG", 0.00, "o", NAVY,   "-",  "TNG $z=0.00$"),
        ("IllustrisTNG", 1.05, "s", TEAL,   "-",  "TNG $z=1.05$"),
        ("IllustrisTNG", 2.00, "^", ORANGE, "-",  "TNG $z=2.00$"),
        ("Astrid",       0.00, "D", PURPLE, "--", "Astrid $z=0.00$"),
    ]
    for sname, zt, mk, col, ls, lab in picks:
        snaps = suites[sname]
        sn = min(snaps, key=lambda r: abs(r["z"] - zt))
        Mc = float(sn["Mc_fit_Msun"])
        bins = np.array(sn["fb_mass_bins"])
        ms = 10.0 ** bins[:, 0]
        fb = bins[:, 1]
        ax1.semilogx(ms, fb, mk, color=col, ms=4.2, alpha=0.88,
                     label=rf"{lab} ($M_c = {Mc/1e9:.1f}\times 10^9\,M_\odot$)" if Mc < 1e10 else rf"{lab} ($M_c = {Mc/1e10:.1f}\times 10^{{10}}\,M_\odot$)")
        ax1.semilogx(M_grid, okamoto_fb(M_grid, Mc), ls=ls, color=col, lw=1.6, alpha=0.85)
    ax1.axhline(0.5, color=SLATE, ls="--", lw=1.0)
    ax1.text(1.6e11, 0.44, r"$f_b = \frac{1}{2}(\Omega_b/\Omega_m) \Rightarrow M_c(z)$", fontsize=7.8, color=SLATE)
    ax1.set_xlim(6e8, 3e12)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_xlabel(r"Halo Mass $M_{200c}\ [M_\odot]$")
    ax1.set_ylabel(r"Normalized Baryon Fraction $f_b / (\Omega_b/\Omega_m)$")
    ax1.set_title(r"(a) CAMELS Halo Retained-Gas Curves & Okamoto Fits")
    ax1.grid(True, which="both", alpha=0.20)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

    # Panel (b): Updated M_cool(z) (cold pre-reio + atomic floor) vs hydro suites with REPAIRED k=6 dQ6!
    _, _, a_fine, _, _, _ = thermal_grid()
    z_f = 1.0 / a_fine - 1.0
    m_z = z_f <= 10.0
    zp = z_f[m_z]
    wm_tot = meta_bg["wm_tot"]
    z_re = meta_bg["z_re"]
    M_cool_canon = v4h.build_cold_atomic_M_fine(a_fine, wm_tot, z_re, include_atom=True)[m_z]
    M_cold_only = v4h.build_cold_atomic_M_fine(a_fine, wm_tot, z_re, include_atom=False)[m_z]
    # Pure atomic floor
    M_atom_only = (np.maximum(0.0, M_cool_canon**4 - M_cold_only**4)) ** 0.25

    ax2.axvspan(0.5, 3.0, color="#F7EBD2", alpha=0.55, label=r"Cosmic Noon peak ($z \in [0.5, 3]$)")
    ax2.semilogy(zp, M_cool_canon, "k-", lw=2.3,
                 label=rf"Canonical $M_{{\rm cool}} = (M_F^4+M_{{\rm atom}}^4)^{{1/4}}$ ($\Delta Q_6 = {c_lock['dQ6']:+.2f}$)")
    ax2.semilogy(zp, M_cold_only, "k:", lw=1.2, alpha=0.7, label=r"Cold Gnedin $M_F$ (no $M_{\rm atom}$ floor)")
    ax2.semilogy(zp, np.maximum(M_atom_only, 1e6), "--", color=SLATE, lw=1.1, alpha=0.75, label=r"Atomic cooling $T_{\rm vir}=10^4\,\mathrm{K}$")

    naud = json.loads((RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").read_text())
    J_n = naud["jobs"]
    lcdm_q6 = float(canon["LCDM_locked"]["Q6_fast"])

    # Plot direct hydro Mc(z) points with full-6D refitted dQ6 and kappa
    for hkey, sname, mk, col, ls, short in [
        ("T6_BAO_hydro_TNG",    "IllustrisTNG", "o", NAVY,    "-",  "CAMELS-TNG"),
        ("T6_BAO_hydro_Astrid", "Astrid",       "s", TEAL,    "-",  "CAMELS-Astrid"),
        ("T6_BAO_hydro_SIMBA",  "SIMBA",        "^", CRIMSON, "--", "CAMELS-SIMBA"),
    ]:
        snaps = sorted(suites[sname], key=lambda r: r["z"])
        zs_h = [r["z"] for r in snaps if r["z"] <= 6.2]
        ms_h = [r["Mc_fit_Msun"] for r in snaps if r["z"] <= 6.2]
        dq = J_n[hkey]["fast"]["Q6_bao"] - lcdm_q6
        kap = J_n[hkey]["fast"]["pars"]["kappa"]
        ax2.semilogy(zs_h, ms_h, mk + ls, color=col, ms=4.5, lw=1.5,
                     label=rf"{short} ($\Delta Q_6 = {dq:+.2f}$, $\hat\kappa = {kap:.3f}$)")

    # Okamoto+08 points
    z_ok = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0])
    M_ok = np.array([9.3e9, 5.7e9, 3.5e9, 1.5e9, 7.0e8, 3.7e8, 1.0e8])
    dq_ok = J_n["T6_BAO_hydro_Okamoto08"]["fast"]["Q6_bao"] - lcdm_q6
    kap_ok = J_n["T6_BAO_hydro_Okamoto08"]["fast"]["pars"]["kappa"]
    ax2.semilogy(z_ok, M_ok, "D:", color=PURPLE, ms=4.5, lw=1.5,
                 label=rf"Okamoto+08 RT ($\Delta Q_6 = {dq_ok:+.2f}$, $\hat\kappa = {kap_ok:.3f}$)")

    ax2.set_xlim(-0.2, 9.5)
    ax2.set_ylim(3e7, 8e11)
    ax2.set_xlabel(r"Redshift $z$")
    ax2.set_ylabel(r"Cooling / Half-Retention Mass $M_c(z)\ [M_\odot]$")
    ax2.set_title(r"(b) $M_{\mathrm{cool}}(z)$ & Hydrodynamic Suites ($k = 6$)")
    ax2.grid(True, which="both", alpha=0.20)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.7)

    save_fig(fig, "fig_v4_4_camels_and_hydro")


def make_fig5():
    """Figure 5: Restart-converged 6D c_omega profiles (BAO & directly AP-targeted) vs single unified
    Definition A theta_s-aligned slice, plus full 6D converged component ablations (F3, F7)."""
    naud = json.loads((RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").read_text())
    J = naud["jobs"]
    P = naud["profile_intervals"]
    lcdm_q6 = float(canon["LCDM_locked"]["Q6_fast"])
    lcdm_ap = float(J["OPT_LCDM_AP"]["fast"]["Q6_ap"])
    cl_q6 = float(c_lock["Q6_fast"])
    cl_ap = float(J["OPT_CL_AP"]["fast"]["Q6_ap"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), constrained_layout=True)

    # Panel (a): Full 6D-refitted c_omega profile (BAO incl. 6.5/7.0/8.0 & AP) vs single unified Definition A slice
    cw_bao_rows = [
        (4.0,  J["T6_BAO_cw_4p0"]["fast"]["Q6_bao"]),
        (4.5,  J["T6_BAO_cw_4p5"]["fast"]["Q6_bao"]),
        (5.0,  J["T6_BAO_cw_5p0"]["fast"]["Q6_bao"]),
        (6.0,  J["T6_BAO_cw_6p0"]["fast"]["Q6_bao"]),
    ]
    for xv, tv in [(6.5, "6p5"), (7.0, "7p0"), (8.0, "8p0")]:
        if f"T6_BAO_cw_{tv}" in J:
            cw_bao_rows.append((xv, J[f"T6_BAO_cw_{tv}"]["fast"]["Q6_bao"]))
    cw_bao_rows += [
        (v4h.CW_VIR, cl_q6),
        (12.0, J["T6_BAO_cw_12p0"]["fast"]["Q6_bao"]),
        (16.0, J["T6_BAO_cw_16p0"]["fast"]["Q6_bao"]),
    ]
    cw_ap_rows = [
        (4.0,  J["T6_AP_cw_4p0"]["fast"]["Q6_ap"]),
        (4.5,  J["T6_AP_cw_4p5"]["fast"]["Q6_ap"]),
        (5.0,  J["T6_AP_cw_5p0"]["fast"]["Q6_ap"]),
        (6.0,  J["T6_AP_cw_6p0"]["fast"]["Q6_ap"]),
        (v4h.CW_VIR, cl_ap),
        (12.0, J["T6_AP_cw_12p0"]["fast"]["Q6_ap"]),
        (16.0, J["T6_AP_cw_16p0"]["fast"]["Q6_ap"]),
    ]
    cws_6d_bao = np.array([r[0] for r in cw_bao_rows])
    dq_bao_6d = np.array([r[1] - lcdm_q6 for r in cw_bao_rows])
    cws_6d_ap = np.array([r[0] for r in cw_ap_rows])
    dq_ap_6d = np.array([r[1] - lcdm_ap for r in cw_ap_rows])

    # Single unified Definition A theta_s-aligned slice across [4.0, 16.0] (ZERO stitching!)
    al_rows = [r for r in canon["unified_align_c_omega"] if r["c_omega"] <= 16.5]
    cws_al = np.array([r["c_omega"] for r in al_rows])
    dqs_al = np.array([r["dQ6_vs_LCDM"] for r in al_rows])

    pb, pa = P["c_omega_BAO"], P["c_omega_AP"]
    ax1.plot(cws_6d_bao, dq_bao_6d, "o-", color=NAVY, lw=2.2, ms=5.8,
             label=rf"Full 6D refit: DESI BAO ($c_\omega = {pb['x_min']:.1f}^{{+{pb['err_plus']:.1f}}}_{{-{pb['err_minus']:.1f}}}$)")
    ax1.plot(cws_6d_ap, dq_ap_6d, "s-", color=CRIMSON, lw=1.9, ms=5.3,
             label=rf"Full 6D refit: + July 2026 Ly$\alpha$ AP (${pa['x_min']:.1f}^{{+{pa['err_plus']:.1f}}}_{{-{pa['err_minus']:.1f}}}$)")
    ax1.plot(cws_al, dqs_al, "^--", color=SLATE, lw=1.3, ms=4.0, alpha=0.80,
             label=r"Unified Def. A $\theta_s$-aligned 1D slice (DESI BAO)")
    ax1.axvline(v4h.CW_VIR, color=TEAL, ls="--", lw=1.5, label=r"Virial free-fall rate $6\sqrt{2} \simeq 8.49$ (inside $1\sigma$)")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xlim(3.7, 16.8)
    ax1.set_ylim(-15.0, 2.5)
    ax1.set_xlabel(r"Dimensionless Relaxation Rate $c_\omega = \omega_0 / \bar{\omega}_{\mathrm{ff}}$")
    ax1.set_ylabel(r"Six-Block $\Delta Q_6$ vs. Flat $\Lambda$CDM")
    ax1.set_title(r"(a) Full 6D Relaxation-Rate Profile $\Delta Q_6(c_\omega)$")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.8)

    # Panel (b): Converged full 6D Component Ablations relative to Flat LCDM
    no_atom_k = J["T6_BAO_no_Matom"]["fast"]["pars"]["kappa"]
    items = [
        ("Canonical\n$M_{\\rm cool}(z)$",  cl_q6 - lcdm_q6,                                    TEAL),
        ("Const.\n$10^8\\,M_\\odot$",       J["T6_BAO_M1e8"]["fast"]["Q6_bao"] - lcdm_q6,       ORANGE),
        ("Const.\n$10^9\\,M_\\odot$",       J["T6_BAO_M1e9"]["fast"]["Q6_bao"] - lcdm_q6,       NAVY),
        ("Const.\n$10^{10}\\,M_\\odot$",    J["T6_BAO_M1e10"]["fast"]["Q6_bao"] - lcdm_q6,      CRIMSON),
        (f"No $M_{{\\rm atom}}$\n($\\hat\\kappa={no_atom_k:.2f}$)", J["T6_BAO_no_Matom"]["fast"]["Q6_bao"] - lcdm_q6, NAVY),
        ("Linear\n$\\mathcal{O}(p)=p$",     J["T6_BAO_linear_O"]["fast"]["Q6_bao"] - lcdm_q6,   CRIMSON),
        ("$\\beta = 0$\n(const. $W$)",      J["T6_BAO_beta0"]["fast"]["Q6_bao"] - lcdm_q6,      ORANGE),
        ("$\\beta = 2$\n($v_{\\rm circ}^2$)", J["T6_BAO_beta2"]["fast"]["Q6_bao"] - lcdm_q6,    NAVY),
    ]
    cats = [x[0] for x in items]
    vals = [x[1] for x in items]
    cols = [x[2] for x in items]
    x = np.arange(len(cats))
    bars = ax2.bar(x, vals, color=cols, width=0.64, alpha=0.9)
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.axhline(vals[0], color=TEAL, ls=":", lw=1.0, alpha=0.7)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v - 0.35, f"{v:+.2f}", ha="center", va="top", fontsize=6.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=6.6)
    ax2.set_ylim(min(vals) - 2.4, 1.8)
    ax2.set_ylabel(r"Full 6D Refitted $\Delta Q_6$ vs. Flat $\Lambda$CDM")
    ax2.set_title(r"(b) Full 6D Component & $\beta$ Ablations ($10^{11}, 10^{12}\,M_\odot$: $+416, +2494$)")
    ax2.grid(axis="y", alpha=0.22)

    save_fig(fig, "fig_v4_5_omega0_and_ablations")


def make_fig7():
    """Figure 7: (a) Fine 10-point 7-Parameter Nested (Lambda, kappa) Test of Lambda_eff = 0;
    (b) Directly BAO- and AP-Targeted 6D Condensation Mass log10(M_c / M_sun) vs Hydro Scale (F6, F7)."""
    naud = json.loads((RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").read_text())
    J = naud["jobs"]
    P = naud["profile_intervals"]
    cl_q6 = float(c_lock["Q6_fast"])
    lc_q6 = float(canon["LCDM_locked"]["Q6_fast"])
    cl_ap = float(J["OPT_CL_AP"]["fast"]["Q6_ap"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), constrained_layout=True)

    # Panel (a): Fine 10-point Nested (Lambda, kappa) profile + Flat LCDM endpoint
    oml_p = P["Omega_Lambda_BAO"]
    om_lcdm = 1.0 - (canon["physical_LCDM"]["wb"] + canon["physical_LCDM"]["wc"] + 0.06 / 93.14) / ((canon["LCDM_locked"]["H0"] / 100.0) ** 2)
    om_x = np.array(oml_p["x_grid"] + [om_lcdm], dtype=float)
    q_bao = np.array(oml_p["q_grid"] + [lc_q6], dtype=float)
    sp_bao = CubicSpline(om_x, q_bao)
    om_g = np.linspace(om_x[0], om_x[-1], 600)
    q_min = float(oml_p["q_min"])
    dq_bao = q_bao - q_min
    sig_from_0 = math.sqrt(max(0.0, float(oml_p["dq_at_ref"])))

    ax1.axhspan(0.0, 1.0, color="#DCE9F5", alpha=0.55, label=r"$1\sigma$ ($\Delta Q_6 \leq 1$)")
    ax1.axhspan(1.0, 4.0, color="#EEF4FA", alpha=0.45, label=r"$2\sigma$ ($\Delta Q_6 \leq 4$)")
    ax1.plot(om_g, sp_bao(om_g) - q_min, "-", color=NAVY, lw=2.2,
             label=rf"DESI DR2 BAO: $\hat{{\Omega}}_\Lambda = {oml_p['x_min']:+.3f}^{{+{oml_p['err_plus']:.3f}}}_{{-{oml_p['err_minus']:.3f}}}$ (${sig_from_0:.2f}\sigma$ from $0$)")
    ax1.plot(om_x, dq_bao, "o", color=NAVY, ms=5.0)
    ax1.axvline(0.0, color=TEAL, ls="-.", lw=1.6, label=r"Pure Cosmic Levity ($\Lambda_{\mathrm{eff}} \equiv 0$)")
    ax1.axvline(om_lcdm, color=SLATE, ls=":", lw=1.3,
                label=rf"Flat $\Lambda$CDM ($\kappa=0$, $+{oml_p['lcdm_dq_above_min']:.1f}$, ${oml_p['lcdm_local_sigma']:.2f}\sigma$ local)")
    ax1.set_xlim(-0.29, 0.74)
    ax1.set_ylim(-0.4, max(18.5, float(dq_bao.max()) + 2.5))
    ax1.set_xlabel(r"Bare Cosmological Constant Density $\Omega_\Lambda$ (7-Parameter Nested Model)")
    ax1.set_ylabel(r"Profile $\Delta Q_6(\Omega_\Lambda) = Q_6(\Omega_\Lambda) - Q_{6,\min}$")
    ax1.set_title(r"(a) Direct Nested Test of $\Lambda_{\mathrm{eff}} = 0$ in $(\Lambda, \kappa)$ Space")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=6.7)

    # Panel (b): Directly BAO- and AP-targeted Condensation Mass log10(M_c / M_sun)
    pmb, pma = P["log10_Mc_BAO"], P["log10_Mc_AP"]
    lm_x = np.array(pmb["x_grid"], dtype=float)
    q_mb = np.array(pmb["q_grid"], dtype=float)
    q_ma = np.array(pma["q_grid"], dtype=float)
    from scipy.interpolate import PchipInterpolator
    sp_mb = PchipInterpolator(lm_x, q_mb)
    sp_ma = PchipInterpolator(lm_x, q_ma)
    lm_g = np.linspace(8.0, 10.0, 600)

    ax2.axvspan(math.log10(1.0e9), math.log10(2.5e9), color="#F7EBD2", alpha=0.75,
                label=r"Cosmic-Noon hydro $M_c(z\approx 1\mathrm{-}2) \in [1.0, 2.5]\times 10^9\,M_\odot$")
    ax2.axhspan(0.0, 1.0, color="#DCE9F5", alpha=0.50)
    ax2.plot(lm_g, sp_mb(lm_g) - pmb["q_min"], "-", color=NAVY, lw=2.2,
             label=rf"DESI DR2 BAO: $\log_{{10}}(M_c/M_\odot) = {pmb['x_min']:.2f}^{{+{pmb['err_plus']:.2f}}}_{{-{pmb['err_minus']:.2f}}}$")
    ax2.plot(lm_x, q_mb - pmb["q_min"], "o", color=NAVY, ms=5.5)
    ax2.plot(lm_g, sp_ma(lm_g) - pma["q_min"], "--", color=CRIMSON, lw=1.9,
             label=rf"+ July 2026 Ly$\alpha$ AP: $\log_{{10}}(M_c/M_\odot) = {pma['x_min']:.2f}^{{+{pma['err_plus']:.2f}}}_{{-{pma['err_minus']:.2f}}}$")
    ax2.plot(lm_x, q_ma - pma["q_min"], "s", color=CRIMSON, ms=5.0)
    # Exact like-for-like evolving M_cool(z) offset against the directly AP-targeted constant-M_c minimum!
    ap_ev_adv = cl_ap - float(pma["q_min"])
    ax2.axhline(ap_ev_adv, color=TEAL, ls="-.", lw=1.4,
                label=rf"Evolving $M_{{\rm cool}}(z)$ on Ly$\alpha$ AP ($\Delta Q_6 = {ap_ev_adv:+.2f}$ vs. const-$M_c$ min)")
    ax2.set_xlim(7.92, 10.08)
    ax2.set_ylim(min(-2.5, ap_ev_adv - 0.8), 9.5)
    ax2.set_xlabel(r"Constant Threshold Mass $\log_{10}(M_c / M_\odot)$ (Full 6D Refit)")
    ax2.set_ylabel(r"Profile $\Delta Q_6(M_c)$ Relative to Constant-$M_c$ Minimum")
    ax2.set_title(r"(b) Cosmological Measurement of Condensation Scale $M_c$")
    ax2.grid(alpha=0.22)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.7)

    save_fig(fig, "fig_v4_7_nested_lambda_and_mc")


def make_fig6():
    """Robustness across M_cool bracket & all 4 hydro suites + far-future Radau stability."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 4.0), gridspec_kw={"width_ratios": [1.26, 1.0]}, constrained_layout=True
    )

    naud = json.loads((RECEIPTS / "V40_K6_COMPLETE_N_AUDITS.json").read_text())
    J = naud["jobs"]
    lcdm_q6 = float(canon["LCDM_locked"]["Q6_fast"])
    cl_q6 = float(c_lock["Q6_fast"])
    cats = [
        "$0.5\\times$\n$M_{\\rm cool}$",
        "$1.0\\times$\n$M_{\\rm cool}$",
        "$2.0\\times$\n$M_{\\rm cool}$",
        "Zero\n$z > 6$",
        "Okam.\n2008",
        "CAMELS\nTNG",
        "CAMELS\nAstrid",
        "CAMELS\nSIMBA",
    ]
    dqs = [
        J["T6_BAO_0p5x_Mcool"]["fast"]["Q6_bao"] - lcdm_q6,
        cl_q6 - lcdm_q6,
        J["T6_BAO_2p0x_Mcool"]["fast"]["Q6_bao"] - lcdm_q6,
        J["T6_BAO_zcut6"]["fast"]["Q6_bao"] - lcdm_q6,
        J["T6_BAO_hydro_Okamoto08"]["fast"]["Q6_bao"] - lcdm_q6,
        J["T6_BAO_hydro_TNG"]["fast"]["Q6_bao"] - lcdm_q6,
        J["T6_BAO_hydro_Astrid"]["fast"]["Q6_bao"] - lcdm_q6,
        J["T6_BAO_hydro_SIMBA"]["fast"]["Q6_bao"] - lcdm_q6,
    ]
    kaps = [
        J["T6_BAO_0p5x_Mcool"]["fast"]["pars"]["kappa"],
        float(pars["kappa"]),
        J["T6_BAO_2p0x_Mcool"]["fast"]["pars"]["kappa"],
        J["T6_BAO_zcut6"]["fast"]["pars"]["kappa"],
        J["T6_BAO_hydro_Okamoto08"]["fast"]["pars"]["kappa"],
        J["T6_BAO_hydro_TNG"]["fast"]["pars"]["kappa"],
        J["T6_BAO_hydro_Astrid"]["fast"]["pars"]["kappa"],
        J["T6_BAO_hydro_SIMBA"]["fast"]["pars"]["kappa"],
    ]
    cols = [NAVY, NAVY, NAVY, TEAL, CRIMSON, CRIMSON, CRIMSON, CRIMSON]
    x = np.arange(len(cats))
    bars = ax1.bar(x, dqs, color=cols, width=0.64, alpha=0.92)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.axvline(2.5, color=SLATE, ls="--", lw=0.85)
    ax1.axvline(3.5, color=SLATE, ls="--", lw=0.85)
    for b, v, kp in zip(bars, dqs, kaps):
        ax1.text(b.get_x() + b.get_width() / 2, v - 0.35, f"{v:+.2f}\n({kp:.3f})", ha="center", va="top", fontsize=6.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.2)
    ax1.set_ylim(-15.5, 2.2)
    ax1.set_ylabel(r"$\Delta Q_6$ vs. Flat $\Lambda$CDM (Equal $k = 6$)")
    ax1.set_title(r"(a) Six-Block Universality Across All 4 Hydro Suites ($\hat{\kappa}$ in parens)")
    ax1.text(1.0, 0.72, r"$M_{\rm cool}$ Bracket", ha="center", fontsize=7.5, fontweight="bold", color=NAVY)
    ax1.text(3.0, 0.72, r"Pre-Reio", ha="center", fontsize=7.3, fontweight="bold", color=TEAL)
    ax1.text(5.5, 0.72, r"All 4 Hydro $M_c(z)$ Suites", ha="center", fontsize=7.5, fontweight="bold", color=CRIMSON)
    ax1.grid(axis="y", alpha=0.22)

    # Panel (b): Far-future Radau integration to a = 1000 directly from repaired canonical background
    from scipy.integrate import solve_ivp
    wb, wc = float(pars["wb"]), float(pars["wc"])
    wm_tot = wb + wc + 0.06 / 93.14
    mass = v4h.M2_REF / 9.0
    W0, Wp0, q0, H0_u = float(rows_bg[-1, 0]), float(rows_bg[-1, 1]), float(rows_bg[-1, 2]), float(rows_bg[-1, 4])
    Y0 = Wp0 - H0_u * W0
    def rhs(N, st):
        W, Y, q = st
        a = math.exp(N); a2 = a * a
        hc = math.sqrt((mass * W) ** 2 + a2 * (wm_tot / (a ** 3) + q + 2.0 * mass * Y / a2))
        phi = -v4h.M2_REF * W / (3.0 * hc); dM = -phi
        q_N = 3.0 * dM * q
        p_de = -q - mass * 2.0 * hc * (1.0 - phi) * W / a2
        hcp = -0.5 * (hc * hc + 3.0 * a2 * p_de)
        Wp = Y + hc * W
        Wpp = (hcp + (4.0 - 3.0 * phi) * hc * hc) * W - 0.5 * a2 * (hc * q_N / mass)
        return [Wp / hc, (Wpp - hcp * W - hc * Wp) / hc, q_N]
    N_eval = np.linspace(0.0, math.log(1000.0), 80)
    sol = solve_ivp(rhs, (0.0, math.log(1000.0)), [W0, Y0, q0], t_eval=N_eval, method="Radau", rtol=1e-9, atol=1e-11)
    a_vals = np.exp(sol.t)
    subh, shear, wde, epsH = [], [], [], []
    for idx in range(len(sol.t)):
        a = a_vals[idx]; a2 = a * a; W, Y, q = sol.y[:, idx]
        hc = math.sqrt((mass * W) ** 2 + a2 * (wm_tot / (a ** 3) + q + 2.0 * mass * Y / a2))
        dM = v4h.M2_REF * W / (3.0 * hc); phi = -dM
        rho_d = q + mass * 2.0 * Y / a2
        p_d = -q - mass * 2.0 * hc * (1.0 - phi) * W / a2
        hcp = -0.5 * (hc * hc + 3.0 * a2 * p_d)
        subh.append(1.0 + dM); shear.append(3.0 + 2.0 * dM)
        wde.append(p_d / rho_d); epsH.append(hcp / (hc * hc) - 1.0)
    subh = np.array(subh); shear = np.array(shear); wde = np.array(wde); epsH = np.array(epsH)

    ax2.semilogx(a_vals, subh, "-", color=NAVY, lw=2.0,
                 label=rf"$1 + \delta_M(a)$ ($\min = +{subh.min():.3f} > 0$)")
    ax2.semilogx(a_vals, shear, "-", color=TEAL, lw=2.0,
                 label=rf"$3 + 2\delta_M(a)$ ($\min = +{shear.min():.3f} > 2$)")
    ax2.semilogx(a_vals, -wde, "--", color=ORANGE, lw=1.9, label=r"$-w_{\mathrm{eff}}(a) \to +1$ (de Sitter)")
    ax2.semilogx(a_vals, epsH, ":", color=CRIMSON, lw=1.9, label=r"$\varepsilon_H(a) < 0 \to 0^-$ ($\dot{H} < 0$)")
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_xlim(0.95, 1100)
    ax2.set_ylim(-0.8, 3.25)
    ax2.set_xlabel(r"Future scale factor $a$")
    ax2.set_ylabel(r"Background Stability Diagnostics")
    ax2.set_title(r"(b) Far-Future Evolution to GR de Sitter ($a \to 10^3$)")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), frameon=True, framealpha=0.94, fontsize=7.4)

    save_fig(fig, "fig_v4_6_robustness_and_future")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("All 7 repaired v4.0 (k=6) figures generated cleanly!")
