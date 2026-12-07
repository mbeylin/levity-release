#!/usr/bin/env python3
"""Generate all 4 publication-ready vector PDF + PNG figures for Cosmic Levity v3.0
directly from the live five-parameter background trajectory and repository JSON receipts.
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
RECEIPTS = REPO / "receipts"
FIG_DIR = REPO / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "native_class/k5_scalefree"))
from scalefree_history import trajectory

LOCKED_PARS = dict(
    wb=0.02219485,
    wc=0.11961612,
    logA=3.03775526,
    ns=0.96300341,
    tau=0.05256058,
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.2,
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

summary = json.loads((RECEIPTS / "TRACKB_WEYL3_AND_CE_CERTIFICATION_SUMMARY.json").read_text())
audit = json.loads((RECEIPTS / "TRACKB_WEYL3_EXTERNAL_AUDIT.json").read_text())
v3_checks = json.loads((RECEIPTS / "V3_VERIFICATION_CHECKS.json").read_text())
v32_audit = json.loads((RECEIPTS / "V32_LENSING_PREREIO_HYDRO_AUDIT.json").read_text())
v33_audit = json.loads((RECEIPTS / "V33_CAMELS_HYDRO_AND_LOCAL_GRAVITY_AUDIT.json").read_text())

N_bg, rows_bg, _ = trajectory("K5_Weyl3_Atom_Walther", LOCKED_PARS, locked_precision=False)
bg = dict(
    N=N_bg,
    rho=rows_bg[:, 7],
    p=rows_bg[:, 8],
    P_causal=rows_bg[:, 10],
    p_filter=rows_bg[:, 17],
    W_F=rows_bg[:, 19],
)


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def make_fig1():
    N = bg["N"]
    z = np.expm1(-N)
    mask = z <= 6.5
    zm = z[mask]
    pF = bg["p_filter"][mask]
    P = bg["P_causal"][mask]
    chi = 4.0 * P * (1.0 - P)
    WF = bg["W_F"][mask]
    rho = bg["rho"][mask]
    pr = bg["p"][mask]
    w = np.where(rho > 1e-12, pr / rho, -1.0)
    rho_norm = rho / float(bg["rho"][-1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

    ax1.plot(zm, pF, "--", color=ORANGE, label=r"Linear collapse $p_F(z)$")
    ax1.plot(zm, P, "-", color=NAVY, label=r"Cattaneo order $P(z)$")
    ax1.plot(zm, chi, "-", color=TEAL, label=r"Susceptibility $\chi(P) = 4P(1-P)$")
    ax1.axvline(1.049, color=TEAL, ls=":", lw=1.1, alpha=0.8)
    ax1.text(1.30, 0.97, r"$z_{\rm pk}=1.05$", color=TEAL, fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax1.set_xlim(0, 6.0)
    ax1.set_ylim(0, 1.06)
    ax1.set_xlabel(r"Redshift $z$")
    ax1.set_ylabel(r"Order / Susceptibility")
    ax1.set_title(r"Baryonic Cosmic-Web Transition ($k = 5$)")
    ax1.grid(alpha=0.22)
    ax1b = ax1.twinx()
    ax1b.plot(zm, WF, "-.", color=PURPLE, lw=1.3, alpha=0.85, label=r"$W_F = \Theta R_{F,\mathrm{phys}}/v_{\mathrm{atom}}$")
    ax1b.set_ylabel(r"Dimensionless rate $W_F(z)$", color=PURPLE)
    ax1b.tick_params(axis="y", colors=PURPLE)
    ax1b.set_ylim(0, 3.2)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.92)

    m2 = zm <= 2.2
    ax2.plot(zm[m2], w[m2], "-", color=NAVY, label=r"$w_{\mathrm{eff}}(z)$")
    ax2.axhline(-1.0, color=SLATE, ls="--", lw=1.0, label=r"$\Lambda$CDM ($w \equiv -1$)")
    ax2.axvline(0.432, color=ORANGE, ls=":", lw=1.1)
    ax2.set_xlim(0, 2.1)
    ax2.set_ylim(-1.78, -0.76)
    ax2.set_xlabel(r"Redshift $z$")
    ax2.set_ylabel(r"Effective equation of state $w_{\mathrm{eff}}(z)$", color=NAVY)
    ax2.tick_params(axis="y", colors=NAVY)
    ax2.set_title(r"Late-Time Expansion Turnover ($w_{\mathrm{eff}}(0) = -0.853$)")
    ax2.grid(alpha=0.22)

    ax2b = ax2.twinx()
    ax2b.plot(zm[m2], rho_norm[m2], "-", color=CRIMSON, lw=1.7, label=r"$\rho_{\mathrm{eff}}(z)/\rho_{\mathrm{eff}}(0)$")
    ax2b.set_ylabel(r"Normalized $\rho_{\mathrm{eff}}(z)/\rho_{\mathrm{eff}}(0)$", color=CRIMSON)
    ax2b.tick_params(axis="y", colors=CRIMSON)
    ax2b.set_ylim(0.55, 1.18)
    ax2b.annotate(r"$+8.76\%$ peak ($z=0.432$)", xy=(0.432, 1.0876), xytext=(0.78, 1.135),
                  arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9), color=CRIMSON, fontsize=8.3)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.92)

    save_fig(fig, "fig_v3_1_web_and_expansion")


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

    xi_map = audit["exact_background_diagnostics"]["Xi_exact"]
    zs = np.array([float(k.split("=")[1]) for k in xi_map.keys()])
    xis = np.array(list(xi_map.values()))
    m = zs <= 3.1
    ax1.plot(zs[m], xis[m], "-", color=NAVY, lw=2.1, label=r"Cosmic Levity baseline ($\Xi(1)=0.878$)")

    cold_row = next(r for r in summary["locked_rows"] if r["tag"] == "K5_Weyl3_Atom_ColdNoFloor_first")
    xi_cold_approx = 1.0 - (1.0 - xis[m]) * ((1.0 - cold_row["Xi1"]) / (1.0 - xis[zs == 1.0][0]))
    ax1.fill_between(zs[m], xis[m], xi_cold_approx, color=TEAL, alpha=0.22, label=r"Warm-to-cold pre-reio band ($0.878$–$0.890$)")
    ax1.axhline(1.0, color=SLATE, ls="--", lw=1.1, label=r"General Relativity ($\Xi \equiv 1$)")

    ax1.errorbar([1.0], [1.001], yerr=[[1.001 - 0.834], [1.258 - 1.001]], fmt="o", color=ORANGE,
                 capsize=4, ms=5, label=r"LVK GWTC-4.0 (icarogw dark, 68% CI)")
    ax1.errorbar([1.06], [0.8776], yerr=[[0.008], [0.008]], fmt="s", color=CRIMSON,
                 capsize=3, ms=4.5, label=r"ET + EM forecast ($\sigma \simeq 0.8\%$)")
    ax1.set_xlim(0, 3.0)
    ax1.set_ylim(0.80, 1.28)
    ax1.set_xlabel(r"Redshift $z$")
    ax1.set_ylabel(r"$\Xi(z) = d_L^{\mathrm{GW}}(z)/d_L^{\mathrm{EM}}(z)$")
    ax1.set_title(r"Parameter-Free Standard-Siren Prediction ($c_T \equiv c$)")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)

    labels = ["CamSpec\nPR4", "low-$\\ell$\nTT", "low-$\\ell$\nEE", "ACT×Plk\n3×2pt", "DESI\nDR2", "DES-\nDovekie", "Total\n6-block", "No-SN\n5-block", "Pan+\n6-block", "Union3\n6-block"]
    vals = [-3.89, +1.04, -1.56, -0.02, -3.55, -4.68, -12.66, -7.99, -10.02, -13.14]
    colors = [NAVY if v < 0 else CRIMSON for v in vals[:6]] + [TEAL, PURPLE, TEAL, TEAL]
    x = np.arange(len(labels))
    bars = ax2.bar(x, vals, color=colors, width=0.68, alpha=0.9)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.axvline(5.5, color=SLATE, ls="--", lw=0.9)
    for b, v in zip(bars, vals):
        va = "top" if v < 0 else "bottom"
        dy = -0.35 if v < 0 else 0.25
        ax2.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.2f}", ha="center", va=va, fontsize=7.3, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.4)
    ax2.set_ylim(-15.5, 3.0)
    ax2.set_ylabel(r"$\Delta Q$ vs. Locked Flat $\Lambda$CDM")
    ax2.set_title(r"Multi-Block Concordance & Locked Catalog Swaps")
    ax2.grid(axis="y", alpha=0.22)

    save_fig(fig, "fig_v3_2_sirens_and_blocks")


def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

    pts = audit["fs8_per_datum"]
    z_spec = [d["z"] for d in pts if d["in_spec"]]
    y_spec = [d["obs"] for d in pts if d["in_spec"]]
    e_spec = [d["err"] for d in pts if d["in_spec"]]
    z_pv = [d["z"] for d in pts if not d["in_spec"]]
    y_pv = [d["obs"] for d in pts if not d["in_spec"]]
    e_pv = [d["err"] for d in pts if not d["in_spec"]]

    z_all = np.array([d["z"] for d in pts])
    ord_z = np.argsort(z_all)
    fs8_lcdm = np.array([d["LCDM_locked"]["fs8"] for d in pts])[ord_z]
    fs8_w3 = np.array([d["K5_Weyl3_Atom_Walther"]["fs8"] for d in pts])[ord_z]

    ax1.plot(z_all[ord_z], fs8_lcdm, "--", color=SLATE, lw=1.6, label=r"Flat $\Lambda$CDM (7-pt BOSS-cov $\chi^2=6.52$)")
    ax1.plot(z_all[ord_z], fs8_w3, "-", color=NAVY, lw=2.0, label=r"Cosmic Levity (7-pt BOSS-cov $\chi^2=6.02$)")
    ax1.errorbar(z_spec, y_spec, yerr=e_spec, fmt="o", color=TEAL, capsize=3, ms=5, label=r"7 spectroscopic RSD bins")
    ax1.errorbar(z_pv, y_pv, yerr=e_pv, fmt="^", color=ORANGE, capsize=3, ms=5, alpha=0.85, label=r"Low-$z$ peculiar velocities (4 pts)")
    ax1.set_xlim(-0.02, 1.60)
    ax1.set_ylim(0.20, 0.65)
    ax1.set_xlabel(r"Redshift $z$")
    ax1.set_ylabel(r"$f\sigma_8(z)$")
    ax1.set_title(r"Linear Growth Rate vs. External RSD & PV")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    rows0 = v3_checks["check_1_exact_table5"]["mg_grid"]["z=0.0"]
    ks = np.array([r["k_Mpc_inv"] for r in rows0])
    dmu25 = np.abs(np.array([r["mu_abs_cE0p25"] for r in rows0]) - 1.0)
    dsig25 = np.abs(np.array([r["Sigma_abs_cE0p25"] for r in rows0]) - 1.0)
    dmu00 = np.abs(np.array([r["mu_abs_cE0p00"] for r in rows0]) - 1.0)
    dsig00 = np.abs(np.array([r["Sigma_abs_cE0p00"] for r in rows0]) - 1.0)

    ax2.loglog(ks, dmu25, "o-", color=NAVY, label=r"$|\mu_{\mathrm{abs}} - 1|$ ($c_E = 0.25$)")
    ax2.loglog(ks, dmu00, "s--", color=ORANGE, lw=1.4, label=r"$|\mu_{\mathrm{abs}} - 1|$ ($c_E = 0.00$)")
    ax2.loglog(ks, np.maximum(dsig25, 1e-6), "^-", color=TEAL, label=r"$|\Sigma_{\mathrm{abs}} - 1|$ ($c_E = 0.25$)")
    ax2.loglog(ks, np.maximum(dsig00, 1e-6), "v:", color=PURPLE, lw=1.3, label=r"$|\Sigma_{\mathrm{abs}} - 1|$ ($c_E = 0.00$)")
    k_ref = np.array([0.003, 0.2])
    ax2.loglog(k_ref, 1.1e-5 * (0.1 / k_ref) ** 2, ":", color=SLATE, lw=1.0, label=r"$\propto k^{-2}$ causal suppression")
    ax2.set_xlabel(r"Comoving wavenumber $k\ [\mathrm{Mpc}^{-1}]$")
    ax2.set_ylabel(r"Absolute GR Deviation at $z = 0$")
    ax2.set_title(r"Subhorizon GR Recovery & $c_E$ Horizon Action")
    ax2.set_ylim(5e-7, 4e-1)
    ax2.grid(True, which="both", alpha=0.2)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    save_fig(fig, "fig_v3_3_mg_and_rsd")


def make_fig4():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 4.0), gridspec_kw={"width_ratios": [1.22, 1.0]}, constrained_layout=True
    )

    hl = v32_audit["headline_summary_locked_precision"]
    hl33 = v33_audit["headline_summary"]
    cats = [
        "$0.5\\times$\n$M_F$",
        "$1.0\\times$\n$M_F$",
        "$2.0\\times$\n$M_F$",
        "Cold\nIGM",
        "Cold+\n$v_{bc}$",
        "$10^4\\,\\mathrm{K}$\nAtom",
        "Okam.\n2008",
        "CAMELS\nTNG",
        "CAMELS\nAstrid",
    ]
    dqs = [
        -13.09,
        -12.66,
        -10.19,
        -12.76,
        float(hl["dQ6_ColdVbc_k5_locked"]),
        float(hl["dQ6_AtomicCool_k5_locked"]),
        float(hl["dQ6_PureOkamoto08_k5_locked"]),
        float(hl33["CAMELS_IllustrisTNG_k5_locked_dQ6"]),
        float(hl33["CAMELS_Astrid_k5_locked_dQ6"]),
    ]
    cols = [NAVY, NAVY, NAVY, TEAL, TEAL, TEAL, CRIMSON, CRIMSON, CRIMSON]
    x = np.arange(len(cats))
    bars = ax1.bar(x, dqs, color=cols, width=0.64, alpha=0.92)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.axvline(2.5, color=SLATE, ls="--", lw=0.85)
    ax1.axvline(5.5, color=SLATE, ls="--", lw=0.85)
    for b, v in zip(bars, dqs):
        ax1.text(b.get_x() + b.get_width() / 2, v - 0.35, f"{v:+.2f}", ha="center", va="top", fontsize=7.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.2)
    ax1.set_ylim(-15.5, 2.2)
    ax1.set_ylabel(r"$\Delta Q_6$ vs. Flat $\Lambda$CDM (Locked $k=5$)")
    ax1.set_title(r"All-Locked $k=5$ ($\kappa\equiv 1$) $M_F$, Pre-Reio & Hydro Suite")
    ax1.text(1.0, 0.72, r"$M_F$ Bracket", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
    ax1.text(4.0, 0.72, r"Pre-Reio IGM", ha="center", fontsize=7.6, fontweight="bold", color=TEAL)
    ax1.text(7.0, 0.72, r"Hydro $M_c(z)$", ha="center", fontsize=7.6, fontweight="bold", color=CRIMSON)
    ax1.grid(axis="y", alpha=0.22)

    snaps = audit["future_radau_stability_a1000"]["held_T6000"]["snapshots"]
    a_vals = np.array([float(k.split("=")[1]) for k in snaps.keys()])
    subh = np.array([v["subhorizon_1_plus_dM"] for v in snaps.values()])
    shear = np.array([v["shear_3_plus_2dM"] for v in snaps.values()])
    wde = np.array([v["w_DE"] for v in snaps.values()])
    epsH = np.array([v["eps_H"] for v in snaps.values()])

    ax2.semilogx(a_vals, subh, "o-", color=NAVY, label=r"$1 + \delta_M(a)$ ($\min = +0.638 > 0$)")
    ax2.semilogx(a_vals, shear, "s-", color=TEAL, label=r"$3 + 2\delta_M(a)$ ($\min = +2.277 > 2$)")
    ax2.semilogx(a_vals, -wde, "^--", color=ORANGE, label=r"$-w_{\mathrm{eff}}(a) \to +1$ (de Sitter)")
    ax2.semilogx(a_vals, epsH, "v:", color=CRIMSON, label=r"$\varepsilon_H(a) < 0 \to 0^-$ ($\dot{H} < 0$)")
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_xlim(0.95, 1100)
    ax2.set_ylim(-0.8, 3.25)
    ax2.set_xlabel(r"Future scale factor $a$")
    ax2.set_ylabel(r"Background Stability Diagnostics")
    ax2.set_title(r"Far-Future Background Evolution to GR de Sitter")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), frameon=True, framealpha=0.94, fontsize=7.6)

    save_fig(fig, "fig_v3_4_robustness_and_future")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 v3.0 figures generated cleanly!")
