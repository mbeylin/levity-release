# Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24583864.svg)](https://doi.org/10.5281/zenodo.24583864)

**Author:** Mark Beylin (Independent Researcher)  
**Date:** November 28, 2026  
**Public Release:** `v3.0` (`https://github.com/mbeylin/levity-release`)  
**Zenodo All-Versions Concept DOI:** https://doi.org/10.5281/zenodo.24583864  
**Preprint PDF:** [`paper/cosmic_levity_paper.pdf`](paper/cosmic_levity_paper.pdf) (REVTeX 4.2, 22 pages, 66 references)  
**Canonical Markdown:** [`paper/cosmic_levity_paper.md`](paper/cosmic_levity_paper.md)  
**LaTeX Source:** [`paper/cosmic_levity_paper.tex`](paper/cosmic_levity_paper.tex)

This repository is the self-contained, path-independent reproducibility package for **Cosmic Levity (Public Release `v3.0`)**. Anyone cloning this repository can immediately validate the complete five-parameter modeling chain—from background integration, synchronous-gauge covariance, general Gnedin filtering, gravitational-wave propagation, and far-future de Sitter stability to live bundled-data likelihoods, native `CLASS` perturbation transfers, publication figures, and REVTeX 4.2 PDF compilation.

---

## Core Proposal & Headline Results (`v3.0`, Five Parameters, Zero Dark-Energy Parameters)

**Cosmic Levity** proposes that late-time cosmic acceleration is the causal, horizon-scale geometric counterpart to the irreversible emergence of macroscopic cosmic structure. Setting the cosmological constant strictly to zero ($\Lambda_{\rm eff} = 0$) while preserving exact covariant matter conservation ($\nabla^\mu T_{\mu\nu}^{\rm mat} = 0$), constant local atomic clocks, and an unmodified scalar Planck mass ($M_{\rm eff}^2 = 1$), we construct a concrete **five-parameter** realization—**one fewer free parameter than six-parameter flat $\Lambda$CDM**, with no fitted dark-energy amplitude and no fitted infrared mass scale $M_{\rm RT}$.

Ordinary baryonic gas collapsing into the cosmic web (tracked by the Doroshkevich–Lee–Shandarin one-axis collapse fraction $p_F$ smoothed at the linear **Gnedin (2000) baryon filtering mass $M_F(z)$** anchored to Ly$\alpha$-forest IGM temperatures; Walther 2018; Walther et al. 2019) dynamically charges a causally transported geometric relaxation scalar $q$ scaled against hydrogen's atomic velocity dispersion ($v_{\rm atom} = \sqrt{\mathrm{Ry}/m_p} = 36.10\,\mathrm{km\,s^{-1}}$) and regulated by a self-limiting geometric memory vector $A_\mu$ with Weyl weight $w = 3$ and Weyl-electric regulator $(c_E, \alpha_D) \equiv (1/4, 1/2)$:

$$G_{\mu\nu} + g_{\mu\nu} q - \bigl(\nabla_\mu A_\nu + \nabla_\nu A_\mu - g_{\mu\nu}\nabla_\alpha A^\alpha\bigr) + \bigl(A_\mu A_\nu - g_{\mu\nu} A_\alpha A^\alpha\bigr) + c_E\bigl(\hat{u}_\mu E_\nu + \hat{u}_\nu E_\mu\bigr) = 8\pi G\,T_{\mu\nu}^{\rm mat},$$

$$u_m^\mu\bigl(\nabla_\mu - 3 A_\mu\bigr)q + \nabla_\mu J_Q^\mu = \kappa\,\frac{8\pi G\rho_b}{3}\,\frac{\Theta R_{F,\rm phys}}{v_{\rm atom}}\,\chi(P)\,\bigl[u_m^\mu\nabla_\mu P\bigr]_+, \qquad \kappa \equiv 1, \quad \chi(P) = 4P(1 - P).$$

### Locked Six-Block Native `CLASS` Results (`N_6 = 11,875`, `ln N_6 = 9.3822`)
Evaluated natively in modified `CLASS v3.3.3` (`qb_class_scalefree`, `sf_mode == 12`, $c_E = 0.25$, $\alpha_D = 0.5$) across six non-overlapping datasets (`Planck PR4 CamSpec` + `Commander lowTT` + `SimAll lowEE` + `ACT/Planck × unWISE 3×2pt` + `DESI DR2 BAO` + `DES-Dovekie 1,820 SNe`):

- **Fit & model selection vs. six-parameter flat $\Lambda$CDM ($Q_6 = 12686.72$):**
  - **$Q_6 = 12674.06$** (**$\Delta Q_6 = -12.66$**), hybrid nuisance-marginalized **$Q_{6,\rm marg} = 12723.24$** (**$\Delta Q_{6,\rm marg} = -12.89$**), two-start locked spread $0.004\,Q$.
  - **Raw $\Delta\mathrm{BIC}_6 = -22.05$** ($-22.27$ marg); **$-21.34$** / **$-19.97$** with Gaussian ($\sigma = \ln 2$: $+0.71$) / wider log-uniform ($[1/8, 16]$: $+2.08$) filtering-mass Laplace charges; **$-12.34$ to $-14.54$** (Gaussian) or **$-10.97$ to $-13.16$** (log-uniform) under explicit 30-candidate charging-law and weight-selection trial charges.
- **Exact Table 7 locked five-parameter tuple:**
  - $\omega_b = 0.02219485$, $\omega_c = 0.11961612$, $\ln(10^{10} A_s) = 3.03775526$, $n_s = 0.96300341$, $\tau_{\rm reio} = 0.05256058$.
  - **Parameter-free predictions:** $H_0 = 67.610\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$ (spanning $67.3\text{--}67.9$ across $M_F$ and IGM thermal brackets), $w_{\rm eff}(0) = -0.853$, $w_{\rm eff} = -1$ crossing and $+8.76\%$ relaxation-density peak at $z = 0.432$, acceleration onset at $z = 0.757$, and standard-siren distance ratio **$\Xi(1) = 0.8776$** ($c_T \equiv c$; native plateau $\Xi(10) = 0.8566$, finite-$z \le 3$ template $\Xi_0 = 0.847, n = 2.20$, LVK flat-$\Lambda$CDM $c_M = -0.582$).
- **Key robustness & external checks:**
  - **Locked-endpoint catalog swaps:** Pantheon+ ($\Delta Q_6 = -10.02$), Union3 ($-13.14$), and supernova-free 5-block data ($-7.99$).
  - **General growth-dependent Gnedin (2000) filtering ODE:** Shifts $M_F(0)$ by $-20.5\%$ while self-compensating to $H_0 = 67.58$ and $\Delta Q_6 = +0.026$ ($\Delta Q_6 = -12.63$ vs. $\Lambda$CDM).
  - **Pre-reionization IGM thermal suite:** Strictly locked $k = 5$ ($\kappa \equiv 1$) succeeds on both post-reionization ($-12.66$) and unheated cold pre-reionization gas ($-12.76$); floating $\kappa$ ($k = 6$) spans $\hat{\kappa} \in [0.907, 1.029]$ with $\Delta Q_6 \in [-12.31, -13.03]$ across all four histories.
  - **External growth & scalar-sector GR recovery:** BOSS-covariance 7-pt RSD $\chi^2 = 6.02$ vs. $\Lambda$CDM $6.52$ (non-overlapping 6-pt: $5.53$ vs. $6.07$); exact field-interpolated Table 5 gives $|\Sigma - \mu(1+\eta)/2| = 2.2\times 10^{-16}$ with subhorizon deviations $\sim 10^{-5}$ at $k = 0.1\,\mathrm{Mpc}^{-1}$ and $\sim 10^{-3}$ at $k = 0.01\,\mathrm{Mpc}^{-1}$.
  - **Far-future background evolution ($a = 1 \to 1000$):** Stiff `Radau` integration stays strictly ghost/anti-damping free ($\min(1+\delta_M) = +0.638 > 0$, $\min(3+2\delta_M) = +2.277 > 2$, $\varepsilon_H < 0 \to 0^-$) and relaxes smoothly toward General-Relativistic de Sitter ($w_{\rm eff}(1000) = -0.987$, $\delta_M(1000) = -0.012$).

---

## Quickstart: Immediate Clean-Checkout Validation

### 1. Install Dependencies & Run Full Modeling-Chain Verifier (~30–45 s, No `CLASS` Compile Needed)
```bash
pip install -r requirements.txt
python reproduce.py quick
```
`reproduce.py quick` runs seven live end-to-end checks directly from the Table 7 five-parameter tuple using only `numpy`, `scipy`, `classy`, and the bundled public datasets in `data/`:
1. Locked five-parameter background integration ($H_0$, $w_{\rm eff}(0)$, $z_{\rm pk}$, $z_{w=-1}$, $\Xi(1)$, Bianchi $< 10^{-8}$, strict active-branch monotonicity $\min_{z\le 30}\bar{P}' > 0$).
2. Pure synchronous-gauge residual time-shift tests on `table.bin` and the Weyl-3 charging + $c_E$ regulator equations.
3. Direct `tensor.h` gravitational-wave propagation ODE vs. exact $\Xi(z)$ integral (`< 1e-6`), $z \le 3$ template error, $\Xi(10)$, and LVK $c_M$.
4. Exact general growth-dependent Gnedin (2000) filtering ODE coupled to the accelerating background.
5. Stiff implicit `Radau` far-future integration to $a = 1000$.
6. Live 3-block bundled-data comparison on DESI DR2 + DES-Dovekie, Union3, and No-SN vs. flat $\Lambda$CDM.
7. Exact Cattaneo lag ($7/24$), CODATA $v_{\rm atom}$, BOSS-covariance 7-pt / 6-pt RSD, and dual-prior Laplace charges.

### 2. Instant Receipt Cross-Check (<1 s, Python Standard Library Only)
```bash
python reproduce.py receipts
```
Cross-checks every machine-readable `v3.0` JSON receipt in `receipts/` against the headline numbers reported in `paper/cosmic_levity_paper.md`.

### 3. Build Native `CLASS` Binary (`qb_class_scalefree`) & Reproduce Table 5 Perturbation Transfers
Follow [`native_class/BUILD_CLASS.md`](native_class/BUILD_CLASS.md) to build `qb_class_scalefree` (`sf_mode == 12`, $c_E = 0.25$, $\alpha_D = 0.5$) and `gr_class` from pinned upstream `mochi_class_public` commit `2b0b16e4601effe416714ad330d2ee8cad289e4c`, then run:
```bash
python reproduce.py mg
```

### 4. Regenerate All 4 Publication Vector Figures & Recompile the 22-Page REVTeX 4.2 PDF
```bash
python paper/generate_v3_figures.py
node paper/build_revtex_pdf.mjs
```

---

## Repository Layout

```text
levity-release/
├── README.md
├── requirements.txt                              # Python dependencies (numpy, scipy, classy, matplotlib)
├── reproduce.py                                  # Clean-checkout v3.0 verifier (`quick`, `mg`, `receipts`)
├── paper/
│   ├── cosmic_levity_paper.pdf                   # Compiled v3.0 REVTeX 4.2 preprint (22 pages, 66 refs)
│   ├── cosmic_levity_paper.tex                   # Generated REVTeX 4.2 LaTeX source
│   ├── cosmic_levity_paper.md                    # Canonical v3.0 Markdown manuscript (incl. Appendix A)
│   ├── build_revtex_pdf.mjs                      # Cross-platform Markdown -> REVTeX 4.2 -> PDF compiler
│   ├── generate_v3_figures.py                    # Live v3.0 vector figure generator (Figures 1-4)
│   ├── figures/                                  # fig_v3_{1..4}_*.{pdf,png} (+ archived v1/v2 figures)
│   └── COSMIC_LEVITY_SUPPLEMENT.md               # Archived v1/v2 companion supplement
├── native_class/
│   ├── BUILD_CLASS.md                            # Pinned upstream mochi_class_public build guide (v3.0 primary)
│   ├── k5_scalefree/                             # v3.0 five-parameter engine & standalone CLASS patcher
│   │   ├── scalefree_history.py                  # Exact k=5 background, general Gnedin support, table.bin builder
│   │   ├── scalefree_models.py                   # Five-parameter & pre-reionization IGM model registry
│   │   └── build_scalefree_pert_engine.py        # Standalone patcher -> qb_class_scalefree & gr_class
│   ├── rt.h, table.h, tensor.h                   # Nonlocal background/perturbation/tensor CLASS C hooks
│   ├── k6_causal/, k6_quadcap/, k6_jeans/        # Archived v2.x six-parameter fixed-M_RT harnesses
│   └── ... (six-block likelihood specs, seeds & historical benchmarks)
├── receipts/                                     # Sanitized machine-readable JSON receipts (zero host paths)
│   ├── CE_HYPERBOLIC_AND_WEYL3_GATE.json         # Pre-flight Weyl-3 gauge & c_E hyperbolicity gate
│   ├── TRACKB_WEYL3_AND_CE_CERTIFICATION_SUMMARY.json  # Locked 6-block Q6, M_F bracket, 4 IGM histories, weights
│   ├── TRACKB_WEYL3_EXTERNAL_AUDIT.json          # LVK GWTC-4.0, RSD, PV, S8, H0, SN swaps, Radau a=1000
│   ├── V3_VERIFICATION_CHECKS.json               # Exact Table 5, live c_E ladder, general Gnedin ODE, BOSS cov
│   ├── TRACK_A_FIRST_PRINCIPLES_K5_GAUNTLET.json # 30-candidate first-principles charging-law sweep
│   ├── TRACK_A_EXACT_CALIBRATED_VERDICT.json     # Exact calibrated candidate ranking
│   └── ... (archived v2.x / v1 receipts preserved for lineage)
├── data/                                         # Bundled public cosmological datasets
│   ├── des_dovekie/                              # DES-Dovekie 1,820 SNe (HD CSV + STAT+SYS.npz)
│   ├── pantheon_plus/                            # Pantheon+ 1,590 SNe (z > 0.01 + STAT+SYS.cov)
│   ├── desi_bao_dr2/                             # DESI DR2 13-point Gaussian BAO mean & covariance
│   ├── union3/                                   # Union3 22-node distance vector & covariance
│   └── gwtc4_v2/                                 # LVK README (run scripts/fetch_gwtc4_v2.sh for chains)
└── scripts/                                      # Archived v2/v1 audits, LVK fetcher & portable path helpers
```

*(Archived releases `v1` and `v2.x` remain preserved in git history/tags and under `native_class/k6_*`, `scripts/k6_*`, and `receipts/` for full provenance.)*
