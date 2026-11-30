# Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24583864.svg)](https://doi.org/10.5281/zenodo.24583864)

**Author:** Mark Beylin (Independent Researcher)  
**Date:** November 29, 2026  
**Public Release:** `v3.2` (`https://github.com/mbeylin/levity-release`)  
**Zenodo All-Versions Concept DOI:** https://doi.org/10.5281/zenodo.24583864  
**Preprint PDF:** [`paper/cosmic_levity_paper.pdf`](paper/cosmic_levity_paper.pdf) (REVTeX 4.2, 24 pages, 66 references)  
**Canonical Markdown:** [`paper/cosmic_levity_paper.md`](paper/cosmic_levity_paper.md)  
**LaTeX Source:** [`paper/cosmic_levity_paper.tex`](paper/cosmic_levity_paper.tex)

This repository is the self-contained, path-independent reproducibility package for **Cosmic Levity (Public Release `v3.2`)**. Anyone cloning this repository can independently validate the complete five-parameter modeling chain—from background integration, synchronous-gauge covariance, general Gnedin filtering, gravitational-wave propagation, and far-future de Sitter relaxation to thread-safe native `CLASS` perturbation transfers, the full six-block locked endpoint likelihood (`N = 11,875`), publication vector figures, and REVTeX 4.2 PDF compilation.

---

## Core Proposal & Headline Results (`v3.2`, Five Parameters, Zero Dark-Energy Parameters)

**Cosmic Levity** proposes that late-time cosmic acceleration is the causal, horizon-scale geometric counterpart to the irreversible emergence of macroscopic cosmic structure. Setting the cosmological constant strictly to zero ($\Lambda_{\rm eff} = 0$) while preserving exact covariant matter conservation ($\nabla^\mu T_{\mu\nu}^{\rm mat} = 0$), constant local atomic clocks, and an unmodified scalar Planck mass ($M_{\rm eff}^2 = 1$), we construct a concrete **five-parameter** realization—**one fewer free parameter than six-parameter flat $\Lambda$CDM**, with no fitted dark-energy amplitude and no fitted infrared mass scale $M_{\rm RT}$.

Ordinary baryonic gas collapsing into the cosmic web (tracked by the Doroshkevich–Lee–Shandarin one-axis collapse fraction $p_F$ smoothed at the linear **Gnedin (2000) baryon filtering mass $M_F(z)$** anchored to Ly$\alpha$-forest IGM temperatures; Walther 2018; Walther et al. 2019) dynamically charges a causally transported geometric relaxation scalar $q \equiv \frac{8\pi G}{3}\rho_q$ scaled against hydrogen's atomic velocity dispersion ($v_{\rm atom} = \sqrt{\mathrm{Ry}/m_p} = 36.10\,\mathrm{km\,s^{-1}}$) and regulated by a self-limiting geometric memory vector $A_\mu$ with Weyl weight $w = 3$ and pre-specified Weyl-electric regulator $(c_E, \alpha_D) \equiv (1/4, 1/2)$:

$$G_{\mu\nu} + 3 q\,g_{\mu\nu} - \bigl(\nabla_\mu A_\nu + \nabla_\nu A_\mu\bigr) + 2\bigl(A_\mu A_\nu - g_{\mu\nu} A_\alpha A^\alpha\bigr) + c_E\bigl(\hat{u}_\mu E_\nu + \hat{u}_\nu E_\mu\bigr) = 8\pi G\,T_{\mu\nu}^{\rm mat},$$

$$u_m^\mu\bigl(\nabla_\mu - 3 A_\mu\bigr)q + \nabla_\mu J_Q^\mu = \kappa\,\frac{8\pi G\rho_b}{3}\,\frac{\Theta R_{F,\rm phys}}{v_{\rm atom}}\,\chi(P)\,\max\!\bigl(0, u_m^\mu\nabla_\mu P\bigr), \qquad \kappa \equiv 1, \quad \chi(P) = 4P(1 - P),$$

with $\hat{u}_\mu \equiv A_\mu / \sqrt{-A_\alpha A^\alpha}$ and $E_\nu \equiv \hat{u}^\alpha F_{\alpha\nu}$ (and regular matter-frame extension $T_{\mu\nu}^E = c_E(u_{m,\mu} u_m^\alpha F_{\alpha\nu} + u_{m,\nu} u_m^\alpha F_{\alpha\mu})$ preserving FLRW and first-order perturbations identically as $A_\mu \to 0$).

### Locked Six-Block Native `CLASS` Results (`N = 11,875`, `ln N = 9.3822`)
Evaluated natively in thread-safe modified `CLASS v3.3.3` (`qb_class_scalefree`, `sf_mode == 12`, $c_E = 0.25$, $\alpha_D = 0.5$) under a single unified three-degenerate-$0.02\,\mathrm{eV}$ neutrino prescription ($N_{\rm eff} = 3.044$) across six non-overlapping datasets (`Planck PR4 CamSpec` `9,915` + `Commander lowTT` `28` + `SimAll lowEE` `28` + `ACT/Planck × unWISE 3×2pt` `71` + `DESI DR2 BAO` `13` + `DES-Dovekie SNe` `1,820`, manifest in [`native_class/k5_scalefree/likelihood_manifest.json`](native_class/k5_scalefree/likelihood_manifest.json)):

- **Fit & model selection vs. six-parameter flat $\Lambda$CDM ($Q_6 = 12686.72$):**
  - **$Q_6 = 12674.06$** (**$\Delta Q_6 = -12.66$**), hybrid 4-replica SMC lensing-marginalized **$Q_{6,\rm marg} = 12723.19 \pm 0.14$** vs. $12736.45 \pm 0.08$ (**$\Delta Q_{6,\rm marg} = -13.26$**; certification dual-start spread $0.043\,Q$, Python-vs-CLASS background agreement $4.1\times 10^{-9}$ across $z \in [0, 100]$).
  - **Raw $\Delta\mathrm{BIC}_6 = -22.05$**; **$-21.34$** / **$-19.97$** with width-only Gaussian ($\sigma = \ln 2$: $+0.71$) / wider log-uniform ($[1/8, 16]$: $+2.08$ width-only, $+1.59$ including slope & finite bounds) filtering-mass Laplace charges; **$-12.34$ to $-14.54$** (Gaussian) or **$-10.97$ to $-13.16$** (log-uniform) under explicit 30-candidate charging-law and weight-selection trial charges; or **$-3.66$** ($-2.96$ Gaussian) under the joint sensitivity combining free $\kappa$ simultaneously with both discrete selection charges (Table 6).
- **Exact Table 7 locked five-parameter tuple (unified $3\times 0.02\,\mathrm{eV}$ neutrinos, $N_{\rm eff} = 3.044$):**
  - $\omega_b = 0.02219938$, $\omega_c = 0.11950550$, $\ln(10^{10} A_s) = 3.03697224$, $n_s = 0.96300341$, $\tau_{\rm reio} = 0.05205475$.
  - **Parameter-free predictions:** $H_0 = 67.646\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$ ($67.61$ in the certification sweep; $67.3\text{--}67.9$ across $M_F$ and IGM thermal brackets), $S_8 = 0.8305$, $w_{\rm eff}(0) = -0.8523$, $w_{\rm eff} = -1$ crossing and $+8.8\%$ relaxation-density peak at $z = 0.433$, acceleration onset at $z = 0.757$, and standard-siren distance ratio **$\Xi(1) = 0.8774$** ($0.8776$ in Table 2; $c_T \equiv c$; native plateau $\Xi(10) = 0.8564$, finite-$z \le 3$ template $\Xi_0 = 0.847, n = 2.20$, LVK flat-$\Lambda$CDM $c_M = -0.583$).
- **Key robustness & external checks:**
  - **Locked-endpoint catalog swaps:** Pantheon+ ($\Delta Q_6 = -10.02$), Union3 ($-13.14$), and supernova-free 5-block data ($-7.99$).
  - **DES Y6 & KiDS-Legacy directly inside the joint likelihood (full 5D vs. 6D refits, locked precision):** Preference survives every combination even on the higher-$S_8$ baseline (+KiDS-Legacy: $\Delta Q_7 = -11.71$, raw $\Delta\mathrm{BIC}_7 = -21.10$; +DES Y6: $\Delta Q_7 = -4.63$, raw $\Delta\mathrm{BIC}_7 = -14.01$; +both DES Y6 & KiDS-Legacy: $Q_8 = 12686.80$ vs. $\Lambda$CDM $12690.51$, **$\Delta Q_8 = -3.71$, raw $\Delta\mathrm{BIC}_8 = -13.10$**), and strengthens to **$\Delta Q_8 = -7.01$ to $-8.52$ (raw $\Delta\mathrm{BIC}_8 = -16.39$ to $-17.90$)** on physical pre-reionization and hydrodynamic curves ($S_8 = 0.811\text{--}0.818$).
  - **General growth-dependent Gnedin (2000) filtering ODE:** Shifts $M_F(0)$ by $-20.5\%$ while self-compensating to $\Delta H_0 = -0.03$ and $\Delta Q_6 = +0.026$ ($\Delta Q_6 = -12.63$ vs. $\Lambda$CDM).
  - **All-locked $k = 5$ ($\kappa \equiv 1$) pre-reionization IGM & Okamoto (2008) hydrodynamic $M_c(z)$ suite:** Full 5D acoustic-ridge optimization confirms strictly locked $\kappa \equiv 1$ beats six-parameter flat $\Lambda$CDM across **all four** analytic pre-reionization histories (post-reio Walther $-12.66$, unheated cold $-12.76$, cold + $v_{bc}$ $-6.68$ with $S_8 = 0.8112$, $10^4\,\mathrm{K}$ atomic cooling $-7.97$ with $S_8 = 0.8126$) as well as the independent **Okamoto, Gao & Theuns (2008)** radiation-hydrodynamic characteristic mass $M_c(z)$ (**$\Delta Q_6 = -10.73$, raw $\Delta\mathrm{BIC}_6 = -20.11$, $H_0 = 67.70$, $S_8 = 0.8183$, profiled $\hat{\kappa}_{\rm hydro} = 0.963 \pm 0.025$**, zero Gnedin $M_F$ floor at $z \le 6$).
  - **External growth & scalar-sector GR recovery:** BOSS-covariance 7-pt RSD $\chi^2 = 6.02$ vs. $\Lambda$CDM $6.52$ (non-overlapping 6-pt: $5.53$ vs. $6.07$); exact field-interpolated Table 5 gives $|\Sigma - \mu(1+\eta)/2| = 2.2\times 10^{-16}$ with subhorizon deviations $\sim 10^{-5}$ at $k = 0.1\,\mathrm{Mpc}^{-1}$ and $\sim 10^{-3}$ at $k = 0.01\,\mathrm{Mpc}^{-1}$.
  - **Far-future background evolution ($a = 1 \to 1000$):** Stiff `Radau` integration shows no tensor or shear anti-damping instabilities ($\min(1+\delta_M) = +0.638 > 0$, $\min(3+2\delta_M) = +2.277 > 2$, $\varepsilon_H < 0 \to 0^-$) and relaxes smoothly toward General-Relativistic de Sitter ($w_{\rm eff}(1000) = -0.987$, $\delta_M(1000) = -0.012$).

---

## Quickstart: Immediate Clean-Checkout Validation

### 1. Install Dependencies & Run Full Modeling-Chain Verifier (~30 s, No `CLASS` Compile Needed)
```bash
pip install -r requirements.txt
python reproduce.py quick
```
`reproduce.py quick` runs seven live end-to-end checks directly from the Table 7 five-parameter tuple using only `numpy`, `scipy`, `classy`, and the bundled public datasets in `data/`:
1. Locked five-parameter background integration under unified $3\times 0.02\,\mathrm{eV}$ neutrinos ($H_0$, $w_{\rm eff}(0)$, $z_{\rm pk}$, $z_{w=-1}$, $\Xi(1)$, Bianchi $< 10^{-8}$, strict active-branch monotonicity $\min_{z\le 30}\bar{P}' > 0$).
2. Pure synchronous-gauge residual time-shift tests on `table.bin` and the Weyl-3 charging + $c_E$ regulator equations.
3. Direct `tensor.h` gravitational-wave propagation ODE vs. exact $\Xi(z)$ integral (`< 1e-6`), $z \le 3$ template error, $\Xi(10)$, and LVK $c_M$.
4. Exact general growth-dependent Gnedin (2000) filtering ODE coupled to the accelerating background.
5. Stiff implicit `Radau` far-future integration to $a = 1000$ carrying $M_F(0)$ and $R_F(0)$ directly from `background.npz`.
6. Live 3-block bundled-data comparison on DESI DR2 + DES-Dovekie, Union3, and No-SN vs. flat $\Lambda$CDM.
7. Exact Cattaneo lag ($7/24$), CODATA $v_{\rm atom}$, BOSS-covariance 7-pt / 6-pt RSD, and Gaussian / log-uniform Laplace charges.

### 2. Instant Receipt Cross-Check (<1 s, Python Standard Library Only)
```bash
python reproduce.py receipts
```
Cross-checks every machine-readable `v3.x` JSON receipt in `receipts/` (including `V31_ENDPOINT_LIKELIHOOD_AUDIT.json`) against the headline tables in `paper/cosmic_levity_paper.md`.

### 3. Build Thread-Safe Native `CLASS` Binary (`qb_class_scalefree`) & Verify Table 5 + Multithreading
Follow [`native_class/BUILD_CLASS.md`](native_class/BUILD_CLASS.md) to build `qb_class_scalefree` (`sf_mode == 12`, $c_E = 0.25$, $\alpha_D = 0.5$, `pthread_once` thread-safe) and `gr_class` from pinned upstream `mochi_class_public` commit `2b0b16e4601effe416714ad330d2ee8cad289e4c`, then run:
```bash
python reproduce.py mg
```
Verifies Python-vs-CLASS background agreement (`< 2e-5`), bit-identical `1 / 2 / 4`-thread OpenMP transfer outputs (`< 1e-12`), and Table 5 numerical tolerances + exact identity (`< 1e-14`).

### 4. Standalone Full Six-Block Locked Endpoint Evaluation (`N = 11,875`)
With the compiled `CLASS` binaries and external public Planck PR4 / lowl / unWISE archives installed (see [`native_class/BUILD_CLASS.md`](native_class/BUILD_CLASS.md) Section 4 and [`native_class/k5_scalefree/likelihood_manifest.json`](native_class/k5_scalefree/likelihood_manifest.json)):
```bash
python reproduce.py likelihood --endpoint-only
# Optional: also run 4-replica SMC lensing nuisance marginalization
python reproduce.py likelihood --endpoint-only --marginal
```

### 5. Regenerate All 4 Publication Vector Figures & Recompile the 24-Page REVTeX 4.2 PDF
```bash
python paper/generate_v3_figures.py
node paper/build_revtex_pdf.mjs
```

---

## Repository Layout

```text
levity-release/
├── README.md
├── requirements.txt                              # Python dependencies (numpy>=1.26, scipy, classy, matplotlib)
├── reproduce.py                                  # Clean-checkout v3.2 verifier (`quick`, `mg`, `likelihood`, `receipts`)
├── paper/
│   ├── cosmic_levity_paper.pdf                   # Compiled v3.2 REVTeX 4.2 preprint (24 pages, 66 refs)
│   ├── cosmic_levity_paper.tex                   # Generated REVTeX 4.2 LaTeX source
│   ├── cosmic_levity_paper.md                    # Canonical v3.2 Markdown manuscript (incl. Appendix A)
│   ├── build_revtex_pdf.mjs                      # Cross-platform Markdown -> REVTeX 4.2 -> PDF compiler
│   ├── generate_v3_figures.py                    # Live v3.x vector figure generator (Figures 1-4)
│   ├── figures/                                  # fig_v3_{1..4}_*.{pdf,png} (+ archived v1/v2 figures)
│   └── COSMIC_LEVITY_SUPPLEMENT.md               # Archived v1/v2 companion supplement
├── native_class/
│   ├── BUILD_CLASS.md                            # Pinned upstream mochi_class_public build guide (v3.1 primary)
│   ├── LIKELIHOOD.md                             # Authoritative v3.1 six-block likelihood specification (N=11,875)
│   ├── k5_scalefree/                             # v3.1 five-parameter engine, patcher & standalone evaluator
│   │   ├── neutrino_config.py                    # Single shared 3 x 0.02 eV neutrino prescription (N_eff=3.044)
│   │   ├── likelihood_manifest.json              # Machine-readable counts, hashes, CLASS precision & priors
│   │   ├── scalefree_history.py                  # Exact k=5 background, general Gnedin ODE, table.bin builder
│   │   ├── scalefree_models.py                   # Five-parameter & pre-reionization IGM model registry
│   │   ├── build_scalefree_pert_engine.py        # Thread-safe standalone patcher -> qb_class_scalefree & gr_class
│   │   └── six_block_endpoint.py                 # Standalone N=11,875 locked endpoint evaluator (+ 4-replica SMC)
│   ├── rt.h, table.h, tensor.h                   # Thread-safe nonlocal background/perturbation/tensor CLASS C hooks
│   ├── k6_causal/, k6_quadcap/, k6_jeans/        # Archived v2.x six-parameter fixed-M_RT harnesses
│   └── ... (seeds & historical benchmarks)
├── receipts/                                     # Sanitized machine-readable JSON receipts (zero host paths)
│   ├── V32_LENSING_PREREIO_HYDRO_AUDIT.json      # v3.2 DES Y6+KiDS joint, 5D pre-reio & Okamoto 08 hydro receipt
│   ├── V31_ENDPOINT_LIKELIHOOD_AUDIT.json        # Live standalone v3.1 locked 6-block + SMC endpoint receipt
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

*(Archived releases `v1`, `v2.x`, and `v3.0` remain preserved in git history/tags and under `native_class/k6_*`, `scripts/k6_*`, and `receipts/` for full provenance.)*
