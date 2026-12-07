# Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24583864.svg)](https://doi.org/10.5281/zenodo.24583864)

**Author:** Mark Beylin (Independent Researcher)  
**Date:** December 6, 2026  
**Public Release:** `v4.0` (`https://github.com/mbeylin/levity-release`, MIT License)  
**Zenodo All-Versions Concept DOI:** https://doi.org/10.5281/zenodo.24583864  
**Preprint PDF:** [`paper/cosmic_levity_paper.pdf`](paper/cosmic_levity_paper.pdf) (REVTeX 4.2, 43 pp., 0 warnings, 87 refs)  
**Canonical Markdown:** [`paper/cosmic_levity_paper.md`](paper/cosmic_levity_paper.md)  
**LaTeX Source:** [`paper/cosmic_levity_paper.tex`](paper/cosmic_levity_paper.tex)

This repository is the self-contained, path-independent reproducibility package for **Cosmic Levity (Public Release `v4.0` — Six-Parameter Conserved-Flux Model)**. Anyone cloning this repository can independently validate the complete modeling chain—from the unified `v4.0` exact Weyl-charge-conserving background integrator (`v4_history.py`, turnaround radius $R_{\rm ta}$ with $\Delta_{\rm ta} = 9\pi^2/16$, bundled with `data/v40_sigma_cache.json` so background, PPN, and figure scripts run cleanly offline with `numpy`/`scipy` alone even without `classy`) and native nine-variable linearized conserved-flux `CLASS` perturbations (`qb_class_scalefree`, `sf_mode == 14`, bit-identical across OpenMP threads) to restart-converged `COBYQA` six- and eight-parameter optimizations (`V40_K6_COMPLETE_N_AUDITS.json`), deterministic receipt assembly (`scripts/v4_build_receipts.py`), raw JSONL importance-sampling draws for all three models (`1,500` CL, `1,000` $\Lambda$CDM, `1,000` Hessian-guided $w_0w_a$CDM) with independent Laplace cross-checks and 8/8 clean Pareto $\hat{k}$ values, a fine 10-point seven-parameter nested $(\Lambda_{\rm eff}, \kappa)$ test of $\Lambda_{\rm eff} = 0$, full-6D re-minimized eight-block $Q_8$, July 2026 DESI DR2 Lyman-$\alpha$ Alcock–Paczyński refits (`arXiv:2607.27410`), four-suite full-6D hydrodynamic universality (`Okamoto+08`, `CAMELS-IllustrisTNG`, `Astrid`, and `SIMBA`), converged dataset swaps, warm-started Planck CMB-only $\kappa$ profiling, unified Definition A $\theta_s$-aligned + full-6D ablations, apples-to-apples 20,000-mock global look-elsewhere calibration, Solar-System PPN screening, coupled hyperbolicity, global de Sitter Lyapunov stability, and zero-warning REVTeX 4.2 PDF compilation. All frozen historical `v3.x` receipts remain preserved intact under `receipts/`.

---

## Core Proposal & Headline Results (`v4.0`, Six Parameters, Zero Cosmological Constant)

**Cosmic Levity** proposes that late-time cosmic acceleration is the causal, horizon-scale geometric counterpart to the irreversible emergence of macroscopic baryonic structure. Setting $\Lambda_{\rm eff} = 0$ while preserving exact covariant matter conservation ($\nabla^\mu T_{\mu\nu}^{\rm mat} = 0$), constant local atomic clocks, and an unmodified scalar Planck mass ($M_{\rm eff}^2 \equiv 1$), the theory matches flat $\Lambda$CDM's exact six-parameter count ($k = 6$), replacing the bare cosmological constant $\Lambda / M_{\rm Pl}^4 \sim 10^{-122}$ with a single dimensionless constitutive coupling $\hat{\kappa} = 0.7681 \sim \mathcal{O}(1)$:

$$u_m^\mu\bigl(\nabla_\mu - 3 A_\mu\bigr)q + \nabla_\mu J_Q^\mu = R_q, \qquad \left[\left(\frac{1}{\omega_0}\,u_m^\mu\nabla_\mu + 1\right)^2 - \frac{c^2}{\omega_0^2}\,h^{\mu\nu}\nabla_\mu\nabla_\nu\right]\!\left(\frac{\Phi_W^3\,R_q}{\bar{\omega}_{\rm ff}}\right) = \frac{\Phi_W^3\,S_{\rm micro}}{\bar{\omega}_{\rm ff}},$$

$$S_{\rm micro} = \kappa\left(\frac{4\pi G\,\rho_b}{3}\right)\frac{\pi}{2\sqrt{2}}\,\frac{v_{\rm circ}(R_{\rm ta})}{c\,\sigma_{\mathcal{R}}(k_H)}\,6 p_{\rm cool}(1 - p_{\rm cool})\,\max\!\bigl(0, u_m^\mu\nabla_\mu p_{\rm cool}\bigr), \qquad \omega_0 = 6\sqrt{2}\,\bar{\omega}_{\rm ff},$$

where $\Phi_W = e^{-\Omega} = a/\tilde{a}$, $\bar{\omega}_{\rm ff} \equiv \sqrt{\frac{8\pi G}{3}\bar{\rho}_m} > 0$, $M_{\rm cool} = (M_F^4 + M_{\rm atom}(10^4\,\mathrm{K})^4)^{1/4}$, and $R_{\rm ta}(M_{\rm cool}, a)$ is the spherical top-hat turnaround radius ($\Delta_{\rm ta} = 9\pi^2/16$).

### Headline `v4.0` Locked Six-Block & Eight-Block Certification (`N = 11,875`, `receipts/V40_K6_CANONICAL_CERTIFICATION.json`)
Evaluated natively in thread-safe modified `CLASS v3.3.3` (`qb_class_scalefree`, `sf_mode == 14`, $c_E = 0.25$, $\alpha_D = 0.5$) under a single unified three-degenerate-$0.02\,\mathrm{eV}$ neutrino prescription ($N_{\rm eff} = 3.044$) across six non-overlapping datasets (`Planck PR4 CamSpec` `9,915` + `Commander lowTT` `28` + `SimAll lowEE` `28` + `ACT/Planck × unWISE 3×2pt` `71` + `DESI DR2 BAO` `13` + `DES-Dovekie SNe` `1,820`):

- **Equal-parameter comparison vs. Flat $\Lambda$CDM ($k = 6$ vs. $k = 6$) and Flat $w_0w_a$CDM ($k = 8$):**
  - **Cosmic Levity ($k = 6$):** **$Q_6 = 12673.85$** vs. flat $\Lambda$CDM $12686.72$ (**$\Delta Q_6 = -12.87$, equal-parameter $\Delta\mathrm{BIC}_6 = -12.87$**), driven by a coherent late-time geometric improvement (`DESI` $-4.81$, `DES-Dovekie` $-4.26$, `CamSpec` $-3.21$, `lowEE` $-1.28$, `3×2pt` $-0.58$; `lowTT` $+1.27$). All $7/7$ canonical and dispersed multi-start `COBYQA` runs converged cleanly (three independent Levity starts agreeing within $0.02$).
  - **Flat $w_0w_a$CDM ($k = 8$, PPF):** $Q_6 = 12673.36$ ($\Delta Q_6 = -13.35$, raw $\Delta\mathrm{BIC}_6 = +5.41$); Cosmic Levity matches $w_0w_a$CDM within $0.49$ in raw $Q_6$ with two fewer parameters (**$\Delta\mathrm{BIC}_6 = -18.28$ vs. $w_0w_a$CDM**) while beating $w_0w_a$CDM on both `DESI` and `CamSpec`.
  - **Full Bayesian Evidence (All-3-Models Widened-Proposal PSIS + Independent Laplace Cross-Check + Locked 4-Replica SMC Lensing Marginalization, `V40_K6_PHASE_B_PSIS_EVIDENCE.json` + raw JSONL draw tables):**
    - **DESI DR2 BAO:** Cosmic Levity ($k = 6$, uniform $\kappa \in [0.2, 2.0]$) yields **$\Delta\ln Z = +5.88 \pm 0.08$ (MC)** (independent PSIS, `ESS = 743.1`, Laplace cross-check $+5.98$) over flat $\Lambda$CDM—retaining **$+5.20 \pm 0.08$** ($+5.31$ Laplace) under wide two-decade log-uniform $\kappa \in [0.1, 10]$—and beats $w_0w_a$CDM ($\Delta\ln Z = +0.35 \pm 0.10$ vs. $\Lambda$CDM) by **$+5.53 \pm 0.07$** ($+5.54$ Laplace).
    - **+ July 2026 DESI DR2 Ly$\alpha$ AP:** Cosmic Levity retains **$\Delta\ln Z = +4.57 \pm 0.08$ (MC)** (Laplace $+4.66$; log-uniform $+3.90 \pm 0.08$) over $\Lambda$CDM while $w_0w_a$CDM drops below $\Lambda$CDM ($\Delta\ln Z = -0.56 \pm 0.10$; Levity ahead by **$+5.13 \pm 0.08$**).
    - **All 8/8 Vehtari et al. (2024) Pareto $\hat{k}$ diagnostics cleanly below threshold (`0.666–0.685`):** CL unif `+0.178` / `-0.196`, CL logU `+0.135` / `-0.177`, $\Lambda$CDM `+0.026` / `+0.063`, $w_0w_a$CDM `+0.006` / `+0.224`—all independently recomputed live from raw JSONL by `reproduce.py receipts`.
    - **Zero-autocorrelation PSIS Posteriors (DESI BAO):** $\kappa = 0.771 \pm 0.032$, $H_0 = 67.21 \pm 0.25\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, $w_{\rm eff}(0) = -0.8564 \pm 0.0017$, $\Xi(1) = 0.8855 \pm 0.0013$.
  - **Joint 8-block (+ Gaussian DES Y6 & KiDS-Legacy $S_8$) and Combined Newest Data ($Q_8^{\rm AP}$):** Full 6D/8D re-minimized $Q_8 = 12681.37$ vs. $\Lambda$CDM $12690.25$ (**$\Delta Q_8 = -8.88$, $\Delta\mathrm{BIC}_8 = -8.88$**) vs. $w_0w_a$CDM $12680.49$ (Levity ahead by **$-17.88$ $\Delta\mathrm{BIC}_8$**; locked at $Q_6$ MAP: $\Delta Q_8 = -7.14$). Combining July 2026 DESI Ly$\alpha$ AP + DES Y6 & KiDS $S_8$ ($Q_8^{\rm AP}$) gives $12686.40$ vs. $\Lambda$CDM $12692.05$ (**$\Delta Q_8^{\rm AP} = -5.65$**, **$\Delta\mathrm{BIC}_8 = -16.38$ vs. $w_0w_a$CDM** at $12684.01$).
  - **July 2026 DESI DR2 Lyman-$\alpha$ Alcock–Paczyński (`arXiv:2607.27410`, symmetric full 6D/8D refit):** $Q_6^{\rm AP} = 12677.98$ vs. $\Lambda$CDM $12688.20$ (**$\Delta Q_6^{\rm AP} = -10.22$**, **$\Delta\mathrm{BIC}_6 = -17.49$ vs. $w_0w_a$CDM** at $12676.71$); favors evolving $M_{\rm cool}(z)$ over directly AP-optimized constant $10^9\,M_\odot$ by $-1.29$.
  - **Direct 7-parameter nested $(\Lambda_{\rm eff}, \kappa)$ test of $\Lambda_{\rm eff} = 0$ (fine 10-point grid on true $\Omega_\Lambda$):** Allowing bare $\Omega_\Lambda$ alongside $\kappa$ measures **$\hat{\Omega}_\Lambda = +0.037^{+0.102}_{-0.099}$** (BAO, $0.26\sigma$ from $0$), rejecting flat $\Lambda$CDM ($\kappa = 0$) as an exact nested 1-DOF submodel at **$3.60\sigma$ (local)**.
  - **Derived physical predictions:** $\hat{\kappa} = 0.7681$, $H_0 = 67.21\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, $r_d = 147.54\,\mathrm{Mpc}$, $S_8 = 0.8269$, $\sigma_8 = 0.8083$, $w_{\rm eff}(0) = -0.8564$, $z_{w=-1} = 0.511$ ($+9.77\%$ peak), $z_{\rm accel} = 0.725$, $\delta_M(0) = -0.2620$, $c_{M,0} = -0.524$, and standard-siren distance ratio **$\Xi(1) = 0.8855$** (closure band $0.878\text{--}0.890$, $0.878\text{--}0.896$ across allowed $H(z)$, $c_T \equiv c$; $> 10\sigma$ separable by LISA and Einstein Telescope).
- **Numerical verification & exact conservation receipts:**
  - Exact asymptotic Weyl-charge conservation error $4.23\times 10^{-9}$ ($99.44\%$ deposited by $z = 0$); Bianchi conservation residual $8.31\times 10^{-11}$; Python-vs-`CLASS` max $|\Delta H/H| = 3.91\times 10^{-9}$ ($z \in [0, 100]$); OpenMP 1 vs. 4 thread invariance $0.000$; locked-vs-fast `CLASS` convergence $+0.021$ at canonical point and $+0.001 \pm 0.043$ across 16 posterior-weighted draws; exact nine-variable Table 5 Poisson identity error $2.22\times 10^{-16}$ with $|\mu_{\rm abs} - 1| = 8\times 10^{-6}$ and $|\Sigma_{\rm abs} - 1| = 2\times 10^{-6}$ at $k = 0.1\,\mathrm{Mpc}^{-1}$; stiff `Radau` far-future stability to $a = 1000$ with $\min(1+\delta_M) = +0.670 > 0$.
- **Full-6D swaps, CMB-only $\kappa$-profile, 4-for-4 hydrodynamics, ablations & calibrated 20,000-mock statistics (`V40_K6_COMPLETE_N_AUDITS.json`, `V40_K6_OPT3_CMB_PROFILE.json`, `V40_K6_N5_APPLES_TO_APPLES.json`):**
  - **Symmetric full-6D converged swaps ($k = 6$ vs. $k = 6$):** Pantheon+ $\Delta Q_6 = -10.38$, Union3 $-14.07$, No-SN $-8.46$; **warm-started restart-converged Planck CMB-only $\kappa$-profile** yields a smooth quadratic minimum $\kappa_{\rm CMB} = 0.761 \pm 0.043$ (max residual `0.026`, $+0.33$ above $\Lambda$CDM's unconstrained CMB-only minimum while improving held-out late blocks by **$-18.8$ to $-24.4$** across the $1\sigma$ interval).
  - **4-for-4 full-6D hydrodynamic suites:** `Okamoto+08` ($\hat{\kappa} = 0.755$, $\Delta Q_6 = -12.58$), `CAMELS-IllustrisTNG` ($0.745$, $-12.49$), `CAMELS-Astrid` ($0.765$, $-12.76$), and `CAMELS-SIMBA` ($0.760$, $-12.36$). A $2\times 2$ ablation proves the conserved-flux filter (eliminating $a^{-3}$ lag dilution), not $\beta = 1$, reduced SIMBA's amplitude shift by $4\times$.
  - **Full-6D cosmological $(\log_{10} M_c, c_\omega)$ measurements & component ablations:** Direct 6D profiling measures $\log_{10}(M_c/M_\odot) = 9.00^{+0.49}_{-0.61}$ (BAO) / $8.87^{+0.41}_{-0.58}$ (+ Ly$\alpha$ AP, consistent with the Cosmic-Noon hydro band) and $c_\omega = 6.6^{+3.6}_{-1.7}$ (BAO, directly sampled at $6.5, 7.0, 8.0$) / $6.8^{+4.7}_{-1.6}$ (+ Ly$\alpha$ AP across $c_\omega \in [4.0, 16.0]$, with $6\sqrt{2} \simeq 8.49$ inside $1\sigma$); linear $\mathcal{O}(p) = p$ is disfavored by up to $+5.41$ full-6D; $\beta = 0$ is $+1.46$ worse while $\beta = 2$ ties $\beta = 1$.
  - **External RSD, ISW cross-correlation, PPN & LVK GWTC-4.0:** 7-pt BOSS-covariant RSD $6.38$ vs. $6.51$ (12-pt RSD+PV $+1.59$); native `CLASS` ISW–galaxy cross-correlation $A_{\rm ISW} = 1.045$ ($z \approx 0.6$) and $1.008$ ($z \approx 1.1$) over $\ell \in [10, 100]$ (compatible with `unWISE`/Planck bounds; $1.084$ at $\ell \in [2, 10]$, $z \approx 1.1$); $|\gamma_{\rm PPN}(1\,\mathrm{AU}) - 1| = 2.69\times 10^{-31}$, $|\dot{G}_{\rm eff}/(G H_0)|_{\rm LLR} = 2.18\times 10^{-37}$; inside the $68\%$ CI of 4/5 official LVK GWTC-4.0 Zenodo v2 chains ($0.0015$ below the 68% edge of `gwcosmo` dark $\Xi_0$, inside 90%).
  - **Apples-to-apples 20,000-mock global look-elsewhere calibration ($M_{\rm menu} = 123$ correlated shapes, $M_{\rm eff} = 4.50$, exact 4-block Planck PR4 + ACT lensing compression extracted from $\Lambda$CDM + $w_0w_a$CDM draws with zero Cosmic Levity draws used):** Real data and mocks scored identically give global **$3.10\sigma$** ($p = (1.95 \pm 0.31)\times 10^{-3}$, $39 / 20{,}000$, DESI BAO, matching converged symmetric nonlinear $\Delta\chi^2_{\rm NL} = +13.32$ and linear score $+13.32$ to `0.002`; local $3.65\sigma$) and **$2.79\sigma$** ($2.77\sigma$ nonlinear, + July 2026 Ly$\alpha$ AP); full 6-block $12.87$ reference is $3.06\sigma$ global ($3.59\sigma$ local); side-by-side wider Planck 2018 distance-prior cross-check (Chen, Huang & Wang 2019, omitting PR4/ACT lensing) gives $2.67\sigma$ BAO ($2.30\sigma$ AP); conservative Bonferroni $M = 64$ ($2.30\sigma$) / $M = 154$ ($1.95\sigma$).

---

## Quickstart: Immediate Clean-Checkout Validation

### 1. Instant Receipt, Live JSONL PSIS & Manuscript Verification (~1 s)
```bash
python reproduce.py receipts
```
Independently recomputes all 8 PSIS $\hat{k}$, ESS, $\ln Z$, and Laplace cross-checks directly from the raw JSONL importance draws (`numpy`/`scipy`), verifies strict mock internal consistency ($p = k/N$), parses section-scoped Markdown table cells in `paper/cosmic_levity_paper.md`, verifies all 11 bundled `data/` SHA-256 hashes (including `data/v40_sigma_cache.json`), and confirms all 9 preserved historical `v3.x` receipts.

### 2. Standalone Background, PPN & Figure Verification (~5 s, Works Offline Without `classy`)
```bash
python native_class/k5_scalefree/v4_history.py
python scripts/v4_local_gravity_ppn.py
python paper/generate_v4_k6_figures.py
```
Runs the canonical `v4.0` ($k = 6$) conserved-flux background integrator (automatically falling back to `data/v40_sigma_cache.json` when `classy` is not installed), prints exact Weyl-charge conservation ($4.23\times 10^{-9}$), Bianchi residual ($8.31\times 10^{-11}$), $\Xi(z)$, $w_{\rm eff}(0)$, $z_{w=-1}$, Solar-System PPN/LLR bounds, and regenerates all 7 publication figures.

### 3. Build Thread-Safe Native `CLASS` Binary (`qb_class_scalefree`, `sf_mode == 14`) & Evaluate Full Six-Block Likelihood (`N = 11,875`)
Follow [`native_class/BUILD_CLASS.md`](native_class/BUILD_CLASS.md) to build `qb_class_scalefree` (supporting both `v4.0` `sf_mode == 14` and legacy `v3.x` `sf_mode == 12`) and `gr_class`, then run:
```bash
# Full six-block locked evaluation for v4.0 Cosmic Levity (k=6) vs Flat LCDM (k=6) and Flat w0waCDM (k=8)
python reproduce.py likelihood --endpoint-only --include-w0wa
# Optional: also verify legacy v3.1 k=5 endpoint
python reproduce.py likelihood --endpoint-only --v3-legacy
```

### 4. Regenerate All 7 Publication Vector Figures & Recompile the Zero-Warning REVTeX 4.2 PDF
```bash
python paper/generate_v4_k6_figures.py
node paper/build_revtex_pdf.mjs
```

---

## Repository Layout

```text
levity-release/
├── LICENSE                                       # MIT License
├── README.md
├── requirements.txt                              # Python dependencies (numpy>=1.26, scipy>=1.14, classy, matplotlib)
├── reproduce.py                                  # Clean-checkout verifier (`receipts`, `likelihood`, `quick`, `mg`)
├── paper/
│   ├── cosmic_levity_paper.pdf                   # Compiled v4.0 REVTeX 4.2 preprint (43 pp., 0 warnings, 87 refs)
│   ├── cosmic_levity_paper.tex                   # Generated REVTeX 4.2 LaTeX source
│   ├── cosmic_levity_paper.md                    # Canonical v4.0 Markdown manuscript (incl. Appendices A–C)
│   ├── build_revtex_pdf.mjs                      # Cross-platform Markdown -> REVTeX 4.2 -> PDF compiler
│   ├── generate_v4_k6_figures.py                 # Live v4.0 vector figure generator (Figures 1–7)
│   ├── figures/                                  # fig_v4_{1..7}_*.{pdf,png}
│   └── COSMIC_LEVITY_SUPPLEMENT.md               # Archived v1/v2 companion supplement
├── native_class/
│   ├── BUILD_CLASS.md                            # Pinned upstream mochi_class_public build guide
│   ├── LIKELIHOOD.md                             # Authoritative six-block likelihood specification (N=11,875)
│   ├── k5_scalefree/                             # v4.0 & v3.x engine, patcher & standalone evaluator
│   │   ├── v4_history.py                         # Canonical v4.0 k=6 exact conserved-flux integrator & table.bin builder
│   │   ├── neutrino_config.py                    # Single shared 3 x 0.02 eV neutrino prescription (N_eff=3.044)
│   │   ├── likelihood_manifest.json              # Machine-readable counts, hashes, CLASS precision & v4.0/v3.x tuples
│   │   ├── build_scalefree_pert_engine.py        # Thread-safe standalone patcher (sf_mode == 14 & 12) -> qb_class_scalefree
│   │   ├── six_block_endpoint.py                 # Standalone N=11,875 locked endpoint evaluator (CL k=6, LCDM, w0waCDM)
│   │   ├── scalefree_history.py                  # Preserved historical v3.x background & table.bin builder
│   │   └── scalefree_models.py                   # Preserved historical v3.x model registry
│   ├── rt.h, table.h, tensor.h                   # Thread-safe nonlocal background/perturbation/tensor CLASS C hooks
│   └── k6_causal/, k6_quadcap/, k6_jeans/        # Archived v2.x six-parameter harnesses
├── receipts/                                     # Sanitized machine-readable JSON receipts (zero host paths)
│   ├── V40_K6_CANONICAL_CERTIFICATION.json       # v4.0 k=6 locked 6/8-block, w0waCDM, DESI bins, Table 5, B.1, omega0, Radau
│   ├── V40_K6_MCMC_AND_EVIDENCE.json             # v4.0 widened-proposal IID Student-t PSIS posteriors, Pareto-k, Laplace & locked-SMC Delta ln Z
│   ├── V40_K6_COMPLETE_N_AUDITS.json             # v4.0 full-6D/8D audits: N13 (Lambda,kappa), Q8, Lya AP, Q8_ap, hydro, swaps, M_c, c_w, beta
│   ├── V40_K6_CANONICAL_RSD.json                 # v4.0 locked-Table-9 canonical 7-pt BOSS-covariant & 12-pt RSD+PV audit
│   ├── V40_K6_SWAPS_ABLATIONS_AUDIT.json         # Archived pre-convergence diagnostic audit (T_vir, z_re, v_bc, 2x2 SIMBA)
│   ├── V40_K6_MOCK_LOOK_ELSEWHERE.json           # v4.0 20,000-mock correlated look-elsewhere calibration
│   ├── V40_K6_N5_APPLES_TO_APPLES.json           # v4.0 apples-to-apples calibrated 20,000-mock BAO & July 2026 Lya AP p-values
│   ├── GWTC4_V2_REAL_DATA_AUDIT.json             # Official LVK GWTC-4.0 Zenodo v2 conditional posteriors
│   └── V3*.json, TRACK*.json                     # Preserved frozen historical v3.x / v2.x receipts
├── data/                                         # Bundled public cosmological datasets
│   ├── des_dovekie/                              # DES-Dovekie 1,820 SNe (HD CSV + STAT+SYS.npz)
│   ├── pantheon_plus/                            # Pantheon+ 1,590 SNe (z > 0.01 + STAT+SYS.cov)
│   ├── desi_bao_dr2/                             # DESI DR2 13-point Gaussian BAO mean & covariance
│   ├── union3/                                   # Union3 22-node distance vector & covariance
│   └── gwtc4_v2/                                 # LVK README (run scripts/fetch_gwtc4_v2.sh for chains)
└── scripts/                                      # Archived audits, LVK fetcher & portable path helpers
```
