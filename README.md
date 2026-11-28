# Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24583864.svg)](https://doi.org/10.5281/zenodo.24583864)

**Author:** Mark Beylin (Independent Researcher)  
**Date:** November 27, 2026  
**Repository:** https://github.com/mbeylin/levity-release (release tag `v2.3-causal-quadcap`)  
**Zenodo All-Versions Concept DOI:** https://doi.org/10.5281/zenodo.24583864  
**Preprint PDF:** [`paper/cosmic_levity_paper.pdf`](paper/cosmic_levity_paper.pdf) (REVTeX 4.2, 62 references)  
**Canonical Markdown:** [`paper/cosmic_levity_paper.md`](paper/cosmic_levity_paper.md)  
**Supplement (Archived v1 / $k=7$ Validation Gates):** [`paper/COSMIC_LEVITY_SUPPLEMENT.md`](paper/COSMIC_LEVITY_SUPPLEMENT.md)

This repository contains the self-contained, path-independent reproducibility package for *Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation*: the compiled REVTeX 4.2 preprint and LaTeX source, all six publication vector figures, the clean-checkout quick verifier (`reproduce.py`), dedicated scripts for the 400-draw conditional inverse source reconstruction, live four-catalog SN swaps, and symbolic `QuadCap_RT` UV/attractor stability theorem, pinned upstream `CLASS` build instructions (`native_class/BUILD_CLASS.md`), both strictly $k = 6$ covariant perturbation engine patches (`qb_class_k6causal` and `qb_class_quadcap`), archived instantaneous $k = 6$ Jeans and $k = 7$ v1 benchmarks, machine-readable JSON audit receipts, and public cosmological datasets.

---

## Core Proposal & Headline Results ($k = 6$, Fully Causal, Covariant, No Fitted Continuous Threshold or Lag Parameters)

Cosmic Levity is a six-parameter ($\Delta k = 0$ vs. flat $\Lambda$CDM) nonlocal extension of General Relativity with no cosmological constant ($\Lambda_{\rm eff} = 0$), constant scalar-sector Planck mass ($M_{\rm eff}^2 = 1$), causal signal speed $v_s = c$, and no dark-energy fluid or scalar field. Replacing $\Omega_\Lambda$ with a single infrared mass scale $M_{\rm RT}^2 = (2.983 \pm 0.018)\,H_0^2$ (3-block Hessian error), the primary bare-`RT` model couples Maggiore's covariantly conserved transverse-projected trace stress to a critically damped relativistic Cattaneo order-parameter field $P(x)$ sourced by the exact Doroshkevich–Lee–Shandarin one-axis collapse fraction $p_F(x)$ smoothed at the linear-theory **Gnedin (2000) baryon filtering mass $M_F(z)$** using four published Ly$\alpha$-forest IGM temperature anchors $T_0(z)$ (Walther 2018; Walther et al. 2019):

$$G_{\mu\nu} - M_{\rm RT}^2\Bigl(-g_{\mu\nu}\,\chi(P)\Bigr)^T = \frac{8\pi G}{c^4}\,T_{\mu\nu}^{\rm mat}, \qquad \chi(P) = 4P(1 - P),$$
$$\bigl(-\Box_{\rm ret} + 3\Theta\,u_m^\mu\nabla_\mu + 4\Theta^2\bigr)\,P(x) = 4\Theta^2\,p_F(x), \qquad \Theta \equiv \nabla_\mu u_m^\mu.$$

### Locked Six-Block Full-CMB Native `CLASS` Results (`N_6 = 11,875`, `ln N_6 = 9.3822`)
Evaluated on six non-overlapping datasets (`CamSpec PR4` + `lowTT` + `SimAll lowEE` + `DESI DR2 BAO` + `DES-Dovekie 1,820 SNe` + `ACT/Planck × unWISE` lensing):

- **Primary Bare-`RT` Baseline (`qb_class_k6causal`, `pars[3] == 9`, exact $\bar{p}_F'$ Hermite gauge channel):**
  - $Q_6 = 12673.1994$, hybrid nuisance-marginalized $Q_{6,\rm marg} = 12722.5320$ (analytic $M_B$ SN + 4-replica SMC over 36 lensing nuisances, SE $= 0.053\,Q$ + profiled Planck PR4 CMB nuisances).
  - **$\Delta Q_6 = -13.521$**, **$\Delta Q_{6,\rm marg} = -13.590$**, **$\Delta\mathrm{BIC}_6 = -13.521$** vs. flat $\Lambda$CDM ($12686.7206$), two-start locked spread $0.0639\,Q$.
  - **Exact baseline six-parameter tuple:** $\omega_b = 0.02222339$, $\omega_c = 0.11912634$, $\ln(10^{10} A_s) = 3.04200489$, $n_s = 0.96335213$, $\tau_{\rm reio} = 0.05465642$, $m^2 = 16.37720574$ ($H_{100}^2$ units; $H_0 = 67.578\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, $S_8 = 0.8281$, $w_{\rm eff}(0) = -0.8949$, $z_{\rm pk} = 1.0402$, $\Xi(1) = 0.8729$).
  - Compiled from `CLASS v3.3.3` patched from pinned `mochi_class_public` commit `2b0b16e4601effe416714ad330d2ee8cad289e4c` (`qb_class_k6causal` SHA-256 `5bc3eee324546905...`), with `classy v3.3.4` for live $\sigma(M)$.
- **Stabilized Pure-Metric Quadratic Horizon Capacitor (`QuadCap_RT`, `qb_class_quadcap`, `pars[3] == 10`, $\beta_1 = 2 M_{\rm RT}^2$, $|\delta_{M,\rm cap}| = 1$):**
  - Adds $-\beta_1(S_\mu S_\nu - g_{\mu\nu} S_\alpha S^\alpha)$ directly to the conserved geometric stress tensor: uniquely UV-stable in power at high $k$ ($C_{\rm split} \equiv 0$), eliminates future tensor ($1 + \delta_M > 0$), helicity-1 vector, and Bianchi-I shear ($3 + 2\delta_M > +1.00$) anti-damping instabilities across the attractor family $\chi \propto a^{-s}$ ($0 \le s < 2$: de Sitter plateau for $s = 0$, accelerating power-law scaling $a \propto t^{2/s}$ for $0 < s < 2$).
  - **Post-reionization locked:** $Q_6 = 12675.1419$ ($\Delta Q_6 = -11.58$, hybrid $\Delta Q_{6,\rm marg} = -11.84$, two-start spread $0.0073\,Q$), $H_0 = 68.153$, $S_8 = 0.8295$, $w_{\rm eff}(0) = -0.933$, $\Xi(1) = 0.8820$, $\mu_{\rm abs}(0.1, 0) = 1.000064$, $\Sigma_{\rm abs} = 0.999998$, pure-gauge residual $2.47\times 10^{-10}$, exact $\beta_1 \to 0$ regression $|\Delta Q_6| = 4.9\times 10^{-7}$; live-`classy` 3-block SN swaps beat $\Lambda$CDM across DES-Dovekie ($-9.37$), Pantheon+ ($-8.04$), Union3 ($-8.57$), and No-SN ($-4.97$).
  - **Cold pre-reionization locked (adiabatic, no $v_{bc}$):** $Q_6 = 12675.86$ ($\Delta Q_6 = -10.87$, $\Delta Q_{6,\rm marg} = -10.77$, $H_0 = 67.62$, $S_8 = 0.8220$, $\Xi(1) = 0.9009$ inside the 68% CI of all five LVK GWTC-4.0 v2 chains).
  - Receipts: [`receipts/QUADCAP_GATE_CHECK.json`](receipts/QUADCAP_GATE_CHECK.json), [`receipts/QUADCAP_Q6_CERTIFICATION_SUMMARY.json`](receipts/QUADCAP_Q6_CERTIFICATION_SUMMARY.json), [`receipts/QUADCAP_EXTERNAL_AUDIT.json`](receipts/QUADCAP_EXTERNAL_AUDIT.json), [`receipts/QUADCAP_UV_STABILITY_THEOREM.json`](receipts/QUADCAP_UV_STABILITY_THEOREM.json).
- **Model-selection accounting & key robustness audits:**
  - **Three-point local profile-Laplace filtering-scale estimate** ($M/M_F \in [1/8, 16]$, width $\ln 128$, cost $+2.26$): **$\Delta Q_{6,\rm eff} = -11.27$** (approx. $280:1$); **worst-case 64-model catalog discrete penalty** ($+2\ln 64 = +8.32$): **$-5.20$** ($\approx 13.5:1$); transferred 3-block 64-model equal-weight menu ($+4.49$): **$-9.04$** ($\approx 92:1$).
  - **Pure synchronous-gauge time-shift verification (`receipts/V22_GAUGE_AND_MG_AUDIT.json`):** Exact $\bar{p}_F'$ Hermite spline cancels pure residual gauge shifts to **$2.88\times 10^{-11}$** (`qb_class_k6causal`) and **$2.47\times 10^{-10}$** (`qb_class_quadcap`).
  - **True absolute Poisson couplings (`cdm + b + ncdm[0]` $\Delta_m$, validated `1.000000` on `gr_class` $\Lambda$CDM):** Bare `RT` at $z = 0, k = 0.10\,\mathrm{Mpc}^{-1}$ gives $\mu_{\rm abs} = 1.000062$, $\Sigma_{\rm abs} = 0.999997$ ($\Sigma_{\rm caus}/\Sigma_{\rm hom} = 1.000000$ to six decimals).
  - **Gnedin's general filtering ODE (Section 4.2):** $Q_6 = 12673.2849$, $Q_{6,\rm marg} = 12722.6216$ ($\Delta Q_6 = +0.0855$ vs. EdS kernel; $-13.436$ vs. $\Lambda$CDM).
  - **Truly live-source SN-catalog swaps & No-SN (zero SN-trained template):** DES-Dovekie ($\Delta\chi^2_3 = -10.68$), Pantheon+ ($-8.78$), Union3 ($-10.99$), and No supernovae ($-5.76$), locking $H_0 = 67.49\text{--}67.57$ and $\Xi(1) = 0.8737\text{--}0.8741$.
  - **Conditional expansion-based inverse source reconstruction (`receipts/V22_INVERSE_AND_TIMING.json`, 400 archived draws + $5\times 5$ Hessian covariance):** Self-test accurate to $2.16\times 10^{-5}$ in $p_F$; on 400 Gaussian/Hessian draws of flat $w_0 w_a$CDM fitted to Planck + DESI DR2 + DES-Dovekie, $100\%$ require an interior peak ($z_{\rm pk} = 0.71^{+0.21}_{-0.11}$), $100\%$ satisfy $p_{F,\rm req} \in [0, 1]$ across $z \in [0, 4]$, $85.2\%$ satisfy the stricter Doroshkevich–Lee–Shandarin Gaussian ceiling $[0, 0.920324]$, and baryonic $p_F(z)$ lies inside the pointwise $95\%$ band across $z \in [0, 4]$.

---

## Quickstart: Clean-Checkout Independent Verification

### 1. Install Dependencies & Run Fast Quick Verifier (~1 min)
```bash
pip install -r requirements.txt
python reproduce.py quick
```
`reproduce.py quick` verifies six checks on the locked bare-`RT` baseline from scratch: (1) background integration & Bianchi conservation (`< 1e-9`), (2) pure synchronous-gauge time-shift test (`2.9e-11`), (3) direct `tensor.h` ODE vs. Eq. (17) (`3.6e-9`), (4) exact algebraic inverse-reconstruction self-test (`2.2e-5`) & analytic timing, (5) stiff `Radau` future integration (`a = 2.98 / 4.35`), and (6) a fast fixed-tuple 3-block check on bundled DES-Dovekie + DESI DR2 + CMB.

### 2. Full Dedicated Reproduction Scripts (Bundled Public Data, No `CLASS` Compile Needed)
```bash
# Full 400-draw flat-w0waCDM Hessian posterior & conditional inverse source reconstruction (Section 6.1, Fig. 6)
python scripts/k6_causal/reconstruct_inverse_source.py

# Full Table 3 live-source 3-block optimizations across DES-Dovekie, Pantheon+, Union3, and No-SN
python scripts/k6_causal/run_live_sn_catalog_swaps.py

# Zero-dependency Node.js symbolic proof of QuadCap_RT UV stability (C_split = 0) & attractor family (Section 7.2)
node scripts/k6_quadcap/verify_quadcap_uv_theorem.mjs
```

### 3. Build Pinned Native `CLASS` Binaries & Verify Gauge + Absolute $(\mu_{\rm abs}, \Sigma_{\rm abs})$
Follow [`native_class/BUILD_CLASS.md`](native_class/BUILD_CLASS.md) to clone pinned `mochi_class_public` (`2b0b16e4601effe416714ad330d2ee8cad289e4c`), compile `qb_class_k6causal`, `qb_class_quadcap`, and `gr_class`, and run:
```bash
python reproduce.py mg
```

### 4. Recompile Preprint PDF From Canonical Markdown (Node.js $\ge 18$ + `pdflatex`)
```bash
node paper/build_revtex_pdf.mjs
```

### 5. Archived v1 / `Branch T` / LVK GWTC-4.0 v2 Audits (Zero-Dependency Node.js $\ge 18$)
```bash
node scripts/verify_front1_baryon_qb_budget_and_smoothing.mjs
node scripts/verify_p01_neutrino_and_p05_bianchi.mjs
node scripts/verify_unified_paper_tables.mjs
node scripts/verify_union3_addon.mjs
bash scripts/fetch_gwtc4_v2.sh && node scripts/verify_gwtc4_v2_audit.mjs
```

---

## Repository Layout

```text
levity-release/
├── README.md
├── requirements.txt                         # Pinned Python dependencies (numpy, scipy, classy, matplotlib)
├── reproduce.py                             # Clean-checkout verifier (`quick` and `mg` modes)
├── paper/
│   ├── cosmic_levity_paper.pdf              # Compiled REVTeX 4.2 preprint (Nov 27, 2026, 62 references)
│   ├── cosmic_levity_paper.tex              # Generated LaTeX source (with automatic \label/\eqref)
│   ├── cosmic_levity_paper.md               # Canonical Markdown manuscript
│   ├── COSMIC_LEVITY_SUPPLEMENT.md          # Archived v1 (k=7) companion supplement & validation gates
│   ├── build_revtex_pdf.mjs                 # Markdown -> REVTeX 4.2 -> PDF compiler
│   ├── generate_k6_figures.py               # Publication figure generator (Figures 1-6, PNG/PDF)
│   └── figures/                             # fig_k6_{1..6}_*.{png,pdf} + archived v1 figures
├── receipts/                                # Machine-readable JSON audit receipts (zero host paths)
│   ├── V22_GAUGE_AND_MG_AUDIT.json          # Pure time-shift gauge test (2.9e-11) & absolute mu/Sigma
│   ├── V22_INVERSE_AND_TIMING.json          # Conditional inverse p_F(z), 400 draws, 5x5 covariance, timing
│   ├── V22_CLAUDE_V15_ADDITIONS.json        # 3x3 rate-mass grid, 3-pt Laplace, a=2.98/4.35, z_re scan
│   ├── V22_CHECKPOINT_SUMMARY.json          # Consolidated bare-RT locked endpoints & live-source SN swaps
│   ├── QUADCAP_GATE_CHECK.json              # QuadCap_RT gauge test (2.5e-10), beta_1->0 regression, mu/Sigma
│   ├── QUADCAP_Q6_CERTIFICATION_SUMMARY.json# QuadCap_RT locked 6-block endpoints (hot, cold, cap=1.2, homog, liveD)
│   ├── QUADCAP_EXTERNAL_AUDIT.json          # QuadCap_RT LVK, RSD, PV, S8, H0, SN swaps, Radau future
│   ├── QUADCAP_UV_STABILITY_THEOREM.json    # Symbolic C_split=(2-p)phi & attractor eigenvalue verification
│   ├── GWTC4_V2_REAL_DATA_AUDIT.json        # Official LVK GWTC-4.0 v2 conditioned audit
│   └── ... (all v2.1 / k=6 Jeans / k=7 benchmark receipts)
├── scripts/
│   ├── k6_causal/                           # Inverse reconstruction, live 4-catalog SN swaps, external audits
│   ├── k6_quadcap/                          # Zero-dependency symbolic QuadCap UV & attractor verifier
│   ├── k6_jeans/                            # Archived v2 instantaneous k=6 Jeans scripts
│   ├── lib/                                 # Portable relative path registry & pure-JS .npz reader
│   ├── fetch_gwtc4_v2.sh                    # Downloads LVK GWTC-4.0 v2 chains (~145 MB)
│   └── verify_*.mjs                         # Standalone Node.js v1 / Branch T / GWTC-4.0 audits
├── data/
│   ├── des_dovekie/                         # DES-Dovekie 1,820 SNe (HD CSV + STAT+SYS.npz storing inv_cov)
│   ├── pantheon_plus/                       # Pantheon+ 1,590 SNe (z > 0.01 + STAT+SYS.cov)
│   ├── desi_bao_dr2/                        # DESI DR2 13-point Gaussian BAO mean & covariance
│   ├── union3/                              # Union3 22-node distance vector & covariance
│   └── gwtc4_v2/                            # LVK README (run scripts/fetch_gwtc4_v2.sh for chains)
└── native_class/
    ├── BUILD_CLASS.md                       # Pinned upstream mochi_class_public build guide (bare RT & QuadCap_RT)
    ├── k6_causal/                           # Portable bare-RT k=6 CLASS harness & qb_class_k6causal patcher
    ├── k6_quadcap/                          # Portable QuadCap_RT k=6 CLASS harness & qb_class_quadcap patcher
    ├── k6_jeans/                            # Archived instantaneous k=6 Jeans harness & patcher
    ├── rt.h, table.h, tensor.h              # Nonlocal background/perturbation/tensor CLASS C hooks
    └── ... (six-block harness, seeds & RESULTS.json)
```

*(Note on `data/des_dovekie/STAT+SYS.npz`: the compressed archive stores the pre-inverted covariance matrix `inv_cov` directly for fast likelihood evaluation.)*
