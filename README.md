# Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24583865.svg)](https://doi.org/10.5281/zenodo.24583865)

**Author:** Mark Beylin (Independent Researcher)  
**Date:** November 27, 2026  
**Repository:** https://github.com/mbeylin/levity-release (tag `v2.2-causal-k6`)  
**Zenodo DOI:** https://doi.org/10.5281/zenodo.24583865  
**Preprint PDF:** [`paper/cosmic_levity_paper.pdf`](paper/cosmic_levity_paper.pdf) (REVTeX 4.2, 61 references)  
**Canonical Markdown:** [`paper/cosmic_levity_paper.md`](paper/cosmic_levity_paper.md)  
**Supplement (Archived v1 / $k=7$ Validation Gates):** [`paper/COSMIC_LEVITY_SUPPLEMENT.md`](paper/COSMIC_LEVITY_SUPPLEMENT.md)

This repository contains the self-contained, path-independent reproducibility package for *Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation*: the compiled REVTeX 4.2 preprint and LaTeX source, all six publication vector figures, the two-command clean-checkout verifier (`reproduce.py`), pinned upstream `CLASS` build instructions (`native_class/BUILD_CLASS.md`), the strictly $k = 6$ fully causal covariant perturbation engine patch (`qb_class_k6causal`), archived instantaneous $k = 6$ Jeans and $k = 7$ v1 benchmarks, machine-readable JSON audit receipts, and public cosmological datasets.

---

## Core Proposal & Headline Results ($k = 6$, Fully Causal, Covariant, No Fitted Continuous Threshold or Lag Parameters)

Cosmic Levity is a six-parameter ($\Delta k = 0$ vs. flat $\Lambda$CDM) nonlocal extension of General Relativity with no cosmological constant ($\Lambda_{\rm eff} = 0$), constant scalar-sector Planck mass ($M_{\rm eff}^2 = 1$), causal signal speed $v_s = c$, and no dark-energy fluid or scalar field. Replacing $\Omega_\Lambda$ with a single infrared mass scale $M_{\rm RT}^2 \approx 2.99\,H_0^2$, the model couples Maggiore's covariantly conserved transverse-projected trace stress to a critically damped relativistic Cattaneo order-parameter field $P(x)$ sourced by the exact Doroshkevich–Lee–Shandarin one-axis collapse fraction $p_F(x)$ smoothed at the linear-theory **Gnedin (2000) baryon filtering mass $M_F(z)$** using four published Ly$\alpha$-forest IGM temperature anchors $T_0(z)$ (Walther 2018; Walther et al. 2019):

$$G_{\mu\nu} - M_{\rm RT}^2\Bigl(-g_{\mu\nu}\,\chi(P)\Bigr)^T = \frac{8\pi G}{c^4}\,T_{\mu\nu}^{\rm mat}, \qquad \chi(P) = 4P(1 - P),$$
$$\bigl(-\Box_{\rm ret} + 3\Theta\,u_m^\mu\nabla_\mu + 4\Theta^2\bigr)\,P(x) = 4\Theta^2\,p_F(x), \qquad \Theta \equiv \nabla_\mu u_m^\mu.$$

### Locked Six-Block Full-CMB Native `CLASS` Results (`qb_class_k6causal`, `pars[3] == 9`)
Evaluated on six non-overlapping datasets (`CamSpec PR4` + `lowTT` + `SimAll lowEE` + `DESI DR2 BAO` + `DES-Dovekie 1,820 SNe` + `ACT/Planck × unWISE` lensing; $N_6 = 11{,}875$, $\ln N_6 = 9.3822$):

- **`K6_CausalFilter_Walther` (`k = 6`, LIVE $\delta P + \delta\Theta$, exact $\bar{p}_F'$ Hermite gauge channel):**
  - $Q_6 = 12673.1994$, hybrid nuisance-marginalized $Q_{6,\rm marg} = 12722.5320$ (analytic $M_B$ SN + 4-replica SMC over 36 lensing nuisances, SE $= 0.053\,Q$ + profiled Planck PR4 CMB nuisances).
  - **$\Delta Q_6 = -13.521$**, **$\Delta Q_{6,\rm marg} = -13.590$**, **$\Delta\mathrm{BIC}_6 = -13.521$** vs. flat $\Lambda$CDM ($12686.7206$), two-start locked spread $0.0639\,Q$.
  - **Exact baseline six-parameter tuple:** $\omega_b = 0.02222339$, $\omega_c = 0.11912634$, $\ln(10^{10} A_s) = 3.04200489$, $n_s = 0.96335213$, $\tau_{\rm reio} = 0.05465642$, $m^2 = 16.37720574$ ($H_{100}^2$ units; $M_{\rm RT}^2/H_0^2 = 2.9884$, $H_0 = 67.578\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, $S_8 = 0.8281$, $w_{\rm eff}(0) = -0.8949$, $z_{\rm pk} = 1.0402$); integrated from $N_{\rm init} = -9.21044$ ($z_{\rm init} = 10{,}000$) with $\bar{W} = \bar{W}' = P = P' = 0$ and radiation-era Mészáros $(D, D_N)$.
  - Compiled from `CLASS v3.3.3` patched from pinned `mochi_class_public` commit `2b0b16e4601effe416714ad330d2ee8cad289e4c` (`qb_class_k6causal` SHA-256 `5bc3eee3245469052fb08792c60402c9808994315ec5aa7d76a97e2ba8638ee1`), with `classy v3.3.4` for live $\sigma(M)$.
- **Model-selection accounting (`receipts/V22_CLAUDE_V15_ADDITIONS.json` & `receipts/K6_CAUSAL_LOOK_ELSEWHERE.json`):**
  - Single-likelihood six-block continuous filtering-scale Laplace marginalization ($M/M_F \in [1/8, 16]$, width $\ln 128$, cost $+2.26$): **$\Delta Q_{6,\rm eff} = -11.27$** ($\approx 280:1$).
  - Assumption-free six-block worst-case discrete 64-model bound ($+2\ln 64 = +8.32$): **$-5.20$** ($\approx 13.5:1$).
  - Transferred three-block 64-model equal-weight BIC menu adjustment ($+4.49$): **$-9.04$** ($\approx 92:1$).
- **Key `v2.2` robustness & audit results:**
  - **Pure synchronous-gauge time-shift verification (`receipts/V22_GAUGE_AND_MG_AUDIT.json`):** Explicit $\bar{p}_F'$ Hermite spline channel cancels pure residual gauge shifts to **$2.88\times 10^{-11}$** (fixing the `v2.1` `Pbarp` gauge discrepancy while shifting locked $Q_6$ by $1.8\times 10^{-7}$).
  - **True absolute Poisson couplings (`cdm + b + ncdm[0]` $\Delta_m$, validated `1.000000` on `gr_class` $\Lambda$CDM):** At $z = 0, k = 0.10\,\mathrm{Mpc}^{-1}$, $\mu_{\rm abs} = 1.000062$, $\Sigma_{\rm abs} = 0.999997$, $\eta_{\rm abs} = 0.99987$ ($\Sigma_{\rm caus}/\Sigma_{\rm hom} = 1.000000$ to six decimals; horizon-scale `RT` metric-auxiliary shift $\mu_{\rm abs}^{\rm hom} = 0.9541, \Sigma_{\rm abs}^{\rm hom} = 0.9663$ at $k = 0.001\,\mathrm{Mpc}^{-1}$). Complete quasi-static forcing matches native `CLASS` $\mu_{\rm caus}/\mu_{\rm hom} - 1$ to $0.6\%\text{--}2.0\%$ across $z \in [0, 2]$.
  - **Locked general accelerating-background Gnedin Eq. (4) ODE:** $Q_6 = 12673.2849$, $Q_{6,\rm marg} = 12722.6216$ ($\Delta Q_6 = +0.0855$ vs. EdS kernel; $-13.436$ vs. $\Lambda$CDM).
  - **Truly live-source SN-catalog swaps & No-SN (zero SN-trained template, live `classy` $\sigma(M_F)$ + coupled $D(a)$ at every point):** DES-Dovekie ($\Delta\chi^2_3 = -10.68$), Pantheon+ ($-8.78$), Union3 ($-10.99$), and No supernovae ($-5.76$), locking $H_0 = 67.49\text{--}67.57$ and $\Xi(1) = 0.8737\text{--}0.8741$.
  - **Cold pre-reionization neutral gas ($z > z_{\rm re}$, 3-block distance scan):** At $z_{\rm re} = 7.76$, adiabatic neutral gas gives $\Delta\chi^2_3 = -9.09$ ($\Xi(1) = 0.8957$); adding Tseliakhovich–Hirata streaming velocity $v_{bc}$ gives $\Delta\chi^2_3 = -9.41$ ($\Xi(1) = 0.8904$). Establishes a baryon-specific monotonic $\Xi(1)$–$z_{\rm re}(\tau)$ correlation spanning $\Xi(1) = 0.874\text{--}0.901$ across $z_{\rm re} = 6\text{--}30$.
  - **Expansion-data inverse source reconstruction (`receipts/V22_INVERSE_AND_TIMING.json`):** Self-test accurate to $2.16\times 10^{-5}$ in $p_F$; on 400 Planck + DESI DR2 + DES-Dovekie $w_0 w_a$CDM draws (zero baryonic input), $100\%$ require an interior susceptibility peak ($z_{\rm pk} = 0.71^{+0.21}_{-0.11}$, $\Xi(1)_{\rm req} = 0.895^{+0.025}_{-0.014}$), $97.2\%$ lie within physical $[0, 1]$ bounds, and baryonic $p_F(z)$ threads directly through the $1\sigma\text{--}2\sigma$ band across $z \in [0, 4]$.
  - **Standard sirens & LVK GWTC-4.0 v2 (`receipts/GWTC4_V2_REAL_DATA_AUDIT.json`):** $\Xi(1) = 0.8729 \pm 0.0015$ ($\Xi_0 = 0.8419, n = 2.273, c_M = -0.592$; cold pre-reionization $0.890\text{--}0.895$ inside the $68\%$ CI of all five LVK chains), matching direct `tensor.h` ODE integration to $3.6\times 10^{-9}$. Testable against GR at $4.0\text{--}15.8\sigma$ (LISA + EM) and $\sim 19.8\sigma$ (ET + EM).
  - **Future tensor-stability EFT boundary (`receipts/V22_CLAUDE_V15_ADDITIONS.json`):** Subhorizon GW anti-damping ($1 + \delta_M = 0$) occurs at $a = 2.98$ ($+19.8\,\mathrm{Gyr}$) and superhorizon shear instability ($3 + 2\delta_M = 0$) at $a = 4.35$ ($+28.4\,\mathrm{Gyr}$), bounding physical EFT validity to $a \lesssim 3$.

---

## Quickstart: Two-Command Clean-Checkout Verification

### 1. Install Python Dependencies & Run Fast Independent Verification (~45 s)
```bash
pip install -r requirements.txt
python reproduce.py quick
```
`reproduce.py quick` verifies six independent checks from scratch with zero precomputed tables or host paths:
1. Locked background integration & Bianchi conservation (`< 1e-9`)
2. Direct `tensor.h` ODE vs. Eq. (14) standard-siren identity (`< 1e-8`)
3. Analytic timing threshold ($\nu_{50} = 0.5314$) & sensitivity slopes
4. Exact expansion-history inverse reconstruction self-test (`< 3e-5` in $p_F$)
5. Live-source 3-block distances (Planck + DESI DR2 + DES-Dovekie, Pantheon+, Union3, No-SN)
6. Future tensor anti-damping ($a = 2.98$) & shear ($a = 4.35$) stability boundaries

### 2. Build Pinned Native `CLASS` Binaries & Verify Gauge + Absolute $(\mu_{\rm abs}, \Sigma_{\rm abs})$
Follow [`native_class/BUILD_CLASS.md`](native_class/BUILD_CLASS.md) to clone pinned `mochi_class_public` (`2b0b16e4601effe416714ad330d2ee8cad289e4c`), compile `qb_class_k6causal` and `gr_class`, and run:
```bash
python reproduce.py mg
```
This runs the pure synchronous-gauge time-shift test (`2.9e-11`) and reproduces Table 6's exact `gr_class` (`1.000000`), `Homog`, and `Causal` absolute Poisson couplings.

### 3. Recompile Preprint PDF From Canonical Markdown (Node.js $\ge 18$ + `pdflatex`)
```bash
node paper/build_revtex_pdf.mjs
```

### 4. Archived v1 / `Branch T` / LVK GWTC-4.0 v2 Audits (Zero-Dependency Node.js $\ge 18$)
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
├── reproduce.py                             # Two-command clean-checkout verifier (`quick` and `mg` modes)
├── paper/
│   ├── cosmic_levity_paper.pdf              # Compiled REVTeX 4.2 preprint (Nov 27, 2026, 61 references)
│   ├── cosmic_levity_paper.tex              # Generated LaTeX source
│   ├── cosmic_levity_paper.md               # Canonical Markdown manuscript
│   ├── COSMIC_LEVITY_SUPPLEMENT.md          # Archived v1 (k=7) companion supplement & validation gates
│   ├── build_revtex_pdf.mjs                 # Markdown -> REVTeX 4.2 -> PDF compiler
│   ├── generate_k6_figures.py               # Publication figure generator (Figures 1-6, PNG/PDF)
│   └── figures/                             # fig_k6_{1..6}_*.{png,pdf} + archived v1 figures
├── receipts/                                # Machine-readable JSON audit receipts (zero host paths)
│   ├── V22_GAUGE_AND_MG_AUDIT.json          # Pure time-shift gauge test (2.9e-11) & absolute mu/Sigma
│   ├── V22_INVERSE_AND_TIMING.json          # Expansion-data inverse p_F(z) & analytic timing
│   ├── V22_CLAUDE_V15_ADDITIONS.json        # 3x3 rate-mass grid, continuous M marg, a=2.98/4.35, z_re scan
│   ├── V22_CHECKPOINT_SUMMARY.json          # Consolidated v2.2 locked endpoints & live-source SN swaps
│   ├── GWTC4_V2_REAL_DATA_AUDIT.json        # Official LVK GWTC-4.0 v2 conditioned audit
│   └── ... (all v2.1 / k=6 Jeans / k=7 benchmark receipts)
├── scripts/
│   ├── k6_causal/                           # Causal Cattaneo audits, external RSD/MG/S8 checks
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
    ├── BUILD_CLASS.md                       # Pinned upstream mochi_class_public build guide
    ├── k6_causal/                           # Portable causal k=6 CLASS harness & qb_class_k6causal patcher
    ├── k6_jeans/                            # Archived instantaneous k=6 Jeans harness & patcher
    ├── rt.h, table.h, tensor.h              # Nonlocal background/perturbation/tensor CLASS C hooks
    └── ... (six-block harness, seeds & RESULTS.json)
```

*(Note on `data/des_dovekie/STAT+SYS.npz`: the compressed archive stores the pre-inverted covariance matrix `inv_cov` directly for fast likelihood evaluation.)*

---

## Contributing & Open Collaboration

Independent reproduction, critical scrutiny, and collaboration are warmly welcomed. Whether you are auditing the Boltzmann pipeline, running full six-dimensional MCMC or nested-sampling chains, calibrating the baryonic collapse response against hydrodynamic simulations, testing the standard-siren and ultra-large-scale clustering predictions, or investigating UV/IR-stable late-time completions, please feel free to open an issue, submit a pull request, or reach out directly.
