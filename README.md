# Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24583865.svg)](https://doi.org/10.5281/zenodo.24583865)

**Author:** Mark Beylin (Independent Researcher)  
**Date:** November 26, 2026  
**Repository:** https://github.com/mbeylin/levity-release (tag `v2.1-causal-k6`)  
**Zenodo DOI:** https://doi.org/10.5281/zenodo.24583865  
**Preprint PDF:** [`paper/cosmic_levity_paper.pdf`](paper/cosmic_levity_paper.pdf) (REVTeX 4.2, 60 references)  
**Canonical Markdown:** [`paper/cosmic_levity_paper.md`](paper/cosmic_levity_paper.md)  
**Supplement (v1 Archive & Validation Gates):** [`paper/COSMIC_LEVITY_SUPPLEMENT.md`](paper/COSMIC_LEVITY_SUPPLEMENT.md)

This repository contains the complete, self-contained reproducibility package for *Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation*: the compiled paper and REVTeX 4.2 source files, all five publication vector figures, the strictly $k = 6$ fully causal covariant native `CLASS` harness and exact perturbation engine patch (`qb_class_k6causal`), the archived instantaneous $k = 6$ Jeans harness (`k6_jeans`), all $k = 7$ v1 verification scripts and benchmarks (`Branch T`, `Weyl_T`, `Clock_a2`), machine-readable JSON audit receipts, and public cosmological datasets.

---

## Core Proposal & Headline Results ($k = 6$, Fully Causal, Manifestly Covariant, Zero Free Lag/Threshold Parameters)

Cosmic Levity is a six-parameter ($\Delta k = 0$ vs. flat $\Lambda$CDM) nonlocal extension of General Relativity with no cosmological constant ($\Lambda_{\rm eff} = 0$), constant scalar-sector Planck mass ($M_{\rm eff}^2 = 1$), causal signal speed $v_s = c$, and no dark-energy fluid or scalar field. Replacing $\Omega_\Lambda$ with a single infrared mass scale $M_{\rm RT}^2 \approx 2.99\,H_0^2$, the model couples Maggiore's covariantly conserved transverse-projected trace stress to a critically damped relativistic Cattaneo order-parameter field $P(x)$ sourced by the exact Doroshkevich–Lee–Shandarin one-axis collapse fraction $p_F(x)$ smoothed at the linear-theory **Gnedin (2000) baryon filtering mass $M_F(z)$** using four published Ly$\alpha$-forest IGM temperature anchors $T_0(z)$ (Walther 2018; Walther et al. 2019):

$$G_{\mu\nu} - M_{\rm RT}^2\Bigl(-g_{\mu\nu}\,\chi(P)\Bigr)^T = \frac{8\pi G}{c^4}\,T_{\mu\nu}^{\rm mat}, \qquad \chi(P) = 4P(1 - P),$$
$$\bigl(-\Box_{\rm ret} + 3\Theta\,u_m^\mu\nabla_\mu + 4\Theta^2\bigr)\,P(x) = 4\Theta^2\,p_F(x), \qquad \Theta \equiv \nabla_\mu u_m^\mu.$$

- **Locked six-block full-CMB native `CLASS` fit with LIVE exact covariant perturbations (`qb_class_k6causal`, `pars[3] == 9`)** (`CamSpec PR4` + `lowTT` + `SimAll lowEE` + `DESI DR2 BAO` + `DES-Dovekie 1,820 SN` + `ACT/Planck × unWISE` lensing; $N_6 = 11{,}875$, $\ln N_6 = 9.3822$):
  - **`K6_CausalFilter_Walther` (`k = 6`, LIVE $\delta P + \delta\Theta$):** $Q_6 = 12673.1994$ ($Q_{6,\rm marg} = 12722.5320$), **$\Delta Q_6 = -13.521$**, **$\Delta Q_{6,\rm marg} = -13.590$**, **$\Delta\mathrm{BIC}_6 = -13.521$** vs. flat $\Lambda$CDM ($12686.7206$), two-start locked spread $0.0639\,Q$.
  - **Exact baseline six-parameter tuple & starting data:** $\omega_b = 0.02222339$, $\omega_c = 0.11912634$, $\ln(10^{10} A_s) = 3.04200489$, $n_s = 0.96335213$, $\tau_{\rm reio} = 0.05465642$, $m^2 = 16.37720574$ ($H_{100}^2$ units; $M_{\rm RT}^2/H_0^2 = 2.9884$, $M_{\rm RT} = 2.492\times 10^{-33}\,\mathrm{eV}$, $m = 8.633\times 10^{-33}\,\mathrm{eV}$, $H_0 = 67.578\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$); integrated from $N_{\rm init} = -9.21044$ ($a_{\rm init} = 9.999\times 10^{-5}$, $z_{\rm init} = 10{,}000$) with $\bar{W} = \bar{W}' = P = P' = 0$ and radiation-era Mészáros $(D, D_N)$. Compiled from `CLASS v3.3.3` (`mochi_class_public`, `qb_class_k6causal` SHA-256 `75fa3bb099811f6ef4470c44ba9398d9f201abf6726ce574bf9f1e54bf622b5f`), with `classy v3.3.4` for live $\sigma(M)$.
  - Achieves the **#1 marginalized six-block score of any model tested ($k = 6$ or $k = 7$)**, matches $k = 7$ `Clock_a2` ($12673.1990$) in raw $Q_6$ with one fewer parameter, beats `Weyl_T` ($-13.36$), `Branch T` ($-12.42$), and prior instantaneous `K6_Jeans_Walther` ($-13.23$), and leads all $k = 7$ models by $9.4\text{--}10.5$ in raw $\Delta\mathrm{BIC}_6$ (and $w_0 w_a$CDM at $+5.46$ by $19.0$).
  - **Transparent 64-model BIC-derived model-weight accounting:** Combining all 51 prior exploratory $k = 6$ trials and all 13 new causal wave/damping operators ($M = 64$, equal-weight menu charge $+4.49$) yields an adjusted BIC-approximate score of **$-9.04$ ($\approx 92:1$ approximate weight ratio conditional on the 64-model catalog)**—leading $k = 7$ models by $4.9\text{--}6.0$ in adjusted BIC and exceeding $k = 7$ 1D Laplace threshold integrals ($-4.9$ to $-8.2$ under $2\text{--}6$ decade priors); even the worst-case discrete model-weight penalty ($+2\ln 64 = +8.32$) retains $-5.20$ ($\approx 13.5:1$).
  - **Robustness gates:** Self-consistent live growth (`liveD`) shifts $Q_6$ by $-0.0001$ ($|\Delta D(0)/D(0)| = 6.5\times 10^{-5}$); replacing Gnedin's matter-era kernel with the general accelerating-background Gnedin (2000) Eq. (4) ODE shifts $z_{\rm pk}$ by $+0.005$ ($1.040 \to 1.045$), $\Xi(1)$ by $< 0.0002$, and six-block $Q_6$ by $+0.091$ at fixed parameters; constant $T_0 \equiv 6500\,\mathrm{K}$ shifts $Q_6$ by only $+0.038$ ($\Delta\mathrm{BIC}_6 = -13.483$); scale brackets at $0.5\times$ and $2.0\times\,M_F$ degrade $Q_6$ by $+0.785$ and $+1.662$; zero numerical overshoot ($\le 1.4\times 10^{-20}$) and Bianchi conservation to $6.6\times 10^{-10}$.
- **Derived subhorizon GR limit & external growth audit (`qb_class_k6causal`):**
  - Hyperbolic causal dynamics automatically suppress subhorizon perturbations as $(6\mathcal{H}/k)^2$: in the standard comoving-matter Poisson convention ($\Delta_m$) at $z = 0, k = 0.10\,\mathrm{Mpc}^{-1}$, $\mu = 1.000066$, $\Sigma = 1.000000$ (unmodified lensing to six decimals), $\eta/\eta_{\rm GR} = 0.999868$ (shifting six-block $Q_6$ by only $+0.0294$ relative to $\delta P \equiv 0$, with exact covariant $\delta\Theta = \nabla_\mu u_m^\mu$ improving $Q_6$ by $-0.0353$ over `nodTheta`).
  - Matches $\Lambda$CDM on the non-overlapping 7-point spectroscopic RSD compilation ($\chi^2 = 5.79$ vs. $6.16$, $\Delta\chi^2 = -0.37$) and eliminates the $+11.4\%$ peculiar-velocity surge of instantaneous local coupling ($\Delta\chi^2 = -17.1$ vs. `Local_dQ` on Boruah+ 2020, $-14.9$ on Said+ 2020, $-3.38$ on Turner+ 2023 / Lai+ 2023).
  - External $S_8$ and $H_0$ follow the standard inverse ladder (fixed-prediction pulls): $S_8 = 0.8281$ ($+0.82\sigma$ vs. KiDS-Legacy, $+3.26\sigma$ vs. DES Y6 $3\times 2$-point compared to $+2.16\sigma$ for $\Lambda$CDM); $H_0 = 67.58$ ($-5.25\sigma$ vs. SH0ES compared to $-4.76\sigma$ for $\Lambda$CDM).
- **Supernova-catalog swaps (equal-$k$, $\Delta k = 0$ vs. $\Lambda$CDM):** DES-Dovekie ($\Delta\chi^2_3 = -10.58$), Pantheon+ ($-8.69$), Union3 ($-10.66$), and **No supernovae** ($-5.59$), locking $H_0 = 67.58\text{--}67.63\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$ across all four.
- **Parameter-free standard-siren prediction & direct tensor verification** (unmodified $\lambda = 0$, $S_0/a \to 0$ branch, $c_T = c$):
  - **$\Xi(z = 1) = d_L^{\rm GW}/d_L^{\rm EM} = 0.8729$** ($\Xi(0.3) = 0.9319$, $\Xi(0.5) = 0.9061$, $\Xi(2.0) = 0.8545$, $\alpha_M(0) = -0.637$), mapping to **$\Xi_0 = 0.8419$, $n = 2.273$** ($\Xi(z) = \Xi_0 + (1-\Xi_0)/(1+z)^n$, max residual $0.0033$ on $z \in [0, 3]$). Modeling pre-reionization gas as cold and neutral above $z_{\rm re}(\tau) = 7.7$ preserves the fit ($\Delta\chi^2_3 = -8.86$) while shifting $\Xi(1) \to 0.895$ ($\Xi_0 \to 0.866$), establishing a thermal-history range $\Xi(1) \approx 0.87\text{--}0.90$.
  - Direct numerical integration of `tensor.h`'s implemented tensor ODE $h'' + 2(\mathcal{H} + 4M_{\rm RT}^2\bar{W})h' + k^2 h = 0$ matches the expansion-history identity Eq. (14) to relative precision **$1.8\times 10^{-8}$** across $z \in [0.1, 3.0]$ (`receipts/RELEASE_VERIFICATION_CHECKS.json`).
  - Compatible with all five official LVK GWTC-4.0 v2 chains (`10.5281/zenodo.22284039`), and testable against GR ($\Xi_0 = 1$) at $4.0\text{--}15.8\sigma$ by published combined LISA + EM forecasts ($1\%\text{--}4\%$ on $\Xi_0$) and $\sim 19.8\sigma$ by combined Einstein Telescope + EM forecasts ($0.8\%$).
- **Far-future homogeneous evolution & tensor-friction boundary (stiff `Radau` solver):** Smooth homogeneous FLRW evolution exhibits **no future turnaround** ($H$ tracks $\mathcal{Q}_{\rm tr}/a$ once $9H^2 \ll \mathcal{Q}_{\rm tr}$): under held $T_0 = 6000\,\mathrm{K}$ acceleration ends at $a = 197.0$ when $P$ crosses $1/2$, while under monotonic $p_F$ expansion approaches coasting ($a H/H_0 \to 6.12$, $w_{\rm eff} \to -1/3$, no event horizon). The tensor-friction diagnostic $F_{\rm tensor}/H = 3 + 2\delta_M(a)$ remains $+2.363$ today and crosses zero at $a = 4.35$, delimiting the late-time phenomenological validity domain.

---

## Repository Layout

```text
levity-release/
├── README.md
├── paper/
│   ├── cosmic_levity_paper.pdf              # Compiled REVTeX 4.2 preprint (Nov 26, 2026)
│   ├── cosmic_levity_paper.tex              # Generated LaTeX source
│   ├── cosmic_levity_paper.md               # Canonical Markdown manuscript
│   ├── COSMIC_LEVITY_SUPPLEMENT.md          # v1 Companion supplement & validation gates
│   ├── build_revtex_pdf.mjs                 # Markdown -> REVTeX 4.2 -> PDF compiler
│   ├── generate_k6_figures.py               # Reproduces Figures 1-3 (PNG/PDF) from locked CLASS outputs
│   └── figures/                             # fig_k6_{1,2,3}_*.{png,pdf} + archived v1 figures
├── receipts/                                # Machine-readable JSON outputs for all k=6 causal, Jeans & k=7 audits
│   ├── K6_CAUSAL_Q6_CERTIFICATION_SUMMARY.json
│   ├── K6_CAUSAL_EXTERNAL_AUDIT.json
│   ├── K6_CAUSAL_LOOK_ELSEWHERE.json
│   ├── STAGE2_GATE_VERIFICATION.json
│   ├── STAGE1C_CRIT_CATTANEO.json
│   ├── K6_JEANS_Q6_CERTIFICATION_SUMMARY.json
│   ├── WEYL_Q6_CERTIFICATION_SUMMARY.json
│   └── ... (all v1 / Branch T / GWTC-4.0 v2 receipts)
├── scripts/
│   ├── k6_causal/                           # Causal Cattaneo triage, Gate 2, external RSD/MG/S8/future audit
│   ├── k6_jeans/                            # Archived v2 k=6 Jeans audits & 51-model menu scripts
│   ├── lib/                                 # Portable relative path registry & pure-JS .npz reader
│   ├── fetch_gwtc4_v2.sh                    # Downloads LVK GWTC-4.0 v2 chains (~145 MB)
│   └── verify_*.mjs                         # Standalone Node.js v1 / Branch T / GWTC-4.0 audits
├── data/
│   ├── des_dovekie/                         # DES-Dovekie 1,820 SNe (HD CSV + STAT+SYS.npz)
│   ├── pantheon_plus/                       # Pantheon+ 1,590 SNe (z > 0.01 + STAT+SYS.cov)
│   ├── desi_bao_dr2/                        # DESI DR2 13-point Gaussian BAO mean & covariance
│   ├── union3/                              # Union3 22-node distance vector & covariance
│   └── gwtc4_v2/                            # LVK README (run scripts/fetch_gwtc4_v2.sh for chains)
└── native_class/
    ├── k6_causal/                           # Fully causal covariant k=6 CLASS harness & qb_class_k6causal C patcher
    ├── k6_jeans/                            # Archived v2 instantaneous k=6 Jeans harness & qb_class_k6pert
    ├── rt.h, table.h, tensor.h              # Nonlocal background/perturbation/tensor CLASS C hooks
    └── ... (v6 six-block harness, seeds & RESULTS.json)
```

---

## Quickstart: Independent Reproduction

### 1. Recompile Paper PDF From Canonical Markdown
```bash
node paper/build_revtex_pdf.mjs
```

### 2. Core Causal $k = 6$ Verification Audits (Python with `numpy`, `scipy`, `classy`)
```bash
# Stage 1C critically damped Cattaneo 3-block SN swaps & analytic mu(k)
python scripts/k6_causal/stage1c_crit_cattaneo_and_perts.py

# Stage 2 native CLASS verification gate (Bianchi < 1e-9, zero overshoot, mu(k,z), low-l TT)
python scripts/k6_causal/stage2_causal_pert_gate.py

# External non-overlapping RSD, peculiar velocities, native CLASS mu(k,z), S8, SN & far-future audit
python scripts/k6_causal/audit_k6_causal_external.py
```

### 3. Archived v1 / `Branch T` / GWTC-4.0 v2 Audits (Zero-Dependency Node.js $\ge 18$)
```bash
node scripts/verify_front1_baryon_qb_budget_and_smoothing.mjs
node scripts/verify_p01_neutrino_and_p05_bianchi.mjs
node scripts/verify_unified_paper_tables.mjs
node scripts/verify_union3_addon.mjs
bash scripts/fetch_gwtc4_v2.sh && node scripts/verify_gwtc4_v2_audit.mjs
```

---

## Contributing & Open Collaboration

Independent reproduction, critical scrutiny, and collaboration are warmly welcomed. Whether you are interested in auditing the Boltzmann pipeline, running full six-dimensional MCMC or nested-sampling chains, calibrating the baryonic collapse response against hydrodynamic simulations, testing the standard-siren and ultra-large-scale clustering predictions, or investigating the deeper microscopic physics of how levity arises in our universe, please feel free to open an issue, submit a pull request, or reach out directly.
