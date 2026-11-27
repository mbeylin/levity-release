# Archived Historical Supplement (v1 / $k = 7$ Development): Code Verification and Extended Audits

> **Archival Notice:** This supplement documents the historical $k = 7$ radiative-baryon-heat (`Branch T`) development audits and Node.js verification scripts archived in `scripts/verify_*.mjs`. For the current six-parameter ($k = 6$) fully causal covariant Cosmic Levity paper (*Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation*, `v2.2-causal-k6`), see [`../README.md`](../README.md), [`../reproduce.py`](../reproduce.py), [`../native_class/BUILD_CLASS.md`](../native_class/BUILD_CLASS.md), and the `v2.2` audit receipts in `../receipts/`.

**Author:** Mark Beylin (November 2026)

---

## S.1 Software Environment, Numerical Tolerances, and Reproducibility Manifest

All standalone analytical and numerical audits were executed in Node.js (v20.17, standard IEEE-754 double precision, using self-contained RK4 integrators, Gauss–Jordan matrix inversions, Cholesky decompositions, Simpson quadrature, and Nelder–Mead optimization with convergence tolerances $10^{-6}\text{--}10^{-11}$, zero external black-box libraries beyond standard filesystem I/O and the repository's `.npz` loader). Native cosmological Boltzmann calculations were performed in a modified fork of CLASS v3 (Blas, Lesgourgues & Tram 2011) linked against the official `Planck PR4 CamSpec` NPIPE likelihood, `Planck 2018 lowTT`, `SimAll lowEE`, `DESI DR2 BAO`, `DES-Dovekie` Type Ia supernovae (`STAT+SYS`), and `ACT/Planck × unWISE` (`ThreeXTwoACTPlanck` with `use_cleft = True`, `want_lensing_lklh_correction = True`).

### Archived Verification Scripts and Machine-Readable Receipts

| Audit Scope | Script | Machine-Readable Receipt |
| :--- | :--- | :--- |
| **Unified Single-Pipeline Tables (Tables 2, 5, 6, 8):** Calibrated Planck CMB distance priors + DESI DR2 BAO + DES-Dovekie / Pantheon+ / Union3 / No-SN swaps, kernel comparisons, covariant controls, and non-parametric 4-node $\chi(\ln x)$ spline | [verify_unified_paper_tables.mjs](verify_unified_paper_tables.mjs) · [verify_union3_addon.mjs](verify_union3_addon.mjs) | [UNIFIED_SINGLE_PIPELINE_AUDIT.json](UNIFIED_SINGLE_PIPELINE_AUDIT.json) |
| **Sheth–Tormen Dark-Matter Halo Threshold Scan (Tables 5 & 8):** Exact $J_{\rm DM} \propto \rho_m\,dF_{\rm ST}(>M_{\rm min})/d\ln a$ scan across $M_{\rm min} = 10^9\text{--}10^{13}\,M_\odot$ (Eisenstein–Hu $\sigma_0(M)$, Planck 2018 $\sigma_8 = 0.811$) and SFRD-marginalized multi-survey separation | [verify_halo_threshold_scan.mjs](verify_halo_threshold_scan.mjs) | [HALO_THRESHOLD_SCAN_AUDIT.json](HALO_THRESHOLD_SCAN_AUDIT.json) |
| **Real-Data LVK GWTC-4.0 v2 & O5 Standard-Siren Audit (Table 4):** Direct scalar-compatibility evaluation of published ApJL 1007, L17 (2026) LVK GWTC-4.0 Zenodo v2 chains (`10.5281/zenodo.22284039`) with induced-prior Savage–Dickey density ratios, plus v1 archive (`16919645`) and `CHIMERA 2.0` O5 (`17143346`) | [verify_gwtc4_v2_audit.mjs](verify_gwtc4_v2_audit.mjs) · [verify_gwtc4_real_data_audit.mjs](verify_gwtc4_real_data_audit.mjs) | [GWTC4_V2_REAL_DATA_AUDIT.json](GWTC4_V2_REAL_DATA_AUDIT.json) · [GWTC4_REAL_DATA_AUDIT.json](GWTC4_REAL_DATA_AUDIT.json) |
| **Channel-Resolved Baryonic Heat (Neutrinos + Delayed SSP), Rescaling Invariance, and Bianchi I $H_{\rm geom}^2 = 0$ Audit (Sections 4.1–4.2, 8.2, Table 9):** Branch E vs. Branch T refits, $Q_B \to A Q_B$ invariance, and exact $H_{\rm geom}^2 = 0$ vs. $H = 0$ domain-boundary audit | [verify_p01_neutrino_and_p05_bianchi.mjs](verify_p01_neutrino_and_p05_bianchi.mjs) | [P01_P02_P05_CLOSURE_AUDIT.json](P01_P02_P05_CLOSURE_AUDIT.json) |
| **Joint 7D Cosmology + Astrophysics MCMC & 2,000 Calibrated Non-Nested Kernel Mocks (Sections 5, 6.1, Table 3):** 4-chain 4D/7D MCMC posteriors + $6\times 6$ $\Xi(z)$ covariance, plus monotone-truth mock calibration ($p = 0.0045 \pm 0.0015$) | [verify_tier1_mcmc_and_kernel_mocks.mjs](verify_tier1_mcmc_and_kernel_mocks.mjs) | [TIER1_P04_P11_P13_MCMC_MOCKS_AUDIT.json](TIER1_P04_P11_P13_MCMC_MOCKS_AUDIT.json) |
| **Source-Identifiability SVD, Causal Dynamical Filter, and Primordial Memory Transfer Matrix (Sections 4.2, 7):** 8-mode SVD singular values across survey tiers, $\tau_R^2\ddot{\bar{f}} + \tau_R\dot{\bar{f}} + \bar{f} = f$ lag scan, and $(U_{\rm init}, C_{S_0})$ transfer bounds | [verify_tier1_svd_causal_primordial.mjs](verify_tier1_svd_causal_primordial.mjs) | [TIER1_P03_P06_P07_AUDIT.json](TIER1_P03_P06_P07_AUDIT.json) |
| **Principal-Symbol Hyperbolicity, Finite-$k$ Horizon Stability, and Rolling-Background Local/Binary Matching (Sections 4.3, 8.1):** $\det M = (\omega^2 - k^2)^2 = 0$, 11-mode $k \in [10^{-4}, 1]\,\text{Mpc}^{-1}$ evolution, and LLR/binary waveform bounds | [verify_tier1_stability_and_local_matching.mjs](verify_tier1_stability_and_local_matching.mjs) | [TIER1_P08_P15_STABILITY_LOCAL_AUDIT.json](TIER1_P08_P15_STABILITY_LOCAL_AUDIT.json) |
| **Sequestering Residual & Dimension-6 EFT Future Regulator (Section 8.3 & Table 9):** Kaloper–Padilla 4-volume sequestered residual and dimension-6 breakdown-scale operator at $\Lambda_S = \frac{9}{2}H_{\rm geom}$ | [verify_eft_future_regulator.mjs](verify_eft_future_regulator.mjs) | [FRONT2_FRONT3_EFT_AUDIT.json](FRONT2_FRONT3_EFT_AUDIT.json) |
| **Front 1:** Complete $100\,\text{GeV}\to z=0$ baryon-fluid $Q_B$ thermal budget (Fermi–Dirac $e^+e^-$, Peebles Compton ODE, QCD, BBN, recombination, stars + 8% AGN) & non-perturbative lognormal $R_s$ smoothing audit | [verify_front1_baryon_qb_budget_and_smoothing.mjs](verify_front1_baryon_qb_budget_and_smoothing.mjs) | [FRONT1_BARYON_QB_AUDIT.json](FRONT1_BARYON_QB_AUDIT.json) |
| **Front 2:** Minimal Maggiore `RT` future friction crossing ($a_{\rm crit} = 7.73$) & exact all-orders nonlinear Bianchi I anisotropic-shear backreaction solver | [verify_front2_bianchi1_and_rt_future.mjs](verify_front2_bianchi1_and_rt_future.mjs) | [FRONT2_BIANCHI1_AND_RT_AUDIT.json](FRONT2_BIANCHI1_AND_RT_AUDIT.json) |
| **Front 3:** Companion 2,000-mock global look-elsewhere calibration, SFRD-tilt-marginalized carrier forecast, and CV-limited ISW S/N | [verify_front3_nonparam_carrier_and_mocks.mjs](verify_front3_nonparam_carrier_and_mocks.mjs) | [FRONT3_NONPARAM_CARRIER_MOCKS_AUDIT.json](FRONT3_NONPARAM_CARRIER_MOCKS_AUDIT.json) |
| Exact synchronous & Newtonian gauge linearization of $H_{\rm geom}$, IR vacuum regulator $\mu_{\rm IR}$, Källén–Lehmann double-pole check, and inverse-distance-ladder / low-$z$ siren drift | [verify_covariance_ghosts_and_h0.mjs](verify_covariance_ghosts_and_h0.mjs) | [COVARIANCE_GHOSTS_AND_H0_AUDIT.json](COVARIANCE_GHOSTS_AND_H0_AUDIT.json) |
| Analytic vs. RK4 ODE primordial impulse check (Law A vs. Law B), unified screening table, symmetric pair operator, and conformal-anomaly coefficient | [verify_law_ab_impulse_and_unified_table.mjs](verify_law_ab_impulse_and_unified_table.mjs) | [LAW_AB_IMPULSE_AND_UNIFIED_AUDIT.json](LAW_AB_IMPULSE_AND_UNIFIED_AUDIT.json) |
| Calibrated Sheth–Tormen DM halo collapse sweep ($10^9\text{--}10^{13}\,M_\odot$), 1D carrier mixture profile, and projected distinguishability | [verify_source_identifiability_and_qrad.mjs](verify_source_identifiability_and_qrad.mjs) | [SOURCE_IDENTIFIABILITY_AND_QRAD_AUDIT.json](SOURCE_IDENTIFIABILITY_AND_QRAD_AUDIT.json) |
| Native CLASS subhorizon linear gravitational couplings $\mu(k, z)$ and $\Sigma(k, z)$ across $z \in [0, 3.2]$, $k \ge 0.05\,\text{Mpc}^{-1}$ | [verify_c1_native_mu_sigma.mjs](verify_c1_native_mu_sigma.mjs) | [C1_NATIVE_MU_SIGMA_AUDIT.json](C1_NATIVE_MU_SIGMA_AUDIT.json) |
| Two-dimensional $(\alpha, \gamma)$ kernel scan, cosmic chronometer compatibility, and asymptotic coasting analysis | [audit_phase2_referee_revisions.mjs](audit_phase2_referee_revisions.mjs) | [PHASE2_REFEREE_AUDIT.json](PHASE2_REFEREE_AUDIT.json) |
| Stationary frozen-boundary compact-object checks, rotational vector modes, and quasi-static NFW halo estimates | [verify_strong_field_and_vector_modes.mjs](verify_strong_field_and_vector_modes.mjs) · [verify_halo_cleft_and_gw_forecasts.mjs](verify_halo_cleft_and_gw_forecasts.mjs) | [STRONG_FIELD_AND_VECTOR_AUDIT.json](STRONG_FIELD_AND_VECTOR_AUDIT.json) · [HALO_CLEFT_AND_GW_FORECAST_AUDIT.json](HALO_CLEFT_AND_GW_FORECAST_AUDIT.json) |
| Early-model exclusions (Deser–Woodard $R[1+f(Y)]$, `RR`, non-wave $\Theta^2$ and local binding-work slip) and 1+1D spherical retarded PDE | [reconstruct_dw19_and_check_gates.mjs](reconstruct_dw19_and_check_gates.mjs) · [simulate_1d_spherical_levity_building_block.mjs](simulate_1d_spherical_levity_building_block.mjs) | [PRUNED_MODELS_EXACT_BENCHMARK.json](PRUNED_MODELS_EXACT_BENCHMARK.json) |
| Nonperturbative QCD Veneziano-ghost scale, perturbative loop suppression ($10^{-96}/10^{-122}$), and causal-diamond scaling audit | [verify_everest_qcd_and_qg.mjs](verify_everest_qcd_and_qg.mjs) | [EVEREST_QCD_AND_QG_AUDIT.json](EVEREST_QCD_AND_QG_AUDIT.json) |
| Full archived 65-page technical dossier (including historical six-phase census, fixed-nuisance `v3` tables, and interpretive Lindblad/thermodynamic analogies) | [COSMIC_LEVITY_EXTENDED_ARCHIVE_v5.md](COSMIC_LEVITY_EXTENDED_ARCHIVE_v5.md) | [REPRODUCIBILITY_MANIFEST.md](REPRODUCIBILITY_MANIFEST.md) |

---

## S.2 Native Boltzmann Campaign Mapping (Internal Identifiers to Paper Nomenclature)

To keep the main manuscript free of internal pipeline identifiers while preserving full audit traceability:

| Plain-English Name in Main Text | Archived Repository Identifier | Receipt Path |
| :--- | :--- | :--- |
| Baryon Radiative Relaxation (live `Q_B / H_geom`, stars + 8% AGN, non-overlapping 6-block, completed) | `Levity_QB_Live` (`v6`, 11/11 fits complete) | [v6 Report](../btg_levity_v6_publication/REPORT.md) · [v6 RESULTS.json](../btg_levity_v6_publication/RESULTS.json) |
| Total-Heat Baryon Radiative Relaxation (`Branch T`: delayed Chabrier-SSP photons + 3% nuclear $\nu$ + prompt core-collapse $\nu$ + 8% Shen AGN, locked 6-block, completed) | `btg_levity_v6_branchT` (locked spread `0.0018`, $\Delta Q_6 = -12.42$, $\Xi(1) = 0.865$) | [BRANCH_T_RESULTS.json](../btg_levity_v6_branchT/BRANCH_T_RESULTS.json) · [Micro-Mechanism & Calorimetry Report](../btg_levity_v6_branchT/MICROMECHANISM_CALORIMETRY_AND_DISCRIMINANTS_REPORT.md) |
| Covariant Baryon-Density Clock ($J \propto n_B^{1/3} \propto a^{-1}$, non-overlapping 6-block, completed) | `Levity_Clock_a2` (`v6`, legacy identifier for $a^{-1}$ source) | [v6 RESULTS.json](../btg_levity_v6_publication/RESULTS.json) |
| Non-Overlapping 6-Block Baselines (`LCDM`, `CPL`, `Mirage`, `Thawing`, `Minimal_RT`, `LCDM_freeMnu`, `Levity_QB_Monotone`, no-SN pair) | `btg_levity_v6_publication` (all 11 fits complete) | [v6 RESULTS.json](../btg_levity_v6_publication/RESULTS.json) |
| Historical 8-Block Baryon Radiative Relaxation (thin-bin $j_{\rm bol}/H_{\rm fid}$, $b_{\rm tot}=0$) | `V5_Qrad_Hfid_bTot0` | [v5 Preregistration](../btg_levity_v5_source_attribution/PREREGISTRATION.md) |
| Historical 8-Block Star-Formation Proxy (reprojected, $b_{\rm tot} \in \{0, 1, 2\}$, + 2,000 Hessian draws) | `V4_Reproj_b1` (`_bTot0`, `_bTot1`) | [v4 Report](../btg_levity_v4_hardening/REPORT.md) · [v4 Hessian](../btg_levity_v4_hardening/hessian_and_predictions.json) |
| Historical 8-Block Constant-Timescale ($H$-free) Radiative Source | `V5_Qrad_Hfree_bTot0` | [v5 Preregistration](../btg_levity_v5_source_attribution/PREREGISTRATION.md) |
| Historical Pre-JWST Star-Formation Control (Madau–Dickinson 2014 only) | `V4_Reproj_MD14` | [v4 Report](../btg_levity_v4_hardening/REPORT.md) |

---

## S.3 Summary of Numerical Validation Gates (Modified CLASS)

All perturbation and background gates verified prior to likelihood scoring:
- Background rescaling invariance: $6.4 \times 10^{-15}$.
- Synchronous-gauge pure-time-shift Lie-derivative source audit across $b_{\rm tot} \in \{0, 1, 2\}$: $2.8 \times 10^{-16}$.
- Dormant/source-off code-path test (verifying inactive nonlocal hooks recover standard GR): $P(k)$ matches to $1.9 \times 10^{-12}$, constant-response $-2\ln\mathcal{L}$ to $1.7 \times 10^{-7}$.
- Aligned Runge–Kutta Einstein constraint audits across $k \in \{0.001, 0.05, 0.2\}\,h\,\text{Mpc}^{-1}$: excess Hamiltonian residual $3.1 \times 10^{-11}$, absolute Hamiltonian $4.5 \times 10^{-10}$, energy conservation $8.2 \times 10^{-12}$, expanded-shear momentum conservation $4.3 \times 10^{-16}$.
- Outgoing gravitational-wave integration ($k = 0.05, 0.1, 0.2\,\text{Mpc}^{-1}$) vs. geometric-optics integral: $2.4 \times 10^{-7}$.
- Grid refinement sensitivity: $+2.2 \times 10^{-4}$ in $q$-sampling, $-7.3 \times 10^{-7}$ in $k$-sampling; perturbation tolerance tightening ($2\times 10^{-7} \to 2\times 10^{-9}$) shifts the late-ISW quadrupole by $1.5 \times 10^{-5}\,\mu\text{K}^2$.
