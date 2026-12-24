# Cosmic Levity: Late-Time Acceleration from Structure Formation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24583864.svg)](https://doi.org/10.5281/zenodo.24583864)

**Author:** Mark Beylin (Independent Researcher)  
**Date:** December 24, 2026  
**Public Release:** `https://github.com/mbeylin/levity-release` (MIT License)  
**Zenodo All-Versions Concept DOI:** https://doi.org/10.5281/zenodo.24583864  
**Preprint PDF:** [`paper/cosmic_levity_paper.pdf`](paper/cosmic_levity_paper.pdf) (REVTeX 4.2, 39 pp., 0 warnings, 4 vector figures, 88 refs)  
**Canonical Markdown:** [`paper/cosmic_levity_paper.md`](paper/cosmic_levity_paper.md)  
**LaTeX Source:** [`paper/cosmic_levity_paper.tex`](paper/cosmic_levity_paper.tex)

This repository is the clean, self-contained, path-independent reproducibility package for **Cosmic Levity (v6.1)**—bringing all four cosmological models (`Both1_vc_free`, `Both1_Lya18pi2`, Flat $\Lambda$CDM, Flat $w_0w_a$CDM) to full **1,500-draw importance-sampling parity**. Earlier releases (`v2.1`–`v6.0`) remain permanently archived in git tags and under the Zenodo concept DOI above.

---

## Core Results (`N = 11,875`, Unified $3 \times 0.02\,\mathrm{eV}$ Neutrinos, $\Lambda_{\rm eff} = 0$)

- **Primary six-parameter model (`Both1_vc_free`, free halo circular speed $v_c$, broad prior $\log_{10}(v_c/\mathrm{km\,s^{-1}}) \in [1.0, 2.5]$):**
  - High-accuracy locked `Q6 = 12673.83` vs. flat $\Lambda$CDM `12686.76` (**$\Delta Q_6 = -12.92$** at equal $k = 6$), lying within `+0.31` of eight-parameter $w_0w_a$CDM (`12673.52`).
  - Profile-weighted $Q_6$ posterior (`1,494/1,500` valid PSIS draws, $\hat{k} = 0.46$, ESS $= 134.3$): **$v_c = 31.84 \pm 1.21\,\mathrm{km\,s^{-1}}$** (well within $1\sigma$ of the $31.26\,\mathrm{km\,s^{-1}}$ hydrogen reference), **$H_0 = 67.13 \pm 0.22\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$** (does not ease the SH0ES Hubble tension), and **$S_8 = 0.8252 \pm 0.0073$** (point optimum $0.8214$).
  - **CamSpec-9D-marginalized, unWISE-profiled conditional log evidence ratio:** **`+5.60 ± 0.11`** vs. flat $\Lambda$CDM and **`+5.28 ± 0.10`** vs. $w_0w_a$CDM (approximate Monte Carlo SE; fit `+6.46 / -0.15`, Occam `-0.88 / +5.30`), remaining positive across 1-decade (`+6.01 / +5.69`), linear `[10, 180]` (`+5.17`), narrower $h_{\rm dim}$ (`+4.91`), clipped $w_0w_a$ (`+4.56 / +3.60`), DESI Ly$\alpha$ full-shape+BAO (`+4.45 / +5.07`), Pantheon+ (`+4.80 / +6.23`), Union3 (`+6.14`), and supernova-free (`+3.39`) variants.
- **Conditional five-parameter reference case (`Both1_Lya18pi2`, fixed $v_\alpha = 31.264\,\mathrm{km\,s^{-1}}$, `1,498/1,500` valid draws, $\hat{k} = -0.26$, ESS $= 833.5$):**
  - Locked `Q6 = 12673.86` (`ΔQ6 = -12.90`), dedicated `Q8 = 12681.20`, posterior $H_0 = 67.20 \pm 0.22$, $S_8 = 0.8223 \pm 0.0039$, CamSpec-9D-marginalized $\ln B = +9.22 \pm 0.08$ vs. $\Lambda$CDM and $+8.90 \pm 0.06$ vs. $w_0w_a$CDM (and $+7.71 \pm 0.08$ / $+9.15 \pm 0.09$ on profiled $Q_8$).
- **Falsifiable predictions & 3D CAMELS diagnostics:**
  - Prospective primary $k = 6$ expansion trajectory (Table 7, peaking at $\Delta H/H = +1.26\%$ at $z = 0.446$, zero crossing at $z = 1.23$ vs. $\Lambda$CDM, within $0.74\%$ in $D_H/r_d$ of $w_0w_a$CDM at $z < 2.3$).
  - Conditional initial-condition & timing predictions (Table 8): $52.3\%$ of today's processed share by $z = 2$, growing comoving radius $R_A = 0.188 \to 0.409\,\mathrm{Mpc}$, high-redshift tidal shear $K_A(z = 6) = +0.916$ with net-addition sign reversal at $z = 4.84$.
  - Eight-snapshot 3D CAMELS-IllustrisTNG diagnostics (Table 9) confirm none of the instantaneous gas proxies examined yet tracks $F(z)$ across redshift, defining the open conserved-tracer test.

---

## Quickstart Verification

```bash
# 1. Instant receipt, 4-model live PSIS, 9D CamSpec, Table 2 & manuscript verification (~3 s)
python reproduce.py receipts

# 2. Offline v6.0 background, Doroshkevich F(2), Bianchi-I & bundled DESI/DES-Dovekie check (~3 s)
python reproduce.py quick

# 3. Regenerate all 4 self-contained vector figures & recompile zero-warning REVTeX 4.2 PDF
python paper/generate_v6_figures.py
node paper/build_revtex_pdf.mjs

# 4. Optional live recomputations (require classy / h5py / external Planck+ACT archives)
python src/run_table2_sensitivities.py              # Live-CLASS Table 2 sensitivity suite
python src/run_camels_shocks_audit.py               # Stream public CAMELS-TNG CV_0 snapshots (Table 9)
python native_class/build_vcdm_class.py             # Build patched Type-II VCDM CLASS v3.3.3 binary
python native_class/six_block_likelihood.py --include-k5 --include-w0wa
```

---

## Repository Structure

```text
.
├── reproduce.py                  # Offline verification & full receipt/PSIS/manuscript gate
├── src/
│   ├── levity_v6_model.py        # Self-contained v6.0 physics engine (Doroshkevich, 6-state ODE, VCDM table)
│   ├── psis_evidence.py          # Vehtari et al. (2024) PSIS smoothing & prior volumes
│   ├── run_table2_sensitivities.py  # Live-CLASS Table 2 sensitivity generator
│   └── run_camels_shocks_audit.py   # Streaming 3D CAMELS-IllustrisTNG CV_0 audit (Table 9)
├── native_class/
│   ├── vcdm_table.h              # Type-II VCDM CLASS v3.3.3 C header (Eq. 13)
│   ├── build_vcdm_class.py       # Patched CLASS v3.3.3 + gr_class builder
│   ├── six_block_likelihood.py   # Full six-block CMB + LSS + BAO + SN likelihood evaluator
│   ├── likelihood_manifest.json  # Frozen v6.0 endpoints, CLASS precision, & dataset SHA-256 hashes
│   ├── neutrino_config.py        # Unified 3 x 0.02 eV neutrino prescription
│   ├── BUILD_CLASS.md            # Compilation & external public data instructions
│   └── LIKELIHOOD.md             # Six-block likelihood specification
├── data/                         # Bundled DESI DR2, DES-Dovekie, Pantheon+, Union3, thermal.npz & v6 cache
├── receipts/                     # Provenance-stamped v6.1 locked, 1,500-draw PSIS (all 4 models), 9D CamSpec, Table 2 & CAMELS receipts
└── paper/
    ├── cosmic_levity_paper.md    # Canonical Markdown manuscript
    ├── cosmic_levity_paper.tex   # Generated REVTeX 4.2 source
    ├── cosmic_levity_paper.pdf   # Compiled 39-page zero-warning PDF
    ├── build_revtex_pdf.mjs      # Markdown -> REVTeX 4.2 -> PDF build script
    ├── generate_v6_figures.py    # Self-contained vector figure generator
    └── figures/                  # 4 vector PDF figures (Figures 1-4)
```
