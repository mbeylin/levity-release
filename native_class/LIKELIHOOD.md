# Authoritative Six-Block Likelihood Specification (`v6.0`, `N = 11,875`)

This document summarizes the six-block cosmological likelihood executed by [`native_class/six_block_likelihood.py`](six_block_likelihood.py). Machine-readable precision settings, unified neutrino parameters, nuisance priors, locked endpoints, and dataset SHA-256 hashes are frozen in [`native_class/likelihood_manifest.json`](likelihood_manifest.json).

---

## 1. Six Non-Overlapping Likelihood Blocks (`N = 11,875`, `ln N = 9.3822`)

| Block | Dataset | Data Points | Nuisance Treatment |
| :--- | :--- | :---: | :--- |
| `CamSpec_PR4` | Planck PR4 NPIPE `CamSpec` TTTEEE | `9,915` | 9 foreground + calibration parameters profiled via L-BFGS-B for locked fits, plus `64 × 32,000` Rao–Blackwellized Student-$t_5$ importance marginalization for Table 6 evidence (`A_planck: 1.0 ± 0.0025`, `calTE: 1.0 ± 0.01`, `calEE: 1.0 ± 0.01`) |
| `lowTT` | Planck 2018 Commander low-$\ell$ TT ($\ell = 2\text{--}29$) | `28` | Shared `A_planck` calibration |
| `lowEE` | Planck 2018 SimAll low-$\ell$ EE ($\ell = 2\text{--}29$) | `28` | Exact step-plateau calibration scan over `A_planck` |
| `ThreeXTwoACTPlanck` | ACT DR6 + Planck PR4 CMB lensing $\times$ unWISE $3\times 2$pt (Farren et al. 2025) | `71` | 36 survey nuisance parameters profiled via L-BFGS-B (plus optional 4-replica SMC marginalization with `--marginal`) |
| `DESI` | DESI DR2 Gaussian BAO (bundled in `data/desi_bao_dr2/`) | `13` | Zero extra parameters |
| `SN` | DES-Dovekie Type Ia SNe (bundled in `data/des_dovekie/`) | `1,820` | Exact analytic Gaussian marginalization over uninformative flat $M_B$ offset |
| **Total** | **Six-block joint likelihood (`Q6`)** | **`11,875`** | **Sensitivity suites:** Pantheon+, Union3, no-SN, DESI Ly$\alpha$ AP, and `Q8` (adding DES Y6 + KiDS-Legacy $S_8$ Gaussians) |

---

## 2. Unified Cosmological & Neutrino Prescription

Every component of the `v6.0` pipeline uses one shared neutrino prescription (`native_class/neutrino_config.py` / `src/levity_v6_model.py`):

- $N_{\rm ur} = 0$, $N_{\rm ncdm} = 1$, $\mathrm{deg}_{\rm ncdm} = 3$, $m_{\rm ncdm} = 0.02\,\mathrm{eV}$ ($\sum m_\nu = 0.06\,\mathrm{eV}$),
- $T_{\rm ncdm} = (4/11)^{1/3}(3.044/3)^{1/4} = 0.7164863646133482$, $T_{\rm cmb} = 2.7255\,\mathrm{K}$ (exact $N_{\rm eff} = 3.04400$),
- Primordial helium $Y_{\rm He} = \text{BBN}$, recombination `HyRec`, nonlinear `halofit`, synchronous gauge.

---

## 3. Running the Standalone Endpoint Evaluator

```bash
# Locked six-block comparison: Primary k=6 (Both1_vc_free), Conditional k=5 (Both1_Lya18pi2), Flat LCDM, Flat w0waCDM
python native_class/six_block_likelihood.py --include-k5 --include-w0wa
```

See [`native_class/BUILD_CLASS.md`](BUILD_CLASS.md) for compilation of `vcdm_class` and installation of external Planck/unWISE archives.
