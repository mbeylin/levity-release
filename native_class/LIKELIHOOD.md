# Authoritative Six-Block Likelihood Specification (`v5.0`, `N = 11,875`)

This document summarizes the exact six-block likelihood executed by the standalone endpoint evaluator [`native_class/k5_scalefree/six_block_endpoint.py`](k5_scalefree/six_block_endpoint.py) (invoked via `python reproduce.py likelihood --endpoint-only --include-w0wa`). Machine-readable precision settings, neutrino parameters, nuisance priors, and dataset SHA-256 hashes are frozen in [`native_class/k5_scalefree/likelihood_manifest.json`](k5_scalefree/likelihood_manifest.json).

---

## 1. Six Non-Overlapping Likelihood Blocks (`N = 11,875`, `ln N = 9.3822`)

| Block | Dataset | Data Points | Nuisance Treatment |
| :--- | :--- | :---: | :--- |
| `CamSpec_PR4` | Planck PR4 NPIPE `CamSpec` TTTEEE | `9,915` | 9 foreground + calibration parameters profiled jointly via L-BFGS-B with official Gaussian priors (`A_planck: 1.0 ± 0.0025`, `calTE: 1.0 ± 0.01`, `calEE: 1.0 ± 0.01`) |
| `lowTT` | Planck 2018 Commander low-$\ell$ TT ($\ell = 2\text{--}29$) | `28` | Shared `A_planck` calibration |
| `lowEE` | Planck 2018 SimAll low-$\ell$ EE ($\ell = 2\text{--}29$) | `28` | Exact step-plateau calibration scan over `A_planck` |
| `ThreeXTwoACTPlanck` | ACT DR6 + Planck PR4 CMB lensing $\times$ unWISE $3\times 2$pt (Farren et al. 2025) | `71` | 36 survey nuisance parameters profiled via L-BFGS-B (exact quadratic template verified to $< 10^{-6}\sigma$), plus optional 4-replica SMC marginalization (`--marginal`, seeds `611211..611214`, `2,048` particles/replica) |
| `DESI` | DESI DR2 Gaussian BAO (bundled in `data/desi_bao_dr2/`) | `13` | Zero extra parameters |
| `SN` | DES-Dovekie Type Ia SNe (bundled in `data/des_dovekie/`) | `1,820` | Exact analytic Gaussian marginalization over uninformative flat $M_B$ offset |
| **Total** | **Six-block joint likelihood** | **`11,875`** | $\ln(11{,}875) = 9.3822$ |

---

## 2. Unified Cosmological & Neutrino Prescription

Every component of the `v5.0` pipeline—the bundled radiation/neutrino background table (`native_class/seeds/thermal.npz`), live `classy` linear $\sigma(M)$ calculation, `v5_history.py`, `reproduce.py quick`, `reproduce.py mg`, and `reproduce.py likelihood`—uses one shared neutrino prescription (`native_class/k5_scalefree/neutrino_config.py`):

- $N_{\rm ur} = 0$, $N_{\rm ncdm} = 1$, $\mathrm{deg}_{\rm ncdm} = 3$, $m_{\rm ncdm} = 0.02\,\mathrm{eV}$ ($\sum m_\nu = 0.06\,\mathrm{eV}$),
- $T_{\rm ncdm} = (4/11)^{1/3}(3.044/3)^{1/4} = 0.7164863646133482$, $T_{\rm cmb} = 2.7255\,\mathrm{K}$ (exact $N_{\rm eff} = 3.04400$),
- Primordial helium $Y_{\rm He} = \text{BBN}$, recombination `HyRec`, nonlinear `halofit`, synchronous gauge.

---

## 3. Running the Standalone Endpoint Evaluator

```bash
# Profiled six-block comparison on Table 9 locked endpoints (v5.0 Cosmic Levity k=6 vs. Flat LCDM k=6 & w0waCDM k=8):
python reproduce.py likelihood --endpoint-only --include-w0wa

# Optional: enable covariant transverse-vector damping c_perp = 0.50 (global Bianchi I stabilization):
python reproduce.py likelihood --endpoint-only --c-perp 0.50

# Including 4-replica SMC lensing nuisance marginalization:
python reproduce.py likelihood --endpoint-only --include-w0wa --marginal
```

See [`native_class/BUILD_CLASS.md`](BUILD_CLASS.md) for installation of the external public Planck PR4 and unWISE data packages.
