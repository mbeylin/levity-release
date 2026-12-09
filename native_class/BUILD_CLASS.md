# Building the Native Causal Perturbation Boltzmann Solver (`qb_class_scalefree`)

This guide builds the exact thread-safe native `CLASS` binaries (`qb_class_scalefree` and `gr_class`) used for the locked six-block CMB + LSS + BAO + SN likelihood (`N = 11,875`) and the exact field-interpolated $(\mu_{\rm abs}, \Sigma_{\rm abs}, \eta_{\rm abs})$ perturbation transfer audit (Table 5 of the `v5.0` paper).

Note that **`python reproduce.py quick` and `python reproduce.py receipts` do NOT require compiling `CLASS`** (and run cleanly offline even without `classy` via bundled `data/v50_sigma_cache.json`).

---

## 1. Upstream Solver Source (Pinned Commit)

We build directly on top of `mochi_class_public` (`CLASS v3.3.3` + `hi_class` infrastructure):

```bash
git clone https://github.com/mcataneo/mochi_class_public.git external/mochi_class_public
cd external/mochi_class_public
git checkout 2b0b16e4601effe416714ad330d2ee8cad289e4c
make -j
cd ../..
```

Ensure a C/C++11 compiler (`clang`/`clang++` on macOS, or `gcc`/`g++` on Linux via `CC`/`CXX`) is available.

---

## 2. Compile Thread-Safe `qb_class_scalefree` (`v5.0` Primary `sf_mode == 14, flags = 4` + `RT_BIND_CPERP`, Legacy `v4.0` & `v3.x`) and `gr_class`

All custom C/C++ hooks are included in `native_class/`:
- `native_class/rt.h`: transverse-projected nonlocal background/perturbation response definitions.
- `native_class/table.h`: thread-safe (`pthread_once`) binary Hermite spline reader for `table.bin` (`RT_BIND_TABLE`).
- `native_class/tensor.h`: modified tensor-propagation friction term $2\mathcal{H}(1 + \delta_M)h'$ (`levity_tensor_rhs`).
- `native_class/k5_scalefree/build_scalefree_pert_engine.py`: patches `source/input.c`, `source/background.c`, and `source/perturbations.c` with the exact thread-safe nine-variable synchronous-gauge conserved-flux perturbation system (Appendix A: `sf_mode == 14`, `flags = 4` peak-background-split Sheth–Tormen bias $b_L(z)$ + synchronous-gauge covariance, Weyl-electric regulator $c_E = 1/4$, causal Maxwell–Cattaneo flux $\alpha_D = 1/2$, optional covariant transverse-vector damping `RT_BIND_CPERP` $= c_\perp$, and `pthread_once` Hermite table loading, while retaining full backward compatibility for `v4.0` and `v3.x`), compiles the modified object files, and links `native_class/k5_scalefree/pert_engine/qb_class_scalefree` and `gr_class`.

Run:

```bash
MOCHI_CLASS_DIR=external/mochi_class_public python native_class/k5_scalefree/build_scalefree_pert_engine.py
```

On Linux with GCC instead of Clang:

```bash
CC=gcc CXX=g++ MOCHI_CLASS_DIR=external/mochi_class_public python native_class/k5_scalefree/build_scalefree_pert_engine.py
```

---

## 2b. Archived v2.x Binaries (`qb_class_k6causal`, `qb_class_quadcap`)

To rebuild the archived six-parameter fixed-$M_{\rm RT}$ binaries for historical comparison:

```bash
MOCHI_CLASS_DIR=external/mochi_class_public python native_class/k6_causal/build_causal_pert_engine.py
MOCHI_CLASS_DIR=external/mochi_class_public python native_class/k6_quadcap/build_quadcap_pert_engine.py
```

---

## 3. Run the Native Perturbation Transfer, Background & Thread-Safety Audits (Table 5)

Once `qb_class_scalefree` and `gr_class` are built:

```bash
python reproduce.py mg
```

Using the authoritative precision and unified neutrino settings (`N_ur = 0, N_ncdm = 1, deg_ncdm = 3, m_ncdm = 0.02 eV, N_eff = 3.044`) from [`native_class/k5_scalefree/likelihood_manifest.json`](k5_scalefree/likelihood_manifest.json), this verifies:
1. Python-vs-CLASS background consistency across $z \in [0, 100]$ (`< 2e-5`).
2. Bit-identical OpenMP multithreading invariance across `1`, `2`, and `4` workers (`< 1e-12`).
3. Table 5 absolute couplings $(\mu_{\rm abs}, \Sigma_{\rm abs}, \eta_{\rm abs})$ against explicit numerical tolerances plus $|\Sigma - \mu(1+\eta)/2| < 10^{-14}$.

---

## 4. Authoritative Six-Block Likelihood Configuration (`N = 11,875`) & Endpoint Reproduction

The single authoritative configuration manifest is [`native_class/k5_scalefree/likelihood_manifest.json`](k5_scalefree/likelihood_manifest.json) (exact counts, dataset SHA-256 hashes, CLASS precision settings, neutrino prescription, and nuisance priors):

Bundled directly in `data/`:
1. **DESI DR2 BAO (`13` points):** `data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_{mean,cov}.txt`
2. **DES-Dovekie SN (`1,820` SNe):** `data/des_dovekie/{DES-Dovekie_HD.csv,STAT+SYS.npz}`
3. **Pantheon+ SN (`1,590` SNe, $z > 0.01$, swap catalog):** `data/pantheon_plus/{Pantheon+SH0ES.dat,Pantheon+SH0ES_STAT+SYS.cov}`
4. **Union3 SN (`22` nodes, swap catalog):** `data/union3/{union3_lcparam_full.txt,union3_mag_covmat.txt}`

External public archives required only for the full six-block endpoint evaluator (`reproduce.py likelihood --endpoint-only`):
5. **Planck PR4 `CamSpec` NPIPE (`9,915` bins) + `Commander` low-$\ell$ TT (`28` multipoles) + `SimAll` low-$\ell$ EE (`28` multipoles):** installable via `cobaya-install planck_NPIPE_highl_CamSpec.TTTEEE planck_2018_lowl.TT planck_2018_lowl.EE` (point `COBAYA_PACKAGES_PATH` and optionally `CAMSPEC_PATH` to the install root).
6. **ACT DR6 + Planck PR4 CMB lensing $\times$ unWISE $3\times 2$pt (`71` bandpowers):** clone `https://github.com/ACTCollaboration/unWISExLens_lklh` (Farren et al. 2025, `arXiv:2409.02109`) and point `UNWISE_LKLH_DIR` to the checkout (and `HEALPIX_DATA_PATH` if `pixel_window_n2048.fits` is stored outside default `healpy` paths).
7. **LVK GWTC-4.0 v2 standard-siren chains (`~145 MB`, DOI `10.5281/zenodo.22284039`):** run `bash scripts/fetch_gwtc4_v2.sh && node scripts/verify_gwtc4_v2_audit.mjs`.

Once the external public Planck/unWISE archives and compiled `CLASS` binaries are in place, reproduce the locked Table 9 endpoints directly:

```bash
python reproduce.py likelihood --endpoint-only --include-w0wa
# Optional: also run 4-replica SMC lensing nuisance marginalization
python reproduce.py likelihood --endpoint-only --include-w0wa --marginal
```
