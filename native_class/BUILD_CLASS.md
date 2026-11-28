# Building the Native Causal Perturbation Boltzmann Solver (`qb_class_k6causal`)

This guide builds the exact native `CLASS` binaries (`qb_class_k6causal` and `gr_class`) used for the locked six-block CMB + LSS + BAO + SN likelihood and the absolute $(\mu_{\rm abs}, \Sigma_{\rm abs}, \eta_{\rm abs})$ perturbation transfer audit.

Note that **`python reproduce.py quick` does NOT require compiling `CLASS`**: it runs out of the box from a clean checkout using `numpy`, `scipy`, and `classy` (the standard Python wrapper for `CLASS`) together with the bundled public BAO and SN datasets in `data/`.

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

## 2. Compile `qb_class_k6causal` and `gr_class`

All custom C/C++ hooks are included in `native_class/`:
- `native_class/rt.h`: transverse-projected nonlocal background/perturbation response definitions.
- `native_class/table.h`: binary Hermite spline reader for `table.bin` (`RT_BIND_TABLE`).
- `native_class/tensor.h`: modified tensor-propagation friction term $2(\mathcal{H} + 4M_{\rm RT}^2\bar{W})h'$ (`levity_tensor_rhs`).
- `native_class/k6_causal/build_causal_pert_engine.py`: patches `source/input.c`, `source/background.c`, and `source/perturbations.c` with the exact covariant `pars[3] == 9` critically damped Cattaneo perturbation system (including the exact $\bar{p}_F'$ Hermite channel in $\delta p_F = b_F\Delta_m + \bar{p}_F'\theta_m/k^2$), compiles the modified object files, and links `native_class/k6_causal/pert_engine/qb_class_k6causal` and `gr_class`.

Run:

```bash
MOCHI_CLASS_DIR=external/mochi_class_public python native_class/k6_causal/build_causal_pert_engine.py
```

On Linux with GCC instead of Clang:

```bash
CC=gcc CXX=g++ MOCHI_CLASS_DIR=external/mochi_class_public python native_class/k6_causal/build_causal_pert_engine.py
```

---

## 2b. Compile the Stabilized `QuadCap_RT` Binary (`qb_class_quadcap`, `pars[3] == 10`)

To build the stabilized six-parameter quadratic auxiliary completion (`QuadCap_RT`, Section 7.2):

```bash
MOCHI_CLASS_DIR=external/mochi_class_public python native_class/k6_quadcap/build_quadcap_pert_engine.py
```

This patches `source/input.c`, `source/background.c`, and `source/perturbations.c` with `pars[3] == 10` (`pars[5] = 1/|\delta_{M,\rm cap}|`, reducing identically to bare `RT` `pars[3] == 9` at `inv_cap = 0`) and links `native_class/k6_quadcap/pert_engine/qb_class_quadcap`.

---

## 3. Run the Native Perturbation Transfer & Symbolic Stability Audits

Once `qb_class_k6causal`, `qb_class_quadcap`, and `gr_class` are built:

```bash
# Bare RT: pure time-shift gauge test + true absolute (mu_abs, Sigma_abs, eta_abs) vs GR LCDM
python reproduce.py mg

# QuadCap_RT: symbolic dispersion determinant (C_split = 0) & attractor eigenvalue theorem (zero deps)
node scripts/k6_quadcap/verify_quadcap_uv_theorem.mjs
```

This runs `qb_class_k6causal` (causal and homogeneous $\delta P \equiv 0$ controls) alongside `gr_class` ($\Lambda$CDM), verifies $\mu_{\rm abs}^{\rm GR} = \Sigma_{\rm abs}^{\rm GR} = 1.000000$ on subhorizon scales in the `cdm + b + ncdm[0]` convention, and reproduces Table 6 and the complete quasi-static forcing check.

---

## 4. Public Datasets for the Full Six-Block Likelihood (`N_6 = 11,875`)

Bundled directly in `data/`:
1. **DESI DR2 BAO (13 points):** `data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_{mean,cov}.txt`
2. **DES-Dovekie SN (1,820 SNe):** `data/des_dovekie/{DES-Dovekie_HD.csv,STAT+SYS.npz}`
3. **Pantheon+ SN (1,590 SNe, $z > 0.01$):** `data/pantheon_plus/{Pantheon+SH0ES.dat,Pantheon+SH0ES_STAT+SYS.cov}`
4. **Union3 SN (22 nodes):** `data/union3/{union3_lcparam_full.txt,union3_mag_covmat.txt}`

External public archives required only for the full six-block CMB + $3\times 2$-point likelihood (see `native_class/LIKELIHOOD.md` for exact block definitions and nuisance specifications):
5. **Planck PR4 `CamSpec` NPIPE (`10,002` bins) + `Commander` low-$\ell$ TT (`28` multipoles) + `SimAll` low-$\ell$ EE (`28` multipoles):** installable via `cobaya-install planck_NPIPE_highl_CamSpec.TTTEEE planck_2018_lowl.TT planck_2018_lowl.EE_sroll2`.
6. **ACT DR6 + Planck PR4 CMB lensing $\times$ unWISE (`48` bandpowers):** public likelihood release from Farren et al. (2024, `arXiv:2309.05659`).
7. **LVK GWTC-4.0 v2 standard-siren chains (`~145 MB`, DOI `10.5281/zenodo.22284039`):** run `bash scripts/fetch_gwtc4_v2.sh && node scripts/verify_gwtc4_v2_audit.mjs`.
