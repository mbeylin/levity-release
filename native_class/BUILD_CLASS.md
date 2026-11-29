# Building the Native Causal Perturbation Boltzmann Solver (`qb_class_scalefree`)

This guide builds the exact native `CLASS` binaries (`qb_class_scalefree` and `gr_class`) used for the locked six-block CMB + LSS + BAO + SN likelihood and the exact field-interpolated $(\mu_{\rm abs}, \Sigma_{\rm abs}, \eta_{\rm abs})$ perturbation transfer audit (Table 5 of the v3.0 paper).

Note that **`python reproduce.py quick` and `python reproduce.py receipts` do NOT require compiling `CLASS`**: they run out of the box from a clean checkout using `numpy`, `scipy`, and `classy` (the standard Python wrapper for `CLASS`) together with the bundled public BAO and SN datasets in `data/`.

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

## 2. Compile `qb_class_scalefree` (v3.0 Primary, `sf_mode == 12`) and `gr_class`

All custom C/C++ hooks are included in `native_class/`:
- `native_class/rt.h`: transverse-projected nonlocal background/perturbation response definitions.
- `native_class/table.h`: binary Hermite spline reader for `table.bin` (`RT_BIND_TABLE`).
- `native_class/tensor.h`: modified tensor-propagation friction term $2\mathcal{H}(1 + \delta_M)h'$ (`levity_tensor_rhs`).
- `native_class/k5_scalefree/build_scalefree_pert_engine.py`: patches `source/input.c`, `source/background.c`, and `source/perturbations.c` with the exact eight-variable synchronous-gauge perturbation system (Appendix A of the v3.0 paper: `sf_mode == 12`, Weyl-electric regulator $c_E = 1/4$, causal Maxwell–Cattaneo flux $\alpha_D = 1/2$, plus exact Hermite channels for $\bar{p}_F'$, $\bar{q}$, $W_F$, and $d\ln R_{F,\rm phys}/dN$), compiles the modified object files, and links `native_class/k5_scalefree/pert_engine/qb_class_scalefree` and `gr_class`.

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

## 3. Run the Native Perturbation Transfer Audit (Table 5)

Once `qb_class_scalefree` and `gr_class` are built:

```bash
python reproduce.py mg
```

This runs `qb_class_scalefree` at $c_E = 0.25$ and $c_E = 0.00$ ($\alpha_D = 0.5$) alongside `gr_class` ($\Lambda$CDM), verifies $\mu_{\rm abs}^{\rm GR} = \Sigma_{\rm abs}^{\rm GR} = 1.000000$ on subhorizon scales in the `cdm + b + ncdm[0]` convention, cubic-spline interpolates $(\Phi, \Psi, \Delta_m)$ in $\ln k$ prior to forming ratios (verifying $|\Sigma - \mu(1+\eta)/2| < 10^{-14}$), and reproduces Table 5 directly.

---

## 4. Public Datasets for the Full Six-Block Likelihood (`N_6 = 11,875`)

Bundled directly in `data/`:
1. **DESI DR2 BAO (13 points):** `data/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_{mean,cov}.txt`
2. **DES-Dovekie SN (1,820 SNe):** `data/des_dovekie/{DES-Dovekie_HD.csv,STAT+SYS.npz}`
3. **Pantheon+ SN (1,590 SNe, $z > 0.01$):** `data/pantheon_plus/{Pantheon+SH0ES.dat,Pantheon+SH0ES_STAT+SYS.cov}`
4. **Union3 SN (22 nodes):** `data/union3/{union3_lcparam_full.txt,union3_mag_covmat.txt}`

External public archives required only for the full six-block CMB + $3\times 2$-point likelihood (see `native_class/LIKELIHOOD.md` for exact block definitions and nuisance specifications):
5. **Planck PR4 `CamSpec` NPIPE (`10,002` bins) + `Commander` low-$\ell$ TT (`28` multipoles) + `SimAll` low-$\ell$ EE (`28` multipoles):** installable via `cobaya-install planck_NPIPE_highl_CamSpec.TTTEEE planck_2018_lowl.TT planck_2018_lowl.EE_sroll2`.
6. **ACT DR6 + Planck PR4 CMB lensing $\times$ unWISE (`48` bandpowers):** public likelihood release from Farren et al. (2025, `arXiv:2409.02109`).
7. **LVK GWTC-4.0 v2 standard-siren chains (`~145 MB`, DOI `10.5281/zenodo.22284039`):** run `bash scripts/fetch_gwtc4_v2.sh && node scripts/verify_gwtc4_v2_audit.mjs`.
