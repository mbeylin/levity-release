# Building the Native Type-II VCDM Boltzmann Solver (`vcdm_class`)

This guide builds the thread-safe native `CLASS v3.3.3` binaries (`vcdm_class` and unmodified `gr_class`) used for the Cosmic Levity v6.0 locked six-block CMB + LSS + BAO + SN likelihood (`N = 11,875`) and Bayesian evidence evaluation.

> **Note:** `python reproduce.py quick`, `python reproduce.py receipts`, and `python paper/generate_v6_figures.py` do **not** require compiling `CLASS` and run cleanly offline in ~3 seconds using the bundled `data/` cache and provenance receipts.

---

## 1. Upstream Solver Source (Pinned Commit)

We patch directly on top of `mochi_class_public` (`CLASS v3.3.3`):

```bash
git clone https://github.com/mcataneo/mochi_class_public.git external/mochi_class_public
cd external/mochi_class_public
git checkout 2b0b16e4601effe416714ad330d2ee8cad289e4c
make -j
cd ../..
```

Ensure a C/C++11 compiler (`clang`/`clang++` on macOS, or `gcc`/`g++` on Linux via `CC`/`CXX`) is installed.

---

## 2. Compile Thread-Safe `vcdm_class` and `gr_class`

The custom Type-II VCDM patch consists of two self-contained files in `native_class/`:
- `native_class/vcdm_table.h`: thread-safe (`pthread_once`) binary Hermite spline reader for the Cosmic Levity effective dark-energy background table (`VCDM_BIND_TABLE`), with zero extra perturbation ODE states and exact unmodified tensor propagation ($c_T = 1$, zero friction shift).
- `native_class/build_vcdm_class.py`: patches `source/input.c`, `source/background.c`, and `source/perturbations.c` with the exact Type-II VCDM synchronous-gauge metric equations (Eq. 13 of the paper) and links `native_class/pert_engine/vcdm_class` and `native_class/pert_engine/gr_class`.

Run:

```bash
MOCHI_CLASS_DIR=external/mochi_class_public python native_class/build_vcdm_class.py
```

On Linux with GCC:

```bash
CC=gcc CXX=g++ MOCHI_CLASS_DIR=external/mochi_class_public python native_class/build_vcdm_class.py
```

---

## 3. External Public Data Archives (Required Only for Full Six-Block `CLASS` Runs)

Bundled directly in `data/` (SHA-256 checksums frozen in [`likelihood_manifest.json`](likelihood_manifest.json)):
1. **DESI DR2 BAO (`13` points):** `data/desi_bao_dr2/`
2. **DES-Dovekie SN (`1,820` SNe):** `data/des_dovekie/`
3. **Pantheon+ SN (`1,590` SNe, swap catalog):** `data/pantheon_plus/`
4. **Union3 SN (`22` nodes, swap catalog):** `data/union3/`
5. **Unified thermal neutrino/radiation table:** `data/thermal.npz`

External public archives required only for `native_class/six_block_likelihood.py`:
6. **Planck PR4 `CamSpec` NPIPE (`9,915` bins) + `Commander` low-$\ell$ TT (`28`) + `SimAll` low-$\ell$ EE (`28`):**
   ```bash
   cobaya-install planck_NPIPE_highl_CamSpec.TTTEEE planck_2018_lowl.TT planck_2018_lowl.EE
   ```
   Set `COBAYA_PACKAGES_PATH` (and optionally `CAMSPEC_PATH`) to the install root.
7. **ACT DR6 + Planck PR4 CMB lensing $\times$ unWISE $3\times 2$pt (`71` bandpowers):**
   Clone `https://github.com/ACTCollaboration/unWISExLens_lklh` (Farren et al. 2025, `arXiv:2409.02109`) and set `UNWISE_LKLH_DIR` (plus `HEALPIX_DATA_PATH` if `pixel_window_n2048.fits` is outside default `healpy` paths).

Once built and configured, evaluate the locked v6.0 six-block endpoints directly:

```bash
python native_class/six_block_likelihood.py --include-k5 --include-w0wa
```
