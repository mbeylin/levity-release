#!/usr/bin/env python3
"""Exact Native CLASS ISW-Galaxy Cross-Correlation Check (Afshordi 2004; Krolewski & Ferraro 2022).

Computes exact relativistic C_ell^{T g} (CMB temperature x galaxy number counts) directly
from the certified nine-variable Cosmic Levity binary (qb_class_scalefree, sf_mode == 14)
vs. flat LCDM (gr_class) at the locked Table 9 endpoints across two wide-area galaxy redshift
windows representative of unWISE Blue / DESI LRGs (z = 0.6 +/- 0.25) and unWISE Green / Quaia
(z = 1.1 +/- 0.35), for both c_E = 0.25 and c_E = 0.00 and homogeneous-perturbation toggle.

Writes: receipts/V40_K6_ISW_CROSS_AUDIT.json
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SF_DIR = REPO / "native_class/k5_scalefree"
RECEIPTS = REPO / "receipts"
for _p in (str(REPO), str(SF_DIR), str(REPO / "native_class/k6_causal"), str(REPO / "native_class/k6_jeans")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v4_history as v4h
from neutrino_config import NEUTRINO_CFG


def read_cl_file(path: Path) -> dict[str, np.ndarray]:
    cols = []
    with path.open() as f:
        for line in f:
            if line.startswith("#"):
                if "1:" in line:
                    cols = [m.group(2).strip() for m in re.finditer(r"(\d+):(.*?)(?=\s+\d+:|$)", line[1:])]
            else:
                break
    arr = np.loadtxt(path)
    return {c: arr[:, i] for i, c in enumerate(cols)}


def run_isw_case(tag: str, exe: Path, pars: dict, is_cl: bool, manifest: dict,
                 c_E: float = 0.25, homog: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"isw_{tag}_") as td:
        td_p = Path(td)
        cfg = dict(manifest["locked_class_precision"])
        cfg.update(NEUTRINO_CFG)
        cfg["output"] = "tCl,nCl"
        cfg["lensing"] = "no"
        cfg["non linear"] = "none"
        cfg["l_max_scalars"] = 120
        cfg["l_max_lss"] = 120
        cfg.pop("accurate_lensing", None)
        cfg.pop("P_k_max_1/Mpc", None)
        cfg.pop("z_pk", None)
        # Representative unWISE Blue / DESI LRG (z=0.6) and unWISE Green / Quaia (z=1.1) windows
        cfg["selection"] = "gaussian"
        cfg["selection_mean"] = "0.6, 1.1"
        cfg["selection_width"] = "0.25, 0.35"
        cfg["selection_bias"] = "1.6, 2.2"
        cfg["non_diagonal"] = 0
        cfg["number_count_contributions"] = "density"
        cfg["temperature_contributions"] = "tsw,eisw,lisw,dop"
        env = dict(os.environ, OMP_NUM_THREADS="4")
        if is_cl:
            hd = td_p / "hist"
            meta = v4h.build_v4_table(
                hd, pars, cw_wff=v4h.CW_VIR, locked_precision=True,
                c_E=c_E, alpha_D=0.5, sf_mode=14, homog_mode=homog,
            )
            cfg["h"] = float(meta["h"])
            cfg["Omega_Lambda"] = 0
            env["RT_BIND_BIAS"] = "-1.0"
            env["RT_BIND_TABLE"] = str(hd / "table.bin")
        else:
            cfg["h"] = float(pars["h"])
        cfg.update(
            omega_b=pars["wb"], omega_cdm=pars["wc"],
            A_s=1e-10 * math.exp(pars["logA"]), n_s=pars["ns"], tau_reio=pars["tau"],
        )
        md = td_p / "run"
        md.mkdir()
        (md / "run.ini").write_text("\n".join([f"root = {md / 'out_'}"] + [f"{k} = {v}" for k, v in cfg.items()]) + "\n")
        subprocess.run([str(exe), str(md / "run.ini")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        cl = read_cl_file(next(md.glob("*_cl.dat")))
        return cl


def main():
    manifest = json.loads((SF_DIR / "likelihood_manifest.json").read_text())
    p_cl = dict(manifest["v40_locked_endpoints"]["Cosmic_Levity_k6"]["physical"])
    p_lc = dict(manifest["v40_locked_endpoints"]["Flat_LCDM_k6"]["physical"])
    exe_sf = SF_DIR / "pert_engine/qb_class_scalefree"
    exe_gr = SF_DIR / "pert_engine/gr_class"

    cl_lc = run_isw_case("LCDM", exe_gr, p_lc, False, manifest)
    cl_25 = run_isw_case("CL_cE025", exe_sf, p_cl, True, manifest, c_E=0.25, homog=False)
    cl_00 = run_isw_case("CL_cE000", exe_sf, p_cl, True, manifest, c_E=0.00, homog=False)
    cl_hm = run_isw_case("CL_homog", exe_sf, p_cl, True, manifest, c_E=0.25, homog=True)

    ell = cl_lc["l"]
    k_d1 = next(k for k in cl_lc if "dens[1]" in k and "T" in k)
    k_d2 = next(k for k in cl_lc if "dens[2]" in k and "T" in k)
    k_g1 = next(k for k in cl_lc if "dens[1]-dens[1]" in k)
    k_g2 = next(k for k in cl_lc if "dens[2]-dens[2]" in k)
    k_tt = "TT"

    def band_summary(cl_m, cl_ref, k_tg, k_gg):
        # Optimal S/N-weighted ISW amplitude A_ISW = sum((2l+1) C_Tg^m C_Tg^ref / (C_TT C_gg)) / sum((2l+1) (C_Tg^ref)^2 / (C_TT C_gg))
        out = {}
        for name, lo, hi in [("ell_2_10", 2, 10), ("ell_11_30", 11, 30), ("ell_31_100", 31, 100), ("ell_10_100_unWISE", 10, 100), ("ell_2_100_all", 2, 100)]:
            m = (ell >= lo) & (ell <= hi)
            w = (2.0 * ell[m] + 1.0) / np.maximum(cl_ref[k_tt][m] * cl_ref[k_gg][m], 1e-40)
            a_isw = float(np.sum(w * cl_m[k_tg][m] * cl_ref[k_tg][m]) / np.sum(w * (cl_ref[k_tg][m] ** 2)))
            out[name] = round(a_isw, 4)
        return out

    res = dict(
        provenance=dict(
            generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            sf_mode=14,
            columns_matched=dict(Tg_z06=k_d1, Tg_z11=k_d2, gg_z06=k_g1, gg_z11=k_g2),
        ),
        windows=dict(
            z06_unWISE_Blue_DESI_LRG=dict(z_mean=0.6, z_width=0.25, bias=1.6),
            z11_unWISE_Green_Quaia=dict(z_mean=1.1, z_width=0.35, bias=2.2),
        ),
        A_ISW_vs_LCDM=dict(
            CL_cE0p25=dict(
                z06_unWISE_Blue_LRG=band_summary(cl_25, cl_lc, k_d1, k_g1),
                z11_unWISE_Green_Quaia=band_summary(cl_25, cl_lc, k_d2, k_g2),
            ),
            CL_cE0p00=dict(
                z06_unWISE_Blue_LRG=band_summary(cl_00, cl_lc, k_d1, k_g1),
                z11_unWISE_Green_Quaia=band_summary(cl_00, cl_lc, k_d2, k_g2),
            ),
            CL_homog_bg_only=dict(
                z06_unWISE_Blue_LRG=band_summary(cl_hm, cl_lc, k_d1, k_g1),
                z11_unWISE_Green_Quaia=band_summary(cl_hm, cl_lc, k_d2, k_g2),
            ),
        ),
        reference_observations=dict(
            Krolewski_Ferraro_2022_unWISE=dict(A_ISW_all=0.96, sigma=0.30, A_ISW_blue=0.98, sigma_blue=0.35, A_ISW_green=0.94, sigma_green=0.37),
            Planck_2015_XXI_NVSS_WISE=dict(A_ISW_comb=1.00, sigma=0.25),
        ),
    )
    out_p = RECEIPTS / "V40_K6_ISW_CROSS_AUDIT.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print("=== NATIVE CLASS ISW-GALAXY CROSS-CORRELATION AUDIT (A_ISW = C_l^Tg(CL) / C_l^Tg(LCDM)) ===")
    print(json.dumps(res["A_ISW_vs_LCDM"], indent=2))


if __name__ == "__main__":
    main()
