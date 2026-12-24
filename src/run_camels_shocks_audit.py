#!/usr/bin/env python3
"""Direct 3D hydrodynamic shock-finder & phase-fraction audit on public
CAMELS-IllustrisTNG CV_0 snapshots (Table 9 of Cosmic Levity v6.0).

Streams one public HDF5 snapshot at a time from the Flatiron Institute archive,
extracts PartType0 gas-cell phase fractions, AREPO shock-finder Machnumber and
EnergyDissipation fields, writes incremental JSON checkpoints to
receipts/PHASE17_CAMELS_TNG_SHOCKS_AUDIT.json, and removes each temporary HDF5
snapshot immediately after processing.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

_TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "receipts/PHASE17_CAMELS_TNG_SHOCKS_AUDIT.json"
BASE_URL = "https://users.flatironinstitute.org/~camels/Sims/IllustrisTNG/CV/CV_0"
SNAP_IDS = [14, 24, 32, 44, 60, 74, 82, 90]  # z ~ 6.0, 4.0, 3.0, 2.0, 1.05, 0.47, 0.21, 0.0

K_B = 1.380649e-16
M_P = 1.67262192369e-24
M_SUN_G = 1.98847e33
KPC_CM = 3.085677581491367e21
MPC_CM = 3.085677581491367e24
H100_S = 1e7 / MPC_CM
X_H = 0.76
GAMMA = 5.0 / 3.0


def rh_entropy_per_eth_kT2(M: np.ndarray) -> np.ndarray:
    """Rankine-Hugoniot conversion eta_S(M) from thermalized shock dissipation to d(S/k_B)/dt."""
    m2 = np.maximum(M, 1.0001) ** 2
    p2_p1 = (5.0 * m2 - 1.0) / 4.0
    r2_r1 = (4.0 * m2) / (m2 + 3.0)
    t2_t1 = p2_p1 / r2_r1
    adiab = r2_r1 ** (2.0 / 3.0)
    ratio = np.maximum(t2_t1 / adiab, 1.0 + 1e-12)
    ds = 1.5 * np.log(ratio)
    deth_over_kT2 = 1.5 * (1.0 - 1.0 / ratio)
    return ds / np.maximum(deth_over_kT2, 1e-12)


def cosmic_time_gyr(z: float, om: float = 0.3, ol: float = 0.7, h: float = 0.6711) -> float:
    H0_gyr = h * H100_S * (1e9 * 365.25 * 86400.0)
    a = 1.0 / (1.0 + z)
    return float((2.0 / (3.0 * H0_gyr * math.sqrt(ol))) * math.asinh(math.sqrt(ol / om) * (a ** 1.5)))


def analyze_snapshot(fp: Path) -> dict:
    t0 = time.time()
    with h5py.File(fp, "r") as f:
        hdr = dict(f["Header"].attrs)
        z = float(hdr["Redshift"])
        a = 1.0 / (1.0 + z)
        h = float(hdr["HubbleParam"])
        om = float(hdr["Omega0"])
        ob = float(hdr.get("OmegaBaryon", 0.049))
        box_mpc = (float(hdr["BoxSize"]) / 1000.0) / h
        vol_cmpc3 = box_mpc ** 3

        unit_m_g = float(hdr.get("UnitMass_in_g", 1e10 * M_SUN_G))
        unit_l_cm = float(hdr.get("UnitLength_in_cm", KPC_CM))
        unit_v_cms = float(hdr.get("UnitVelocity_in_cm_per_s", 1e5))
        unit_t_s = unit_l_cm / unit_v_cms
        ediss_to_erg_s = (unit_m_g * (unit_v_cms ** 2) / unit_t_s) / a

        mass_code = f["PartType0/Masses"][:].astype(np.float64)
        u_code = f["PartType0/InternalEnergy"][:].astype(np.float64)
        xe = f["PartType0/ElectronAbundance"][:].astype(np.float64)
        rho_code = f["PartType0/Density"][:].astype(np.float64)
        has_mach = "Machnumber" in f["PartType0"]
        has_ediss = "EnergyDissipation" in f["PartType0"]
        mach = f["PartType0/Machnumber"][:].astype(np.float64) if has_mach else np.zeros_like(mass_code)
        ediss = f["PartType0/EnergyDissipation"][:].astype(np.float64) if has_ediss else np.zeros_like(mass_code)

        m_gas_code = float(np.sum(mass_code))
        m_star_code = float(np.sum(f["PartType4/Masses"][:].astype(np.float64))) if "PartType4" in f and "Masses" in f["PartType4"] else 0.0
        m_bh_code = float(np.sum(f["PartType5/Masses"][:].astype(np.float64))) if "PartType5" in f and "Masses" in f["PartType5"] else 0.0
        m_bar_tot_code = m_gas_code + m_star_code + m_bh_code
        m_bar_tot_g = m_bar_tot_code * (unit_m_g / h)
        N_b_tot = m_bar_tot_g / M_P

        mu = 4.0 / (1.0 + 3.0 * X_H + 4.0 * X_H * xe)
        T_K = (GAMMA - 1.0) * (u_code * (unit_v_cms ** 2)) * (mu * M_P / K_B)
        rho_phys = rho_code * (unit_m_g * (h ** 2)) / ((a * unit_l_cm) ** 3)
        rho_b_mean_phys = m_bar_tot_g / ((a * box_mpc * MPC_CM) ** 3)
        overdens = rho_phys / rho_b_mean_phys

        def mfrac(mask: np.ndarray) -> float:
            return round(float(np.sum(mass_code[mask]) / m_bar_tot_code), 6)

        phases = {
            "f_gas_total": round(m_gas_code / m_bar_tot_code, 6),
            "f_stars_bh": round((m_star_code + m_bh_code) / m_bar_tot_code, 6),
            "f_T_gt_3e4K": mfrac(T_K > 3e4),
            "f_T_gt_1e5K": mfrac(T_K > 1e5),
            "f_WHIM_1e5_1e7K": mfrac((T_K >= 1e5) & (T_K <= 1e7)),
            "f_ICM_gt_1e7K": mfrac(T_K > 1e7),
            "f_hot_or_condensed": round(float((np.sum(mass_code[T_K > 1e5]) + m_star_code + m_bh_code) / m_bar_tot_code), 6),
            "f_delta_gt_10_T_gt_3e4K": mfrac((overdens > 10.0) & (T_K > 3e4)),
        }

        ds_st_per_b = (1.0 / mu) * (1.5 * np.log(np.maximum(T_K, 1e2) / 1e4) - np.log(np.maximum(overdens, 1e-4)))
        mean_ds_st_hot = float(np.sum(mass_code[T_K > 3e4] * np.maximum(0.0, ds_st_per_b[T_K > 3e4])) / m_bar_tot_code)
        mean_ds_st_all = float(np.sum(mass_code * ds_st_per_b) / m_bar_tot_code)

        shock_mask = (mach > 1.3) & (ediss > 0.0)
        e_diss_erg_s = ediss * ediss_to_erg_s
        GYR_S = 1e9 * 365.25 * 86400.0
        eta_s = rh_entropy_per_eth_kT2(mach[shock_mask])
        dSig_dt_RH = float(np.sum((e_diss_erg_s[shock_mask] / (K_B * np.maximum(T_K[shock_mask], 1e2))) * eta_s) / N_b_tot * GYR_S)
        dSig_dt_simple = float(np.sum(e_diss_erg_s[shock_mask] / (K_B * np.maximum(T_K[shock_mask], 1e2))) / N_b_tot * GYR_S)

        return {
            "file": fp.name,
            "z": round(z, 5),
            "a": round(a, 6),
            "h": round(h, 5),
            "Omega_m": round(om, 5),
            "Omega_b": round(ob, 5),
            "box_cMpc": round(box_mpc, 4),
            "n_gas_cells": int(len(mass_code)),
            "has_tracers_PartType3": "PartType3" in f,
            "has_Machnumber": has_mach,
            "has_EnergyDissipation": has_ediss,
            "phases": phases,
            "sackur_tetrode_inventory_nats_per_b": {
                "hot_gas_T_gt_3e4K_excess": round(mean_ds_st_hot, 4),
                "all_gas_mean_vs_1e4K_delta1": round(mean_ds_st_all, 4),
            },
            "shock_finder": {
                "ediss_M_gt_1p3_erg_s_cMpc3": float(f"{float(np.sum(e_diss_erg_s[shock_mask]) / vol_cmpc3):.4e}"),
                "dSig_dt_RH_nats_per_b_Gyr": round(dSig_dt_RH, 5),
                "dSig_dt_simple_dQ_T_nats_per_b_Gyr": round(dSig_dt_simple, 5),
            },
            "analyze_s": round(time.time() - t0, 2),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream public CAMELS-IllustrisTNG CV_0 snapshots for Table 9")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tmp-dir", type=Path, default=Path(tempfile.gettempdir()) / "camels_cv0_tmp")
    args = ap.parse_args()
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    results = json.loads(args.out.read_text()).get("snapshots", {}) if args.out.exists() else {}
    for sid in SNAP_IDS:
        fn = f"snapshot_{sid:03d}.hdf5"
        if fn in results:
            continue
        local = args.tmp_dir / fn
        tmp = args.tmp_dir / (fn + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "30", "-o", str(tmp), f"{BASE_URL}/{fn}"], check=True)
        tmp.rename(local)
        try:
            info = analyze_snapshot(local)
            info["t_Gyr"] = round(cosmic_time_gyr(info["z"], info["Omega_m"], 1.0 - info["Omega_m"], info["h"]), 4)
            results[fn] = info
        finally:
            if local.exists():
                local.unlink()

        ordered = sorted(results.values(), key=lambda d: d["z"], reverse=True)
        ts = np.array([d["t_Gyr"] for d in ordered])
        r_rh = np.array([d["shock_finder"]["dSig_dt_RH_nats_per_b_Gyr"] for d in ordered])
        summary = {}
        if len(ts) >= 2:
            summary["integrated_zmax_to_zmin"] = {
                "z_range": [ordered[0]["z"], ordered[-1]["z"]],
                "dt_Gyr": round(float(ts[-1] - ts[0]), 3),
                "Sigma_RH_total_nats_per_b": round(float(_TRAPZ(r_rh, ts)), 3),
            }
        payload = {
            "provenance": {
                "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "script": "src/run_camels_shocks_audit.py",
                "source_url": BASE_URL,
                "elapsed_s": round(time.time() - t_all, 1),
            },
            "integrated_summary": summary,
            "snapshots": results,
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
