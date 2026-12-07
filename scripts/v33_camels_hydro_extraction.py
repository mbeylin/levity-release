#!/usr/bin/env python3
"""Cosmic Levity v4 Validation — Track #3: Direct Nonlinear Baryonic Source Calibration
from Public CAMELS Cosmological Radiation-Hydrodynamic Simulations (IllustrisTNG, SIMBA, Astrid, & DM-only).

Downloads real public data directly from https://users.flatironinstitute.org/~camels/:
  Part 3A: Direct 3D nonlinear cosmic-web baryon collapse fraction p_hydro^web(z) and spatial
           overdensity bias b_hydro(z) = Cov(dp_web, d_m) / Var(d_m) across 27 independent
           cosmic-variance (CV) 3D boxes (128^3 grids, L = 25 Mpc/h) at z = 0.0, 0.5, 1.0, 1.5, 2.0
           for BOTH IllustrisTNG AND SIMBA, plus voxel-matched Baryons vs. CDM (Mcdm) ablation!
           Uses exact 3D FFT tidal deformation tensor T_ij = d_i d_j Phi eigenvalues (lambda_1 >= lambda_2 >= lambda_3),
           matching Doroshkevich (1970) / Lee & Shandarin (1998) / Martizzi et al. (2019).
  Part 3B: Direct high-redshift (z = 0 -> 6) halo baryon-retention curves f_b(M_200, z) and
           characteristic halo mass M_c(z) from FOF_Subfind HDF5 catalogs for IllustrisTNG, SIMBA,
           Astrid, and IllustrisTNG_DM, plus CAMELS 1P variations (Omega_m, sigma_8, A_SN1, A_AGN1, Omega_b)
           to prove feedback robustness and baryonic scaling.
"""
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
import h5py
import numpy as np
from scipy.optimize import curve_fit

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "SUITE3_CAMELS_HYDRO_EXTRACTION.json"

BASE_URL = "https://users.flatironinstitute.org/~camels"
BOX_MPC_H = 25.0  # CAMELS L25n256 box size in Mpc/h
H_CAMELS = 0.6711
OM_CAMELS = 0.30
OB_CAMELS = 0.049

# Physical Gnedin filtering scale R_F_comov(z) [Mpc/h] from our locked v3.2 baseline for exact scale-matched smoothing
# (plus fixed smoothing scales 0.25, 0.35, 0.50 Mpc/h to test scale sensitivity!)
RF_COMOV_MPC_H = {
    0.0: 0.245,
    0.5: 0.238,
    1.0: 0.232,
    1.5: 0.228,
    2.0: 0.224,
}


def download_file(rel_url: str, local_path: Path) -> Path:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.exists() and local_path.stat().st_size > 1000:
        return local_path
    url = f"{BASE_URL}/{rel_url.lstrip('/')}"
    tmp = local_path.with_suffix(local_path.suffix + ".part")
    print(f"  [DL] {rel_url} -> {local_path.name} ...", flush=True)
    t0 = time.time()
    subprocess.run(
        ["curl", "-fSL", "--retry", "3", "--connect-timeout", "20", "-o", str(tmp), url],
        check=True,
    )
    tmp.rename(local_path)
    mb = local_path.stat().st_size / (1024 * 1024)
    print(f"  [DL] done {local_path.name} ({mb:.1f} MB in {time.time()-t0:.1f}s)", flush=True)
    return local_path


def tidal_eigenvalues_3d(delta_3d: np.ndarray, box_l: float, r_smooth: float) -> tuple:
    """Compute exact 3D gravitational tidal tensor T_ij = d_i d_j Phi eigenvalues (lam1 >= lam2 >= lam3)
    in periodic box of side box_l with Gaussian smoothing r_smooth [same units as box_l]."""
    N = delta_3d.shape[0]
    dx = box_l / N
    kx = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    kz = 2.0 * np.pi * np.fft.rfftfreq(N, d=dx)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2_safe = np.where(K2 > 0.0, K2, 1.0)

    dk = np.fft.rfftn(delta_3d.astype(np.float32))
    if r_smooth > 0.0:
        W = np.exp(-0.5 * K2 * (r_smooth ** 2)).astype(np.float32)
        dk = dk * W

    # T_ij(k) = (k_i k_j / k^2) * delta(k)  [so Tr(T) = delta_smooth!]
    inv_k2 = np.where(K2 > 0.0, 1.0 / K2_safe, 0.0).astype(np.float32)
    Txx = np.fft.irfftn(dk * (KX * KX * inv_k2), s=(N, N, N))
    Tyy = np.fft.irfftn(dk * (KY * KY * inv_k2), s=(N, N, N))
    Tzz = np.fft.irfftn(dk * (KZ * KZ * inv_k2), s=(N, N, N))
    Txy = np.fft.irfftn(dk * (KX * KY * inv_k2), s=(N, N, N))
    Txz = np.fft.irfftn(dk * (KX * KZ * inv_k2), s=(N, N, N))
    Tyz = np.fft.irfftn(dk * (KY * KZ * inv_k2), s=(N, N, N))

    # Closed-form vectorized analytic eigenvalues of real symmetric 3x3 matrix (10x faster than np.linalg.eigvalsh!)
    # Shift by p1 = trace / 3 so B = T - p1 * I is traceless
    q = (Txx + Tyy + Tzz) / 3.0
    bxx = Txx - q
    byy = Tyy - q
    bzz = Tzz - q
    p2 = (bxx * bxx + byy * byy + bzz * bzz + 2.0 * (Txy * Txy + Txz * Txz + Tyz * Tyz)) / 6.0
    p = np.sqrt(np.maximum(p2, 1e-30))
    inv_p = 1.0 / p
    # det(B / p) / 2
    detB = (
        bxx * (byy * bzz - Tyz * Tyz)
        - Txy * (Txy * bzz - Tyz * Txz)
        + Txz * (Txy * Tyz - byy * Txz)
    )
    r_cos = np.clip(0.5 * detB * (inv_p ** 3), -1.0, 1.0)
    phi = np.arccos(r_cos) / 3.0
    lam1 = q + 2.0 * p * np.cos(phi)
    lam3 = q + 2.0 * p * np.cos(phi + (2.0 * np.pi / 3.0))
    lam2 = 3.0 * q - lam1 - lam3
    return lam1, lam2, lam3


def analyze_cmd_3d_suite(suite_name: str, redshifts=(0.0, 0.5, 1.0, 1.5, 2.0), save_state=None):
    """Extract p_hydro^web(z), p_cdm^web(z), morphology fractions, and sub-box b_hydro(z) across 27 CV boxes."""
    print(f"\n=== PART 3A: 3D NONLINEAR COSMIC-WEB EXTRACTION ({suite_name}, 27 CV boxes, 128^3) ===", flush=True)
    suite_res = {}
    for z in redshifts:
        z_str = f"{z:.1f}"
        t_z = time.time()
        f_gas = download_file(f"CMD/3D_grids/data/{suite_name}/Grids_Mgas_{suite_name}_CV_128_z={z_str}.npy",
                              DATA_DIR / f"Grids_Mgas_{suite_name}_CV_128_z={z_str}.npy")
        f_star = download_file(f"CMD/3D_grids/data/{suite_name}/Grids_Mstar_{suite_name}_CV_128_z={z_str}.npy",
                               DATA_DIR / f"Grids_Mstar_{suite_name}_CV_128_z={z_str}.npy")
        f_tot = download_file(f"CMD/3D_grids/data/{suite_name}/Grids_Mtot_{suite_name}_CV_128_z={z_str}.npy",
                              DATA_DIR / f"Grids_Mtot_{suite_name}_CV_128_z={z_str}.npy")
        f_cdm = download_file(f"CMD/3D_grids/data/{suite_name}/Grids_Mcdm_{suite_name}_CV_128_z={z_str}.npy",
                              DATA_DIR / f"Grids_Mcdm_{suite_name}_CV_128_z={z_str}.npy")

        mgas = np.load(f_gas, mmap_mode="r")
        mstar = np.load(f_star, mmap_mode="r")
        mtot = np.load(f_tot, mmap_mode="r")
        mcdm = np.load(f_cdm, mmap_mode="r")
        n_boxes = mgas.shape[0]
        assert mgas.shape[1:] == (128, 128, 128)

        # Evaluate at TWO physically anchored smoothing scales:
        #   1. Exact scale-matched Gnedin filtering radius R_F(z) (~0.23-0.25 Mpc/h)
        #   2. Standard Martizzi+2019 TNG100 cosmic-web smoothing R_s = 0.50 Mpc/h (sigma ~ 0.5 Mpc/h)
        r_scales = {"RF_matched": RF_COMOV_MPC_H[z], "R_0p50_Mpch": 0.50}
        # Evaluate at Zel'dovich thresholds lambda_th in {0.0, 0.2, 0.3} (0.0 = exact Doroshkevich 1-axis collapse,
        # 0.2 & 0.3 = Martizzi et al. 2019 nonlinear tidal threshold)
        lam_ths = (0.0, 0.2, 0.3)

        z_entry = {"z": z, "n_boxes": int(n_boxes), "scales": {}}
        for s_lbl, r_s in r_scales.items():
            # Collect per-box fractions and per-subbox (2x2x2 = 8 subboxes of 12.5 Mpc/h -> 216 subboxes!) overdensities
            p_bar_web = {lt: [] for lt in lam_ths}
            p_gas_web = {lt: [] for lt in lam_ths}
            p_cdm_web = {lt: [] for lt in lam_ths}
            morph_bar = {lt: {"void": [], "sheet": [], "filament": [], "knot": []} for lt in lam_ths}
            sub_dm = []
            sub_dp_bar = {lt: [] for lt in lam_ths}
            sub_dp_cdm = {lt: [] for lt in lam_ths}
            # Also direct gas density threshold fraction (independent of tidal tensor: delta_gas > 1.0, > 3.0)
            p_gas_ov1 = []
            p_gas_ov3 = []

            for ib in range(n_boxes):
                g_box = np.array(mgas[ib], dtype=np.float64)
                s_box = np.array(mstar[ib], dtype=np.float64)
                t_box = np.array(mtot[ib], dtype=np.float64)
                c_box = np.array(mcdm[ib], dtype=np.float64)
                b_box = g_box + s_box

                b_sum = float(np.sum(b_box))
                g_sum = float(np.sum(g_box))
                c_sum = float(np.sum(c_box))
                t_mean = float(np.mean(t_box))
                delta_m = t_box / t_mean - 1.0

                if s_lbl == "RF_matched":
                    g_mean = float(np.mean(g_box))
                    p_gas_ov1.append(float(np.sum(b_box[g_box > 2.0 * g_mean]) / b_sum))
                    p_gas_ov3.append(float(np.sum(b_box[g_box > 4.0 * g_mean]) / b_sum))

                lam1, lam2, lam3 = tidal_eigenvalues_3d(delta_m, BOX_MPC_H, r_s)

                # Sub-box matter overdensities (2x2x2 = 8 subboxes of 64^3 voxels = 12.5 Mpc/h)
                t_sub = t_box.reshape(2, 64, 2, 64, 2, 64).sum(axis=(1, 3, 5))
                dm_sub = (t_sub / (np.sum(t_box) / 8.0) - 1.0).ravel()
                b_sub = b_box.reshape(2, 64, 2, 64, 2, 64).sum(axis=(1, 3, 5)).ravel()
                c_sub = c_box.reshape(2, 64, 2, 64, 2, 64).sum(axis=(1, 3, 5)).ravel()
                sub_dm.append(dm_sub)

                for lt in lam_ths:
                    m_web = (lam1 >= lt)
                    pb = float(np.sum(b_box[m_web]) / b_sum)
                    pg = float(np.sum(g_box[m_web]) / g_sum)
                    pc = float(np.sum(c_box[m_web]) / c_sum)
                    p_bar_web[lt].append(pb)
                    p_gas_web[lt].append(pg)
                    p_cdm_web[lt].append(pc)

                    # Full 4-component cosmic-web decomposition (void/sheet/filament/knot)
                    n_pos = (lam1 >= lt).astype(np.int8) + (lam2 >= lt).astype(np.int8) + (lam3 >= lt).astype(np.int8)
                    morph_bar[lt]["void"].append(float(np.sum(b_box[n_pos == 0]) / b_sum))
                    morph_bar[lt]["sheet"].append(float(np.sum(b_box[n_pos == 1]) / b_sum))
                    morph_bar[lt]["filament"].append(float(np.sum(b_box[n_pos == 2]) / b_sum))
                    morph_bar[lt]["knot"].append(float(np.sum(b_box[n_pos == 3]) / b_sum))

                    # Sub-box collapsed fraction -> local response b_hydro = Cov(p_sub - p_box, delta_m_sub) / Var(delta_m_sub)
                    bw_sub = (b_box * m_web).reshape(2, 64, 2, 64, 2, 64).sum(axis=(1, 3, 5)).ravel()
                    cw_sub = (c_box * m_web).reshape(2, 64, 2, 64, 2, 64).sum(axis=(1, 3, 5)).ravel()
                    sub_dp_bar[lt].append(bw_sub / np.maximum(b_sub, 1e-30) - pb)
                    sub_dp_cdm[lt].append(cw_sub / np.maximum(c_sub, 1e-30) - pc)

            dm_all = np.concatenate(sub_dm)
            var_dm = float(np.var(dm_all))
            scale_out = {"r_smooth_Mpch": r_s, "subbox_var_delta_m": var_dm, "thresholds": {}}
            if s_lbl == "RF_matched":
                scale_out["p_bar_gas_delta_gt_1"] = [round(float(np.mean(p_gas_ov1)), 5), round(float(np.std(p_gas_ov1)), 5)]
                scale_out["p_bar_gas_delta_gt_3"] = [round(float(np.mean(p_gas_ov3)), 5), round(float(np.std(p_gas_ov3)), 5)]

            for lt in lam_ths:
                dp_b_all = np.concatenate(sub_dp_bar[lt])
                dp_c_all = np.concatenate(sub_dp_cdm[lt])
                # OLS slope b_hydro = Cov(dp, dm) / Var(dm) and standard error across 216 subboxes
                b_bar = float(np.cov(dp_b_all, dm_all, ddof=1)[0, 1] / np.var(dm_all, ddof=1))
                resid_b = dp_b_all - b_bar * dm_all
                b_bar_se = float(math.sqrt(np.var(resid_b, ddof=2) / (len(dm_all) * np.var(dm_all, ddof=1))))
                b_cdm = float(np.cov(dp_c_all, dm_all, ddof=1)[0, 1] / np.var(dm_all, ddof=1))

                scale_out["thresholds"][f"lam_{lt:.1f}"] = dict(
                    p_bar_web_mean=round(float(np.mean(p_bar_web[lt])), 5),
                    p_bar_web_std=round(float(np.std(p_bar_web[lt])), 5),
                    p_gas_web_mean=round(float(np.mean(p_gas_web[lt])), 5),
                    p_cdm_web_mean=round(float(np.mean(p_cdm_web[lt])), 5),
                    p_cdm_web_std=round(float(np.std(p_cdm_web[lt])), 5),
                    bar_minus_cdm=round(float(np.mean(p_bar_web[lt]) - np.mean(p_cdm_web[lt])), 5),
                    b_hydro_bar=round(b_bar, 5),
                    b_hydro_bar_se=round(b_bar_se, 5),
                    b_hydro_cdm=round(b_cdm, 5),
                    morphology_bar_mean={k: round(float(np.mean(v)), 5) for k, v in morph_bar[lt].items()},
                )
            z_entry["scales"][s_lbl] = scale_out

        suite_res[f"z={z_str}"] = z_entry
        t03 = z_entry["scales"]["RF_matched"]["thresholds"]["lam_0.3"]
        t00 = z_entry["scales"]["RF_matched"]["thresholds"]["lam_0.0"]
        print(
            f"  [{suite_name} z={z_str}] RF_matched: "
            f"lam>=0.0: p_bar={t00['p_bar_web_mean']:.4f}+/-{t00['p_bar_web_std']:.4f} (CDM={t00['p_cdm_web_mean']:.4f}), b_hydro={t00['b_hydro_bar']:.4f}+/-{t00['b_hydro_bar_se']:.4f} | "
            f"lam>=0.3: p_bar={t03['p_bar_web_mean']:.4f}+/-{t03['p_bar_web_std']:.4f} (CDM={t03['p_cdm_web_mean']:.4f}), b_hydro={t03['b_hydro_bar']:.4f}+/-{t03['b_hydro_bar_se']:.4f} ({time.time()-t_z:.1f}s)",
            flush=True,
        )
        if save_state is not None:
            save_state["part_3A_3D_cosmic_web"][suite_name] = suite_res
            OUT_JSON.write_text(json.dumps(save_state, indent=2) + "\n")

    return suite_res


def okamoto_fb_model(logM, fb0, logMc, alpha):
    M = 10.0 ** logM
    Mc = 10.0 ** logMc
    return fb0 * (1.0 + (2.0 ** (alpha / 3.0) - 1.0) * ((Mc / M) ** alpha)) ** (-3.0 / alpha)


def analyze_fof_catalog(hdf5_path: Path):
    """Extract halo baryon fraction curve f_b(M_200), fitted Okamoto M_c(z), and total halo-collapsed
    baryon & DM fractions from a CAMELS FOF_Subfind HDF5 catalog."""
    with h5py.File(hdf5_path, "r") as f:
        hdr = dict(f["Header"].attrs)
        z = float(hdr["Redshift"])
        h = float(hdr["HubbleParam"])
        om = float(hdr["Omega0"])
        ob = float(hdr.get("OmegaBaryon", OB_CAMELS))
        box = float(hdr["BoxSize"])  # kpc/h
        if box > 1000.0:
            box_mpch = box / 1000.0
        else:
            box_mpch = box
        # Total box mass in 1e10 Msun/h: rho_crit = 27.7536627 * 1e10 (Msun/h) / (Mpc/h)^3
        rho_c_1e10 = 27.7536627
        m_tot_box = rho_c_1e10 * om * (box_mpch ** 3)  # 1e10 Msun/h
        m_bar_box = rho_c_1e10 * ob * (box_mpch ** 3)  # 1e10 Msun/h
        m_dm_box = rho_c_1e10 * (om - ob) * (box_mpch ** 3)

        if "Group" not in f or "GroupMassType" not in f["Group"]:
            return dict(z=z, n_halos=0)

        gmt = np.array(f["Group/GroupMassType"], dtype=np.float64)  # [N, 6] in 1e10 Msun/h (0=gas,1=dm,4=star,5=bh)
        m200 = np.array(f["Group/Group_M_Crit200"], dtype=np.float64)  # 1e10 Msun/h
        m_gas = gmt[:, 0]
        m_dm = gmt[:, 1]
        m_star = gmt[:, 4]
        m_bh = gmt[:, 5] if gmt.shape[1] > 5 else np.zeros_like(m_gas)
        m_bar = m_gas + m_star + m_bh
        m_tot_grp = m_bar + m_dm

        f_bar_in_halos = float(np.sum(m_bar) / m_bar_box) if m_bar_box > 0 else 0.0
        f_dm_in_halos = float(np.sum(m_dm) / m_dm_box) if m_dm_box > 0 else 0.0
        f_tot_in_halos = float(np.sum(m_tot_grp) / m_tot_box)

        # Fit Okamoto (2008) baryon retention curve f_b(M) / (Omega_b/Omega_m) vs M_200 [M_sun]
        fb_cosmo = ob / om if ob > 0 else 0.0
        M_msun = m200 * 1e10 / h
        mask = (M_msun > 1e8) & (m_tot_grp > 0)
        mc_fit_msun = None
        fb_bins = []
        if fb_cosmo > 0 and np.sum(mask) > 30:
            logM = np.log10(M_msun[mask])
            fb_norm = (m_bar[mask] / m_tot_grp[mask]) / fb_cosmo
            edges = np.linspace(8.8, min(13.8, float(np.percentile(logM, 99.5))), 14)
            bx, by = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = (logM >= lo) & (logM < hi)
                if np.sum(sel) >= 5:
                    xm = float(np.median(logM[sel]))
                    ym = float(np.median(fb_norm[sel]))
                    bx.append(xm)
                    by.append(ym)
                    fb_bins.append([round(xm, 3), round(ym, 4), int(np.sum(sel))])
            if len(bx) >= 4:
                try:
                    popt, _ = curve_fit(
                        lambda lm, lmc: okamoto_fb_model(lm, 1.0, lmc, 2.0),
                        np.array(bx), np.array(by),
                        p0=[9.5], bounds=([7.5], [12.5]), maxfev=5000,
                    )
                    mc_fit_msun = float(10.0 ** popt[0])
                except Exception:
                    mc_fit_msun = None

        return dict(
            z=round(z, 4),
            h=round(h, 4),
            Om=round(om, 4),
            Ob=round(ob, 5),
            n_halos=int(len(m200)),
            f_bar_in_fof_halos=round(f_bar_in_halos, 5),
            f_dm_in_fof_halos=round(f_dm_in_halos, 5),
            f_tot_in_fof_halos=round(f_tot_in_halos, 5),
            Mc_fit_Msun=round(mc_fit_msun, 1) if mc_fit_msun is not None else None,
            fb_mass_bins=fb_bins,
        )


def run_part_3b_fof_highz_and_1p(save_state):
    """Extract z = 0 -> 6 halo baryon-retention curves across IllustrisTNG, SIMBA, Astrid, & TNG_DM,
    plus 1P parameter sensitivity (Omega_m, sigma_8, A_SN1, A_AGN1, Omega_b)."""
    print("\n=== PART 3B: HIGH-Z (z = 0..6) FOF HALO BARYON RETENTION & 1P FEEDBACK/OMEGA_B ABLATION ===", flush=True)

    # Selected CAMELS snapshots spanning z ~ 6 down to z = 0 (IllustrisTNG uses 014..090; SIMBA/Astrid use 004..090)
    tng_snaps = ["014", "018", "024", "032", "044", "052", "060", "074", "082", "090"]
    simba_snaps = ["014", "024", "032", "044", "060", "074", "090"]
    astrid_snaps = ["014", "024", "032", "044", "060", "074", "090"]

    highz_suites = {}
    for suite, snaps, is_dm in [
        ("IllustrisTNG", tng_snaps, False),
        ("IllustrisTNG_DM", ["014", "024", "044", "060", "090"], True),
        ("SIMBA", simba_snaps, False),
        ("Astrid", astrid_snaps, False),
    ]:
        rows = []
        for sn in snaps:
            rel = f"FOF_Subfind/{suite}/CV/CV_0/groups_{sn}.hdf5"
            lp = DATA_DIR / "fof" / suite / f"CV_0_groups_{sn}.hdf5"
            try:
                download_file(rel, lp)
                r = analyze_fof_catalog(lp)
                r["snap"] = sn
                rows.append(r)
                print(
                    f"  [FOF {suite:15s} snap={sn} z={r['z']:5.2f}] f_bar_halo={r['f_bar_in_fof_halos']:.4f}, "
                    f"f_dm_halo={r['f_dm_in_fof_halos']:.4f}, Mc={r['Mc_fit_Msun']}",
                    flush=True,
                )
            except Exception as e:
                print(f"  [FOF {suite} snap={sn}] skipped: {e}", flush=True)
        highz_suites[suite] = rows

    # 1P ablation at z = 0 (snap 090) and z = 1 (snap 060) in IllustrisTNG!
    # p1=Omega_m, p2=sigma_8, p3=A_SN1, p4=A_AGN1, p7=Omega_b (variants n2=min, 0=fiducial, 2=max)
    onep_res = {}
    onep_params = [
        ("p1_Omega_m", "1P_p1_n2", "1P_p1_0", "1P_p1_2"),
        ("p2_sigma_8", "1P_p2_n2", "1P_p2_0", "1P_p2_2"),
        ("p3_A_SN1_4x", "1P_p3_n2", "1P_p3_0", "1P_p3_2"),
        ("p4_A_AGN1_4x", "1P_p4_n2", "1P_p4_0", "1P_p4_2"),
        ("p7_Omega_b", "1P_p7_n2", "1P_p7_0", "1P_p7_2"),
    ]
    for pname, lo_tag, fid_tag, hi_tag in onep_params:
        onep_res[pname] = {}
        for tag in (lo_tag, fid_tag, hi_tag):
            onep_res[pname][tag] = {}
            for sn in ("060", "090"):  # z ~ 1.0 and z = 0.0
                rel = f"FOF_Subfind/IllustrisTNG/1P/{tag}/groups_{sn}.hdf5"
                lp = DATA_DIR / "fof_1p" / f"{tag}_groups_{sn}.hdf5"
                try:
                    download_file(rel, lp)
                    r = analyze_fof_catalog(lp)
                    onep_res[pname][tag][f"snap_{sn}"] = {
                        k: r[k] for k in ("z", "Om", "Ob", "n_halos", "f_bar_in_fof_halos", "f_dm_in_fof_halos", "Mc_fit_Msun")
                    }
                    print(
                        f"  [1P {pname:13s} {tag:9s} z={r['z']:.2f}] f_bar_halo={r['f_bar_in_fof_halos']:.4f}, "
                        f"f_dm_halo={r['f_dm_in_fof_halos']:.4f}, Mc={r['Mc_fit_Msun']}",
                        flush=True,
                    )
                except Exception as e:
                    print(f"  [1P {tag} snap={sn}] skipped: {e}", flush=True)

    save_state["part_3B_FOF_highz_and_1P"] = dict(
        highz_CV0_suites=highz_suites,
        oneP_feedback_and_cosmo_ablation=onep_res,
    )
    OUT_JSON.write_text(json.dumps(save_state, indent=2) + "\n")


def main():
    t0 = time.time()
    state = dict(
        suite="Cosmic Levity v4 Validation — Track #3 (CAMELS IllustrisTNG / SIMBA / Astrid / DM-only Direct Hydrodynamic Extraction)",
        data_source=BASE_URL,
        part_3A_3D_cosmic_web={},
        part_3B_FOF_highz_and_1P={},
    )
    # Run Part 3B first (super lightweight ~300 MB total, gives immediate z=0..6 + 1P feedback & Omega_b results in ~2 min!)
    run_part_3b_fof_highz_and_1p(state)
    # Then run Part 3A (full 3D 128^3 27-box cosmic-web tidal tensor + sub-box b_hydro extraction for IllustrisTNG & SIMBA!)
    analyze_cmd_3d_suite("IllustrisTNG", redshifts=(0.0, 0.5, 1.0, 1.5, 2.0), save_state=state)
    analyze_cmd_3d_suite("SIMBA", redshifts=(0.0, 0.5, 1.0, 1.5, 2.0), save_state=state)
    state["total_elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(state, indent=2) + "\n")
    print(f"\n>>> TRACK #3 CAMELS HYDRO EXTRACTION COMPLETE in {state['total_elapsed_s']}s! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
