#!/usr/bin/env python3
"""Parse already-completed Stage 2 Gate qb_class_k6causal outputs (no re-run of CLASS)."""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
GATE_DIR = OUT / 'stage2_gate_runs'


def read_tk(path):
    cols = []
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                if '1:k' in line:
                    cols = [c.split(':')[1] for c in line[1:].split() if ':' in c]
            else:
                break
    arr = np.loadtxt(path)
    return {c: arr[:, i] for i, c in enumerate(cols)}


def main():
    print('=== GATE 1: BIANCHI CONSERVATION & ZERO OVERSHOOT ACROSS ALL 5 k=6 CAUSAL ARMS ===', flush=True)
    g1 = {}
    for bg_dir in sorted(GATE_DIR.glob('bg_*')):
        m = bg_dir.name[3:]
        meta = json.loads((bg_dir / 'history.json').read_text())
        g1[m] = dict(
            h=round(meta['h'], 5),
            P0=round(meta['P0'], 4),
            p_filter0=round(meta['p_filter0'], 4),
            overshoot=meta['overshoot'],
            z_peak=round(meta['z_peak'], 3),
            w0=round(meta['w0'], 4),
            M_RT2_H02=round(meta['M_RT2_over_H02'], 4),
            bianchi_res=meta['bianchi_max_res'],
        )
        print(
            f"  {m:26s}: h={meta['h']:.5f} P0={meta['P0']:.4f} over={meta['overshoot']:+.2e} "
            f"z_pk={meta['z_peak']:.3f} w0={meta['w0']:.4f} bianchi={meta['bianchi_max_res']:.2e}",
            flush=True,
        )

    print('\n=== GATE 2: EXACT NATIVE CLASS (qb_class_k6causal) FINITE-k PERTURBATIONS & mu(k,z) ===', flush=True)
    meta_c = json.loads((GATE_DIR / 'pert_causal/history/history.json').read_text())
    h_val = meta_c['h']

    tk_h_list = [read_tk(GATE_DIR / f'pert_homog/out__z{zi}_tk.dat') for zi in (1, 2, 3, 4)]
    tk_c_list = [read_tk(GATE_DIR / f'pert_causal/out__z{zi}_tk.dat') for zi in (1, 2, 3, 4)]
    tk_n_list = [read_tk(GATE_DIR / f'pert_causal_nodH/out__z{zi}_tk.dat') for zi in (1, 2, 3, 4)]
    print('  dTk columns:', list(tk_c_list[0].keys()), flush=True)

    k_list = [0.001, 0.003, 0.01, 0.05, 0.1, 0.2]
    z_labels = ['0.0', '0.5', '1.0', '2.0']
    g2_by_z = {}
    for idx, zlab in enumerate(z_labels):
        tkh, tkc, tkn = tk_h_list[idx], tk_c_list[idx], tk_n_list[idx]
        kh = tkh['k'] * h_val
        kc = tkc['k'] * h_val
        kn = tkn['k'] * h_val
        rows = []
        print(f'\n  --- z = {zlab} ---', flush=True)
        for kt in k_list:
            dm_c = float(np.interp(kt, kc, tkc['d_tot']))
            dm_h = float(np.interp(kt, kh, tkh['d_tot']))
            dm_n = float(np.interp(kt, kn, tkn['d_tot']))
            psi_c = float(np.interp(kt, kc, tkc['psi']))
            psi_h = float(np.interp(kt, kh, tkh['psi']))
            psi_n = float(np.interp(kt, kn, tkn['psi']))
            phi_c = float(np.interp(kt, kc, tkc['phi']))
            phi_h = float(np.interp(kt, kh, tkh['phi']))
            phi_n = float(np.interp(kt, kn, tkn['phi']))
            mu_c = (psi_c / dm_c) / (psi_h / dm_h)
            mu_n = (psi_n / dm_n) / (psi_h / dm_h)
            sig_c = ((phi_c + psi_c) / dm_c) / ((phi_h + psi_h) / dm_h)
            sig_n = ((phi_n + psi_n) / dm_n) / ((phi_h + psi_h) / dm_h)
            eta_c = phi_c / psi_c
            eta_h = phi_h / psi_h
            row = dict(
                k_Mpc_inv=kt,
                mu_causal=round(mu_c, 6),
                mu_nodH=round(mu_n, 6),
                Sigma_causal=round(sig_c, 6),
                Sigma_nodH=round(sig_n, 6),
                eta_ratio=round(eta_c / eta_h, 6),
                d_tot_ratio=round(dm_c / dm_h, 6),
                d_tot_nodH_ratio=round(dm_n / dm_h, 6),
            )
            rows.append(row)
            print(
                f"    k={kt:5.3f}: mu_c={mu_c:.6f} (nodH={mu_n:.6f})  Sig_c={sig_c:.6f}  "
                f"eta_c/h={eta_c/eta_h:.6f}  dm_c/h={dm_c/dm_h:.6f}",
                flush=True,
            )
        g2_by_z[f'z={zlab}'] = rows

    cl_h = np.loadtxt(GATE_DIR / 'pert_homog/out__cl_lensed.dat')
    cl_c = np.loadtxt(GATE_DIR / 'pert_causal/out__cl_lensed.dat')
    cl_n = np.loadtxt(GATE_DIR / 'pert_causal_nodH/out__cl_lensed.dat')
    print('\n  --- CMB C_l^TT lensed shifts (causal vs Homog) ---', flush=True)
    lowl_table = {}
    for ell_idx in [0, 1, 2, 3, 5, 8, 13, 18, 28]:
        ell = int(cl_h[ell_idx, 0])
        rc = float(cl_c[ell_idx, 1] / cl_h[ell_idx, 1] - 1.0)
        rn = float(cl_n[ell_idx, 1] / cl_h[ell_idx, 1] - 1.0)
        lowl_table[f'l={ell}'] = dict(causal_pct=round(rc * 100, 4), nodH_pct=round(rn * 100, 4))
        print(f'    l={ell:2d}: causal={rc*100:+8.4f}%  nodH={rn*100:+8.4f}%', flush=True)
    rel_tt_low = float(np.max(np.abs(cl_c[:29, 1] / cl_h[:29, 1] - 1.0)))
    rel_tt_low_nodh = float(np.max(np.abs(cl_n[:29, 1] / cl_h[:29, 1] - 1.0)))
    rel_tt_high = float(np.max(np.abs(cl_c[29:2000, 1] / cl_h[29:2000, 1] - 1.0)))
    rel_tt_high_nodh = float(np.max(np.abs(cl_n[29:2000, 1] / cl_h[29:2000, 1] - 1.0)))
    print(
        f'  Max low-l (2..30): causal={rel_tt_low*100:.4f}%  nodH={rel_tt_low_nodh*100:.4f}%',
        flush=True,
    )
    print(
        f'  Max high-l (31..2000): causal={rel_tt_high*100:.5f}%  nodH={rel_tt_high_nodh*100:.5f}%',
        flush=True,
    )

    pk_summary = {}
    for zi, zlab in [(1, 'z=0.0'), (2, 'z=0.5'), (3, 'z=1.0'), (4, 'z=2.0')]:
        pkh = np.loadtxt(GATE_DIR / f'pert_homog/out__z{zi}_pk.dat')
        pkc = np.loadtxt(GATE_DIR / f'pert_causal/out__z{zi}_pk.dat')
        pkn = np.loadtxt(GATE_DIR / f'pert_causal_nodH/out__z{zi}_pk.dat')
        pk_summary[zlab] = {
            f'k={kv}': dict(
                causal=round(float(np.interp(kv, pkc[:, 0], pkc[:, 1]) / np.interp(kv, pkh[:, 0], pkh[:, 1])), 6),
                nodH=round(float(np.interp(kv, pkn[:, 0], pkn[:, 1]) / np.interp(kv, pkh[:, 0], pkh[:, 1])), 6),
            )
            for kv in (0.002, 0.01, 0.05, 0.1, 0.2)
        }
        print(
            f"  P(k) {zlab}: k=0.002={pk_summary[zlab]['k=0.002']['causal']:.5f} "
            f"(nodH={pk_summary[zlab]['k=0.002']['nodH']:.5f}) | "
            f"k=0.1={pk_summary[zlab]['k=0.1']['causal']:.6f} "
            f"(nodH={pk_summary[zlab]['k=0.1']['nodH']:.6f})",
            flush=True,
        )

    z0_k01 = g2_by_z['z=0.0'][4]
    res = dict(
        gate1_backgrounds=g1,
        gate2_finite_k=g2_by_z,
        cmb_lowl_samples=lowl_table,
        cmb_tt_max_rel_diff_lowl=round(rel_tt_low, 6),
        cmb_tt_max_rel_diff_lowl_nodH=round(rel_tt_low_nodh, 6),
        cmb_tt_max_rel_diff_highl=round(rel_tt_high, 6),
        cmb_tt_max_rel_diff_highl_nodH=round(rel_tt_high_nodh, 6),
        pk_ratios_hMpc=pk_summary,
        passed=bool(
            all(v['bianchi_res'] < 1e-5 and v['overshoot'] <= 1e-5 for v in g1.values())
            and abs(z0_k01['mu_causal'] - 1.0) < 5e-3
            and abs(z0_k01['Sigma_causal'] - 1.0) < 5e-3
        ),
    )
    (OUT / 'STAGE2_GATE_VERIFICATION.json').write_text(json.dumps(res, indent=2) + '\n')
    print(f"\n=== STAGE 2 GATE PASSED = {res['passed']} -> {OUT / 'STAGE2_GATE_VERIFICATION.json'} ===", flush=True)


if __name__ == '__main__':
    main()
