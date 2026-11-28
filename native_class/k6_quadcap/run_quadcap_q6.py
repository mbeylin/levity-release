"""Full parallel locked six-block native CLASS certification for strictly k = 6 Pure-Metric Quadratic Horizon Capacitor (QuadCap_RT).

Runs in parallel with 1 OMP thread per worker:
  Batch 1 (4 parallel COBYQA optimization workers):
    - K6_QuadCap_Walther (first + second starts) [Primary strictly k=6, |delta_{M,cap}|=1, beta_1=2 M_RT^2]
    - K6_QuadCap_Walther_cap1p2 (first start)    [Sensitivity bracket |delta_{M,cap}|=1.2]
    - K6_QuadCap_ColdPreReio (first start)       [Cold neutral pre-reionization IGM check]
  Batch 2 (5 parallel locked native CLASS endpoints + diagnostics):
    - Locked K6_QuadCap_Walther (first + second starts -> locked_spread + 4-replica SMC marginal Q6_marg)
    - Locked K6_QuadCap_Walther_homog (exact same bg with delta P = 0, QuadCap delta S active)
    - Locked K6_QuadCap_Walther_cap1p2 (first start)
    - Locked K6_QuadCap_ColdPreReio (first start)
  Batch 3 (1 worker):
    - Locked K6_QuadCap_Walther_liveD (self-consistent live CLASS P_m(k=0.1,z)^{1/2} growth feedback)
    - Writes QUADCAP_Q6_CERTIFICATION_SUMMARY.json benchmarked against locked LCDM and locked Paper 1 v22 Walther.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'CEL_NATIVE_THREADS'):
    os.environ[key] = '1'
os.nice(10)

import sys, re, json, time, hashlib, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(OUT))


def worker_fit(model, start, warm_from_log=False):
    from fitting import fit
    from local import read
    dst = OUT / 'fits' / f'{model}_Q6_{start}'
    opt_file = dst / 'optimizer.json'
    if opt_file.exists():
        prev = read(opt_file)
        if prev.get('converged'):
            print(f'[{model} {start}] already converged Q={prev["best"]["Q"]:.4f}', flush=True)
            return
    warm = None
    ev_file = dst / 'evaluations.jsonl'
    if warm_from_log and ev_file.exists():
        rows = [json.loads(line) for line in ev_file.read_text().splitlines() if line.strip()]
        if rows:
            best_row = min(rows, key=lambda r: r['value'])
            pt_file = OUT / 'points' / f'{best_row["point"]}.json'
            if pt_file.exists():
                warm = read(pt_file)['physical']
                print(f'[{model} {start}] warm-starting from Q={best_row["value"]:.4f} ({len(rows)} evals)', flush=True)
    t0 = time.time()
    res = fit(model, start, 'Q6', warm=warm, maxfev=200)
    print(f'[{model} {start}] DONE ({(time.time()-t0)/60:.1f}m) converged={res["converged"]} Q={res["best"]["Q"]:.4f}', flush=True)


def build_live_D_spline(locked_dir, model, pars):
    from scipy.interpolate import CubicSpline
    from quadcap_history import trajectory
    N_ode, rows, _ = trajectory(model, pars, locked_precision=True)
    D_ode = rows[:, 15]
    ode_sp = CubicSpline(N_ode, D_ode)

    full_dir = Path(locked_dir) / 'full'
    z_list, amp_list = [], []
    for pk_file in sorted(full_dir.glob('run__z*_pk.dat')):
        if '_nl' in pk_file.name or '_cb' in pk_file.name:
            continue
        with pk_file.open() as f:
            head = f.readline()
        m = re.search(r'z=([0-9.eE+-]+)', head)
        if not m:
            continue
        zv = float(m.group(1))
        data = np.loadtxt(pk_file)
        pk_0p1 = float(np.interp(0.1, data[:, 0], data[:, 1]))
        z_list.append(zv)
        amp_list.append(np.sqrt(pk_0p1))

    order = np.argsort(z_list)[::-1]
    z_arr = np.array(z_list)[order]
    amp_arr = np.array(amp_list)[order]
    N_pk = -np.log1p(z_arr)
    scale = float(ode_sp(N_pk[0])) / amp_arr[0]
    D_pk = amp_arr * scale

    mask_hi = N_ode < (N_pk[0] - 0.02)
    N_comb = np.concatenate([N_ode[mask_hi], N_pk])
    D_comb = np.concatenate([D_ode[mask_hi], D_pk])
    rel_diff_z0 = (D_pk[-1] - float(ode_sp(0.0))) / float(ode_sp(0.0))
    return CubicSpline(N_comb, D_comb), float(rel_diff_z0)


def run_locked_point(tag, model, pars, live_D_spline=None, causal_pert=True, disable_dH_term=False, extra_meta=None):
    from local import read, dump, sha, execute
    from likelihood import config_for, selected_config, blocks
    from scipy.interpolate import CubicSpline
    key = hashlib.sha256(json.dumps([tag, model, pars, 'p2_quadcap_locked_v1', bool(causal_pert), bool(disable_dH_term)], sort_keys=True).encode()).hexdigest()
    folder = OUT / f'locked_{tag}_{key[:12]}'
    folder.mkdir(exist_ok=True)
    rec = folder / 'endpoint.json'
    if rec.exists():
        r = read(rec)
        print(f'[locked {tag}] cached Q6={sum(r["profile"].values()):.4f}', flush=True)
        return r
    t0 = time.time()
    cfg, exe, env = config_for(
        model, pars, folder, 'locked',
        live_D_spline=live_D_spline,
        causal_pert=causal_pert,
        disable_dH_term=disable_dH_term,
    )
    full = folder / 'full'
    c, _ = selected_config(cfg, 'full')
    execute(full, c, exe, env)
    dump(full / 'native.json', dict(model=model, dlnF=0, amplitude_ratio=1, A_s=c['A_s'], binary_sha256=sha(exe)))
    r, _ = blocks(folder, cfg, 'locked', True, None)
    r.update(
        tag=tag, key=key, physical=pars, model=model, level='locked', final=True,
        causal_pert=bool(causal_pert), disable_dH_term=bool(disable_dH_term),
        config=c, binary_sha=sha(exe), native_directory=str(folder),
        cosmology={k: cfg[k] for k in ('h', 'omega_b', 'omega_cdm', 'A_s', 'n_s', 'tau_reio')},
    )
    if extra_meta:
        r.update(extra_meta)
    if env:
        r['history'] = read(folder / 'history/history.json')
        with np.load(folder / 'history/background.npz') as bg:
            N_bg, W_bg, h_bg, D_bg = bg['N'], bg['W'], bg['hc'], bg['D']
        sp = CubicSpline(N_bg, pars['m2'] * W_bg / (3.0 * h_bg))
        r['Xi'] = {f'z={zv}': float(np.exp(sp.integrate(-np.log1p(zv), 0.0))) for zv in (0.5, 1.0, 1.5, 2.0, 3.0)}
        z_pk = r['history'].get('z_peak')
        if z_pk is not None and r.get('sigma8'):
            D_sp = CubicSpline(N_bg, D_bg)
            r['sigma8_at_z_peak'] = float(r['sigma8'] * D_sp(-np.log1p(z_pk)) / D_bg[-1])
    dump(rec, r)
    print(f'[locked {tag}] DONE ({(time.time()-t0)/60:.1f}m) Q6={sum(r["profile"].values()):.4f} H0={r["H0"]:.3f} S8={r["S8"]:.4f} Xi1={r.get("Xi",{}).get("z=1.0",1.0):.4f}', flush=True)
    return r


def worker_endpoint(tag, model, start_name):
    from local import read
    opt = read(OUT / 'fits' / f'{model}_Q6_{start_name}' / 'optimizer.json')
    pars = opt['best']['physical']
    if tag.endswith('_homog'):
        run_locked_point(tag, model, pars, causal_pert=False)
    elif tag.endswith('_nodTheta'):
        run_locked_point(tag, model, pars, causal_pert=True, disable_dH_term=True)
    else:
        run_locked_point(tag, model, pars, causal_pert=True)


def worker_liveD():
    from local import read
    opt = read(OUT / 'fits/K6_QuadCap_Walther_Q6_first/optimizer.json')
    pars = opt['best']['physical']
    eps = sorted(OUT.glob('locked_K6_QuadCap_Walther_first_*/endpoint.json'))
    assert eps, 'Must finish locked K6_QuadCap_Walther_first before liveD!'
    base_dir = eps[0].parent
    live_sp, rel_diff = build_live_D_spline(base_dir, 'K6_QuadCap_Walther', pars)
    print(f'[liveD] Built live CLASS D_m(k=0.1,z) spline (rel_diff at z=0 = {rel_diff:+.4e})', flush=True)
    run_locked_point(
        'K6_QuadCap_Walther_liveD', 'K6_QuadCap_Walther', pars,
        live_D_spline=live_sp, causal_pert=True,
        extra_meta=dict(live_D_rel_diff_z0=rel_diff, source_locked_dir=str(base_dir)),
    )


def spawn_sub(args, log_name):
    log_path = OUT / f'{log_name}.log'
    cmd = [sys.executable, __file__, *args]
    with log_path.open('a') as lf:
        lf.write(f'\n=== START {time.strftime("%Y-%m-%d %H:%M:%S")} : {" ".join(args)} ===\n')
        lf.flush()
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = '\n'.join(log_path.read_text().splitlines()[-25:])
        raise RuntimeError(f'Subprocess {args} failed (rc={p.returncode}). Tail:\n{tail}')
    return log_name


def run_batch(jobs):
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = [ex.submit(spawn_sub, args, log) for args, log in jobs]
        for fut in futs:
            fut.result()


def build_summary():
    from local import read, dump
    lnN = float(np.log(11875))
    causal_sum = read(ROOT / 'btg_levity_p2_k6_causal/K6_CAUSAL_Q6_CERTIFICATION_SUMMARY.json')
    lcdm_row = next(r for r in causal_sum['rows'] if r['label'] == 'LCDM_locked')
    Q_lcdm = float(lcdm_row['Q6'])
    Q_lcdm_m = float(lcdm_row['Q6_marginal'])

    # Also read locked v22 Walther baseline!
    v22_ep = read(ROOT / 'btg_levity_p2_k6_causal/locked_v22_Walther_first_d6bf429d5204/endpoint.json')
    v22_Q = float(sum(v22_ep['profile'].values()))
    v22_Qm = float(sum(v22_ep['marginal'].values()))

    rows = [
        dict(label='LCDM_locked', k=6, Q6=round(Q_lcdm, 4), Q6_marginal=round(Q_lcdm_m, 4),
             dQ6=0.0, dQ6_marginal=0.0, dBIC6=0.0, H0=lcdm_row['H0'], S8=lcdm_row['S8'],
             sigma8=lcdm_row['sigma8'], rd=lcdm_row['rd'], w0=-1.0, Xi1=1.0,
             F_T_min_inf=3.0, blocks_profile=lcdm_row['blocks_profile']),
        dict(label='BareRT_v22_Walther_locked', k=6, Q6=round(v22_Q, 4), Q6_marginal=round(v22_Qm, 4),
             dQ6=round(v22_Q - Q_lcdm, 4), dQ6_marginal=round(v22_Qm - Q_lcdm_m, 4),
             dBIC6=round(v22_Q - Q_lcdm, 4), H0=round(v22_ep['H0'], 3), S8=round(v22_ep['S8'], 4),
             sigma8=round(v22_ep['sigma8'], 4), rd=round(v22_ep['rd'], 3),
             w0=round(v22_ep['history']['w0'], 4), Xi1=round(v22_ep['Xi']['z=1.0'], 4),
             F_T_min_inf=-999.0, blocks_profile={k: round(v, 4) for k, v in v22_ep['profile'].items()},
             physical=v22_ep['physical']),
    ]

    def load_ep(prefix):
        eps = sorted(OUT.glob(f'locked_{prefix}_*/endpoint.json'))
        return read(eps[-1]) if eps else None

    for tag, label, cap_val in [
        ('K6_QuadCap_Walther_first', 'K6_QuadCap_Walther (cap=1.0)', 1.0),
        ('K6_QuadCap_Walther_second', 'K6_QuadCap_Walther (second start)', 1.0),
        ('K6_QuadCap_Walther_homog', 'K6_QuadCap_Walther (homog deltaP=0)', 1.0),
        ('K6_QuadCap_Walther_liveD', 'K6_QuadCap_Walther (liveD feedback)', 1.0),
        ('K6_QuadCap_Walther_cap1p2_first', 'K6_QuadCap_Walther_cap1p2 (cap=1.2)', 1.2),
        ('K6_QuadCap_ColdPreReio_first', 'K6_QuadCap_ColdPreReio (cap=1.0)', 1.0),
    ]:
        ep = load_ep(tag)
        if not ep:
            continue
        Qp = float(sum(ep['profile'].values()))
        Qm = float(sum(ep['marginal'].values()))
        hinfo = ep.get('history', {})
        rows.append(dict(
            label=label, tag=tag, k=6, cap=cap_val,
            Q6=round(Qp, 4), Q6_marginal=round(Qm, 4),
            dQ6=round(Qp - Q_lcdm, 4), dQ6_marginal=round(Qm - Q_lcdm_m, 4),
            dBIC6=round(Qp - Q_lcdm, 4),
            H0=round(ep['H0'], 3), S8=round(ep['S8'], 4),
            sigma8=round(ep['sigma8'], 4) if ep.get('sigma8') else None,
            rd=round(ep['rd'], 3),
            w0=round(hinfo.get('w0', -1.0), 4),
            Xi1=round(ep['Xi']['z=1.0'], 4) if ep.get('Xi') else None,
            Xi=ep.get('Xi'),
            P0=round(hinfo['P0'], 4) if hinfo.get('P0') is not None else None,
            z_peak=round(hinfo['z_peak'], 3) if hinfo.get('z_peak') is not None else None,
            M_RT2_over_H02=round(hinfo['M_RT2_over_H02'], 4) if hinfo.get('M_RT2_over_H02') is not None else None,
            delta_M0=round(hinfo['delta_M0'], 4) if hinfo.get('delta_M0') is not None else None,
            phi0=round(hinfo['phi0'], 4) if hinfo.get('phi0') is not None else None,
            F_T0=round(hinfo['F_T0'], 4) if hinfo.get('F_T0') is not None else None,
            F_T_min_inf=round(3.0 - 2.0 * cap_val, 4),
            bianchi_max_res=hinfo.get('bianchi_max_res'),
            blocks_profile={k: round(v, 4) for k, v in ep['profile'].items()},
            blocks_marginal={k: round(v, 4) for k, v in ep['marginal'].items()},
            physical=ep['physical'],
            native_directory=ep['native_directory'],
        ))

    ep1 = load_ep('K6_QuadCap_Walther_first')
    ep2 = load_ep('K6_QuadCap_Walther_second')
    spread = abs(sum(ep1['profile'].values()) - sum(ep2['profile'].values())) if (ep1 and ep2) else None
    summary = dict(
        generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        N_data=11875, lnN=round(lnN, 4),
        primary_locked_spread=round(spread, 5) if spread is not None else None,
        rows=rows,
    )
    dump(OUT / 'QUADCAP_Q6_CERTIFICATION_SUMMARY.json', summary)
    print('\n=== QUADCAP_RT NATIVE 6-BLOCK CERTIFICATION SUMMARY ===', flush=True)
    for r in rows:
        print(f"  {r['label']:40s} Q6={r['Q6']:10.4f}  dQ6={r['dQ6']:+8.4f}  dQ6m={r['dQ6_marginal']:+8.4f}  "
              f"H0={r['H0']:6.3f}  S8={r['S8']:.4f}  w0={r['w0']:+.4f}  Xi1={r['Xi1']:.4f}", flush=True)
    if spread is not None:
        print(f'  Primary 2-start locked_spread = {spread:.5f}', flush=True)


def main():
    if len(sys.argv) >= 2:
        mode = sys.argv[1]
        if mode == 'fit':
            worker_fit(sys.argv[2], sys.argv[3], warm_from_log=('--warm' in sys.argv))
            return
        if mode == 'endpoint':
            worker_endpoint(sys.argv[2], sys.argv[3], sys.argv[4])
            return
        if mode == 'liveD':
            worker_liveD()
            return
        if mode == 'summary':
            build_summary()
            return
        raise ValueError(f'Unknown mode: {mode}')

    t0 = time.time()
    print('=== Batch 1: 4 Parallel COBYQA Optimizations (QuadCap_RT) ===', flush=True)
    run_batch([
        (['fit', 'K6_QuadCap_Walther', 'first', '--warm'], 'fit_QuadCap_Walther_first'),
        (['fit', 'K6_QuadCap_Walther', 'second', '--warm'], 'fit_QuadCap_Walther_second'),
        (['fit', 'K6_QuadCap_Walther_cap1p2', 'first', '--warm'], 'fit_QuadCap_cap1p2_first'),
        (['fit', 'K6_QuadCap_ColdPreReio', 'first', '--warm'], 'fit_QuadCap_ColdPreReio_first'),
    ])

    print('=== Batch 2: 5 Parallel Locked 6-Block Native CLASS Endpoints ===', flush=True)
    run_batch([
        (['endpoint', 'K6_QuadCap_Walther_first', 'K6_QuadCap_Walther', 'first'], 'locked_QuadCap_Walther_first'),
        (['endpoint', 'K6_QuadCap_Walther_second', 'K6_QuadCap_Walther', 'second'], 'locked_QuadCap_Walther_second'),
        (['endpoint', 'K6_QuadCap_Walther_homog', 'K6_QuadCap_Walther', 'first'], 'locked_QuadCap_Walther_homog'),
        (['endpoint', 'K6_QuadCap_Walther_cap1p2_first', 'K6_QuadCap_Walther_cap1p2', 'first'], 'locked_QuadCap_cap1p2_first'),
        (['endpoint', 'K6_QuadCap_ColdPreReio_first', 'K6_QuadCap_ColdPreReio', 'first'], 'locked_QuadCap_ColdPreReio_first'),
    ])

    print('=== Batch 3: Live CLASS Growth-Feedback Verification (liveD) ===', flush=True)
    run_batch([
        (['liveD'], 'locked_QuadCap_Walther_liveD'),
    ])

    build_summary()
    print(f'=== ALL QUADCAP_RT CERTIFICATION COMPLETE ({(time.time()-t0)/60:.1f}m) ===', flush=True)


if __name__ == '__main__':
    main()
