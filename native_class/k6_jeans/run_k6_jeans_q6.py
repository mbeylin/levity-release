"""Full parallel locked six-block native CLASS certification for Frozen k = 6 Baryon-Jeans Cosmic-Web.

Executes SIX_BLOCK_K6_JEANS_RUN_PLAN.md cleanly in parallel batches (1 OMP thread/worker):
  Batch 1 (5 parallel optimization workers):
    - K6_Jeans_Walther (first + second starts)   [Primary frozen k=6 model]
    - K6_Jeans_T6500   (first start)             [Constant 6500 K benchmark, Claude f=0.80]
    - K6_Jeans_Walther_0p5x (first start)        [0.5x M_J sensitivity]
    - K6_Jeans_Walther_2p0x (first start)        [2.0x M_J sensitivity]
  Batch 2 (2 parallel optimization workers + first locked endpoints):
    - K6_Jeans_Walther_H2 (first start)          [Binary Shannon entropy H_2(p) alternative]
    - K6_Filter_Walther   (first start)          [Gnedin filtering mass M_F(z) sensitivity]
    - Locked endpoints for all Batch-1 optima + exact locked LCDM reference
  Batch 3 (final locked endpoints + post-checks):
    - Locked endpoints for H2 and Filter arms
    - Locked K6_Jeans_Walther_liveD (CLASS P_m(k=0.1, z)^{1/2} growth feedback check)
    - Locked K6_Jeans_Walther_dQpert (Claude exact algebraic delta Q perturbation check, if built)
    - Writes K6_JEANS_Q6_CERTIFICATION_SUMMARY.json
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
    res = fit(model, start, 'Q6', warm=warm, maxfev=180)
    print(f'[{model} {start}] DONE ({(time.time()-t0)/60:.1f}m) converged={res["converged"]} Q={res["best"]["Q"]:.4f}', flush=True)

def build_live_D_spline(locked_dir, model, pars):
    from scipy.interpolate import CubicSpline
    from jeans_history import trajectory
    N_ode, rows, _ = trajectory(model, pars)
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

def run_locked_point(tag, model, pars, live_D_spline=None, pert_binary=None, extra_meta=None):
    from local import read, dump, sha, execute
    from likelihood import config_for, selected_config, blocks
    from scipy.interpolate import CubicSpline
    key = hashlib.sha256(json.dumps([tag, model, pars, 'p2_k6_jeans_locked_v1', bool(pert_binary)], sort_keys=True).encode()).hexdigest()
    folder = OUT / f'locked_{tag}_{key[:12]}'
    folder.mkdir(exist_ok=True)
    rec = folder / 'endpoint.json'
    if rec.exists():
        r = read(rec)
        print(f'[locked {tag}] cached Q6={sum(r["profile"].values()):.4f}', flush=True)
        return r
    t0 = time.time()
    cfg, exe, env = config_for(model, pars, folder, 'locked', live_D_spline=live_D_spline, pert_binary=pert_binary)
    full = folder / 'full'
    c, _ = selected_config(cfg, 'full')
    execute(full, c, exe, env)
    dump(full / 'native.json', dict(model=model, dlnF=0, amplitude_ratio=1, A_s=c['A_s'], binary_sha256=sha(exe)))
    r, _ = blocks(folder, cfg, 'locked', True, None)
    r.update(
        tag=tag, key=key, physical=pars, model=model, level='locked', final=True,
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
    print(f'[locked {tag}] DONE ({(time.time()-t0)/60:.1f}m) Q6={sum(r["profile"].values()):.4f} H0={r["H0"]:.3f} S8={r["S8"]:.4f}', flush=True)
    return r

def worker_endpoint(tag, model, start_name):
    from local import read
    if start_name == 'seed':
        pars = read(OUT / 'seeds' / f'{model}.json')['physical']
    else:
        pars = read(OUT / 'fits' / f'{model}_Q6_{start_name}' / 'optimizer.json')['best']['physical']
    run_locked_point(tag, model, pars)

def worker_postcheck(kind):
    from local import read
    cands = []
    for s in ('first', 'second'):
        opt_p = OUT / 'fits' / f'K6_Jeans_Walther_Q6_{s}' / 'optimizer.json'
        if not opt_p.exists():
            continue
        p = read(opt_p)['best']['physical']
        tag = f'K6_Jeans_Walther_{s}'
        key = hashlib.sha256(json.dumps([tag, 'K6_Jeans_Walther', p, 'p2_k6_jeans_locked_v1', False], sort_keys=True).encode()).hexdigest()
        ep_p = OUT / f'locked_{tag}_{key[:12]}' / 'endpoint.json'
        if ep_p.exists():
            rec = read(ep_p)
            cands.append((sum(rec['profile'].values()), s, p, rec))
    cands.sort(key=lambda t: t[0])
    _, win_s, win_p, win_rec = cands[0]
    if kind == 'liveD':
        sp, rel_d0 = build_live_D_spline(win_rec['native_directory'], 'K6_Jeans_Walther', win_p)
        run_locked_point('K6_Jeans_Walther_liveD', 'K6_Jeans_Walther', win_p, live_D_spline=sp, extra_meta=dict(ref_start=win_s, liveD_rel_shift_z0=rel_d0))
    elif kind == 'dQpert':
        pb = OUT / 'pert_engine/qb_class_k6pert'
        if not pb.exists():
            print('[dQpert] pert_engine/qb_class_k6pert not present, skipping', flush=True)
            return
        run_locked_point('K6_Jeans_Walther_dQpert', 'K6_Jeans_Walther', win_p, pert_binary=pb, extra_meta=dict(ref_start=win_s))

def summarize_all():
    from local import read, dump
    def load_locked(tag, model, pars, pert=False):
        key = hashlib.sha256(json.dumps([tag, model, pars, 'p2_k6_jeans_locked_v1', pert], sort_keys=True).encode()).hexdigest()
        p = OUT / f'locked_{tag}_{key[:12]}' / 'endpoint.json'
        return read(p) if p.exists() else None

    lcdm_p = read(OUT / 'seeds/LCDM.json')['physical']
    lcdm = load_locked('LCDM_ref', 'LCDM', lcdm_p)
    q_lcdm = sum(lcdm['profile'].values()) if lcdm else 12686.7206
    lnN = float(np.log(11875))

    def pack(label, k, rec, spread=None):
        q6 = sum(rec['profile'].values())
        dq6 = q6 - q_lcdm
        dbic = dq6 + (k - 6) * lnN
        h = rec.get('history', {})
        return dict(
            label=label, k=k, Q6=round(q6, 4), Q6_marginal=round(sum(rec['marginal'].values()), 4) if 'marginal' in rec else None,
            dQ6=round(dq6, 4), dBIC6=round(dbic, 4), locked_spread=round(spread, 5) if spread is not None else None,
            H0=round(rec['H0'], 3), S8=round(rec['S8'], 4), sigma8=round(rec['sigma8'], 4) if rec.get('sigma8') else None,
            rd=round(rec['rd'], 3), w0=round(h['w0'], 4) if 'w0' in h else -1.0,
            Xi1=round(rec['Xi']['z=1.0'], 4) if 'Xi' in rec else 1.0,
            p0=round(h['p0'], 4) if 'p0' in h else None,
            z_peak=round(h['z_peak'], 3) if h.get('z_peak') else None,
            M_RT2_over_H02=round(h['M_RT2_over_H02'], 4) if 'M_RT2_over_H02' in h else None,
            blocks_profile={bk: round(v, 4) for bk, v in rec['profile'].items()},
            physical=rec['physical'],
        )

    rows = []
    if lcdm:
        rows.append(pack('LCDM_locked', 6, lcdm))

    # Append locked k=7 benchmarks from Weyl summary for direct side-by-side comparison
    weyl_sum = ROOT / 'btg_levity_p2_weyl_q6/WEYL_Q6_CERTIFICATION_SUMMARY.json'
    if weyl_sum.exists():
        for wr in read(weyl_sum)['rows']:
            if wr['label'] in ('Branch_T_locked (v6)', 'Clock_a2_z1e4', 'Weyl_T_b1p8'):
                rows.append(wr)

    win_p = None
    for model, starts in [
        ('K6_Jeans_Walther', ('first', 'second')),
        ('K6_Jeans_T6500', ('first',)),
        ('K6_Jeans_Walther_0p5x', ('first',)),
        ('K6_Jeans_Walther_2p0x', ('first',)),
        ('K6_Jeans_Walther_H2', ('first',)),
        ('K6_Filter_Walther', ('first',)),
    ]:
        recs = []
        for s in starts:
            opt_p = OUT / 'fits' / f'{model}_Q6_{s}' / 'optimizer.json'
            if not opt_p.exists():
                continue
            p = read(opt_p)['best']['physical']
            r = load_locked(f'{model}_{s}', model, p)
            if r is not None:
                recs.append((sum(r['profile'].values()), s, p, r))
        if not recs:
            continue
        recs.sort(key=lambda t: t[0])
        spread = abs(recs[0][0] - recs[1][0]) if len(recs) == 2 else None
        rows.append(pack(model, 6, recs[0][3], spread=spread))
        if model == 'K6_Jeans_Walther':
            win_p = recs[0][2]

    if win_p is not None:
        r_ld = load_locked('K6_Jeans_Walther_liveD', 'K6_Jeans_Walther', win_p)
        if r_ld:
            row_ld = pack('K6_Jeans_Walther_liveD', 6, r_ld)
            row_ld['liveD_rel_shift_z0'] = r_ld.get('liveD_rel_shift_z0')
            rows.append(row_ld)
        r_pt = load_locked('K6_Jeans_Walther_dQpert', 'K6_Jeans_Walther', win_p, pert=True)
        if r_pt:
            rows.append(pack('K6_Jeans_Walther_dQpert', 6, r_pt))

    summary = dict(generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), N_data=11875, lnN=round(lnN, 4), rows=rows)
    dump(OUT / 'K6_JEANS_Q6_CERTIFICATION_SUMMARY.json', summary)
    print('\n=== FINAL SIX-BLOCK LOCKED CERTIFICATION SUMMARY (k = 6 JEANS vs k = 7 BENCHMARKS) ===', flush=True)
    for r in rows:
        print(f"  {r['label']:26s} k={r['k']} Q6={r['Q6']:10.4f} dQ6={r['dQ6']:+8.4f} dBIC6={r['dBIC6']:+7.4f} H0={r['H0']:6.3f} S8={r['S8']:.4f} w0={r['w0']:7.4f} Xi1={r['Xi1']:.4f} z_pk={str(r.get('z_peak')):>5s}", flush=True)

def _run_sub(args, tag):
    env = dict(os.environ, LEVITY_WORKER=tag)
    log_p = OUT / f'{tag}.log'
    with log_p.open('a') as log:
        log.write(f'\n=== START {time.strftime("%Y-%m-%d %H:%M:%S")} : {args} ===\n')
        log.flush()
        proc = subprocess.run([sys.executable, str(OUT / 'run_k6_jeans_q6.py')] + args, stdout=log, stderr=subprocess.STDOUT, env=env)
    return tag, proc.returncode

def run_campaign():
    t0 = time.time()
    print('=== BATCH 1: 5 PARALLEL k=6 OPTIMIZATIONS (Primary x2 + T6500 + 0.5x + 2.0x) ===', flush=True)
    b1 = [
        (['fit', 'K6_Jeans_Walther', 'first'],       'fit_Walther_first'),
        (['fit', 'K6_Jeans_Walther', 'second'],      'fit_Walther_second'),
        (['fit', 'K6_Jeans_T6500', 'first'],         'fit_T6500_first'),
        (['fit', 'K6_Jeans_Walther_0p5x', 'first'],  'fit_0p5x_first'),
        (['fit', 'K6_Jeans_Walther_2p0x', 'first'],  'fit_2p0x_first'),
    ]
    with ThreadPoolExecutor(max_workers=5) as ex:
        res1 = list(ex.map(lambda it: _run_sub(it[0], it[1]), b1))
    print(f'=== BATCH 1 COMPLETE ({(time.time()-t0)/60:.1f}m): {res1} ===', flush=True)

    print('=== BATCH 2: Remaining 2 Opts (H2 + Filter) + Batch-1 Locked Endpoints ===', flush=True)
    b2 = [
        (['fit', 'K6_Jeans_Walther_H2', 'first'],                         'fit_H2_first'),
        (['fit', 'K6_Filter_Walther', 'first'],                           'fit_Filter_first'),
        (['endpoint', 'LCDM_ref', 'LCDM', 'seed'],                        'locked_LCDM_ref'),
        (['endpoint', 'K6_Jeans_Walther_first', 'K6_Jeans_Walther', 'first'],   'locked_Walther_first'),
        (['endpoint', 'K6_Jeans_Walther_second', 'K6_Jeans_Walther', 'second'], 'locked_Walther_second'),
    ]
    with ThreadPoolExecutor(max_workers=5) as ex:
        res2 = list(ex.map(lambda it: _run_sub(it[0], it[1]), b2))
    print(f'=== BATCH 2 COMPLETE ({(time.time()-t0)/60:.1f}m): {res2} ===', flush=True)

    print('=== BATCH 3: Remaining Locked Endpoints + liveD & dQpert Gates ===', flush=True)
    b3 = [
        (['endpoint', 'K6_Jeans_T6500_first', 'K6_Jeans_T6500', 'first'],               'locked_T6500_first'),
        (['endpoint', 'K6_Jeans_Walther_0p5x_first', 'K6_Jeans_Walther_0p5x', 'first'], 'locked_0p5x_first'),
        (['endpoint', 'K6_Jeans_Walther_2p0x_first', 'K6_Jeans_Walther_2p0x', 'first'], 'locked_2p0x_first'),
        (['endpoint', 'K6_Jeans_Walther_H2_first', 'K6_Jeans_Walther_H2', 'first'],     'locked_H2_first'),
        (['endpoint', 'K6_Filter_Walther_first', 'K6_Filter_Walther', 'first'],         'locked_Filter_first'),
    ]
    with ThreadPoolExecutor(max_workers=5) as ex:
        res3 = list(ex.map(lambda it: _run_sub(it[0], it[1]), b3))
    print(f'=== BATCH 3 COMPLETE ({(time.time()-t0)/60:.1f}m): {res3} ===', flush=True)

    print('=== BATCH 4: Post-Checks (liveD & dQpert) ===', flush=True)
    b4 = [
        (['postcheck', 'liveD'],  'locked_Walther_liveD'),
        (['postcheck', 'dQpert'], 'locked_Walther_dQpert'),
    ]
    with ThreadPoolExecutor(max_workers=2) as ex:
        res4 = list(ex.map(lambda it: _run_sub(it[0], it[1]), b4))
    print(f'=== BATCH 4 COMPLETE ({(time.time()-t0)/60:.1f}m): {res4} ===', flush=True)
    summarize_all()

if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'campaign'
    if cmd == 'fit':
        worker_fit(sys.argv[2], sys.argv[3], warm_from_log=('--warm' in sys.argv))
    elif cmd == 'endpoint':
        worker_endpoint(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == 'postcheck':
        worker_postcheck(sys.argv[2])
    elif cmd == 'summary':
        summarize_all()
    elif cmd == 'campaign':
        run_campaign()
    else:
        raise SystemExit(f'Unknown command: {cmd}')
