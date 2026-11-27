"""Shared native 6-block likelihood for strictly k = 6 Fully Causal Covariant Cattaneo Filtering-Mass models."""
import tempfile, shutil
from local import *
from score_cmb import profile as profile_cmb
import causal_models as models
from isw_split import selected_config
from control_score import q, score
from geometry import score as distances, obs, mu

os.environ['OMP_NUM_THREADS'] = str(worker_threads)
GRID = read(OUT / 'seeds/grid.json')
REFS = read(OUT / 'seeds/references.json')
COUNTS = {k: v for k, v in REFS['LCDM']['counts'].items() if k not in ('SDSS_LRG', 'eBOSS_QSO')}
assert sum(COUNTS.values()) == 11875
CACHE = OUT / 'points'
CACHE.mkdir(exist_ok=True)

CAUSAL_EXE = OUT / 'pert_engine/qb_class_k6causal'

COARSE_PRECISION = dict(
    background_Nloga=8000, tol_background_integration=1e-8, tol_thermo_integration=1e-6,
    k_step_super=.02, k_step_sub=.05, perturbations_integration_stepsize=.25,
    perturbations_sampling_stepsize=.05, tol_perturbations_integration=1e-5,
    l_logstep=1.05, l_linstep=30, q_linstep=.45, k_per_decade_for_pk=30,
)
COARSE_GRIDS = {
    'standard': COARSE_PRECISION,
    'tight': dict(COARSE_PRECISION, q_linstep=.35, k_step_super=.01, tol_perturbations_integration=5e-6),
}
COARSE_GRIDS['angular'] = dict(COARSE_GRIDS['tight'], l_linstep=12)

def coarse_settings():
    gate = read(OUT / 'seeds/angular.json')
    if not gate['passed']:
        raise RuntimeError('Fast-track precision gate is closed')
    return COARSE_GRIDS[gate['variant']]

def config_for(model, pars, folder, level, live_D_spline=None, causal_pert=True, disable_dH_term=False):
    cfg = dict(
        GRID['cfg'],
        T_ncdm=(4 / 11) ** (1 / 3) * (3.044 / 3) ** .25,
        YHe='BBN',
        omega_b=pars['wb'],
        omega_cdm=pars['wc'],
        A_s=float(1e-10 * np.exp(pars['logA'])),
        n_s=pars['ns'],
        tau_reio=pars['tau'],
    )
    if level == 'coarse':
        cfg.update(coarse_settings())
    elif level != 'locked':
        raise ValueError(level)

    if model in models.MODEL_SPEC:
        from causal_history import build_native
        hist = folder / 'history'
        meta = build_native(
            hist, model, pars,
            live_D_spline=live_D_spline,
            causal_pert=causal_pert,
            disable_dH_term=disable_dH_term,
            locked_precision=(level == 'locked'),
        )
        cfg.update(h=meta['h'], Omega_Lambda=0)
        return cfg, CAUSAL_EXE, dict(RT_BIND_BIAS='-1.0', RT_BIND_TABLE=str(hist / 'table.bin'))

    if model == 'LCDM':
        cfg['h'] = pars['H0'] / 100.0
        return cfg, OUT / 'engine/gr_class', {}
    raise ValueError(f'Unknown model: {model}')

def blocks(folder, cfg, level, final, center):
    full = folder / 'full'
    dump(folder / 'inputs.json', dict(full=str(full), model='tier2', d=0, ratio=1))
    engine = score(folder, cfg, 'locked' if final else 'profile')
    g = read(full / 'score.json')['growth']
    d = distances(full)
    counts = dict(
        CamSpec_PR4=len(engine.primary.data_vector),
        lowTT=engine.low.lmax - engine.low.lmin + 1,
        lowEE=q.EE._lmax - q.EE._lmin + 1,
        ThreeXTwoACTPlanck=len(engine.obs),
        DESI=len(obs),
        SN=len(mu),
    )
    assert counts == COUNTS
    result = dict(S8=g['S8'], sigma8=g.get('sigma8'), rd=d['rd_Mpc'], H0=d['H0'], N=sum(counts.values()), counts=counts)
    for method in (('profile', 'marginal') if final else ('profile',)):
        row = read(folder / (method + '.json'))
        values = {k: v for k, v in dict(row['blocks'], DESI=d['BAO'], SN=d['SN']).items() if k in COUNTS}
        assert values.keys() == COUNTS.keys() and np.all(np.isfinite(list(values.values())))
        result[method] = values
    cmb = profile_cmb(engine, *(q.dl(full, key) for key in ('TT', 'TE', 'EE')), center_nuisance=center)
    fixed = {m: result[m].copy() for m in ('profile', 'marginal') if m in result}
    result['fixed_cmb'] = dict(blocks=fixed, nuisance=engine.fixed, prior_Q=0., data_Q=sum(fixed['profile'][k] for k in cmb['blocks']))
    result['profiled_cmb'] = cmb
    for method, row in fixed.items():
        result[method] = dict(row, **cmb['blocks'])
        result[method]['CamSpec_PR4'] += cmb['prior_Q']
    result['survey_profile'] = read(full / 'score.json')['nuisance']
    result['drag_z'] = d['drag_z']
    result['DESI_predictions'] = d['pred_DESI']
    if final:
        marginal = read(folder / 'marginal.json')
        result['nuisance_replicas'] = marginal['replicas']
        result['marginal_Q_standard_error'] = marginal['nuisance_Q_standard_error']
    return result, engine

def evaluate(model, pars, level, final=False, center=None, live_D_spline=None, causal_pert=True, disable_dH_term=False):
    exe_ref = CAUSAL_EXE if model in models.MODEL_SPEC else (OUT / 'engine/gr_class')
    identity = dict(
        objective_version='p2_k6_causal_v1',
        center_nuisance=center,
        final=final,
        cmb_code_sha=sha(OUT / 'score_cmb.py'),
        model=model,
        physical=pars,
        level=level,
        grid_sha=GRID['grid_sha'],
        history_sha=sha(OUT / 'causal_history.py'),
        models_sha=sha(OUT / 'causal_models.py'),
        live_D=live_D_spline is not None,
        causal_pert=bool(causal_pert),
        disable_dH_term=bool(disable_dH_term),
        implementation=sha(exe_ref),
    )
    if level == 'coarse':
        identity.update(coarse_precision=coarse_settings(), score_version='profile_only_v1')

    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    save = CACHE / (key + '.json')
    if save.is_file():
        cached = read(save)
        if not final or ('native_directory' in cached and Path(cached['native_directory']).is_dir() and 'marginal' in cached):
            return cached

    folder = Path(tempfile.mkdtemp(prefix=model + '_', dir=OUT))
    cfg, exe, env = config_for(
        model, pars, folder, level,
        live_D_spline=live_D_spline,
        causal_pert=causal_pert,
        disable_dH_term=disable_dH_term,
    )
    full = folder / 'full'
    c, _ = selected_config(cfg, 'full')
    execute(full, c, exe, env)
    dump(full / 'native.json', dict(model=model, dlnF=0, amplitude_ratio=1, A_s=c['A_s'], binary_sha256=sha(exe)))
    result, _ = blocks(folder, cfg, level, final, center)
    result.update(
        identity,
        cosmology={k: cfg[k] for k in ('h', 'omega_b', 'omega_cdm', 'A_s', 'n_s', 'tau_reio')},
        config={k: v for k, v in c.items() if k != 'root'},
        binary_sha=sha(exe),
        key=key,
    )
    if env:
        result['history'] = read(folder / 'history/history.json')
        from scipy.interpolate import CubicSpline
        with np.load(folder / 'history/background.npz') as bg:
            N_bg, W_bg, h_bg = bg['N'], bg['W'], bg['hc']
        sp = CubicSpline(N_bg, pars['m2'] * W_bg / (3.0 * h_bg))
        result['Xi'] = {f'z={zv}': float(np.exp(sp.integrate(-np.log1p(zv), 0.0))) for zv in (0.5, 1.0, 2.0)}
    if final:
        assert level == 'locked'
        result['native_directory'] = str(folder)
    dump(save, result)
    if not final:
        shutil.rmtree(folder)
    return result
