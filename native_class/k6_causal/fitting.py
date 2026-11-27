"""Strictly k = 6 COBYQA optimizer for Fully Causal Covariant Cattaneo Filtering-Mass models."""
from local import *
from causal_models import *
from scipy.optimize import minimize

AXES = {
    'wb':   (.00018, .014, .035),
    'wc':   (.0015,  .06,  .22),
    'logA': (.018,   2.4,  3.7),
    'ns':   (.006,   .85,  1.12),
    'tau':  (.009,   .01,  .18),
    'H0':   (.8,     45.0, 95.0),
    'm2':   (.45,    .5,   45.0),
}

def seed(model):
    return read(OUT / 'seeds' / f'{model}.json')['physical']

def names(model):
    return list(seed(model))

def encode(model, p):
    return np.array([p[k] for k in names(model)], dtype=np.float64)

def decode(model, x):
    return dict(zip(names(model), [float(v) for v in x]))

def steps(model):
    return np.array([AXES[k][0] for k in names(model)], dtype=np.float64)

def fit(model, start, subset='Q6', warm=None, maxfev=200):
    from likelihood import evaluate
    dst = OUT / 'fits' / f'{model}_{subset}_{start}'
    dst.mkdir(exist_ok=True, parents=True)
    ref = seed(model)
    ns = names(model)
    assert len(ns) == 6, f'Expected strictly k=6 parameters, got {len(ns)}: {ns}'
    scale = steps(model)
    x0 = encode(model, ref if warm is None else warm)
    if start == 'second' and warm is None:
        x0 = x0 + np.array([{'wb': 1.4, 'wc': -1.4, 'm2': 1.6, 'H0': 1.4}.get(k, 0.5) for k in ns]) * scale
    lower, upper = np.array([AXES[k][1:] for k in ns]).T
    history = []
    best = None
    for attempt in range(4):
        def objective(u):
            nonlocal best
            p = decode(model, x0 + u * scale)
            try:
                r = evaluate(model, p, 'coarse', causal_pert=True)
            except ArithmeticError as exc:
                with (dst / 'rejected.jsonl').open('a') as log:
                    print(json.dumps(dict(p=p, error=str(exc))), file=log)
                return 1e12
            val = sum(r['profile'].values())
            if best is None or val < best['Q']:
                best = dict(Q=val, physical=p, point_key=r['key'])
            with (dst / 'evaluations.jsonl').open('a') as log:
                print(json.dumps(dict(value=val, attempt=attempt, point=r['key'])), file=log)
            return val

        sol = minimize(
            objective, np.zeros(len(ns)), method='COBYQA',
            bounds=np.c_[(lower - x0) / scale, (upper - x0) / scale],
            options=dict(maxfev=maxfev, maxiter=3000, initial_tr_radius=.35 if warm is None else .12, final_tr_radius=.005),
        )
        history.append(dict(status=int(sol.status), message=str(sol.message), calls=sol.nfev))
        result = dict(model=model, start=start, attempts=history, converged=bool(sol.status == 0 and sol.success and best and sol.fun < 1e12), best=best)
        dump(dst / 'optimizer.json', result)
        if result['converged']:
            return result
        if sol.status != 5 or best is None:
            break
        x0 = encode(model, best['physical'])
    raise ArithmeticError(f'Strict convergence failed: {model}, {start}, {history}')
