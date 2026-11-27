"""All searches and Hessian evaluations use the same dimensionless coordinate metric."""
from local import *
from models import *
from scipy.optimize import minimize, LinearConstraint

AXES={'wb':(.00018,.014,.035),'wc':(.0015,.06,.22),'logA':(.018,2.4,3.7),
      'ns':(.006,.85,1.12),'tau':(.009,.01,.18),'H0':(.8,45,95),
      'm2':(.45,.01,50.),'sat':(.04,1e-8,.16),'w':(.055,-2.5,-.2),'wa':(.18,-3.5,2.5)}
AXES['mnu']=(.04,0.,3.)
def seed(model):
    return read(OUT/'seeds'/(model+'.json'))['physical']
def names(model):return list(seed(model))
def encode(model,p):return np.array([np.log(p[k]) if k=='sat' else p[k] for k in names(model)])
def decode(model,x):return dict(zip(names(model),[float(np.exp(v) if k=='sat' else v) for k,v in zip(names(model),x)]))
def steps(model):return np.array([.004 if model=='Minimal_RT' and k=='m2' else .25 if model==MONO and k=='sat' else AXES[k][0] for k in names(model)])
def fit(model,start,subset='Q6',warm=None):
    assert subset in ('Q6','noSN')
    from likelihood import evaluate
    dst=OUT/'fits'/f'{model}_{subset}_{start}';dst.mkdir(exist_ok=True)
    ref=seed(model);ns=names(model);scale=steps(model)
    x0=encode(model,ref if warm is None else warm)
    if start=='second' and warm is None:
        if model=='CPL':x0=encode(model,read(ROOT/'btg_levity_v4_hardening/fits/CPL_second/optimizer.json')['best']['physical'])
        if model=='CPL' and np.array_equal(x0,encode(model,ref)):x0=encode(model,read(ROOT/'btg_levity_v4_hardening/fits/CPL_first/optimizer.json')['best']['physical'])
        else:x0+=np.array([{'wb':1.5,'wc':-1.5,'m2':1.7,'sat':-1.8,'H0':1.4}.get(k,.5) for k in ns])*scale
    lower,upper=np.array([np.log(AXES[k][1:]) if k=='sat' else AXES[k][1:] for k in ns]).T
    history=[];best=None
    for attempt in range(4):
        def objective(u):
            nonlocal best
            p=decode(model,x0+u*scale)
            if p.get('w',-1)+p.get('wa',0)>=0:return 1e12
            try:
                r=evaluate(model,p,'coarse')
            except ArithmeticError as exc:
                with (dst/'rejected.jsonl').open('a') as log:print(json.dumps(dict(p=p,error=str(exc))),file=log)
                return 1e12
            val=sum(v for k,v in r['profile'].items() if subset=='Q6' or k!='SN')
            if best is None or val<best['Q']:best=dict(Q=val,physical=p,point_key=r['key'])
            with (dst/'evaluations.jsonl').open('a') as log:print(json.dumps(dict(value=val,attempt=attempt,point=r['key'])),file=log)
            return val
        constraints=[]
        if model=='CPL':constraints=[LinearConstraint([s if k in ('w','wa') else 0 for k,s in zip(ns,scale)],-np.inf,-1e-7-x0[ns.index('w')]-x0[ns.index('wa')])]
        sol=minimize(objective,np.zeros(len(ns)),method='COBYQA',bounds=np.c_[(lower-x0)/scale,(upper-x0)/scale],
                     constraints=constraints,options=dict(maxfev=300,maxiter=3000,initial_tr_radius=.4 if warm is None else .25,final_tr_radius=.01 if warm is None else .003))
        history.append(dict(status=int(sol.status),message=str(sol.message),calls=sol.nfev))
        result=dict(model=model,start=start,attempts=history,converged=bool(sol.status==0 and sol.success and best and sol.fun<1e12),best=best)
        dump(dst/'optimizer.json',result)
        if result['converged']:return result
        if sol.status!=5 or best is None:break
        x0=encode(model,best['physical'])
    raise ArithmeticError(f'Strict convergence failed: {model}, {start}, {history}')
