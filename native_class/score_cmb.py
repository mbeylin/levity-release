"""Profile the installed CamSpec power-law foreground and calibration model."""
from local import *
from functools import lru_cache
from scipy.linalg.blas import dsymm
from scipy.optimize import minimize
from scipy.special import roots_chebyt
from numpy.polynomial.chebyshev import chebvander,chebval,chebder
from cobaya.likelihoods.planck_2018_lowl.EE import EE

@lru_cache(maxsize=1)
def setup(primary):
    spec=primary.get_defaults()['params']
    names=['A_planck','calTE','calEE','amp_143','amp_217','amp_143x217','n_143','n_217','n_143x217']
    assert set(names)=={k for k,v in spec.items() if isinstance(v,dict) and 'prior' in v}
    center=np.array([spec[k]['ref']['loc'] for k in names],float)
    scales=np.array([spec[k]['ref']['scale'] for k in names],float)
    bounds=np.array([[(spec[k]['prior'].get(side,default)-c)/s for side,default in [('min',-np.inf),('max',np.inf)]] for k,c,s in zip(names,center,scales)])
    count=26;nodes=roots_chebyt(count)[0];design=chebvander(nodes,count-1)
    size=len(primary.data_vector)
    basis=np.zeros((size,1+3*count),order='F');basis[:,0]=primary.data_vector
    offset=0
    for i,n in enumerate(primary.used_sizes):
        if not n:continue
        if i in (1,2,3):
            ell=np.asarray(primary.ell_ranges[i])/1500.
            values=ell[None,:]**(2.5*(1+nodes[:,None]))
            basis[offset:offset+n,1+(i-1)*count:1+i*count]=np.linalg.solve(design,values).T
        offset+=n
    inv=primary.covinv if np.isfortran(primary.covinv) else primary.covinv.T
    weighted=dsymm(1.,inv,basis,lower=0)
    return names,center,scales,bounds,inv,weighted,basis.T@weighted,count,EE({},packages_path=str(ROOT/'external_cobaya_packages'))

def profile(engine,dt,dx,de,center_nuisance=None):
    primary=engine.primary
    names,center,scales,bounds,inv,weighted,static,count,ee=setup(primary)
    size=len(primary.data_vector);sky=np.zeros((size,3),order='F');offset=0
    for i,n in enumerate(primary.used_sizes):
        if not n:continue
        j=max(0,i-3);sky[offset:offset+n,j]=(dt,dx,de)[j][primary.ell_ranges[i]];offset+=n
    cross=weighted.T@sky
    gram=np.block([[static,cross],[cross.T,sky.T@dsymm(1.,inv,sky,lower=0)]])
    constants={k:v for k,v in primary.get_defaults()['params'].items() if k not in names}
    def coeff(x):
        # The same coefficients work with complex-step derivatives.
        a,te,ec,*_=x; tilts=chebvander(x[6:]/2.5-1,count-1)
        return np.r_[1.,(-x[3:6,None]*tilts/a**2).ravel(),-1./(a*a*np.array([1,te,ec]))]
    @lru_cache(maxsize=16384)
    def low(ca):
        return -2*engine.low.log_likelihood(dt,ca)
    polishing=False
    provenance=[]
    origin=coeff(center)
    origin_grad=gram@origin
    origin_Q=origin@origin_grad
    def smooth(u):
        x=center+u*scales;a,te,ec=x[:3]
        c=coeff(x)
        if polishing:
            # Recenter the same quadratic to avoid cancellation in small line-search steps.
            delta=c-origin
            v=gram@delta+origin_grad
            data_Q=origin_Q+delta@(origin_grad+v)
        else:
            v=gram@c
            data_Q=c@v
        prior=np.sum(((x[:3]-1)/[.0025,.01,.01])**2)
        fg_v=v[1:-3].reshape(3,count).T
        tilt=x[6:]/2.5-1
        fg_value=chebval(tilt,fg_v,tensor=False)
        fg_deriv=chebval(tilt,chebder(fg_v),tensor=False)/2.5
        grad=np.r_[-2*(c[1:]@v[1:])/a,-c[-2]*v[-2]/te,-c[-1]*v[-1]/ec,
                   -fg_value/a**2,-x[3:6]*fg_deriv/a**2]*2*scales
        grad[:3]+=2*(x[:3]-1)*scales[:3]/np.array([.0025,.01,.01])**2
        grad[0]+=(low(a+2e-7)-low(a-2e-7))*scales[0]/4e-7
        return float(data_Q+low(a)+prior),grad
    def fit(start,interval=None):
        b=bounds.copy()
        if interval is not None:b[0]=(np.asarray(interval)-center[0])/scales[0]
        x0=np.clip(start,b[:,0],b[:,1])
        options=dict(ftol=1e-14,gtol=2e-6,maxiter=500,maxls=50,maxcor=20)
        if polishing:options.update(gtol=1e-9,maxls=100)
        opt=minimize(smooth,x0,jac=True,bounds=b,method='L-BFGS-B',options=options)
        abnormal='ABNORMAL' in str(opt.message).upper()
        if abnormal and not polishing:raise ArithmeticError(str(opt.message))
        if polishing:
            record=dict(interval=interval,start=x0.tolist(),method='L-BFGS-B',
                        message=str(opt.message),Q=float(opt.fun),nfev=opt.nfev)
            provenance.append(record)
            if abnormal:
                # Exclude the fixed calibration coordinate on a SimAll plateau.
                free=b[:,1]>b[:,0]
                x=opt.x.copy()
                def reduced(v):
                    x[free]=v
                    return smooth(x)[0]
                powell=minimize(reduced,x[free],method='Powell',bounds=b[free],
                                options=dict(xtol=1e-10,ftol=1e-14,maxiter=1200))
                x[free]=powell.x
                record['powell']=dict(message=str(powell.message),Q=float(powell.fun),nfev=powell.nfev)
                if powell.success:
                    opt=powell
                    opt.x=x
        return opt
    def one(start,bin_starts):
        opt=fit(start)
        if not opt.success:raise ArithmeticError(str(opt.message))
        x=center+scales*opt.x;a=x[0]
        # Enumerate the exact SimAll plateaux close to the smooth optimum.
        # The search window is expanded if its best point approaches either edge.
        width=.012
        for repeat in range(4):
            lo,hi=a-width,a+width;edges=[lo,hi]
            for power in de[ee._lmin:ee._lmax+1]/ee._stepEE:
                indices=np.arange(max(1,int(power/hi**2)),min(ee._nstepsEE,int(power/lo**2)+2))
                edges.extend(np.sqrt(power/indices))
            edges=np.unique(np.clip(edges,lo,hi))
            lower=edges[:-1]+1e-12;upper=edges[1:]-1e-12
            keep=upper>=lower;lower=lower[keep];upper=upper[keep]
            sample=np.clip(a,lower,upper)
            values=de[None,ee._lmin:ee._lmax+1]/(sample[:,None]**2*ee._stepEE)
            valid=np.all((values>=0)&(values<ee._nstepsEE),axis=1)
            lowq=np.full(len(sample),np.inf)
            lowq[valid]=-2*ee.probEE[values[valid].astype(int),np.arange(values.shape[1])].sum(axis=1)
            # Measure the reprofiled local curvature for ranking candidate bins.
            delta=.0003
            flank=[fit(opt.x,(t,t)).fun for t in (a-delta,a+delta)]
            curvature=max(1.,(sum(flank)-2*opt.fun)/(2*delta**2))
            order=np.argsort(lowq+curvature*(sample-a)**2)
            best=None
            for idx in order[:12]:
                # Calibration at the smooth minimum, or the closest side of
                # each SimAll cell. Conditional fits use eight free coordinates.
                ca=sample[idx]
                f=fit(opt.x if polishing else bin_starts,(ca,ca))
                if not f.success:continue
                pars=center+scales*f.x
                actual=f.fun-2*ee.log_likelihood(de,pars[0])
                if best is None or actual<best[0]:best=(actual,pars)
            if best is None:raise ArithmeticError('No converged calibration interval')
            if abs(best[1][0]-a)<.85*width:return best
            width*=2
        raise ArithmeticError('Calibration scan did not bracket an interior optimum')
    official=np.zeros(len(names))
    displaced=np.random.default_rng(14041).normal(0,.35,len(names))
    warm=official if center_nuisance is None else (np.array([center_nuisance[k] for k in names])-center)/scales
    starts=(warm,displaced)
    reason=None
    try:
        fits=[one(start,start) for start in starts]
        initial_spread=abs(fits[0][0]-fits[1][0])
        if initial_spread>=1e-4:reason=f'restart spread {initial_spread}'
    except ArithmeticError as exc:
        if 'ABNORMAL' not in str(exc).upper():raise
        reason=str(exc)
    if reason is not None:
        polishing=True
        fits=[]
        for label,start in zip(('official','displaced'),starts):
            provenance.append(dict(independent_start=label))
            fits.append(one(start,start))
    spread=abs(fits[0][0]-fits[1][0])
    if spread>=1e-4:raise ArithmeticError(f'CMB nuisance restart spread {spread}')
    def replay(result):
        objective,x=result
        pars=dict(constants,**dict(zip(names,x)))
        terms=dict(CamSpec_PR4=float(primary.chi_squared(dt,dx,de,pars)),
                   lowTT=float(-2*engine.low.log_likelihood(dt,x[0])),lowEE=float(-2*ee.log_likelihood(de,x[0])))
        prior=float(np.sum(((x[:3]-1)/[.0025,.01,.01])**2))
        error=abs(sum(terms.values())+prior-objective)
        if not error<2e-6:raise ArithmeticError(f'Direct official CamSpec replay difference {error}')
        return terms,prior,error,pars
    terms,prior,error,pars=replay(min(fits,key=lambda r:r[0]))
    fallback={}
    if polishing:
        direct=[replay(r) for r in fits]
        direct_spread=abs(sum(direct[0][0].values())+direct[0][1]-sum(direct[1][0].values())-direct[1][1])
        if not direct_spread<1e-4:raise ArithmeticError(f'Direct restart spread {direct_spread}')
        fallback=dict(polish=dict(trigger=reason,ftol=1e-14,gtol=1e-9,attempts=provenance,
                      objectives=[r[0] for r in fits],nuisances=[r[3] for r in direct],
                      direct_errors=[r[2] for r in direct],direct_spread=direct_spread))
    return dict(blocks=terms,prior_Q=prior,data_Q=sum(terms.values()),nuisance=pars,
                restart_spread=spread,direct_error=error,defaults=primary.get_defaults()['params'],**fallback)
