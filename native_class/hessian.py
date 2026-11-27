"""Profile-curvature stencil with four sign combinations per coordinate pair."""
from itertools import combinations,product
from fitting import *
TARGETS=('LCDM',PRIMARY)
def stencil(model):
    n=len(names(model))
    yield (0,)*n
    for i,j in combinations(range(n),2):
        for s,t in product((-1,1),repeat=2):
            v=[0]*n;v[i]=s;v[j]=t
            yield tuple(v)
def index_name(index):return '_'.join(map(str,index))
def point(model,index):
    from likelihood import evaluate
    center=read(OUT/'scores'/f'{model}_Q6.json')
    p=center['physical'];step=steps(model)
    delta=np.array(index)*step
    physical=decode(model,encode(model,p)+delta)
    r=evaluate(model,physical,'coarse',center=center['profiled_cmb']['nuisance'])
    folder=OUT/'hessian'/model;folder.mkdir(parents=True,exist_ok=True)
    dump(folder/(index_name(index)+'.json'),dict(physical=physical,Q=sum(r['profile'].values()),S8=r['S8'],rd=r['rd'],point=r['key']))
def coefficients(samples,field):
    zero=next(k for k in samples if not any(k));n=len(zero)
    center=samples[zero][field];sums=np.zeros((n,n));H=np.zeros((n,n));gradient=np.zeros(n)
    for i,j in combinations(range(n),2):
        for s,t in product((-1,1),repeat=2):
            k=list(zero);k[i]=s;k[j]=t
            diff=samples[tuple(k)][field]-center
            sums[i,j]+=diff/4;H[i,j]+=s*t*diff/8
            gradient[i]+=s*diff/(4*(n-1));gradient[j]+=t*diff/(4*(n-1))
        H[j,i]=H[i,j];sums[j,i]=sums[i,j]
    diagonal=(sums.sum(axis=1)-sums.sum()/(2*(n-1)))/(n-2)
    np.fill_diagonal(H,diagonal)
    misfit=max(abs(sums[i,j]-diagonal[i]-diagonal[j]) for i,j in combinations(range(n),2))
    return H,gradient,misfit
def assemble(model):
    folder=OUT/'hessian'/model
    samples={k:read(folder/(index_name(k)+'.json')) for k in stencil(model)}
    keys=names(model);step=steps(model);center=samples[(0,)*len(keys)]
    H,g,misfit=coefficients(samples,'Q');eig=np.linalg.eigvalsh(H)
    grad={k:(coefficients(samples,k)[1]/step).tolist() for k in ('Q','S8','rd')}
    r=dict(coordinates=keys,log_coordinates=[k for k in keys if k=='sat'],center=center['physical'],Q=center['Q'],evaluations=len(samples),step=step.tolist(),grid='angular profile',scaled_fisher=H.tolist(),center_stationarity_normalized=g.tolist(),pair_sum_max_residual_Q=misfit,scaled_eigenvalues=eig.tolist(),gradients=grad,positive_definite=bool(eig[0]>0))
    S2,S1,sres=coefficients(samples,'S8')
    r['S8_surrogate']=dict(scaled_first=S1.tolist(),scaled_second_over_two=S2.tolist(),pair_residual=sres)
    if r['positive_definite']:
        cov=np.linalg.inv(H)*np.outer(step,step);r['covariance']=cov.tolist()
        sig=np.sqrt(np.diag(cov));r['correlation']=(cov/np.outer(sig,sig)).tolist()
        seen={v['point'] for v in samples.values()};errors=[];x0=encode(model,center['physical'])
        for fit_dir in (OUT/'fits').glob(f'{model}_Q6_*'):
            log=fit_dir/'evaluations.jsonl'
            if not log.is_file():continue
            for line in log.read_text().splitlines():
                key=json.loads(line)['point']
                if key in seen:continue
                seen.add(key);v=read(OUT/'points'/(key+'.json'));dx=(encode(model,v['physical'])-x0)/step
                if dx@H@dx>16:continue
                delta=v['S8']-center['S8']
                errors.append(float(S1@dx+dx@S2@dx-delta))
        r['S8_surrogate']['coarse_holdout_within_4sigma']=dict(points=len(errors),max_abs_error=max(map(abs,errors),default=None),rms=float(np.sqrt(np.mean(np.square(errors)))) if errors else None)
    dump(folder/'curvature.json',r)
    if not r['positive_definite']:raise ArithmeticError(f'{model}: measured non-positive Hessian {eig}')
def verify():
    rng=np.random.default_rng(321)
    for model,count in ((PRIMARY,85),('LCDM',61)):
        n=len(names(model));X=rng.normal(size=(n,n));H=X.T@X;g=rng.normal(size=n)
        samples={i:{'Q':np.asarray(i)@H@i+g@i+13.7} for i in stencil(model)}
        A,b,m=coefficients(samples,'Q');assert len(samples)==count and max(abs(A-H).max(),abs(b-g).max(),m)<1e-13
if __name__=='__main__':verify()
