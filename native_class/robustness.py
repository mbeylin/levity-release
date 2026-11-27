from local import *
from models import PRIMARY
from geometry import C,obs
def no_sn():
    rows={m:read(OUT/'scores'/f'{m}_noSN.json') for m in ('LCDM',PRIMARY)}
    full={m:read(OUT/'scores'/f'{m}_Q6.json') for m in rows}
    zs=obs[:,0].astype(float);sets={}
    for z in np.unique(zs):
        keep=zs!=z;cov=C[np.ix_(keep,keep)]
        v={}
        for m,r in full.items():
            d=(np.asarray(r['DESI_predictions'])-obs[:,1].astype(float))[keep]
            v[m]=d@np.linalg.solve(cov,d)
        sets[str(z)]=dict(removed_indices=np.flatnonzero(~keep).tolist(),**v,delta=v[PRIMARY]-v['LCDM'])
    dump(OUT/'gates/noSN_and_DESI.json',dict(no_SN_refit={m:r['selected_Q'] for m,r in rows.items()},delta_Q5=rows[PRIMARY]['selected_Q']-rows['LCDM']['selected_Q'],within_DESI_at_Q6_coordinates=sets))
def fitted_modes():
    from gate_modes import run
    r=read(OUT/'scores'/f'{PRIMARY}_Q6.json')
    import gate_modes
    exe=OUT/'engine/qb_modes_stable192_legendre'
    execute_modes=gate_modes.execute
    gate_modes.execute=lambda folder,c,original,env:execute_modes(folder,c,exe,env)
    check=run('fitted',Path(r['native_directory'])/'history',1.5,tol=1e-11,bins=192)
    check.update(exe_sha=sha(exe),production_equations='inherited CLASS',quadrature='192-node Gauss-Legendre [0,60]')
    dump(OUT/'modes/fitted/check.json',check)
    from likelihood import evaluate
    trial=evaluate(PRIMARY+'_pedestal',r['physical'],'locked',final=False)
    delta={k:v-r['profile'][k] for k,v in trial['profile'].items()}
    dump(OUT/'gates/fitted_pedestal.json',dict(primary=r['key'],trial=trial['key'],delta_Q6=sum(delta.values()),blocks=delta,H0=trial['H0'],delta_H0=trial['H0']-r['H0'],initial_U_over_Usat=.00072))
    return check
def bias(b):
    from likelihood import evaluate
    p=read(OUT/'scores'/f'{PRIMARY}_Q6.json')['physical']
    r=evaluate(f'{PRIMARY}_bias{b}',p,'locked',final=False)
    dump(OUT/'gates'/f'bias{b}.json',r)
def tabulate_eos():
    r=read(OUT/'scores'/f'{PRIMARY}_Q6.json')
    with np.load(Path(r['native_directory'])/'history/background.npz') as b:
        rho=b['rho'];p=b['p'];active=rho>0
        np.savez(OUT/'gates/fitted_eos.npz',N=b['N'],rho=rho,pressure=p,valid_w=active,w=np.divide(p,rho,out=np.full_like(rho,np.nan),where=active))
    dump(OUT/'gates/fitted_eos.json',dict(physical=r['physical'],sha=sha(OUT/'gates/fitted_eos.npz'),units='rho and pressure in 3 H100^2/(8 pi G); N=ln(a)',inactive='rho=p=0; w undefined'))
