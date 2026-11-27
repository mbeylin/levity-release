"""Push the local Gaussian covariance through native thermodynamics and RT."""
from fitting import *
from future_model import future,thermal
from history import H100
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq,least_squares
import shutil,tempfile

REDSHIFTS=(.1,.3,.5,.7,1.,1.5,2.,3.)
def cross(n,y,last=False):
    roots=np.flatnonzero(y[1:]*y[:-1]<0)
    if not len(roots):return None
    i=roots[-1] if last else roots[0]
    f=CubicSpline(n,y)
    return float(brentq(f,n[i],n[i+1]))
def outputs(model,p,bg=None):
    wm=p['wc']+p['wb'];rho,pressure=thermal()(1.)
    if model=='LCDM':
        h=p['H0']/100;w0=p.get('w',-1);wa=p.get('wa',0.)
        # Use the archived thermal density/pressure at each redshift.
        with np.load(OUT/'seeds/thermal.npz') as f:
            n=f['N'];a=np.exp(n);rhoDE=(h*h-wm-rho/3)*a**(-3*(1+w0+wa))*np.exp(-3*wa*(1-a))
            # sign of rho_total+3p_total selects the transition
            accel=wm/a**3+(f['rho']+3*f['pressure'])/3+rhoDE*(1+3*(w0+wa*(1-a)))
            zroot=cross(n,accel,True)
        rec=dict(H0=p['H0'],Omega_m=(wm+(rho-3*pressure)/3)/h**2,
                 w_DE_0=w0,w_DE_0_5=w0+wa/3,w_DE_1=w0+wa/2,
                 z_half=None,z_accel=np.expm1(-zroot) if zroot is not None else None,
                 a_crit=None,delta_M_0=0.,Xi_0=1.,n=None)
        return rec|{f'GW_EM_z{z:g}':1. for z in REDSHIFTS}
    n=bg['N'];h=bg['H'][-1]
    sel=bg['rho']!=0;w=CubicSpline(n[sel],bg['p'][sel]/bg['rho'][sel])
    damping=p['m2']*bg['W']/(3*bg['hc']);s=CubicSpline(n,damping)
    gw=lambda z:np.exp(s.integrate(-np.log1p(z),0))
    # Xi_0 uses the actual dormant high-z limit. Fit n on evenly spaced z
    # over the same observational range, holding that asymptote fixed.
    xi=np.exp(s.integrate(n[0],0));zs=np.linspace(.05,3,60);ratios=[gw(z) for z in zs]
    shape=least_squares(lambda x:xi+(1-xi)*(1+zs)**(-x[0])-ratios,[2.],bounds=(0,np.inf))
    half=cross(n,bg['U']-p['sat']) if 'sat' in p else None;acc=cross(n,bg['hcp']/bg['hc']**2,True)
    _,_,crit=future(bg,p,model,end=10,stop_at_crossing=True)
    return dict(H0=100*h,Omega_m=(wm+(rho-3*pressure)/3)/h**2,
                w_DE_0=float(w(0)),w_DE_0_5=float(w(-np.log(1.5))),w_DE_1=float(w(-np.log(2))),
                z_half=np.expm1(-half) if half is not None else None,
                z_accel=np.expm1(-acc) if acc is not None else None,
                a_crit=crit['a_crit'],delta_M_0=damping[-1],Xi_0=xi,n=shape.x[0],
                **{f'GW_EM_z{z:g}':gw(z) for z in REDSHIFTS})

def native_drag(tmp,cfg,exe,env,dest,index,count,physical):
    """Use the locked native call first. Recover only nonfinite thermodynamics."""
    def solve(label,trial):
        folder=tmp/label
        execute(folder,trial,exe,env)
        line,=[l for l in (folder/'class.log').read_text().splitlines() if l.startswith('DRAG ')]
        z,rd=map(float,line.split()[1:])
        return (z,rd) if np.isfinite([z,rd]).all() and z>0 and rd>0 else None
    trace=dest/f'thermo_replay_{index}_{count}'
    initial=solve('thermo',cfg)
    if initial is not None:
        if trace.is_dir():
            shutil.copy2(tmp/'thermo/class.log',trace/'successful_locked.log')
            dump(trace/'attempts.json',dict(physical=physical,binary_sha=sha(exe),attempts=[
                dict(label='locked_on_resume',tol=cfg['tol_thermo_integration'],redshift_and_horizon=initial)]))
        return initial[1]
    trace.mkdir(exist_ok=True)
    shutil.copy2(tmp/'thermo/class.log',trace/'locked.log')
    shutil.copy2(tmp/'thermo/class.ini',trace/'locked.ini')
    records=[]
    def check(label,tol):
        value=solve(label,dict(cfg,tol_thermo_integration=tol))
        shutil.copy2(tmp/label/'class.log',trace/(label+'.log'))
        shutil.copy2(tmp/label/'class.ini',trace/(label+'.ini'))
        records.append(dict(label=label,tol=tol,redshift_and_horizon=value))
        dump(trace/'attempts.json',dict(physical=physical,binary_sha=sha(exe),attempts=records))
        return value
    tol=float(cfg['tol_thermo_integration'])
    exact=check('locked_replay',tol)
    if exact is not None:return exact[1]
    # Only the reported draw observable uses a refined integration if the
    # nominal HyRec trajectory is nonfinite twice. No scored sky uses this path.
    for factor in (2,4,8,16):
        current=check('tighter_'+str(factor),tol/factor)
        prev=records[-2]['redshift_and_horizon']
        if current is not None and prev is not None and abs(current[1]-prev[1])<1e-4 and abs(current[0]-prev[0])<1e-3:
            return current[1]
    raise ArithmeticError(f'Native drag failed to converge for draw {index}/{count}')

def batch(model,index):
    from likelihood import config_for
    hess=read(OUT/'hessian_locked'/model/'curvature.json');assert hess['positive_definite']
    keys=hess['coordinates'];p0=hess['center'];mu=encode(model,p0)
    cov=np.array(hess['covariance']);rng=np.random.default_rng(450010+index+100*('LCDM',PRIMARY).index(model))
    locked=read(OUT/'scores'/(model+'_Q6.json'))
    dest=OUT/'predictions'/model;dest.mkdir(exist_ok=True,parents=True)
    checkpoint=dest/f'batch_{index}.jsonl'
    rows=[];rejected=0
    if checkpoint.exists():
        # Only whole newline-terminated checkpoints are committed.
        with checkpoint.open('rb+') as f:
            for line in iter(f.readline,b''):
                if not line.endswith(b'\n'):
                    f.truncate(f.tell()-len(line));break
                rows.append(json.loads(line))
    initial=len(rows);count=0
    while count<200:
        v=rng.multivariate_normal(mu,cov,check_valid='raise');p=decode(model,v)
        if any(not AXES[k][1]<=p[k]<=AXES[k][2] for k in keys) or p.get('w',-1)+p.get('wa',0)>=0:
            rejected+=1;continue
        count+=1
        if count<=initial:continue
        tmp=Path(tempfile.mkdtemp(prefix='draw_',dir=WORKER))
        cfg,_,env=config_for(model,p,tmp,'locked')
        exe=OUT/'engine'/('drag_rt' if env else 'drag_gr')
        rd=native_drag(tmp,cfg,exe,env,dest,index,count,p)
        if env:
            with np.load(tmp/'history/background.npz') as bg:values=outputs(model,p,bg)
        else:values=outputs(model,p)
        dx=(v-mu)/np.asarray(hess['step']);sur=hess['S8_surrogate']
        linear=locked['S8']+np.dot(sur['scaled_first'],dx)
        values.update(rd=rd,S8=linear+dx@np.asarray(sur['scaled_second_over_two'])@dx,S8_first_order=linear)
        values.update(bao_and_sirens(model,p,rd,tmp,values))
        row=dict(physical=p,values=values)
        with checkpoint.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        rows.append(row)
        shutil.rmtree(tmp)
    dump(dest/f'batch_{index}.json',dict(seed=450010+index+100*('LCDM',PRIMARY).index(model),draws=count,
        rejected_outside_domain=rejected,checkpoint_sha=sha(checkpoint)))



# Forecast redshifts include all DESI consensus effective redshifts.
FORECAST_Z=tuple(sorted(set(REDSHIFTS+(.295,.51,.706,.934,1.321,1.484,2.33))))
def bao_and_sirens(model,p,rd,tmp,outputs):
    from scipy.integrate import cumulative_simpson
    if model=='LCDM':
        with np.load(OUT/'seeds/thermal.npz') as f:
            N=f['N'];wm=p['wb']+p['wc'];H=np.sqrt(wm*np.exp(-3*N)+f['rho']/3+(p['H0']/100)**2-wm-f['rho'][-1]/3)
        flux=np.zeros_like(N)
    else:
        with np.load(tmp/'history/background.npz') as bg:
            N=bg['N'];H=bg['H'];flux=p['m2']*bg['W']/(3*bg['hc'])
    use=N>=-2;N=N[use];H=H[use];inv=CubicSpline(N,np.exp(-N)/(H*H100));h=CubicSpline(N,H)
    ds=CubicSpline(N,flux[use]);ans={}
    for z in FORECAST_Z:
        n=-np.log1p(z)
        ans.update({f'DM_over_rd_z{z:g}':inv.integrate(n,0)/rd,f'DH_over_rd_z{z:g}':1/(h(n)*H100*rd),f'Xi_z{z:g}':np.exp(ds.integrate(n,0))})
    if model!= 'LCDM':
        ans.update(m2_over_H100_sq=p['m2'],M_RT_eV=np.sqrt(p['m2']/3)*3.24077928944e-18*6.582119569e-16,U_sat=p['sat'])
    return ans
