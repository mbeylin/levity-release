"""Retarded backgrounds and CLASS interpolation tables in the archived H100 units."""
import ctypes as ct
from functools import lru_cache
from history import H100
from local import *
from models import *
from scipy.interpolate import CubicHermiteSpline,CubicSpline,PchipInterpolator
from numpy.ctypeslib import ndpointer
class Params(ct.Structure):
    _fields_=[(k,ct.c_double) for k in ('wb','wm','m2','sat','alpha','gamma','step')]+[('kind',ct.c_int)]
@lru_cache(maxsize=1)
def integrator():
    lib=ct.CDLL(str(OUT/'engine/background_rk.dylib'))
    arr=ndpointer(np.float64,flags='C_CONTIGUOUS')
    lib.integrate_bg.argtypes=[Params,ct.c_int,arr,arr,arr,ct.c_double]
    return lib.integrate_bg
@lru_cache(maxsize=5)
def inputs(model):
    minimal=model=='Minimal_RT'
    with np.load(OUT/'seeds'/('thermal_rt.npz' if minimal else 'thermal.npz')) as f:
        N=f['N'];thermal=f['rho'];pressure=f['pressure']
    fine=np.linspace(N[0],0,4*(len(N)-1)+1)
    th=CubicHermiteSpline(N,np.log(thermal),-3*(1+pressure/thermal))
    rho=np.exp(th(fine));p=-rho*(1+th(fine,1)/3);rho[::4]=thermal;p[::4]=pressure
    if model==CLOCK:
        from sources import load_source
        w=load_source(OUT/'seeds/clock.npz')
    elif minimal or model=='off':
        w=None
    else:
        with np.load(OUT/'seeds/emissivity.npz') as f:
            w=PchipInterpolator(f['N'],(f['stars']+f['agn'])/(RHO_CRIT_H2*H100_YR))
    src=w(fine) if w else np.zeros_like(fine);der=w(fine,1) if w else np.zeros_like(fine)
    return N,np.column_stack([np.exp(fine),rho,p,src,der])
def trajectory(model,pars,pedestal=0):
    N,base=inputs(model)
    code=7 if model=='Minimal_RT' else 2 if model=='off' else 1 if model==CLOCK else 6
    sat=pars.get('sat',1.);alpha=0. if code==7 else 1.;gamma=-2. if code==7 else float(model!=MONO)
    p=Params(pars['wb'],pars['wb']+pars['wc'],pars['m2'],sat,alpha,gamma,-N[0]/(2*(len(N)-1)),code)
    data=base
    if code==6:data=base.copy();data[:,3:]/=p.wb
    rows=np.empty((len(N),15));force=np.empty(((len(data)+1)//2,2))
    fail=integrator()(p,len(data),data,rows,force,pedestal*sat)
    if fail:raise ArithmeticError(f'Invalid retarded solution at fine node {fail-1}')
    return N,rows,force,p
def build_native(folder,model,pars,pedestal=0):
    folder.mkdir(parents=True,exist_ok=True)
    N,rows,force,p=trajectory(model,pars,pedestal)
    u,up,W,Wp,H,h,hp,rho,pr,pN,F,Fu,Fuu,w,wn=rows.T
    np.savez(folder/'background.npz',N=N,H=H,hc=h,hcp=hp,U=u,Up=up,W=W,Wp=Wp,rho=rho,p=pr,F=F,Fu=Fu,Fuu=Fuu,w=w,wn=wn)
    vals=np.column_stack([u,up*H100,W/H100,Wp,rho*H100**2,pr*H100**2])
    ds=CubicSpline(N,vals)(N,1);ds[:,0]=up/h;ds[:,2]=Wp/(h*H100);ds[:,4]=-3*(rho+pr)*H100**2;ds[:,5]=pN*H100**2
    with (folder/'table.bin').open('wb') as f:
        np.array([len(N)-1,N[0],2*p.step,p.kind,p.m2*H100**2,0,p.sat,p.alpha,p.gamma,0,0],dtype='=f8').tofile(f)
        CubicHermiteSpline(N,vals,ds).c.transpose(1,0,2).astype('=f8').tofile(f)
        force.tofile(f)
    meta=dict(params=dict(WM=p.wm,WB=p.wb,m2=p.m2,U_sat=p.sat,alpha=p.alpha,gamma=p.gamma,M_mem2=0),model=model,h=H[-1],U_today=u[-1],
              initial_N=N[0],initial_U=pedestal*p.sat,Omega_DE=rho[-1]/H[-1]**2,table_sha=sha(folder/'table.bin'))
    dump(folder/'history.json',meta)
    dump(folder/'primordial.json',dict(A_s=np.exp(pars['logA'])*1e-10,n_s=pars['ns'],tau_reio=pars['tau']))
    return meta
