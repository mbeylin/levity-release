"""Run the modified CLASS background and tensor kernel beyond today on the native RT trajectory."""
from model_history import *
from build import D,compile_unit,link
from fitting import seed
from future_model import thermal
from scipy.optimize import brentq
from scipy.integrate import simpson
from native_config import point_config
import re
def audit(p0=None,hist=None,outlabel='native_future'):
    model='Minimal_RT';p0=seed(model) if p0 is None else p0
    hist=OUT/'gates'/model if hist is None else hist
    N,matrix=inputs(model)
    _,_,_,p=trajectory(model,p0)
    # Continue on the identical fixed logarithmic grid. n contains every fourth RK stage.
    d=N[1]-N[0];add=int(np.ceil(np.log(10)/d));N=np.r_[N,d*np.arange(1,add+1)]
    nm=d*np.arange(1,4*add+1)/4;a=np.exp(nm);th=np.array([thermal()(t) for t in a])
    entries=np.vstack([matrix,np.column_stack([a,th,np.zeros((len(a),2))])])
    rows=np.empty((len(N),15));force=np.empty(((len(entries)+1)//2,2))
    assert integrator()(p,len(entries),entries,rows,force,0)==0
    u,up,W,Wp,H,h,hp,rho,pr,pN,*_=rows.T
    vals=np.column_stack([u,up*H100,W/H100,Wp,rho*H100**2,pr*H100**2]);ds=CubicSpline(N,vals)(N,1)
    ds[:,0]=up/h;ds[:,2]=Wp/(h*H100);ds[:,4]=-3*(rho+pr)*H100**2;ds[:,5]=pN*H100**2
    folder=OUT/'gates'/outlabel;folder.mkdir(exist_ok=True);file=folder/'extended.bin'
    with file.open('wb') as f:
        np.array([len(N)-1,N[0],2*p.step,p.kind,p.m2*H100**2,0,p.sat,p.alpha,p.gamma,0,0],dtype='=f8').tofile(f)
        CubicHermiteSpline(N,vals,ds).c.transpose(1,0,2).astype('=f8').tofile(f);force.tofile(f)
    src=(ROOT/'btg_levity_v4_hardening/engine/drag_main.c').read_text()
    body=r'''
    double *vec=calloc(ba.bg_size,sizeof(double)),*B=calloc(ba.bi_size,sizeof(double));
    for(int i=0;i<=10000;i++){
        double a=exp(log(10.)*i/10000);
        if(background_functions(&ba,a,B,normal_info,vec)==_FAILURE_)return 1;
        double hc=a*vec[ba.index_bg_H], friction=1-levity_tensor_rhs(a,hc,0,0,1,0,1)/hc;
        printf("FUT %.17g %.17g %.17g\n",a,hc/a,friction);
    }
    return 0;
    '''
    src='#include "table.h"\n#include "tensor.h"\n'+src[:src.index('  if (thermodynamics_init')]+body+'}\n'
    o=compile_unit('native_future_main',src)
    link('native_future',{'input.o':D/'input.o','background.o':D/'background.o','class.o':o,'perturbations.opp':D/'v6_perturbations.opp'})
    cfg=point_config(settings(),hist)
    cfg.pop('non linear',None)
    cfg.update(output='',lensing='no',T_ncdm=(4/11)**(1/3)*(3.044/3)**.25,YHe='BBN')
    execute(folder,cfg,D/'native_future',dict(RT_BIND_TABLE=str(file)))
    y=np.array([line.split()[1:] for line in (folder/'class.log').read_text().splitlines() if line.startswith('FUT ')],float)
    a,Hclass,F=y.T;i,=np.flatnonzero(F[:-1]*F[1:]<0)
    crit=brentq(CubicSpline(a,F),a[i],a[i+1]);from predictions import outputs
    with np.load(hist/'background.npz') as data:v=outputs(model,p0,data)
    dump(folder/'check.json',dict(a_crit_CLASS=crit,independent_future_Radau=v['a_crit'],bracket=[a[i],a[i+1]],H0_native=Hclass[0]*299792.458,abs_difference=abs(crit-v['a_crit']),F_today=F[0],F_at_10=F[-1],passed=abs(crit-v['a_crit'])<1e-5,grid_points=len(y),table_sha=sha(file),binary_sha=sha(D/'native_future')))
    if outlabel!='native_future':return
    old=OUT/'gates/independent_RT';log=(old/'class.log').read_text();gamma=float(re.search(r'gamma nonlocal = ([\deE.+-]+)',log)[1])
    arr=np.loadtxt(old/'run_background.dat');z=arr[:,0];a=1/(1+z);h0=.68*H100;HH=arr[:,3];U,V,Vp=arr[:,13],arr[:,15],arr[:,16]
    Xi=np.exp(simpson(-1.5*gamma*h0*h0*V/(a*HH),x=np.log(a)))
    w=(HH[-1]*V[-1]-U[-1])/(HH[-1]*V[-1]+U[-1]-Vp[-1])
    dump(old/'check.json',dict(code='CLASS nonlocal v2.4.5, model 2 (RT field equations)',binary_sha=sha(ROOT/'external/class_nonlocal_ref/class'),gamma=gamma,m_over_H0=3*np.sqrt(gamma),w0=w,Xi_infinity=Xi,matched_omega_and_h=True,early_start_z=z.max()))
if __name__=='__main__':audit()
