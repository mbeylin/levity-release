"""Retarded stellar-flux background in H100 units, with live stage-by-stage H."""
from local import *
from models import RHO_CRIT_H2,H100_YR,response
H100=100/299792.458
from scipy.interpolate import CubicHermiteSpline,CubicSpline
from scipy.optimize import minimize_scalar

def sfr(z,jwst_amp=1.,tilt=0.,onset=30.):
    """SFR density and d/d ln(a), with a quintic onset from z=30 to 25."""
    x=1+z
    r=(x/2.9)**5.6
    md=.015*x**2.7/(1+r)
    mdz=md*(2.7-5.6*r/(1+r))/x
    tan=np.tanh(z-5.5);gauss=jwst_amp*.004*np.exp(-.5*((z-8.5)/2.2)**2)
    extra=.5*(1+tan)*gauss
    ez=-(z-8.5)*extra/2.2**2+.5*gauss*(1-tan**2)
    t=np.clip((onset-z)/5.,0.,1.)
    taper=t**3*(10-15*t+6*t*t)
    taper_z=-6*t*t*(1-t)**2
    val=(md+extra)*taper
    return val*x**tilt,(-x*((mdz+ez)*taper+(md+extra)*taper_z)-tilt*val)*x**tilt

def reproject(z,psi,psiN):
    matter=.3*(1+z)**3
    efid=.7*np.sqrt(matter+.7)
    return psi/efid,(psiN+1.5*psi*matter/(matter+.7))/efid

def build(name,p,kind='flux_jwst'):
    if kind not in ('flux_jwst','flux_reproj','off','constant','v5_table'):raise ValueError(kind)
    f=OUT/name;f.mkdir(parents=True,exist_ok=True)
    with np.load(OUT/'seeds/thermal.npz') as t:
        N=t['N'];rho0=t['rho'];p0=t['pressure']
    therm=CubicHermiteSpline(N,np.log(rho0),-3*(1+p0/rho0))
    norm=1./(p['WB']*RHO_CRIT_H2*H100_YR)
    fine=np.linspace(N[0],0,4*(len(N)-1)+1);a=np.exp(fine);z=np.expm1(-fine)
    th=np.exp(therm(fine));pr=-th*(1+therm(fine,1)/3)
    th[::4]=rho0;pr[::4]=p0
    psi,psiN=sfr(z,p['jwst_amp'],p.get('tilt',0.),p.get('onset',30.));psi*=norm;psiN*=norm
    if kind=='flux_reproj':psi,psiN=reproject(z,psi,psiN)
    if kind=='v5_table':
        from sources import load_source
        src=load_source(p['source_table'])
        psi,psiN=src(fine),src(fine,1)
    if kind in ('off','constant'):psi[:]=0;psiN[:]=0
    mass=p['m2']/9
    def rhs(y,i):
        u,up,W,Wp=y;aa=a[i];a2=aa*aa
        F,Fu,Fuu=response(u,p,kind=='constant')
        b=mass*W
        hc=np.sqrt(b*b+a2*(p['WM']/aa**3+th[i]/3+mass*F)+2*mass*Wp)-b
        H=hc/aa;w=psi[i] if kind in ('flux_reproj','v5_table') else psi[i]/H
        rho=mass*(F+2*(Wp-hc*W)/a2);pressure=-mass*(F+2*hc*W/a2)
        hcp=-(hc*hc+a2*(pr[i]+3*pressure))/2
        wn=psiN[i] if kind in ('flux_reproj','v5_table') else psiN[i]/H-w*(hcp/hc**2-1)
        upp=-2*hc*up-a2*p['M_mem2']*u+3*p['WB']*w/aa
        wpp=(hcp+4*hc*hc)*W-a2*Fu*up/2
        pn=-mass*(Fu*up+2/a2*((hcp-2*hc*hc)*W+hc*Wp))/hc
        return np.array([up,upp,Wp,wpp])/hc,(H,hc,hcp,rho,pressure,pn,F,Fu,Fuu,w,wn)
    step=(N[-1]-N[0])/(2*(len(N)-1))
    first=max(0,np.searchsorted(N,-np.log1p(p.get("onset",30.)))-1)
    y=np.zeros(4);rows=[];forcing=[]
    for i in range(0,len(fine),2):
        k1,x=rhs(y,i);forcing.append(x[-2:])
        if i%4==0:rows.append([*y,*x])
        if i>=4*first and i+2<len(fine):
            k2,_=rhs(y+.5*step*k1,i+1);k3,_=rhs(y+.5*step*k2,i+1)
            k4,_=rhs(y+step*k3,i+2);y+=step*(k1+2*k2+2*k3+k4)/6
    u,up,W,Wp,H,hc,hcp,rho,pr,pN,F,Fu,Fuu,w,wn=np.array(rows).T
    vals=np.stack([u,up*H100,W/H100,Wp,rho*H100**2,pr*H100**2],axis=1)
    ds=CubicSpline(N,vals)(N,1);ds[:,0]=up/hc;ds[:,2]=Wp/(hc*H100)
    ds[:,4]=-3*(rho+pr)*H100**2;ds[:,5]=pN*H100**2
    np.savez(f/'background.npz',N=N,H=H,hc=hc,hcp=hcp,U=u,Up=up,W=W,Wp=Wp,rho=rho,p=pr,
             F=F,Fu=Fu,Fuu=Fuu,w=w,wn=wn)
    header=[len(N)-1-first,N[first],2*step,{'constant':3,'off':2,'flux_jwst':1,'flux_reproj':1,'v5_table':1}[kind],
            p['m2']*H100**2,p['M_mem2']*H100**2,p['U_sat'],p['alpha'],p['gamma'],0,0]
    with (f/'table.bin').open('wb') as out:
        np.array(header,dtype='=f8').tofile(out)
        CubicHermiteSpline(N[first:],vals[first:],ds[first:]).c.transpose(1,0,2).astype('=f8').tofile(out)
        np.asarray(forcing[2*first:],dtype='=f8').tofile(out)
    dump(f/'history.json',dict(params=p,kind=kind,h=H[-1],Omega_DE=rho[-1]/H[-1]**2,
        normalization=norm,H_units='H/H100',source_units='fraction of baryonic mass converted per Hubble time',onset_z=p.get("onset",30.),max_w=max(w),U_today=u[-1],
        thermal_sha=sha(OUT/'seeds/thermal.npz'),table_sha=sha(f/'table.bin')))
    return f
