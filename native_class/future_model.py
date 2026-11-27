"""Cosmic-time RT evolution. H, S and time use H100, H100 and H100^-1."""
from history import H100,sfr
from local import *
from models import *
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import roots_laguerre
from functools import lru_cache

@lru_cache(maxsize=1)
def thermal():
    # Normalize the massive Fermi gas and the radiation term to the archived
    # thermal density and pressure today. The mass, temperature and CMB are frozen.
    with np.load(OUT/'seeds/thermal.npz') as f:rho,pr=float(f['rho'][-1]),float(f['pressure'][-1])
    x,w=roots_laguerre(48);w=w*x*x/(1+np.exp(-x));m=.02/(8.617333262145e-5*2.7255*((4/11)**(1/3)*(3.044/3)**.25))
    def gas(a):
        e=np.hypot(x,m*a)
        return np.array([w@e,(w*x*x)@(1/e)/3])/a**4
    g=gas(1);rad,nu=np.linalg.solve([[1,g[0]],[1/3,g[1]]],[rho,pr])
    return lambda a:rad*np.array([1,1/3])/a**4+nu*gas(a)

def future(bg,p,model,continued=False,end=10.,stop_at_crossing=False):
    mass=p['m2'];sat=p.get('sat',1.);wb=p['wb'];wm=wb+p['wc']
    def chi(u):
        if model=='Minimal_RT':return u,1.
        if model==MONO:return u/(sat+u),sat/(sat+u)**2
        return response(u,dict(U_sat=sat,**settings_for(model)))[:2]
    options=settings_for(model);th=thermal()
    def rhs(n,y):
        u,j,B,E,t=y;a=np.exp(n);h=E/a
        rho,pr=th(a);Q=mass*chi(u)[0]
        sd=(9*h*h-9*wm/a**3-3*rho-Q)/2
        accel=-.5*E+(Q+2*E*B-3*pr)*a*a/(6*E)
        if continued:raise ValueError('Unspecified future emissivity history')
        # d(a^3 Udot)/dN = a^3 R/H for curvature-sourced minimal RT.
        dJ=6*a*a*(E+accel) if model=='Minimal_RT' else 0.
        return [j/(a**3*h),dJ,sd/E-B,accel,1/h]
    def critical(n,y):return 3+2*np.exp(2*n)*y[2]/(3*y[3])
    critical.terminal=stop_at_crossing;critical.direction=-1
    init=[bg['U'][-1],bg['Up'][-1],mass*bg['W'][-1],bg['H'][-1],0.]
    sol=solve_ivp(rhs,(0,np.log(end)),init,method='Radau',rtol=3e-11,atol=[2e-14,1e-15,1e-13,1e-13,1e-12],dense_output=True,events=critical)
    if not sol.success:raise ArithmeticError(sol.message)
    event=sol.t_events[0]
    rec=dict(a_crit=float(np.exp(event[0])) if len(event) else None,
             delta_t_crit_Gyr=float(sol.y_events[0][0][-1]/(1e9*H100_YR)) if len(event) else None)
    return sol,rhs,rec

