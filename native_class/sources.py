"""Predeclared source shapes in N=ln(a). Rates and overall response units follow v4."""
from functools import lru_cache
from local import OUT, np, read, dump
from models import QH,QF,DH,DL,CLOCK,MIX,RHO_CRIT_H2,H100_YR
from history import sfr
from scipy.interpolate import PchipInterpolator, CubicSpline, PPoly
from scipy.integrate import cumulative_simpson, simpson
from scipy.special import spherical_jn

REF=dict(WM=.142,WB=.0222,h=.675,ns=.965,sigma8=.81)
NMIN=-np.log1p(10000.)
NODES=np.unique(np.r_[np.linspace(NMIN,0,4097),-np.log1p([220.,200.,30.,25.])])
def hfid(z):
    return .7*np.sqrt(.3*(1+z)**3+.7)

@lru_cache(maxsize=1)
def luminosity():
    # Same 602 redshifts, midpoint convolution, and SSP lifetime as the screening verifier.
    z=np.r_[0.,35*(np.arange(1,602)/601.)**2.5]
    mid=(z[1:]+z[:-1])/2
    h_gyr=70e3/3.085677581491367e22*365.25*86400*1e9
    dt=np.diff(z)/((1+mid)*h_gyr*np.sqrt(.3*(1+mid)**3+.7))
    t=np.r_[0.,np.cumsum(dt)]
    mass=sfr(mid)[0]*dt
    tm=(t[1:]+t[:-1])/2
    j=np.array([mass[i:]@(1+(tm[i:]-v)/.003)**-1.3 for i,v in enumerate(t)])
    inside=z<30
    return PchipInterpolator(np.r_[z[inside],30.],np.r_[j[inside]/max(j),0.])

def sigma_ratio(mass,wm,wb,h,ns):
    """Eisenstein–Hu smooth transfer, spherical top-hat at physical mass and 8 h^-1 Mpc."""
    fb=wb/wm
    sound=44.5*np.log(9.83/wm)/np.sqrt(1+10*wb**.75)
    alpha=1-.328*np.log(431*wm)*fb+.38*np.log(22.3*wm)*fb**2
    logk=np.linspace(np.log(1e-5),np.log(1e3),4097)
    k=np.exp(logk)
    q=k*(2.7255/2.7)**2/(wm*(alpha+(1-alpha)/(1+(.43*k*sound)**4)))
    L=np.log(2*np.e+1.8*q)
    T=L/(L+(14.2+731/(1+62.5*q))*q*q)
    shape=k**(3+ns)*T*T
    def variance(radius):
        x=k*radius
        return simpson(shape*(3*spherical_jn(1,x)/x)**2,x=logk)
    radius=(3*mass/(4*np.pi*RHO_CRIT_H2*wm))**(1/3)
    return np.sqrt(variance(radius)/variance(8/h))

def initial_growth(n,p):
    om=p['WM']/p['h']**2
    a=np.exp(n);m=om/(om+(1-om)*a**3)
    def g(m):
        l=1-m
        return 2.5*m/(m**(4/7)-l+(1+m/2)*(1+l/70))
    return np.log(p['sigma8']*a*g(m)/g(om))

def dm_rate(n,mass,p,growth):
    if growth is None:
        knots=np.linspace(NMIN,0,257)
        growth=CubicSpline(knots,initial_growth(knots,p))
    # Above the final radiation-era-relevant sample extend log growth with its endpoint slope.
    xmin=growth.x[0]; inside=np.maximum(n,xmin);slope=growth(inside,1)
    logsig=growth(inside)+slope*(n-inside)
    sig=np.exp(logsig)*sigma_ratio(mass,p['WM'],p['WB'],p['h'],p['ns'])
    nu=1.686/sig;y=.707*nu**2
    return .3222*np.sqrt(2*.707/np.pi)*slope*nu*(1+y**(-.3))*np.exp(-y/2)

def raw(base,n,p,growth=None):
    z=np.expm1(-n)
    if base=='SFR':
        return sfr(z)[0]/(p['WB']*RHO_CRIT_H2*H100_YR*hfid(z))
    if base in (QH,QF):
        emitted=luminosity()(np.minimum(z,30.))/p['WB']
        return emitted/hfid(z) if base==QH else emitted
    if base==CLOCK:
        t=np.clip((220-z)/20,0,1)
        return np.exp(2*n)*t**3*(10+t*(-15+6*t))
    if base in (DH,DL):
        return dm_rate(n,1e12 if base==DH else 1e11,p,growth)
    raise KeyError(base)

def reference_response(w,n):
    # J=a^3 Udot, J_N=3 omega_b w/H; U_N=J/(a^3 H) in H100 units.
    wr=2.469e-5*(2.7255/2.725)**4*(1+.22710731766*3.044)
    H=np.sqrt(REF['WM']*np.exp(-3*n)+wr*np.exp(-4*n)+REF['h']**2-REF['WM']-wr)
    J=cumulative_simpson(3*REF['WB']*w/H,x=n,initial=0.)
    return simpson(J*np.exp(-3*n)/H,x=n)

def calibration():
    n=np.linspace(NMIN,0,32769)
    responses={b:reference_response(PchipInterpolator(NODES,raw(b,NODES,REF))(n),n)
               for b in ('SFR',QH,QF,DH,DL,CLOCK)}
    return dict(reference=REF,raw_U_today=responses,target=responses['SFR'],
                scales={k:responses['SFR']/v for k,v in responses.items()})
def shape(base,p,cal,growth=None):
    def unit(b):
        return cal['scales'][b]*raw(b,NODES,p,growth)
    # Interpolate both normalized components before mixing for exact endpoint identities.
    if base==MIX:
        sfr,dm=(PchipInterpolator(NODES,unit(b)) for b in ('SFR',DH))
        return PPoly(.5*(sfr.c+dm.c),NODES)
    return PchipInterpolator(NODES,unit(base))
def save_source(file,spline):
    np.savez(file,x=spline.x,c=spline.c)
def load_source(file):
    with np.load(file) as data:
        return PPoly(data['c'],data['x'])
