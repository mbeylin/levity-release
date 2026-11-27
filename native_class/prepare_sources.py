"""Prepare physical stellar and AGN power per comoving volume on the reference survey clock."""
from local import *
from models import *
from scipy.interpolate import PchipInterpolator,CubicHermiteSpline
from scipy.integrate import cumulative_trapezoid,simpson
from scipy.special import expit
import re

def agn(z):
    # Shen et al. (2020), equations 11, 14, 16 and Table 4, Global Fit B.
    # Integrate the bolometric QLF over a finite fixed luminosity window.
    dex=np.linspace(42,48,241);x=(1+z[:,None])/3.
    g1=.3653*x**(-.6006);g2=2*2.4709/(x**(-.9963)+x**1.0716)
    lstar=np.log10(3.828e33)+2*12.9656/(x**(-.5758)+x**.4698)
    logphi=-3.6276-.3444*(1+z[:,None])
    t=(dex-lstar)*np.log(10.)
    return simpson(np.exp((dex+logphi)*np.log(10.)-np.logaddexp(g1*t,g2*t)),x=dex,axis=1)

def emissivity():
    from sources import save_source
    n=np.linspace(-np.log1p(10000.),0.,8193);z=np.expm1(-n)
    H=.7*np.sqrt(.3*np.exp(-3*n)+.7)
    t=cumulative_trapezoid(1/(H*H100_YR),n,initial=0.)
    zm=np.expm1(-(n[:-1]+n[1:])/2);x=1+zm
    psi=.015*x**2.7/(1+(x/2.9)**5.6)+.004*np.exp(-.5*((zm-8.5)/2.2)**2)*expit(2*(zm-5.5))
    # K integrates to unity over stellar age. Integrate exactly over each birth bin.
    stars=np.zeros_like(n)
    for i in range(1,len(t)):
        surv=(1+(t[i]-t[:i+1])/3e6)**(-.3)
        stars[i]=.002*psi[:i]@np.diff(surv)
    raw=agn(z);scale=.08*simpson(stars,x=t)/simpson(raw,x=t)
    j=scale*raw
    meta=dict(source='Shen et al. 2020 Table 4, fit B, eqs 14 and 16',doi='10.1093/mnras/staa1381',redshift_data=[0,7],high_z='fit B extrapolation',Lbol_erg_s=[1e42,1e48],agn_energy_over_stars=simpson(j,x=t)/simpson(stars,x=t),stellar_emission_efficiency=.002,stellar_units='solar masses of rest-energy per yr per comoving Mpc^3',AGN_shape_scale=scale,clock='survey reference h=.7, Omega_m=.3',initial_redshift=10000,stellar_peak_z=z[stars.argmax()],agn_peak_z=z[j.argmax()])
    assert abs(meta['agn_energy_over_stars']-.08)<1e-14
    np.savez(OUT/'seeds/emissivity.npz',N=n,z=z,stars=stars,agn=j)
    dump(OUT/'seeds/emissivity.json',meta)
def thermal():
    cfg=dict(h=.68,omega_b=.0222,omega_cdm=.12,N_ur=0,N_ncdm=1,deg_ncdm=3,m_ncdm=.02,
        T_ncdm=(4/11)**(1/3)*(3.044/3)**.25,T_cmb=2.7255,YHe='BBN',background_Nloga=96000,
        a_ini_over_a_today_default='1e-10',tol_background_integration=1e-12,
        **{'write background':'yes','headers':'yes','background_verbose':1})
    f=OUT/'thermal';execute(f,cfg,OUT/'engine/gr_class')
    path=next(f.glob('*background.dat'))
    cols=re.findall(r'\d+:(\S+)',path.open().readline())
    # Some CLASS versions introduce the numbered columns after several comment lines.
    if not cols:
        with path.open() as st:
            for line in st:
                if '1:z' in line:cols=re.findall(r'\d+:(\S+)',line);break
    d=np.loadtxt(path,usecols=[cols.index(x) for x in ('z','(.)rho_g','(.)rho_ncdm[0]','(.)p_ncdm[0]')]).T
    X=-np.log1p(d[0]);fac=3*(299792.458/100)**2
    rho=(d[1]+d[2])*fac;pressure=(d[1]/3+d[3])*fac
    interp=CubicHermiteSpline(X,np.log(rho),-3*(1+pressure/rho))
    for tag,start in [('thermal',1e4),('thermal_rt',1e9)]:
        N=np.linspace(-np.log1p(start),0.,65537)
        R=np.exp(interp(N));P=-R*(1+interp(N,1)/3)
        np.savez(OUT/'seeds'/(tag+'.npz'),N=N,rho=R,pressure=P)
    dump(f/'receipt.json',dict(cfg=cfg,source_sha=sha(path),early_Neff=3*(cfg['T_ncdm']/(4/11)**(1/3))**4))
if __name__=='__main__':emissivity();thermal()
