"""Fixed hypotheses. Physical coordinates omitted from a fit are restored here."""
from math import comb
RHO_CRIT_H2=2.77536627e11
H100_YR=1.022712165e-10
PRIMARY='Levity_QB_Live'
MONO='Levity_QB_Monotone'
CLOCK='Levity_Clock_a2'
QH='V5_Qrad_Hfid'
QF='V5_Qrad_Hfree'
DH='V5_DM_ST_1e12'
DL='V5_DM_ST_1e11'
MIX='V5_Mixture_eta05'
DK={PRIMARY,CLOCK,MONO,'Minimal_RT',PRIMARY+'_bias0',PRIMARY+'_bias2'}
REFERENCE=('LCDM','CPL','Mirage','Thawing','LCDM_freeMnu',CLOCK)
MAIN=(*REFERENCE,'Minimal_RT',PRIMARY,MONO)
def settings_for(model):
    return dict(alpha=1.,gamma=float(model!=MONO),jwst_amp=1.,tilt=0.,onset=10000.)
def response(u,p,constant=False):
    if constant:return 1.,0.,0.
    s=p['U_sat']; a=p['alpha'];g=p['gamma']
    if u<=-.5*s:return 0.,0.,0.
    x=u/s;d=1+x
    if a==1 and g==1:return x/d**2,(1-x)/(s*d**3),2*(x-2)/(s*s*d**4)
    if a==1 and g==0:return .25*x/d,.25/(s*d*d),-.5/(s*s*d**3)
    if a < 1 or int(a)!=a or g<0:raise ValueError('Finite smooth onset requires a supported integer alpha')
    n=.25/((a/(a+g))**a*(g/(a+g))**g) if g else .25
    b=a+g
    v=x**int(a)
    v1=a*x**int(a-1);v2=a*(a-1)*x**int(a-2) if a>=2 else 0.
    return n*v/d**b,n*(v1-b*v/d)/(s*d**b),n*(v2-2*b*v1/d+b*(b+1)*v/d**2)/(s*s*d**b)
