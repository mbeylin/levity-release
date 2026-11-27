"""Project the measured native Weyl transfer using the archived survey windows."""
from local import *
from control_score import g
from scipy.interpolate import RectBivariateSpline
from scipy.integrate import cumulative_trapezoid
def shear_summary(root,s8):
    import re
    bg=g.table(next(root.glob('*background.dat')));zb=bg['z'][::-1]
    H,chi=[bg[key][::-1] for key in ('H [1/Mpc]','comov. dist.')]
    rhom=sum(bg[key] for key in ('(.)rho_b','(.)rho_cdm','(.)rho_ncdm[0]'))-3*bg['(.)p_ncdm[0]']
    h=H[0]*299792.458/100;uc=[]
    for f in root.glob('*_tk.dat'):
        with f.open() as st:zi=float(re.search(r'z=([\d.eE+-]+)',st.readline())[1])
        t=g.table(f);kk=t['k (h/Mpc)'];rho=np.interp(zi,zb,rhom[::-1])
        sigma=-(kk*h)**2*(t['phi']+t['psi'])*(1+zi)**2/(3*rho*t['d_m'])
        pfile=f.with_name(f.name.replace('_tk.dat','_pk.dat'));kp,pk=np.loadtxt(pfile,unpack=True)
        uc.append((zi,kk,sigma,kp,pk))
    uc.sort(key=lambda row:row[0]);zz,kk,ss,kp,pk=zip(*uc)
    assert all(np.array_equal(kk[0],k) for k in kk) and all(np.array_equal(kp[0],k) for k in kp)
    sigma=RectBivariateSpline(zz,np.log(kk[0]),ss);pkf=RectBivariateSpline(zz,np.log(kp[0]),np.log(pk))
    z=np.linspace(.001,3,1501);c=np.interp(z,zb,chi);hz=np.interp(z,zb,H);res={}
    for name,path in [('DES_Y3',g.CACHE/'des_y3.fits'),('KiDS_Legacy',g.CACHE/'KiDS_Legacy_cosmic_shear_data_release/data/KiDS_Legacy_bandpowers.fits')]:
        curves=[]
        for src in g.windows(path):
            nz=np.interp(z,src[:,0],src[:,1],left=0,right=0)
            tail=lambda x:-cumulative_trapezoid(x[::-1],z[::-1],initial=0)[::-1]
            curves.append((tail(nz)-c*tail(nz/c))/np.trapezoid(nz,z))
        res[name]={}
        for ell in (100,200):
            k=(ell+.5)/(c*h);use=(k>=max(kk[0][0],kp[0][0]))&(k<=min(kk[0][-1],kp[0][-1]))
            if not np.any(use):raise ValueError('No common lensing support')
            sel=np.clip(k,max(kk[0][0],kp[0][0]),min(kk[0][-1],kp[0][-1]))
            sig=sigma.ev(z,np.log(sel));wt=np.exp(pkf.ev(z,np.log(sel)))*(1+z)**2/hz*use
            def mean(kernel):return np.trapezoid(wt*kernel*sig,z)/np.trapezoid(wt*kernel,z)
            avg=mean(np.mean(curves,axis=0)**2)
            res[name][str(ell)]=dict(mean_Sigma=avg,effective_S8=s8*avg,auto_bin_mean_Sigma=[mean(x*x) for x in curves])
    return res

