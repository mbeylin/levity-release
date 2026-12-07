"""Construct the frozen six-block likelihood with private CamSpec data and cache locks."""
from local import *
import types,shutil
P2=Path(os.environ.get('LEGACY_NATIVE_CACHE', str(ROOT/'external')))
sys.path[:0]=list(map(str,(P2/'isw_diagnostic',P2/'profile_2d',P2,P2/'prelock_bd',ROOT/'external_likelihoods/com_stellar_unit_v1')))
p=P2/'prelock_unwise.py'
u=types.ModuleType('prelock_unwise');u.__file__=str(p);sys.modules[u.__name__]=u
line="os.environ.update(MPLCONFIGDIR=str(CACHE/'mpl'),XDG_CACHE_HOME=str(CACHE))"
s=p.read_text();assert s.count(line)==1
assert (P2/'.native_cache/pixel_window_functions/pixel_window_n2048.fits').exists()
s=s.replace(line,'')
s=s.replace("bg['(.)rho_ncdm[0]'][-1]*(299792.458/100)**2","(bg['(.)rho_ncdm[0]'][-1] if '(.)rho_ncdm[0]' in bg else 0.)*(299792.458/100)**2")
s=s.replace("a,b=np.loadtxt(str(path).replace('_tk.dat',end),unpack=True)","file=Path(str(path).replace('_tk.dat',end))\n                if not file.exists() and '_cb' in end and '(.)rho_ncdm[0]' not in bg:file=Path(str(file).replace('_cb',''))\n                a,b=np.loadtxt(file,unpack=True)")
exec(compile(s,str(p),'exec'),u.__dict__)
import measure as q,prelock_growth as g
q.OUT=OUT
import joint_native
module=sys.modules[q.Joint.__module__];_official=module.TTTEEE
def camspec(info):
    dst=WORKER/'cache/CamSpec/CamSpec_NPIPE';dst.mkdir(parents=True,exist_ok=True)
    for f in (P2/'.native_cache/CamSpec/CamSpec_NPIPE').iterdir():
        if not f.is_file() or f.name.endswith(('.locked','.lock_err')):continue
        x=dst/f.name
        if not x.exists():
            # Copy-on-write clones where available. No shared writable covariance files.
            import tempfile
            with tempfile.NamedTemporaryFile(dir=dst,delete=False) as tmp:t=Path(tmp.name)
            subprocess.run(["cp","-c",str(f.resolve()),str(t)],check=True);t.replace(x)
    return _official(dict(info,path=str(dst.parent)))
joint_native.TTTEEE=camspec
from functools import lru_cache
@lru_cache(maxsize=1)
def worker_engine(pid):
    return joint_native.Joint()

def growth_at_zero(folder):
    from scipy.special import spherical_jn
    from scipy.integrate import simpson
    import re
    bg=q.table(next(folder.glob('*background.dat')))
    def today(key):return bg[key][-1] if key in bg else 0.
    h=bg['H [1/Mpc]'][-1]*299792.458/100.
    omega=(u.P['wm']+(today('(.)rho_ncdm[0]')-3*today('(.)p_ncdm[0]'))*(299792.458/100)**2)/h**2
    for path in folder.glob('*_pk.dat'):
        with path.open() as f:z=float(re.search(r'z=([.\dEe+-]+)',f.readline())[1])
        if z==0:
            k,pk=np.loadtxt(path,unpack=True)
            sigma=np.sqrt(simpson(k**3*pk*(3*spherical_jn(1,8*k)/(8*k))**2/(2*np.pi**2),x=np.log(k)))
            return dict(S8=sigma*np.sqrt(omega/.3),sigma8=sigma,Omega_m=omega)
    raise ValueError('Missing z=0 matter power')
def score(folder,cfg,level):
    wb=float(cfg['omega_b']);wc=float(cfg['omega_cdm'])
    u.P=dict(u.P,wm=wb+wc,wb=wb,ns=float(cfg['n_s']),ln10As=np.log(1e10*float(cfg['A_s'])))
    g.P=u.P
    engine=worker_engine(os.getpid())
    full=folder/'full'
    row=engine.score(full)
    dump(full/'score.json',row)
    fixed_ee=q.EE({},packages_path=str(ROOT/'external_cobaya_packages'))
    blocks=dict(row['blocks'],lowEE=float(-2*fixed_ee.log_likelihood(q.dl(full,'EE'),engine.fixed['A_planck'])))
    dump(folder/'profile.json',dict(blocks=blocks,Q=sum(blocks.values())))
    if level=="locked":q.marginal(folder.name,engine)
    return engine

# Keep subsequent local driver imports inside this isolated campaign.
sys.path.insert(0,str(OUT))
