"""Frozen DESI DR2 and DES-Dovekie scores from each model's native geometry."""
from local import *
A=read(ROOT/"btg_p3_forward_dynamics_v1/STAGE_A_RESULTS.json")
from control_score import q
table=q.table
from scipy.interpolate import PchipInterpolator
meta=A['metadata']['datasets']
mean,cov,hd,packed=map(Path,meta[1:5])
obs=np.loadtxt(mean,dtype=str);C=np.loadtxt(cov)
rows=[l.split() for l in hd.read_text().splitlines() if l.startswith(('VARNAMES:','SN:'))]
names=rows.pop(0)
z,zhel,mu=np.array([[float(r[names.index(k)]) for k in ('zHD','zHEL','MU')] for r in rows]).T
with np.load(packed) as f:
    n=int(f['nsn'][0]);precision=np.zeros((n,n))
    precision[np.triu_indices(n)]=f['cov']
assert n==len(mu)==1820 and min(z)>0 and C.shape==(13,13)
precision=precision+np.triu(precision,1).T
weights=precision.sum(axis=0)
def score(folder):
    bf=next(folder.glob('*background.dat'));tf=next(folder.glob('*thermodynamics.dat'))
    b=table(bf);th=table(tf);zb=b['z'][::-1]
    at=lambda key:PchipInterpolator(zb,b[key][::-1],extrapolate=False)
    zd=float(PchipInterpolator(th['kappa_b'],th['z'])(1)) if min(np.diff(th['kappa_b']))>0 else float(np.interp(1,th['kappa_b'],th['z']))
    rd=float(at('comov.snd.hrz.')(zd));dm=at('comov. dist.');hz=at('H [1/Mpc]')
    pred=[]
    for zi,val,label in obs:
        zi=float(zi);dm_rs=dm(zi)/rd;dh_rs=1/(hz(zi)*rd)
        pred.append({'DM_over_rs':dm_rs,'DH_over_rs':dh_rs,'DV_over_rs':(zi*dm_rs**2*dh_rs)**(1/3)}[label])
    e=pred-obs[:,1].astype(float);delta=5*np.log10((1+zhel)*dm(z))+25-mu
    offset=delta@weights/sum(weights);d=delta-offset
    return dict(BAO=float(e@np.linalg.solve(C,e)),SN=float(d@precision@d),
                SN_marginal_additive_constant=float(np.log(weights.sum()/(2*np.pi))),SN_offset_mag=offset,
                drag_z=zd,rd_Mpc=rd,H0=float(hz(0)*299792.458),pred_DESI=pred,background=str(bf),thermodynamics=str(tf))
