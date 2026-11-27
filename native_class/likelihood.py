"""Shared native likelihood; only the model and independent coordinates vary between families."""
from local import *
from score_cmb import profile as profile_cmb
from history import build
import models
from isw_split import selected_config
from control_score import q,score
from geometry import score as distances,obs,mu
from shear import shear_summary
import tempfile,shutil,fcntl
from contextlib import contextmanager

# The upstream scoring imports set OMP to one during initialization.
os.environ['OMP_NUM_THREADS']=str(worker_threads)
GRID=read(OUT/'seeds/grid.json')
REFS=read(OUT/'seeds/references.json')
COUNTS={k:v for k,v in REFS['LCDM']['counts'].items() if k not in ('SDSS_LRG','eBOSS_QSO')}
assert sum(COUNTS.values())==11875
assert GRID['grid_sha']==REFS['B6_b1']['grid_sha']
CACHE=OUT/'points'
CACHE.mkdir(exist_ok=True)
COARSE_PRECISION=dict(
    background_Nloga=8000, tol_background_integration=1e-8, tol_thermo_integration=1e-6,
    k_step_super=.02, k_step_sub=.05, perturbations_integration_stepsize=.25,
    perturbations_sampling_stepsize=.05, tol_perturbations_integration=1e-5,
    l_logstep=1.05, l_linstep=30, q_linstep=.45, k_per_decade_for_pk=30,
)
COARSE_GRIDS={
    'standard':COARSE_PRECISION,
    'tight':dict(COARSE_PRECISION,q_linstep=.35,k_step_super=.01,tol_perturbations_integration=5e-6),
}
COARSE_GRIDS['angular']=dict(COARSE_GRIDS['tight'],l_linstep=12)

def coarse_settings():
    gate=read(OUT/'seeds/angular.json')
    if not gate['passed']:raise RuntimeError('Fast-track precision gate is closed')
    precision=COARSE_GRIDS[gate['variant']]
    if precision!=gate['coarse_precision'] or gate['grid_sha']!=GRID['grid_sha']:
        raise RuntimeError('Coarse precision receipt mismatch')
    return precision

def config_for(model,pars,folder,level):
    cfg=dict(GRID['cfg'],T_ncdm=(4/11)**(1/3)*(3.044/3)**.25,YHe='BBN',omega_b=pars['wb'],omega_cdm=pars['wc'],A_s=float(1e-10*np.exp(pars['logA'])),
             n_s=pars['ns'],tau_reio=pars['tau'])
    if level=='coarse':
        cfg.update(coarse_settings())
    elif level!='locked':raise ValueError(level)
    if model in models.DK or model==models.PRIMARY+'_pedestal':
        from model_history import build_native
        base_model=models.PRIMARY if model.startswith(models.PRIMARY+'_') else model
        hist=folder/'history';meta=build_native(hist,base_model,pars,pedestal=.00072 if model==models.PRIMARY+'_pedestal' else 0.)
        cfg.update(h=meta['h'],Omega_Lambda=0)
        b=0 if base_model==models.CLOCK else (float(model.split('_bias')[-1]) if '_bias' in model else 1.5)
        return cfg,OUT/'engine/qb_class',dict(RT_BIND_BIAS=str(b-1),RT_BIND_TABLE=str(hist/'table.bin'))
    cfg['h']=pars['H0']/100
    if model=='LCDM_freeMnu':
        if pars['mnu']>0:cfg['m_ncdm']=pars['mnu']/3
        else:
            for k in ('T_ncdm','m_ncdm','deg_ncdm'):cfg.pop(k)
            cfg.update(N_ncdm=0,N_ur=3.044)
    elif model in ('CPL','Mirage','Thawing'):
        wa=pars['wa'] if model=='CPL' else -{'Mirage':3.66,'Thawing':1.58}[model]*(1+pars['w'])
        if pars['w']+wa>=0:raise ArithmeticError('Outside early-time fluid support')
        if pars['w']!=-1 or wa!=0:
            cfg.update(Omega_Lambda=0,w0_fld=pars['w'],wa_fld=wa,use_ppf='yes',cs2_fld=1.)
    elif model!='LCDM':raise ValueError(model)
    return cfg,OUT/'engine/gr_class',{}

def blocks(folder,cfg,level,final,center):
    full=folder/'full'
    dump(folder/'inputs.json',dict(full=str(full),model='tier2',d=0,ratio=1))
    engine=score(folder,cfg,'locked' if final else 'profile')
    g=read(full/'score.json')['growth']; d=distances(full)
    counts=dict(CamSpec_PR4=len(engine.primary.data_vector),lowTT=engine.low.lmax-engine.low.lmin+1,
                lowEE=q.EE._lmax-q.EE._lmin+1,
                ThreeXTwoACTPlanck=len(engine.obs),DESI=len(obs),SN=len(mu))
    assert counts==COUNTS
    result=dict(S8=g['S8'],rd=d['rd_Mpc'],H0=d['H0'],N=sum(counts.values()),counts=counts)
    for method in (('profile','marginal') if final else ('profile',)):
        row=read(folder/(method+'.json')); values={k:v for k,v in dict(row['blocks'],DESI=d['BAO'],SN=d['SN']).items() if k in COUNTS}
        assert values.keys()==COUNTS.keys() and np.all(np.isfinite(list(values.values())))
        result[method]=values
    cmb=profile_cmb(engine,*(q.dl(full,key) for key in ('TT','TE','EE')),center_nuisance=center)
    fixed={m:result[m].copy() for m in ('profile','marginal') if m in result}
    result['fixed_cmb']=dict(blocks=fixed,nuisance=engine.fixed,prior_Q=0.,data_Q=sum(fixed['profile'][k] for k in cmb['blocks']))
    result['profiled_cmb']=cmb
    for method, row in fixed.items():
        result[method]=dict(row,**cmb['blocks'])
        result[method]['CamSpec_PR4']+=cmb['prior_Q']  # attach the shared CMB prior once
    result['survey_profile']=read(full/'score.json')['nuisance']
    result['drag_z']=d['drag_z']
    result['DESI_predictions']=d['pred_DESI']
    if final:
        like=engine.like
        result['lensing_config']=dict(want_lensing_lklh_correction=like.want_lensing_lklh_correction,use_cleft=engine.th.use_cleft,
            use_linear_theory=engine.th.use_linear_theory,include_lensing_auto_spectrum=like.include_lensing_auto_spectrum,
            lranges_gg=like.lranges_gg,lranges_kg=like.lranges_kg,lranges_kk=like.lranges_kk,
            accepted_indices_gg_kg=[[np.flatnonzero(mask).tolist() for mask in pair] for pair in like._ell_conds],
            accepted_indices_kk=[np.flatnonzero(mask).tolist() for mask in like._ell_conds_kk],
            nonlinear=cfg['non linear'],nuisance_defaults=engine.cfg['params'],additional_priors=engine.cfg['prior'])
        marginal=read(folder/'marginal.json')
        result['nuisance_replicas']=marginal['replicas']
        result['marginal_Q_standard_error']=marginal['nuisance_Q_standard_error']
    return result,engine

def evaluate(model,pars,level,final=False,center=None):
    identity=dict(objective_version="v6_native_q6_1",center_nuisance=center,final=final,cmb_code_sha=sha(OUT/'score_cmb.py'),model=model,physical=pars,level=level,grid_sha=GRID['grid_sha'],implementation=sha(OUT/'engine/rt_class'),history_version=sha(OUT/'history.py'),families_sha=sha(OUT/'models.py'))
    if model in models.DK or model==models.PRIMARY+'_pedestal':
        identity.update(implementation=sha(OUT/'engine/qb_class'), history_version=sha(OUT/'model_history.py'),
                        background_kernel=sha(OUT/'engine/background_rk.dylib'),
                        radiation=sha(OUT/'seeds'/('thermal_rt.npz' if model=='Minimal_RT' else 'thermal.npz')),
                        source=sha(OUT/'seeds'/('clock.npz' if model==models.CLOCK else 'emissivity.npz')))
    if level=='coarse':
        identity.update(coarse_precision=coarse_settings(),score_version='profile_only_v1')
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    save=CACHE/(key+'.json')
    if save.is_file():
        cached=read(save)
        if not final or ('native_directory' in cached and Path(cached['native_directory']).is_dir() and 'marginal' in cached):return cached
    folder=Path(tempfile.mkdtemp(prefix=model+'_',dir=OUT))
    # Scratch is owned by this evaluation. Preserve failed cases for diagnosis.
    cfg,exe,env=config_for(model,pars,folder,level);full=folder/'full'
    c,_=selected_config(cfg,'full')
    execute(full,c,exe,env)
    dump(full/'native.json',dict(model=model,dlnF=0,amplitude_ratio=1,A_s=c['A_s'],binary_sha256=sha(exe)))
    result,engine=blocks(folder,cfg,level,final,center)
    result.update(identity,cosmology={k:cfg[k] for k in ('h','omega_b','omega_cdm','A_s','n_s','tau_reio')},
                  config={k:v for k,v in c.items() if k!='root'},binary_sha=sha(exe),key=key)
    if env:result['history']=read(folder/'history/history.json')
    if final:
        assert level=='locked'
        result['native_directory']=str(folder)
    dump(save,result)
    if not final:shutil.rmtree(folder)
    return result

