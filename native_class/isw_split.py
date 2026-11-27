"""Separate the low-multipole split diagnostics from the full likelihood configuration."""
from local import *

SOURCES={'full':'tsw,eisw,lisw,dop,pol','off':'tsw,eisw,dop,pol','late':'lisw'}
AUDIT=OUT/'isw_split_validation'
def split_config(base,kind,fast):
    cfg=dict(base,temperature_contributions=SOURCES[kind],early_late_isw_redshift=50)
    if not fast:return cfg
    if kind not in ('off','late'):raise ValueError('Only ISW split spectra have a fast configuration')
    for key in ('non linear','P_k_max_1/Mpc','k_per_decade_for_pk','z_pk'):cfg.pop(key,None)
    cfg.update(output='tCl,lCl' if kind=='off' else 'tCl',l_max_scalars=500 if kind=='off' else 40,
               lensing='yes' if kind=='off' else 'no',**{'write background':'no','write thermodynamics':'no'})
    return cfg

def selected_config(base,kind):
    cfg=split_config(base,kind,kind=='late')
    if kind=='late':cfg['k_max_tau0_over_l_max']=157.5
    return cfg,('validated_full_k_coverage' if kind=='late' else 'locked_'+kind)
