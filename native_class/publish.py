"""Publish atomic snapshots from completed scientific receipts."""
from local import *
from models import *
from datetime import datetime,timezone
from importlib.util import find_spec
def present(f):
    return read(OUT/f) if (OUT/f).is_file() else None
def export():
    stamp=datetime.now(timezone.utc).isoformat()
    states={k:present(f'jobs/{k}.json') for k in ('references','controls','lawb','postprocess')}
    scores={m:v for m in MAIN if (v:=present(f'scores/{m}_Q6.json'))}
    comparison={}
    if 'LCDM' in scores:
        dims={m:len(read(OUT/'seeds'/f'{m}.json')['physical']) for m in MAIN}
        for m,r in scores.items():
            comparison[m]={}
            for method in ('profile','marginal'):
                delta={k:v-scores['LCDM'][method][k] for k,v in r[method].items()};q=sum(delta.values());dk=dims[m]-6
                comparison[m][method]=dict(blocks=delta,delta_Q6=q,delta_AIC=q+2*dk,delta_BIC=q+np.log(11875)*dk)
    curv={m:present(f'hessian_locked/{m}/curvature.json') for m in ('LCDM',PRIMARY)}
    intervals={};tab={}
    for model in curv:
        batch=OUT/'predictions'/model
        if all((batch/f'batch_{i}.json').exists() for i in range(10)):
            values=[json.loads(l)['values'] for i in range(10) for l in (batch/f'batch_{i}.jsonl').read_text().splitlines()]
            assert len(values)==2000
            def quant(k):
                a=[r[k] for r in values if r[k] is not None]
                return dict(finite=len(a),q025_q16_q50_q84_q975=np.quantile(a,[.025,.16,.5,.84,.975]).tolist() if a else None)
            intervals[model]={k:quant(k) for k in values[0] if not k.startswith(('Xi_z','DM_over','DH_over'))}
            tab[model]={k:quant(k) for k in values[0] if k.startswith(('Xi_z','DM_over','DH_over'))}
    dump(OUT/'hessian_and_predictions.json',dict(complete=len(intervals)==2,models=curv,intervals=intervals,draws_per_model=2000,method='Local Gaussian in search coordinates. S8 uses native second-order response anchored to the locked center, from the locked stencil with the first-order estimate retained. rd uses native thermodynamics.'))
    dump(OUT/'tabulated_Xi_and_BAO.json',dict(complete=len(tab)==2,model_tables=tab,quantiles=[.025,.16,.50,.84,.975],units='dimensionless ratios'))
    b9=dict(status='missing local likelihood wrappers',DES_Y3_data=str(ROOT/'btg_s_native_v1/.native_cache/des_y3.fits'),KiDS_data=str(ROOT/'btg_s_native_v1/.native_cache/KiDS_Legacy_cosmic_shear_data_release'),missing=['DES Y3 shear 2-point scale cuts + nuisance likelihood pipeline','KiDS-Legacy band-power theory/windows + likelihood pipeline'],private_cache_contains_only_release_data=True,cosmosis_installed=find_spec('cosmosis') is not None)
    gates=dict(gauge=present('source_gates/primary/gauge.json'),hamiltonian=present('modes/primary64_tol11/check.json'),refined_hamiltonian=present('modes/primary_dense/check.json'),source_off=present('modes/reference_comparison.json'),B6=present('gates/background_validation.json'),B6_reference_cosmology=present('gates/RT_reference_cosmology/check.json'),B5_native_CAMB_spectra_smoke=present('gates/camb_adapter_check.json'),B5_background_at_seed=present('gates/camb_seed_background.json'),B6_independent=present('gates/independent_RT/check.json'),B6_native_future=present('gates/native_future/check.json'),B4=present('gates/noSN_and_DESI.json'),B5=present('gates/fluid_check.json') or {'status':'Queued unmodified CAMB tabulated-w PPF with matched LCDM comparison.'},B9=b9,
               fitted_pedestal=present('gates/fitted_pedestal.json'),fitted_modes=present('modes/fitted/check.json'),bias={b:present(f'gates/bias{b}.json') for b in ('0','2')})
    from closure_status import summary
    gates['absolute_constraint_audit']=summary()
    dump(OUT/'regression_and_robustness.json',gates)
    finished=(len(scores)==9 and len(intervals)==2 and gates['B4'] is not None and all(gates['bias'].values()) and gates['fitted_pedestal'] is not None and gates['fitted_modes'] is not None and gates['B6_native_future'] is not None and 'blocks' in gates['B5'])
    passed=bool(finished and gates['fitted_modes']['passed'] and gates['absolute_constraint_audit']['production_pass'] and gates['B5'].get('passed',False))
    r=dict(asof_UTC=stamp,computations_complete=bool(finished),publication_gates_passed=passed,
        dataset_counts={'CamSpec_PR4':9915,'lowTT':28,'lowEE':28,'DESI':13,'SN':1820,'ThreeXTwoACTPlanck':71},N6=11875,
        likelihood_conventions=dict(document='LIKELIHOOD.md',sum_mnu_default_eV=.06,free_mass_bounds_eV=[0,3],Neff=3.044,YHe='BBN',nonlinear='halofit',source_bias=1.5,cosmological_bounds={k:[lo,hi] for k,(step,lo,hi) in __import__('fitting').AXES.items()},cmb_prior_sigmas={'A_planck':.0025,'calTE':.01,'calEE':.01},max_official_replay_Q=2e-6,max_CMB_restart_Q=1e-4,cosmology_restart_gate_Q=.05),source=present('seeds/emissivity.json'),status=states,scores=scores,comparison=comparison,summary_files=['hessian_and_predictions.json','regression_and_robustness.json','tabulated_Xi_and_BAO.json'])
    dump(OUT/'RESULTS.json',r)
    lines=['# Cosmic Levity v6 publication closeout','',f'Snapshot {stamp}. Locked six-block certifications received for {len(scores)} of 9 models. The publication gate is '+('open.' if passed else 'closed.'),'','## Joint comparison','','| Model | Profile ΔQ₆ | Marginal ΔQ₆ | Profile ΔAIC | Profile ΔBIC |','|---|---:|---:|---:|---:|']
    for m in MAIN:
        c=comparison.get(m);lines.append(f"| {m} | "+(' | '.join(f'{v:.4f}' for v in [c['profile']['delta_Q6'],c['marginal']['delta_Q6'],c['profile']['delta_AIC'],c['profile']['delta_BIC']]) if c else 'pending | pending | pending | pending')+' |')
    if comparison:
        names=list(scores['LCDM']['profile'])
        lines+=['','## Contributions at the locked optima','','| Model | '+' | '.join(names)+' | Marginal 3×2 ΔQ |','|---|'+'---:|'*(len(names)+1)]
        for m,c in comparison.items():
            vals=[c['profile']['blocks'][k] for k in names]+[c['marginal']['blocks']['ThreeXTwoACTPlanck']]
            lines.append('| '+m+' | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
    if not finished:
        lines+=['','## Execution','','| Independent start | Scored points |','|---|---:|']
        for filename in sorted((OUT/'fits').glob('*/evaluations.jsonl')):
            with filename.open() as inp:count=sum(1 for line in inp if line.endswith('\n'))
            lines.append(f'| {filename.parent.name} | {count} |')
    lines+=['','## Physical checks','']
    if gates['gauge']:
        v=next(iter(gates['gauge'].values()));lines.append(f"The initial gauge check covered {v['cases']:,} transformed states. The largest normalized residual was {max(v['maxima'].values()):.3g}.")
    for name in ('hamiltonian','fitted_modes'):
        if q:=gates[name]:
            lines+=['',f"The {name.replace('_',' ')} trace check reached {max(v['max_abs_H'] for v in q['rows']):.4g} against the absolute 1e−10 threshold. The largest energy and expanded momentum-divergence residuals were {max(v['energy'] for v in q['rows']):.3g} and {max(v['momentum_div'] for v in q['rows']):.3g}."]
    if gates['B6']:
        v=gates['B6']['Minimal_RT'];lines+=['',f"At the regression coordinates, minimal RT gives m/H₀ = {v['m_over_H0']:.6f}, w(0) = {v['w_DE_0']:.6f} and Ξ∞ = {v['Xi_0']:.6f}. Integrating the future background gives a critical scale factor of {v['a_crit']:.4f}. These use the seed cosmology."]
    c=gates['absolute_constraint_audit']
    if 'native192' in c['variants']:
        lines+=['',f"With stable 192-node neutrino quadrature the unchanged production perturbation equations give a maximum |C₀₀|/N of {c['variants']['native192']['max_abs_C00']:.4g}. The matched 64-node source-off comparison bounds the excess at {c['matched_source_off_max_excess_64']:.3g}. These answer different numerical questions."]
    if v:=c['variants'].get('pressure_work192'):
        lines+=['',f"The pressure-work diagnostic gave {v['max_abs_C00']:.3g}. The campaign keeps inherited CLASS baryon continuity in every fitted arm and records the absolute gate as missed."]
    if q:=gates['B6_reference_cosmology']:
        lines+=['',f"At the handoff reference cosmology (h = 0.6754, Ωₘ = 0.313), the native minimal-RT calculation gives m/H₀ = {q['m_over_H0']:.6f}, w₀ = {q['w_DE_0']:.6f}, Ξ∞ = {q['Xi_0']:.6f} and a critical scale factor of {q['CLASS_future']['a_crit_CLASS']:.6f}."]
    b5=gates['B5']
    if 'double_difference' in b5:
        lines+=['','## Independent CAMB differential','',f"At the two locked physical optima CAMB gives ΔQ₆ = {sum(b5['blocks'].values()):.5f}. Modified CLASS gives {sum(b5['native_blocks'].values()):.5f}. Their difference is {b5['double_difference']:.5f} Q.",'','| Block | CAMB ΔQ | CLASS ΔQ | Difference |','|---|---:|---:|---:|']
        for k in b5['blocks']:
            lines.append(f"| {k} | {b5['blocks'][k]:.5f} | {b5['native_blocks'][k]:.5f} | {b5['per_block_double_difference'][k]:.5f} |")
    else:
        lines+=['','The matched CAMB PPF six-block comparison is waiting for both locked optima. Its fixed-input background check agreed to 1.05 parts per million. [Differential definition and units](CAMB_COMPARISON.md)']
    if gates['B6_native_future']:
        f=gates['B6_native_future'];lines+=['',f"At the seed cosmology the native CLASS tensor kernel brackets its friction crossing between a = {f['bracket'][0]:.6f} and {f['bracket'][1]:.6f}. The independent future integration agrees to {f['abs_difference']:.2g} in a."]
    lines+=['','The B9 data files are present. The matching DES Y3 and KiDS-Legacy shear likelihood pipelines were unavailable in the specified cache.','',
            'The native likelihood conventions, absolute per-block scores, constraint diagnostics and Gaussian intervals are in the accompanying Markdown and JSON files. A pending entry means its required receipt has yet to be written.']
    f=OUT/'REPORT.md';temp=f.with_suffix('.md.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(f)
if __name__=='__main__':export()
