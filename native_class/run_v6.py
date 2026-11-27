"""Run isolated native work units, certifying only matched independent optima."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys,fcntl,time,subprocess,traceback,json
ROOT=Path(__file__).resolve().parent
GR=('LCDM','CPL','Mirage','Thawing','LCDM_freeMnu')
def task(action,model,subset,start):
    tag='_'.join((action,model,subset,start))
    with (ROOT/'jobs'/(tag+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (ROOT/'jobs'/(tag+'.json')).is_file():return
        work(action,model,subset,start)
    if action=='fit' and all((ROOT/'jobs'/f'fit_{model}_{subset}_{name}.json').exists() for name in ('first','second')):
        try:
            task('certify',model,subset,'matched')
        except Exception:
            # Preserve the valid fit. The supervisor can resume certification from its receipts.
            (ROOT/'jobs'/f'early_certify_{model}_{subset}.err').write_text(traceback.format_exc())
    if action=='certify' and subset=='Q6' and model in ('LCDM','Levity_QB_Live'):
        if all((ROOT/'scores'/f'{m}_Q6.json').exists() for m in ('LCDM','Levity_QB_Live')):
            try:
                from fluid_check import run as compare
                compare()
            except Exception:
                (ROOT/'jobs'/'early_CAMB_comparison.err').write_text(traceback.format_exc())
def work(action,model,subset,start):
    from local import OUT,read,dump
    from fitting import fit,steps,names
    dest=OUT/'jobs'/f'{action}_{model}_{subset}_{start}.json'
    if action=='fit':
        result=fit(model,start,subset)
    elif action=='certify':
        from likelihood import evaluate
        rows=[read(OUT/'fits'/f'{model}_{subset}_{i}'/'optimizer.json') for i in ('first','second')]
        if not all(r['converged'] for r in rows):raise ArithmeticError('Unconverged cosmology start')
        spread=abs(rows[0]['best']['Q']-rows[1]['best']['Q'])
        original_spread=spread
        polish_rounds=[]
        if spread>=.05:
            for n in range(2):
                options=[fit(model,f'{tag}_polish{n+1}',subset,warm=row['best']['physical']) for tag,row in zip(('first','second'),rows)]
                rows=[min((new,old),key=lambda r:r['best']['Q']) for new,old in zip(options,rows)]
                spread=abs(rows[0]['best']['Q']-rows[1]['best']['Q'])
                polish_rounds.append(dict(spread=spread,objectives=[r['best']['Q'] for r in rows]))
                if spread<.05:break
        center=min(rows,key=lambda r:r['best']['Q'])['best']['physical']
        selection=dict(original_spread=original_spread,polish_rounds=polish_rounds,physical=center,spread=spread,matched=spread<.05,starts=[r['best'] for r in rows],subset=subset)
        dump(OUT/'fits'/f'{model}_{subset}.json',selection)
        if spread>=.05:raise ArithmeticError(f'Independent starts differ by {spread} Q')
        r=evaluate(model,center,'locked',final=subset=='Q6')
        dump(OUT/'scores'/f'{model}_{subset}.json',dict(r,subset=subset,selected_Q=sum(v for k,v in r['profile'].items() if subset=='Q6' or k!='SN')))
        result=selection
    else:raise ValueError(action)
    dump(dest,result)
def run(models,label,workers):
    todo=[('fit',m,subset,s) for subset in ('Q6','noSN') for s in ('first','second') for m in models if subset=='Q6' or m in ('LCDM','Levity_QB_Live')]
    todo.extend(('certify',m,q,'matched') for a,m,q,s in todo.copy() if s=='first')
    active={};done=set();failed={}
    with (ROOT/'jobs'/(label+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while todo or active:
            for spec,(proc,log) in list(active.items()):
                if proc.poll() is None:continue
                log.close();del active[spec]
                if proc.returncode:failed[spec]=proc.returncode
                else:done.add(spec)
            for spec in list(todo):
                if len(active)>=workers:break
                a,m,q,s=spec
                if a=='certify':
                    deps={('fit',m,q,x) for x in ('first','second')}
                    if deps.intersection(failed):todo.remove(spec);failed[spec]='blocked by fit';continue
                    if not deps<=done:continue
                tag='_'.join(spec);todo.remove(spec)
                if (ROOT/'jobs'/(tag+'.json')).exists():done.add(spec);continue
                log=(ROOT/'jobs'/(tag+'.log')).open('a')
                proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'task',*spec],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,LEVITY_WORKER=tag))
                active[spec]=(proc,log)
            state=dict(done=sorted(done),active={'/'.join(s):p.pid for s,(p,l) in active.items()},failed={'/'.join(s):v for s,v in failed.items()},pending=todo)
            p=ROOT/'jobs'/(label+'.json');temp=p.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2));temp.replace(p)
            if active:time.sleep(3)
if __name__=='__main__':
    if sys.argv[1]=='task':task(*sys.argv[2:])
    else:run(sys.argv[4:],sys.argv[2],int(sys.argv[3]))
