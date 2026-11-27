"""Schedule dependent checks as cores free up. Publish partial and final evidence."""
import os,sys,time,json,subprocess,fcntl,traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PYTHON=sys.executable
def command(spec):
    t,*args=spec
    if t=='assist':
        from run_v6 import task
        task(*args)
    elif t=='stencil':
        from hessian_locked import point
        point(args[0],tuple(map(int,args[1].split('_'))))
    elif t=='invert':
        from hessian_locked import assemble
        assemble(args[0])
    elif t=='draw':
        from predictions import batch
        batch(args[0],int(args[1]))
    elif t=='bias':
        from robustness import bias
        bias(args[0])
    elif t=='fit_modes':
        from robustness import fitted_modes
        fitted_modes()
    elif t=='noSN':
        from robustness import no_sn
        no_sn()
    elif t=='w_export':
        from robustness import tabulate_eos
        tabulate_eos()
    elif t=='fluid':
        from fluid_check import run
        run()
    else:raise ValueError(spec)
def initialize_worker():
    os.environ['LEVITY_WORKER']=f'post_{os.getpid()}'
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
def run():
    from hessian import TARGETS,stencil,index_name
    from local import dump,read
    from models import PRIMARY
    import publish,importlib
    root=ROOT/'jobs/post';root.mkdir(exist_ok=True)
    with (root/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deps={}
        def add(spec,files=(),tasks=()):deps[spec]=(list(files),list(tasks))
        q=ROOT/'scores'/f'{PRIMARY}_Q6.json'
        for b in ('0','2'):add(('bias',b),[q])
        add(('fit_modes',),[q]);add(('w_export',),[q])
        if (ROOT/'fluid_check.py').exists():add(('fluid',),[q,ROOT/'scores/LCDM_Q6.json'],[('w_export',)])
        add(('noSN',),[ROOT/'scores'/f'{m}_{s}.json' for m in TARGETS for s in ('Q6','noSN')])
        for model in TARGETS:
            points=[]
            for k in stencil(model):
                s=('stencil',model,index_name(k));points.append(s);add(s,[ROOT/'scores'/f'{model}_Q6.json'])
            s=('invert',model);add(s,tasks=points)
            for b in range(10):add(('draw',model,str(b)),tasks=[s])
        def path(s):return root/(('locked__' if s[0] in ('stencil','invert','draw') else '')+'__'.join(s)+'.json')
        done={s for s in deps if path(s).is_file()};failed={};active={}
        pool=ProcessPoolExecutor(max_workers=6,initializer=initialize_worker)
        while True:
            for s,future in list(active.items()):
                if not future.done():continue
                del active[s]
                try:future.result()
                except Exception:
                    failed[s]=traceback.format_exc()
                    (root/('__'.join(s)+'.log')).write_text(failed[s])
                else:dump(path(s),dict(task=s,success=True));done.add(s)
            pools=[read(ROOT/'jobs'/f'{g}.json') for g in ('references','lawb','controls')]
            # Reserve each fit pool's full concurrency while it has work remaining.
            capacity=6-sum(n for n,p in zip((4,1,1),pools) if p['active'] or p['pending'])
            available=[s for s,(files,tasks) in deps.items() if s not in done|set(active)|set(failed) and all(f.exists() for f in files) and all(t in done for t in tasks)]
            supplemental=[]
            if capacity and capacity<6:
                # Share free cores with untouched independent starts. Each task has
                # a receipt lock also acquired by its original scheduling group.
                running=set().union(*(set(group['active']) for group in pools))
                for group in pools:
                    for spec in reversed(group['pending']):
                        t=('assist',*spec)
                        if spec[0]!='fit' or '/'.join(spec) in running or t in active or t in failed:continue
                        if not (ROOT/'jobs'/('_'.join(spec)+'.json')).is_file():
                            supplemental.append(t)
            for s in (supplemental+available)[:max(0,capacity-len(active))]:
                active[s]=pool.submit(command,s)
            pending=set(deps)-done-set(active)-set(failed)
            dump(ROOT/'jobs/postprocess.json',dict(active=sorted('/'.join(s) for s in active),done=len(done),pending=len(pending),failed={'/'.join(s):c for s,c in failed.items()}))
            importlib.reload(publish).export()
            if capacity==6 and not active and not available:break
            time.sleep(45)
        pool.shutdown(wait=True)
if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='job':command(sys.argv[2:])
    else:run()
