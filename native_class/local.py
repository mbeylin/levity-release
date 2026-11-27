"""Read-only research inputs and a single writable native run root."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
SRC=ROOT/'external/mochi_class_public'
V1=ROOT/'btg_p3_native_v1'
V2=ROOT/'btg_p3_v2_native'
A=ROOT/'btg_nl_zero_lambda_v1'
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','CEL_NATIVE_THREADS'):os.environ[key]='1'
worker_threads=1
if worker_threads not in (1,2,3):raise ValueError('Invalid worker thread allocation')
for key in ('OMP_NUM_THREADS','CEL_NATIVE_THREADS'):os.environ[key]=str(worker_threads)
WORKER=OUT/'workers'/os.environ.get('LEVITY_WORKER',str(os.getpid()))
for key in ('MPLCONFIGDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR','TMPDIR'):
    f=WORKER/'cache'/key;f.mkdir(exist_ok=True,parents=True);os.environ[key]=str(f)
sys.dont_write_bytecode=True
import numpy as np
def read(f):return json.loads(f.read_text())
def dump(f,x):
    tmp=f.with_name(f.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item())+'\n');tmp.replace(f)
def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
def config(f):return dict(line.split(' = ',1) for line in f.read_text().splitlines() if ' = ' in line)
def settings():
    return dict(read(OUT/'seeds/grid.json')['cfg'],l_logstep=1.0001,transfer_neglect_late_source=400.5,
                tol_thermo_integration=3e-9,tol_perturbations_integration=3e-9,tol_background_integration=1e-12,background_Nloga=96000)
def execute(f,c,exe,env=None):
    assert OUT in f.resolve().parents
    if (env or {}).get('RT_BIND_MODES') and exe.name=='rt_class':
        raise ValueError('Use the trace-mode executable for evolved stress diagnostics')
    f.mkdir(parents=True,exist_ok=True);ini=f/'class.ini'
    cfg=dict(c,root=str(f/'run_'))
    ini.write_text('\n'.join(f'{k} = {v}' for k,v in cfg.items())+'\n')
    # Imported likelihood modules can reset OMP_NUM_THREADS after local.py loads.
    native_env=dict(os.environ,**(env or {}))
    native_env.update(OMP_NUM_THREADS=str(worker_threads),CEL_NATIVE_THREADS=str(worker_threads))
    dump(f/'execution.json',dict(omp_threads=worker_threads,binary=str(exe),rt_binding={k:v for k,v in (env or {}).items() if k in ('RT_BIND_BIAS','RT_BIND_TABLE')}))
    with (f/'class.log').open('w') as log:
        subprocess.run([str(exe),str(ini)],cwd=f,env=native_env,stdout=log,stderr=subprocess.STDOUT,check=True)

def params(pt='B6'):
    p=read(OUT/'seeds/references.json')['B6_b1']['physical']
    return dict(WM=p['wb']+p['wc'],WB=p['wb'],m2=p['m2'],U_sat=p['sat'],M_mem2=0.,p_sat=1.,alpha_V=0.,U_V=1.,p_V=1.)
