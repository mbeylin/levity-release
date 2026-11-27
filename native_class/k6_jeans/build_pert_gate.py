"""Build isolated perturbation-gate binary pert_engine/qb_class_k6pert (strictly inside btg_levity_p2_k6_jeans/).

Adds pars[3] == 8 implementing Claude's exact algebraic peak-background-split closure:
  delta p(k, z) = [nu * f_1(nu) / 3] * Delta_m(k, z)
  delta F(k, z) = (1 - 2p) * delta p(k, z) = r.w * Delta_m(k, z)
  delta F'(k, z) = h * r.wn * Delta_m(k, z) + r.w * Delta_m'(k, z)
where r.w = dF/d(delta_L) and r.wn = d(r.w)/dN are read from table.bin's force array,
and Delta_m = (rho_c*delta_c + rho_b*(delta_b + 3*h*theta_b/k^2)) / (rho_c + rho_b) in CLASS synchronous gauge.
Leaves Paper 1 / locked qb_class completely untouched.
"""
import subprocess
from pathlib import Path
import sys
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(OUT))
from local import dump, sha

SRC = ROOT / 'external/mochi_class_public'
PUB = ROOT / 'btg_levity_v6_publication'
D = OUT / 'pert_engine'
D.mkdir(exist_ok=True)

def replace_once(s, a, b):
    assert s.count(a) == 1, f'Needle not unique ({s.count(a)}): {a[:80]}'
    return s.replace(a, b)

def main():
    s = (PUB / 'engine/v6_perturbations.c').read_text()
    needle = '''      if(pars[3]==7)t.upp+=3*a*a*(pw->delta_rho-3*pw->delta_p);
      return t;'''
    patch = '''      if(pars[3]==7)t.upp+=3*a*a*(pw->delta_rho-3*pw->delta_p);
      if(pars[3]==8){
        /* Claude Sec. 5 exact algebraic peak-background-split closure:
           df = dF_ddelta * Delta_m,  dfp = h * d(dF_ddelta)/dN * Delta_m + dF_ddelta * Delta_m' */
        double rc=pb[ba->index_bg_rho_cdm], rb=pb[ba->index_bg_rho_b], rm=rc+rb;
        double dc=y[pw->pv->index_pt_delta_cdm], db=y[pw->pv->index_pt_delta_b];
        double k2=k*k, a2=a*a, mm=b.m2/9.0;
        double Dm=(rm>0.) ? (rc*dc + rb*(db + 3.*h*tb/k2))/rm : db;
        double Dmp=-0.5*hp - ((rm>0.) ? (rb/rm)*tb : 0.);
        double df=b.w*Dm, dfp=h*b.wn*Dm + b.w*Dmp;
        t.dr=mm*(df+2.*(m.vp-h*m.v)/a2);
        t.dp=-mm*(df+(2.*h*m.v+2.*k2*m.s/3.+hp*b.W/3.)/a2);
        t.mom=mm*k2/a2*(m.v+m.sp-2.*h*m.s);
        t.shear=4.*mm*k2/(3.*a2)*(m.s+alpha*b.W);
        t.upp=0.;
        t.vpp=(b.hp+4.*h*h)*m.v-a2*dfp/2.-k2*(m.v+m.sp-4.*h*m.s)/2.-(b.Wp-3.*h*b.W)*hp/2.;
        t.spp=(2.*b.hp+4.*h*h-2.*k2)*m.s-m.vp-4.*h*m.v-a2*df-(hp+4.*k2*alpha)*b.W/3.;
      }
      return t;'''
    s = replace_once(s, needle, patch)
    src_f = D / 'k6_perturbations.c'
    src_f.write_text(s)
    obj_f = D / 'k6_perturbations.opp'
    inc = [PUB, SRC / 'include', SRC / 'gravity_smg/include', *(SRC / 'external').glob('*')]
    flags = ['-O2', '-DHYREC', '-DHI_CLASS_PATH', f'-D__CLASSDIR__="{SRC}"', *['-I' + str(x) for x in inc if x.is_dir()]]
    subprocess.run(['clang++', '-x', 'c++', '-std=c++11', '-Wno-writable-strings', *flags, '-w', '-c', str(src_f), '-o', str(obj_f)], check=True)
    obj = {f.name: f for f in (SRC / 'build').iterdir() if f.suffix in ('.o', '.opp')}
    mods = {'input.o': PUB / 'engine/input.o', 'background.o': PUB / 'engine/background.o', 'perturbations.opp': obj_f}
    objects = obj | mods
    exe = D / 'qb_class_k6pert'
    subprocess.run(['clang++', *map(str, objects.values()), '-o', str(exe)], check=True)
    dump(D / 'qb_class_k6pert.json', dict(binary_sha=sha(exe)))
    print(f'Built {exe} cleanly! sha={sha(exe)[:16]}', flush=True)

if __name__ == '__main__':
    main()
