"""Build isolated QuadCap_RT perturbation binary pert_engine/qb_class_quadcap directly from mochi_class_public.

Works standalone inside the public repository with zero external directory dependencies:
  MOCHI_CLASS_DIR=/path/to/mochi_class_public python native_class/k6_quadcap/build_quadcap_pert_engine.py

Adds pars[3] == 10 implementing the exact synchronous-gauge linear perturbation of:
  1. Pure-Metric Quadratic Horizon Capacitor (QuadCap_RT):
       G_{mu nu} - M_RT^2 [ -g_{mu nu} chi(P) + nabla_mu S_nu + nabla_nu S_mu
                            - beta_1 (S_mu S_nu - g_{mu nu} S_alpha S^alpha) ] = 8 pi G T_{mu nu}^{mat}
     with beta_1 = 2 M_RT^2 * inv_cap, inv_cap = pars[5] = 1 / |delta_{M,cap}|.
     (Setting inv_cap = 0 reproduces bare RT pars[3] == 9 identically.)
  2. Exact covariant critically damped Cattaneo PDE for P with appended Hermite pFbar' channel.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent
REPO = NATIVE.parent
D = HERE / 'pert_engine'
D.mkdir(exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def replace_once(s: str, a: str, b: str) -> str:
    assert s.count(a) == 1, f'Needle not unique ({s.count(a)}): {a[:80]}'
    return s.replace(a, b)


def find_mochi_src() -> Path:
    env_dir = os.environ.get('MOCHI_CLASS_DIR')
    cands = ([Path(env_dir)] if env_dir else []) + [
        REPO / 'external/mochi_class_public',
        REPO.parent / 'external/mochi_class_public',
    ]
    for c in cands:
        if (c / 'source/perturbations.c').is_file() and (c / 'build').is_dir():
            return c.resolve()
    raise FileNotFoundError(
        'Could not locate built mochi_class_public checkout. Set MOCHI_CLASS_DIR=/path/to/mochi_class_public '
        '(see native_class/BUILD_CLASS.md).'
    )


def compile_unit(src_dir: Path, name: str, text: str, cpp: bool = False) -> Path:
    f = D / f'{name}.c'
    f.write_text(text)
    o = D / f'{name}{".opp" if cpp else ".o"}'
    cc = os.environ.get('CXX', 'clang++') if cpp else os.environ.get('CC', 'clang')
    inc = [NATIVE, src_dir / 'include', src_dir / 'gravity_smg/include', *(src_dir / 'external').glob('*')]
    flags = ['-O2', '-DHYREC', '-DHI_CLASS_PATH', f'-D__CLASSDIR__="{src_dir}"', *['-I' + str(x) for x in inc if x.is_dir()]]
    extra = ['-x', 'c++', '-std=c++11', '-Wno-writable-strings'] if cpp else []
    subprocess.run([cc, *extra, *flags, '-w', '-c', str(f), '-o', str(o)], check=True)
    return o


def link_exe(src_dir: Path, name: str, mods: dict) -> Path:
    cxx = os.environ.get('CXX', 'clang++')
    obj = {f.name: f for f in (src_dir / 'build').iterdir() if f.suffix in ('.o', '.opp')}
    objects = obj | mods
    exe = D / name
    subprocess.run([cxx, *map(str, objects.values()), '-o', str(exe)], check=True)
    return exe


def main():
    src_dir = find_mochi_src()

    # 1. Patch input.c
    s_in = (src_dir / 'source/input.c').read_text()
    anchor = '  /* ** END OF BUDGET EQUATION ** */'
    s_in = replace_once(s_in, anchor, '''  if(getenv("RT_BIND_TABLE")){
      class_test(!flag1 || param1!=0 || pba->Omega0_k!=0,pba->error_message,"RT requires explicit zero Lambda and flat space");
      pba->Omega0_lambda=0.;pba->Omega0_fld=0.; /* flat closure is supplied by RT */
    }
''' + anchor)
    inp_o = compile_unit(src_dir, 'quadcap_input', s_in, cpp=False)

    # 2. Patch background.c
    s_bg = (src_dir / 'source/background.c').read_text()
    pos = s_bg.index('  if (pba->has_fld == _TRUE_)', s_bg.index('rho_de += pvecback[pba->index_bg_rho_lambda]'))
    s_bg = '#include "table.h"\n' + s_bg[:pos] + '''  if(getenv("RT_BIND_TABLE")){
      Track r=track(a);rho_tot+=r.v[4];p_tot+=r.v[5];rho_de+=r.v[4];dp_dloga+=r.pn;
    }
''' + s_bg[pos:]
    bg_o = compile_unit(src_dir, 'quadcap_background', s_bg, cpp=False)

    # 3. Patch perturbations.c with RT auxiliary variables, tensor friction, and pars[3] == 10 QuadCap_RT
    s = (src_dir / 'source/perturbations.c').read_text()
    anchor = '    class_define_index(ppv->index_pt_delta_cdm,pba->has_cdm,index_pt,1); /* cdm density */'
    s = replace_once(s, anchor, anchor + '\n    if(getenv("RT_BIND_TABLE"))index_pt+=6;')
    anchor = '''        ppv->y[ppv->index_pt_delta_cdm] =
          ppw->pv->y[ppw->pv->index_pt_delta_cdm];'''
    s = replace_once(s, anchor, anchor + '\n        if(getenv("RT_BIND_TABLE"))for(int j=1;j<=6;j++)ppv->y[ppv->index_pt_delta_cdm+j]=ppw->pv->y[ppw->pv->index_pt_delta_cdm+j];')

    rt_state_fn = '''static Tangent rt_state(struct background *ba,struct perturbations_workspace *pw,const double *y,
        double k,double hp,double alpha,Epoch *epoch,Mode *mode){
      double *pb=pw->pvecback;double a=pb[ba->index_bg_a],h=a*pb[ba->index_bg_H];Track r=track(a);
      Epoch b={a,h,h*h+a*pb[ba->index_bg_H_prime],r.v[0],r.v[1],r.v[2],r.v[3],r.w,r.wn,
           pb[ba->index_bg_rho_b],pars[4],pars[5],response(r.v[0],pars[6],pars[7],pars[8],pars[9],pars[10],pars[3]==3)};
      const double *v=y+pw->pv->index_pt_delta_cdm+1;
      Mode m={v[0],v[1]*U100,v[2]/U100,v[3],v[4]/(U100*U100),v[5]/U100};
      if(epoch)*epoch=b;if(mode)*mode=m;
      double tb=y[pw->pv->index_pt_theta_b];
      Tangent t=rt_rhs(b,m,k,y[pw->pv->index_pt_delta_b],tb,hp,alpha,rtbias);
      if(pars[3]==6){
        double rho=pb[ba->index_bg_rho_tot],p=pb[ba->index_bg_p_tot];
        t.upp+=qb_density_term(b,k,tb,pw->delta_rho,rho,p);
      }
      if(pars[3]==7)t.upp+=3*a*a*(pw->delta_rho-3*pw->delta_p);
      if(pars[3]==10){
        /* Exact covariant synchronous-gauge linearization of QuadCap_RT + Cattaneo P.
           pars[5]  = inv_cap = 1 / |delta_{M,cap}| (0.0 reproduces bare RT pars[3]==9 identically).
           pars[9]  = 0 (Fisher) or 1 (Shannon).
           pars[10] = 0 (full covariant), 1 (no delta Theta), 2 (homog: delta P = 0, QuadCap delta S active). */
        static double *pfp_force = NULL;
        static int pfp_loaded = 0;
        if(!pfp_loaded){
          FILE *fp_pfp = fopen(getenv("RT_BIND_TABLE"), "rb");
          size_t n_hdr = (size_t)pars[0];
          size_t n_pfp = (2 * n_hdr + 1) * 2;
          long offset = (long)((11 + n_hdr * 24 + n_pfp) * sizeof(double));
          if(!fp_pfp || fseek(fp_pfp, offset, SEEK_SET) != 0){
            fprintf(stderr, "ERROR: table.bin missing appended pFbarp Hermite block for pars[3]==10\\n");
            abort();
          }
          pfp_force = (double*)calloc(n_pfp, sizeof(double));
          if(!pfp_force || fread(pfp_force, sizeof(double), n_pfp, fp_pfp) != n_pfp){
            fprintf(stderr, "ERROR: failed to read pFbarp Hermite block from table.bin\\n");
            abort();
          }
          fclose(fp_pfp);
          pfp_loaded = 1;
        }
        double Pbar = b.U, Pbarp = b.Up;
        double fp = 0.0, fpp = 0.0;
        if(pars[9] > 0.5){
          double pc = Pbar < 1e-9 ? 1e-9 : (Pbar > 1.0 - 1e-9 ? 1.0 - 1e-9 : Pbar);
          double inv4ln2 = 1.0 / (4.0 * log(2.0));
          fp = log((1.0 - pc) / pc) * inv4ln2;
          fpp = -inv4ln2 / (pc * (1.0 - pc));
        } else {
          fp = 1.0 - 2.0 * Pbar;
          fpp = -2.0;
        }
        int homog_mode = (pars[10] > 1.5);
        double df  = homog_mode ? 0.0 : (fp * m.u);
        double dfp = homog_mode ? 0.0 : (fpp * Pbarp * m.u + fp * m.up);
        double k2 = k*k, a2 = a*a, mm = b.m2 / 9.0;
        double inv_cap = pars[5];
        double phi = (h > 0.0) ? (-b.m2 * b.W * inv_cap / (3.0 * h)) : 0.0;
        double hPhi_p = -(b.m2 * inv_cap / 3.0) * b.Wp;

        double rc = pb[ba->index_bg_rho_cdm], rb = pb[ba->index_bg_rho_b], rm = rc + rb;
        double dc = y[pw->pv->index_pt_delta_cdm], db = y[pw->pv->index_pt_delta_b];
        double tm = (rm > 0.) ? (rb * tb / rm) : tb;
        double Dm = (rm > 0.) ? (rc*dc + rb*(db + 3.*h*tb/k2)) / rm : (db + 3.*h*tb/k2);

        double bg_lag36 = 0.0;
        double pFbarp = 0.0;
        double x_tab = (log(a) - pars[1]) / pars[2];
        if(x_tab >= 0.0){
          int n_tab = (int)pars[0];
          int it = (int)fmin(floor(x_tab), n_tab - 1);
          double dh = fmin(1.0, x_tab - it) * pars[2];
          const double *cc = coeff + it * 24;
          double dPbarp_dN = (3.0*cc[1]*dh + 2.0*cc[7])*dh + cc[13];
          bg_lag36 = -h * (dPbarp_dN + 11.0 * Pbarp);
          int ip = (int)fmin(floor(x_tab * 2.0), 2 * n_tab - 1);
          double tp = fmin(1.0, 2.0 * x_tab - ip), dtp = 0.5 * pars[2];
          const double *sp = pfp_force + ip * 2;
          double d_p = sp[2] - sp[0], c2_p = 3.0*d_p - dtp*(2.0*sp[1] + sp[3]), c3_p = -2.0*d_p + dtp*(sp[1] + sp[3]);
          pFbarp = sp[0] + tp*(dtp*sp[1] + tp*(c2_p + tp*c3_p));
        }
        double dTheta_Theta = (pars[10] < 0.5 && h > 0.0) ? ((0.5 * hp + tm) / (3.0 * h)) : 0.0;
        double dpF = b.w * Dm + pFbarp * (tm / k2);

        t.dr    = mm * (df + 2.*(m.vp - h*m.v)/a2);
        t.dp    = -mm * (df + (2.*h*(1. - 2.*phi)*m.v + 2.*k2*m.s/3. + hp*b.W/3.)/a2);
        t.mom   = mm * k2 / a2 * (m.v + m.sp - 2.*h*(1. - phi)*m.s);
        t.shear = 4.*mm * k2 / (3.*a2) * (m.s + alpha*b.W);
        if(homog_mode){
          t.upp = -11.*h*m.up - (k2 + 36.*h*h)*m.u;
        } else {
          t.upp = -11.*h*m.up - (k2 + 36.*h*h)*m.u - 0.5*hp*Pbarp
                  + 36.*h*h*dpF
                  - dTheta_Theta * (9.*h*Pbarp + 2.0*bg_lag36);
        }
        t.vpp = (b.hp + (4. - 6.*phi)*h*h)*m.v - a2*dfp/2.
                - k2*(m.v + m.sp - 2.*h*(2. - phi)*m.s)/2.
                - (b.Wp - (3. - phi)*h*b.W)*hp/2.;
        t.spp = (2.*b.hp - 2.*hPhi_p + 4.*h*h*(1. - phi) - 2.*k2)*m.s
                - 2.*h*phi*m.sp - m.vp - 4.*(1. - phi)*h*m.v - a2*df
                - (hp + 4.*k2*alpha)*b.W/3.;
      }
      return t;
    }

'''
    s = replace_once(s, 'int perturbations_einstein(', rt_state_fn + 'int perturbations_einstein(')

    anchor = '        /* first equation involving total density fluctuation (not only _smg) */'
    s = replace_once(s, anchor, '''        if(getenv("RT_BIND_TABLE")){
          Tangent t=rt_state(pba,ppw,y,k,0,0,NULL,NULL);
          ppw->delta_rho+=t.dr;ppw->rho_plus_p_theta+=t.mom;
        }
''' + anchor)
    pos = s.index('        /* eventually, infer radiation streaming approximation for', s.index(anchor))
    s = s[:pos] + '''        if(getenv("RT_BIND_TABLE"))ppw->delta_p+=rt_state(pba,ppw,y,k,ppw->pvecmetric[ppw->index_mt_h_prime],0,NULL,NULL).dp;
''' + s[pos:]
    anchor = '        /* fourth equation involving total shear */'
    idx = s.index(anchor, s.index('/* Here we are storing deviations'))
    s = s[:idx] + '''        if(getenv("RT_BIND_TABLE"))ppw->rho_plus_p_shear+=rt_state(pba,ppw,y,k,ppw->pvecmetric[ppw->index_mt_h_prime],ppw->pvecmetric[ppw->index_mt_alpha],NULL,NULL).shear;
''' + s[idx:]
    anchor = '        dy[pv->index_pt_delta_cdm] = -metric_continuity; /* cdm density */'
    s = replace_once(s, anchor, anchor + '''
        if(getenv("RT_BIND_TABLE")){
          double *dv=dy+pv->index_pt_delta_cdm+1;Mode m;
          Tangent t=rt_state(pba,ppw,y,k,pvecmetric[ppw->index_mt_h_prime],pvecmetric[ppw->index_mt_alpha],NULL,&m);
          dv[0]=m.up;dv[1]=t.upp/U100;dv[2]=m.vp*U100;dv[3]=t.vpp;
          dv[4]=m.sp*U100*U100;dv[5]=t.spp*U100;
          if(ppt->get_h_from_trace)dy[pv->index_pt_h_prime_from_trace]=pvecmetric[ppw->index_mt_h_prime_prime];
        }''')
    s = replace_once(
        s,
        '-2.*a_prime_over_a*y[ppw->pv->index_pt_gwdot]-(k2+2.*pba->K)*y[ppw->pv->index_pt_gw]+ppw->gw_source',
        'levity_tensor_rhs(a,a_prime_over_a,k2+2.*pba->K,y[ppw->pv->index_pt_gw],y[ppw->pv->index_pt_gwdot],ppw->gw_source,getenv("RT_BIND_TABLE")!=NULL)',
    )
    s = '#include "table.h"\n#include "tensor.h"\n' + s
    pert_o = compile_unit(src_dir, 'quadcap_perturbations', s, cpp=True)

    exe_quadcap = link_exe(src_dir, 'qb_class_quadcap', {'input.o': inp_o, 'background.o': bg_o, 'perturbations.opp': pert_o})
    exe_gr = link_exe(src_dir, 'gr_class', {})
    meta = dict(
        qb_class_quadcap_sha256=sha256_file(exe_quadcap),
        gr_class_sha256=sha256_file(exe_gr),
        upstream_commit='2b0b16e4601effe416714ad330d2ee8cad289e4c',
    )
    (D / 'qb_class_quadcap.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'Built {exe_quadcap} (sha={meta["qb_class_quadcap_sha256"][:16]}) and {exe_gr} cleanly!', flush=True)


if __name__ == '__main__':
    main()
