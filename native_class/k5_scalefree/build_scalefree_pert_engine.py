"""Build isolated Cosmic Levity v3.0 CLASS binary pert_engine/qb_class_scalefree directly from mochi_class_public.

Works standalone inside the public repository with zero external directory dependencies:
  MOCHI_CLASS_DIR=/path/to/mochi_class_public python native_class/k5_scalefree/build_scalefree_pert_engine.py

Implements the exact eight-variable synchronous-gauge perturbation system (Appendix A of the v3.0 paper):
  - sf_mode == 12 (promoted v3.0 five-parameter law):
      u_m^mu (nabla_mu - 3 A_mu) q + nabla_mu J_Q^mu
        = kappa (8 pi G rho_b / 3) (Theta R_{F,phys} / v_atom) chi(P) [u_m^mu nabla_mu P]_+
  - sf_mode == 11 (earlier constant-rate comparison law):
      u_m^mu nabla_mu q + (gamma/3) Theta q + nabla_mu J_Q^mu
        = kappa_b (8 pi G rho_b / 3) chi(P) [u_m^mu nabla_mu P]_+
  - Weyl-electric regulator c_E = pars[8] (default 0.25, subluminal speeds c_-^2 = 3/5, c_V^2 = 4/5)
  - Causal Maxwell-Cattaneo flux alpha_D = pars[9] (default 0.5, closing the coupled Jordan block)

Also links reference gr_class for direct absolute Poisson coupling validation.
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
    subprocess.run([cxx, *map(str, objects.values()), '-lpthread', '-o', str(exe)], check=True)
    return exe


def main():
    src_dir = find_mochi_src()

    # 1. Patch input.c
    s_in = (src_dir / 'source/input.c').read_text()
    anchor = '  /* ** END OF BUDGET EQUATION ** */'
    s_in = replace_once(s_in, anchor, '''  if(getenv("RT_BIND_TABLE")){
      class_test(!flag1 || param1!=0 || pba->Omega0_k!=0,pba->error_message,"RT requires explicit zero Lambda and flat space");
      pba->Omega0_lambda=0.;pba->Omega0_fld=0.; /* flat closure is supplied by Cosmic Levity */
    }
''' + anchor)
    inp_o = compile_unit(src_dir, 'scalefree_input', s_in, cpp=False)

    # 2. Patch background.c
    s_bg = (src_dir / 'source/background.c').read_text()
    pos = s_bg.index('  if (pba->has_fld == _TRUE_)', s_bg.index('rho_de += pvecback[pba->index_bg_rho_lambda]'))
    s_bg = '#include "table.h"\n' + s_bg[:pos] + '''  if(getenv("RT_BIND_TABLE")){
      Track r=track(a);rho_tot+=r.v[4];p_tot+=r.v[5];rho_de+=r.v[4];dp_dloga+=r.pn;
    }
''' + s_bg[pos:]
    bg_o = compile_unit(src_dir, 'scalefree_background', s_bg, cpp=False)

    # 3. Patch perturbations.c with 8 auxiliary perturbation slots (u, up, v, vp, s, sp, dq, psi_q) + sf_mode 11 & 12
    s = (src_dir / 'source/perturbations.c').read_text()
    anchor = '    class_define_index(ppv->index_pt_delta_cdm,pba->has_cdm,index_pt,1); /* cdm density */'
    s = replace_once(s, anchor, anchor + '\n    if(getenv("RT_BIND_TABLE"))index_pt+=8;')
    anchor = '''        ppv->y[ppv->index_pt_delta_cdm] =
          ppw->pv->y[ppw->pv->index_pt_delta_cdm];'''
    s = replace_once(s, anchor, anchor + '\n        if(getenv("RT_BIND_TABLE"))for(int j=1;j<=8;j++)ppv->y[ppv->index_pt_delta_cdm+j]=ppw->pv->y[ppw->pv->index_pt_delta_cdm+j];')

    rt_state_fn = '''static double *sf_pfp_force = NULL;
static double *sf_qbg_force = NULL;
static double *sf_wf_force  = NULL;
static double *sf_rfln_force = NULL;
static int sf_mode_cached = 0;
static pthread_once_t sf_table_once = PTHREAD_ONCE_INIT;
static void sf_table_init(void){
  FILE *fp_sf = fopen(getenv("RT_BIND_TABLE"), "rb");
  size_t n_hdr = (size_t)pars[0];
  size_t n_ch  = (2 * n_hdr + 1) * 2;
  long off_pfp = (long)((11 + n_hdr * 24 + n_ch) * sizeof(double));
  if(!fp_sf || fseek(fp_sf, off_pfp, SEEK_SET) != 0){
    fprintf(stderr, "ERROR: table.bin missing extra Hermite blocks for pars[3]==%g\\n", pars[3]);
    abort();
  }
  sf_pfp_force = (double*)calloc(n_ch, sizeof(double));
  sf_qbg_force = (double*)calloc(n_ch, sizeof(double));
  if(!sf_pfp_force || !sf_qbg_force ||
     fread(sf_pfp_force, sizeof(double), n_ch, fp_sf) != n_ch ||
     fread(sf_qbg_force, sizeof(double), n_ch, fp_sf) != n_ch){
    fprintf(stderr, "ERROR: failed to read pFbarp & qbg Hermite blocks from table.bin\\n");
    abort();
  }
  if(pars[3] == 12){
    sf_wf_force   = (double*)calloc(n_ch, sizeof(double));
    sf_rfln_force = (double*)calloc(n_ch, sizeof(double));
    if(!sf_wf_force || !sf_rfln_force ||
       fread(sf_wf_force, sizeof(double), n_ch, fp_sf) != n_ch ||
       fread(sf_rfln_force, sizeof(double), n_ch, fp_sf) != n_ch){
      fprintf(stderr, "ERROR: failed to read W_F & dln(R_F,phys)/dN Hermite blocks for pars[3]==12\\n");
      abort();
    }
  }
  fclose(fp_sf);
  sf_mode_cached = (int)pars[3];
}
static Tangent rt_state(struct background *ba,struct perturbations_workspace *pw,const double *y,
        double k,double hp,double alpha,Epoch *epoch,Mode *mode,double *dqp_out,double *psiqp_out){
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
      double dqp_local = 0.0;
      double psiqp_local = 0.0;
      if(pars[3]==11 || pars[3]==12){
        /* Exact covariant synchronous-gauge linearization (v3.0/v3.1 Appendix A, thread-safe):
             pars[3]==11: constant-rate scale-free comparison law
             pars[3]==12: promoted five-parameter Weyl-weight -3 atomic-velocity law (w_q = 3.0)
           with Weyl-electric regulator c_E = pars[8] (default 0.25), Maxwell-Cattaneo flux alpha_D = pars[9] (default 0.5),
           and explicit active/inactive charging indicator 1_{Pbar' > 0}. */
        pthread_once(&sf_table_once, sf_table_init);
        const double *pfp_force = sf_pfp_force;
        const double *qbg_force = sf_qbg_force;
        const double *wf_force  = sf_wf_force;
        const double *rfln_force = sf_rfln_force;
        const int sf_mode = sf_mode_cached;
        double Pbar = b.U, Pbarp = b.Up;
        double chi_bg = 4.0 * Pbar * (1.0 - Pbar);
        double chip_bg = 4.0 * (1.0 - 2.0 * Pbar);
        double k2 = k*k, a2 = a*a, mm = b.m2 / 9.0;
        double inv_cap = pars[5];
        double gamma_q = pars[6];
        double kappa_b = pars[7];
        double cE      = pars[8];
        double alpha_D = pars[9];
        int homog_mode = (pars[10] > 1.5);
        double phi = (h > 0.0) ? (-b.m2 * b.W * inv_cap / (3.0 * h)) : 0.0;
        double hPhi_p = -(b.m2 * inv_cap / 3.0) * b.Wp;

        double rc = pb[ba->index_bg_rho_cdm], rb = pb[ba->index_bg_rho_b], rm = rc + rb;
        double dc = y[pw->pv->index_pt_delta_cdm], db = y[pw->pv->index_pt_delta_b];
        double tm = (rm > 0.) ? (rb * tb / rm) : tb;
        double Dm = (rm > 0.) ? (rc*dc + rb*(db + 3.*h*tb/k2)) / rm : (db + 3.*h*tb/k2);

        double bg_lag36 = 0.0, pFbarp = 0.0, q_bg = 0.0, q_bg_N = 0.0, W_F = 1.0, dlnRF_dN = 0.0;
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
          const double *sq = qbg_force + ip * 2;
          double d_q = sq[2] - sq[0], c2_q = 3.0*d_q - dtp*(2.0*sq[1] + sq[3]), c3_q = -2.0*d_q + dtp*(sq[1] + sq[3]);
          q_bg = sq[0] + tp*(dtp*sq[1] + tp*(c2_q + tp*c3_q));
          q_bg_N = sq[1] + tp*(2.0*c2_q + 3.0*tp*c3_q) / dtp;
          if(sf_mode == 12){
            const double *sw = wf_force + ip * 2;
            double d_w = sw[2] - sw[0], c2_w = 3.0*d_w - dtp*(2.0*sw[1] + sw[3]), c3_w = -2.0*d_w + dtp*(sw[1] + sw[3]);
            W_F = sw[0] + tp*(dtp*sw[1] + tp*(c2_w + tp*c3_w));
            const double *sr = rfln_force + ip * 2;
            double d_r = sr[2] - sr[0], c2_r = 3.0*d_r - dtp*(2.0*sr[1] + sr[3]), c3_r = -2.0*d_r + dtp*(sr[1] + sr[3]);
            dlnRF_dN = sr[0] + tp*(dtp*sr[1] + tp*(c2_r + tp*c3_r));
          }
        }
        double dTheta_Theta = (pars[10] < 0.5 && h > 0.0) ? ((0.5 * hp + tm) / (3.0 * h)) : 0.0;
        double dpF = b.w * Dm + pFbarp * (tm / k2);

        /* 7th & 8th perturbation slots: dq = delta(Q/9), psi_q = a * nabla_mu J_Q^mu */
        double dq = homog_mode ? 0.0 : (v[6] * U100 * U100);
        double psi_q = homog_mode ? 0.0 : (v[7] * U100 * U100 * U100);
        if(!homog_mode && x_tab >= 0.0){
          double tap_q = 1.0;
          double dN_on = log(a) - pars[1];
          if(dN_on < 0.25){
            double tt = fmax(0.0, dN_on / 0.25);
            tap_q = tt * tt * tt * (10.0 - 15.0 * tt + 6.0 * tt * tt);
          }
          /* Active/inactive charging switch matching background max(0, P_N) and Appendix A */
          double active_sw = (Pbarp > 0.0) ? 1.0 : 0.0;
          double dq_comov = dq - (h * q_bg_N) * (tm / k2);
          double flux_term = 0.0;
          if(alpha_D > 0.0){
            flux_term = -psi_q;
            psiqp_local = -6.0 * h * psi_q + alpha_D * k2 * dq_comov;
          } else if(alpha_D < 0.0 && h > 0.0){
            flux_term = -(-alpha_D) * (k2 / (6.0 * h)) * dq_comov;
            psiqp_local = -6.0 * h * psi_q;
          }
          if(sf_mode == 11){
            dqp_local = -gamma_q * h * dq
                        + flux_term
                        - gamma_q * ((0.5 * hp + tm) / 3.0) * q_bg
                        + tap_q * active_sw * kappa_b * rb * (chi_bg * Pbarp * db + chip_bg * Pbarp * m.u + chi_bg * m.up);
          } else {
            /* Weyl-weight (-w_q, w_q = 3) derivative u^mu(nabla_mu - w_q A_mu)q with W_F = Theta*R_{F,phys}/v_atom */
            double dWF_WF = dTheta_Theta + (h * dlnRF_dN) * (tm / k2);
            double w_q = gamma_q;
            dqp_local = -w_q * h * phi * dq
                        + (w_q / 3.0) * b.m2 * m.v * q_bg
                        + flux_term
                        + tap_q * active_sw * kappa_b * rb * W_F * (chi_bg * Pbarp * (db + dWF_WF) + chip_bg * Pbarp * m.u + chi_bg * m.up);
          }
        }

        double df_eq  = dq / mm;
        double dfp_eq = dqp_local / mm;

        t.dr    = dq + mm * 2.*(m.vp - h*m.v)/a2;
        t.dp    = -dq - mm * (2.*h*(1. - 2.*phi)*m.v + 2.*k2*m.s/3. + hp*b.W/3.)/a2;
        t.mom   = mm * k2 / a2 * (m.v + m.sp - 2.*h*(1. - phi)*m.s);
        t.shear = 4.*mm * k2 / (3.*a2) * (m.s + alpha*b.W);
        if(homog_mode){
          t.upp = -11.*h*m.up - (k2 + 36.*h*h)*m.u;
        } else {
          t.upp = -11.*h*m.up - (k2 + 36.*h*h)*m.u - 0.5*hp*Pbarp
                  + 36.*h*h*dpF
                  - dTheta_Theta * (9.*h*Pbarp + 2.0*bg_lag36);
        }
        t.vpp = (b.hp + (4. - 6.*phi)*h*h)*m.v - a2*dfp_eq/2.
                - k2*(m.v + m.sp - 2.*h*(2. - phi)*m.s)/2.
                - (b.Wp - (3. - phi)*h*b.W)*hp/2.;
        t.spp = (2.*b.hp - 2.*hPhi_p + 4.*h*h*(1. - phi) - 2.*k2)*m.s
                - 2.*h*phi*m.sp - m.vp - 4.*(1. - phi)*h*m.v - a2*df_eq
                - (hp + 4.*k2*alpha)*b.W/3.;

        /* Weyl-electric regulator (c_E >= 0, E_nu = u_hat^alpha F_{alpha nu}):
           Leaves t.dr, t.dp, t.shear, tensor.h, and FLRW background identically unchanged. */
        if(cE > 0.0){
          t.mom += mm * k2 / a2 * cE * (m.sp - m.v);
          t.vpp += 0.5 * cE * k2 * (m.v - m.sp);
          t.spp  = (t.spp + cE * (m.vp + 2.0 * h * (m.v - m.sp))) / (1.0 + cE);
        }
      }
      if(dqp_out) *dqp_out = dqp_local;
      if(psiqp_out) *psiqp_out = psiqp_local;
      return t;
    }

'''
    s = replace_once(s, 'int perturbations_einstein(', rt_state_fn + 'int perturbations_einstein(')

    anchor = '        /* first equation involving total density fluctuation (not only _smg) */'
    s = replace_once(s, anchor, '''        if(getenv("RT_BIND_TABLE")){
          Tangent t=rt_state(pba,ppw,y,k,0,0,NULL,NULL,NULL,NULL);
          ppw->delta_rho+=t.dr;ppw->rho_plus_p_theta+=t.mom;
        }
''' + anchor)
    pos = s.index('        /* eventually, infer radiation streaming approximation for', s.index(anchor))
    s = s[:pos] + '''        if(getenv("RT_BIND_TABLE"))ppw->delta_p+=rt_state(pba,ppw,y,k,ppw->pvecmetric[ppw->index_mt_h_prime],0,NULL,NULL,NULL,NULL).dp;
''' + s[pos:]
    anchor = '        /* fourth equation involving total shear */'
    idx = s.index(anchor, s.index('/* Here we are storing deviations'))
    s = s[:idx] + '''        if(getenv("RT_BIND_TABLE"))ppw->rho_plus_p_shear+=rt_state(pba,ppw,y,k,ppw->pvecmetric[ppw->index_mt_h_prime],ppw->pvecmetric[ppw->index_mt_alpha],NULL,NULL,NULL,NULL).shear;
''' + s[idx:]
    anchor = '        dy[pv->index_pt_delta_cdm] = -metric_continuity; /* cdm density */'
    s = replace_once(s, anchor, anchor + '''
        if(getenv("RT_BIND_TABLE")){
          double *dv=dy+pv->index_pt_delta_cdm+1;Mode m;double dqp_val=0.0,psiqp_val=0.0;
          Tangent t=rt_state(pba,ppw,y,k,pvecmetric[ppw->index_mt_h_prime],pvecmetric[ppw->index_mt_alpha],NULL,&m,&dqp_val,&psiqp_val);
          dv[0]=m.up;dv[1]=t.upp/U100;dv[2]=m.vp*U100;dv[3]=t.vpp;
          dv[4]=m.sp*U100*U100;dv[5]=t.spp*U100;
          dv[6]=dqp_val/(U100*U100);dv[7]=psiqp_val/(U100*U100*U100);
          if(ppt->get_h_from_trace)dy[pv->index_pt_h_prime_from_trace]=pvecmetric[ppw->index_mt_h_prime_prime];
        }''')
    s = replace_once(
        s,
        '-2.*a_prime_over_a*y[ppw->pv->index_pt_gwdot]-(k2+2.*pba->K)*y[ppw->pv->index_pt_gw]+ppw->gw_source',
        'levity_tensor_rhs(a,a_prime_over_a,k2+2.*pba->K,y[ppw->pv->index_pt_gw],y[ppw->pv->index_pt_gwdot],ppw->gw_source,getenv("RT_BIND_TABLE")!=NULL)',
    )
    s = '#include "table.h"\n#include "tensor.h"\n' + s
    pert_o = compile_unit(src_dir, 'scalefree_perturbations', s, cpp=True)

    exe_sf = link_exe(src_dir, 'qb_class_scalefree', {'input.o': inp_o, 'background.o': bg_o, 'perturbations.opp': pert_o})
    exe_gr = link_exe(src_dir, 'gr_class', {})
    meta = dict(
        qb_class_scalefree_sha256=sha256_file(exe_sf),
        gr_class_sha256=sha256_file(exe_gr),
        upstream_commit='2b0b16e4601effe416714ad330d2ee8cad289e4c',
    )
    (D / 'qb_class_scalefree.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'Built {exe_sf} (sha={meta["qb_class_scalefree_sha256"][:16]}) and {exe_gr} cleanly!', flush=True)


if __name__ == '__main__':
    main()
