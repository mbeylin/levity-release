"""Build isolated causal perturbation binary pert_engine/qb_class_k6causal (strictly inside btg_levity_p2_k6_causal/).

Adds pars[3] == 9 implementing the EXACT synchronous-gauge linear perturbation of the
critically damped covariant Cattaneo wave equation:
  (-Box_ret + 3*Theta*D + 4*Theta^2) P = 4*Theta^2 p_F,   Theta = 3 H_geom
with F(P) = P(1 - P) [or Shannon H2(P)/(4 ln 2) when pars[9] == 1]:
  delta F  = F_P(Pbar) * delta P
  delta F' = F_PP(Pbar) * Pbar' * delta P + F_P(Pbar) * delta P'
  delta P'' = -11*h*delta P' - (k^2 + 36*h^2)*delta P - 0.5*hp*Pbar'
              + 36*h^2*(dpF_ddelta * Delta_m)
              - (delta_rho_tot / (2*rho_tot)) * (9*h*Pbar' + 72*h^2*(Pbar - pF_bar))
where table.bin stores:
  vals[:, 0] = Pbar, vals[:, 1] = Pbar' [Mpc^-1],
  vals[:, 2] = W_code / H100, vals[:, 3] = Wp_code,
  vals[:, 4] = rho_de * H100^2, vals[:, 5] = p_de * H100^2,
  force[:, 0] = dpF / d(delta_m) = nu_F * f_1(nu_F) / 3,
  force[:, 1] = Pbar - pF_bar.
Leaves Paper 1 / locked qb_class and btg_levity_p2_k6_jeans completely untouched.
"""
import subprocess
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / 'btg_levity_p2_k6_jeans'))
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
      if(pars[3]==9){
        /* Exact manifestly covariant synchronous-gauge linearization of:
             (-Box_ret + 3*Theta*u_m^mu nabla_mu + 4*Theta^2) P = 4*Theta^2 p_F,
           where Theta = nabla_mu u_m^mu = (3*h + 0.5*hp + theta_m) / a is the exact
           matter expansion scalar (with theta_m = (rho_b / rho_m) * theta_b in synchronous gauge).
           b.U = Pbar, b.Up = Pbar' [Mpc^-1], b.w = dpF/ddelta_m (exact Hermite spline).
           36*h^2*(Pbar - pF_bar) = -(h * d(Pbar')/dN + 11*h*Pbar') read exactly from coeff spline.
           pars[9] == 0 => Fisher F(P) = P(1-P); pars[9] == 1 => Shannon F(P) = H2(P)/(4 ln 2).
           pars[10] == 0 => full covariant delta(Theta); pars[10] == 1 => delta(Theta) disabled diagnostic. */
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
        double df  = fp * m.u;
        double dfp = fpp * Pbarp * m.u + fp * m.up;
        double k2 = k*k, a2 = a*a, mm = b.m2 / 9.0;
        double rc = pb[ba->index_bg_rho_cdm], rb = pb[ba->index_bg_rho_b], rm = rc + rb;
        double dc = y[pw->pv->index_pt_delta_cdm], db = y[pw->pv->index_pt_delta_b];
        double tm = (rm > 0.) ? (rb * tb / rm) : tb;
        double Dm = (rm > 0.) ? (rc*dc + rb*(db + 3.*h*tb/k2)) / rm : (db + 3.*h*tb/k2);
        /* Exact 36*h^2*(Pbar - pF_bar) from analytic d(Pbar')/dN in Hermite table */
        double bg_lag36 = 0.0;
        double x_tab = (log(a) - pars[1]) / pars[2];
        if(x_tab >= 0.0){
          int n_tab = (int)pars[0];
          int it = (int)fmin(floor(x_tab), n_tab - 1);
          double dh = fmin(1.0, x_tab - it) * pars[2];
          const double *cc = coeff + it * 24;
          double dPbarp_dN = (3.0*cc[1]*dh + 2.0*cc[7])*dh + cc[13];
          bg_lag36 = -h * (dPbarp_dN + 11.0 * Pbarp);
        }
        double dTheta_Theta = (pars[10] < 0.5 && h > 0.0) ? ((0.5 * hp + tm) / (3.0 * h)) : 0.0;
        double dpF = b.w * Dm + Pbarp * (tm / k2);
        t.dr = mm * (df + 2.*(m.vp - h*m.v)/a2);
        t.dp = -mm * (df + (2.*h*m.v + 2.*k2*m.s/3. + hp*b.W/3.)/a2);
        t.mom = mm * k2 / a2 * (m.v + m.sp - 2.*h*m.s);
        t.shear = 4.*mm * k2 / (3.*a2) * (m.s + alpha*b.W);
        t.upp = -11.*h*m.up - (k2 + 36.*h*h)*m.u - 0.5*hp*Pbarp
                + 36.*h*h*dpF
                - dTheta_Theta * (9.*h*Pbarp + 2.0*bg_lag36);
        t.vpp = (b.hp + 4.*h*h)*m.v - a2*dfp/2. - k2*(m.v + m.sp - 4.*h*m.s)/2. - (b.Wp - 3.*h*b.W)*hp/2.;
        t.spp = (2.*b.hp + 4.*h*h - 2.*k2)*m.s - m.vp - 4.*h*m.v - a2*df - (hp + 4.*k2*alpha)*b.W/3.;
      }
      return t;'''
    s = replace_once(s, needle, patch)
    src_f = D / 'k6_causal_perturbations.c'
    src_f.write_text(s)
    obj_f = D / 'k6_causal_perturbations.opp'
    inc = [PUB, SRC / 'include', SRC / 'gravity_smg/include', *(SRC / 'external').glob('*')]
    flags = ['-O2', '-DHYREC', '-DHI_CLASS_PATH', f'-D__CLASSDIR__="{SRC}"', *['-I' + str(x) for x in inc if x.is_dir()]]
    subprocess.run(['clang++', '-x', 'c++', '-std=c++11', '-Wno-writable-strings', *flags, '-w', '-c', str(src_f), '-o', str(obj_f)], check=True)
    obj = {f.name: f for f in (SRC / 'build').iterdir() if f.suffix in ('.o', '.opp')}
    mods = {'input.o': PUB / 'engine/input.o', 'background.o': PUB / 'engine/background.o', 'perturbations.opp': obj_f}
    objects = obj | mods
    exe = D / 'qb_class_k6causal'
    subprocess.run(['clang++', *map(str, objects.values()), '-o', str(exe)], check=True)
    dump(D / 'qb_class_k6causal.json', dict(binary_sha=sha(exe)))
    print(f'Built {exe} cleanly! sha={sha(exe)[:16]}', flush=True)

if __name__ == '__main__':
    main()
