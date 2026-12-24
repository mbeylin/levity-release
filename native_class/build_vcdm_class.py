#!/usr/bin/env python3
"""Build thread-safe Cosmic Levity v6.0 Type-II VCDM CLASS v3.3.3 binary:
  native_class/pert_engine/vcdm_class  (and unmodified gr_class)

Usage:
  MOCHI_CLASS_DIR=external/mochi_class_public python native_class/build_vcdm_class.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT_DIR = HERE / "pert_engine"
MOCHI_SRC = Path(os.environ.get("MOCHI_CLASS_DIR", str(REPO / "external/mochi_class_public"))).resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replace_once(s: str, a: str, b: str) -> str:
    cnt = s.count(a)
    assert cnt == 1, f"Needle not unique ({cnt}): {a[:100]!r}"
    return s.replace(a, b)


def compile_unit(name: str, text: str, cpp: bool = False) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f = OUT_DIR / f"{name}.c"
    f.write_text(text)
    o = OUT_DIR / f"{name}{'.opp' if cpp else '.o'}"
    cc = os.environ.get("CXX", "clang++") if cpp else os.environ.get("CC", "clang")
    inc = [HERE, MOCHI_SRC / "include", MOCHI_SRC / "gravity_smg/include", *(MOCHI_SRC / "external").glob("*")]
    flags = [
        "-O2",
        "-DHYREC",
        "-DHI_CLASS_PATH",
        f'-D__CLASSDIR__="{MOCHI_SRC}"',
        *["-I" + str(x) for x in inc if x.is_dir()],
    ]
    extra = ["-x", "c++", "-std=c++11", "-Wno-writable-strings"] if cpp else []
    subprocess.run([cc, *extra, *flags, "-w", "-c", str(f), "-o", str(o)], check=True)
    return o


def link_exe(name: str, mods: dict[str, Path]) -> Path:
    cxx = os.environ.get("CXX", "clang++")
    obj = {f.name: f for f in (MOCHI_SRC / "build").iterdir() if f.suffix in (".o", ".opp")}
    objects = obj | mods
    exe = OUT_DIR / name
    subprocess.run([cxx, *map(str, objects.values()), "-lpthread", "-o", str(exe)], check=True)
    return exe


def main() -> None:
    assert (MOCHI_SRC / "source/perturbations.c").is_file() and (MOCHI_SRC / "build").is_dir(), (
        f"Build upstream mochi_class_public first (set MOCHI_CLASS_DIR; looked in {MOCHI_SRC})."
    )

    # 1. Patch input.c
    s_in = (MOCHI_SRC / "source/input.c").read_text()
    anchor = "  /* ** END OF BUDGET EQUATION ** */"
    s_in = replace_once(
        s_in,
        anchor,
        '''  if(getenv("VCDM_BIND_TABLE") || getenv("V86_BIND_TABLE")){
      class_test(!flag1 || param1!=0 || pba->Omega0_k!=0,pba->error_message,"vcdm requires explicit zero Lambda and flat space");
      pba->Omega0_lambda=0.;pba->Omega0_fld=0.;
    }
''' + anchor,
    )
    inp_o = compile_unit("vcdm_input", s_in, cpp=False)

    # 2. Patch background.c
    s_bg = (MOCHI_SRC / "source/background.c").read_text()
    pos = s_bg.index("  if (pba->has_fld == _TRUE_)", s_bg.index("rho_de += pvecback[pba->index_bg_rho_lambda]"))
    s_bg = (
        '#include "vcdm_table.h"\n'
        + s_bg[:pos]
        + '''  if(vcdm_enabled()){
      VcdmBg _vcdm = vcdm_eval_bg(a);
      rho_tot  += _vcdm.rho_de;
      p_tot    += _vcdm.p_de;
      rho_de   += _vcdm.rho_de;
      dp_dloga += _vcdm.dp_de_dN;
    }
'''
        + s_bg[pos:]
    )
    bg_o = compile_unit("vcdm_background", s_bg, cpp=False)

    # 3. Patch perturbations.c (zero extra ODE states, exact Type-II VCDM metric equations)
    s = (MOCHI_SRC / "source/perturbations.c").read_text()
    s = '#include "vcdm_table.h"\n' + s

    einstein_start = "      else { // Standard equations"
    einstein_end = '''        /* fourth equation involving total shear */
        ppw->pvecmetric[ppw->index_mt_alpha_prime] =  //TBC
          - 2. * a_prime_over_a * ppw->pvecmetric[ppw->index_mt_alpha]
          + y[ppw->pv->index_pt_eta]
          - 4.5 * (a2/k2) * ppw->rho_plus_p_shear;
      }'''
    i0 = s.index(einstein_start)
    i1 = s.index(einstein_end, i0) + len(einstein_end)
    orig_block = s[i0:i1]

    vcdm_einstein = '''      else if (vcdm_enabled()) {
        const double _a_bg = ppw->pvecback[pba->index_bg_a];
        VcdmBg _vbg = vcdm_eval_bg(_a_bg);
        ppw->pvecmetric[ppw->index_mt_eta] = y[ppw->pv->index_pt_eta];
        double _hp_gr;
        if (ppt->get_h_from_trace == _TRUE_) {
          _hp_gr = y[ppw->pv->index_pt_h_prime_from_trace];
        } else {
          _hp_gr = (k2 * s2_squared * y[ppw->pv->index_pt_eta] + 1.5 * a2 * ppw->delta_rho) / (0.5 * a_prime_over_a);
        }
        double _f_vcdm = 0.0;
        if (_vbg.active && vcdm_pert_mode() == 1) {
          const double _rho_ord = ppw->pvecback[pba->index_bg_rho_tot] - _vbg.rho_de;
          const double _p_ord   = ppw->pvecback[pba->index_bg_p_tot]   - _vbg.p_de;
          const double _S_ord   = 3.0 * a2 * (_rho_ord + _p_ord);
          const double _S_de    = 3.0 * a2 * (_vbg.rho_de + _vbg.p_de);
          _f_vcdm = -3.0 * _S_de / (3.0 * _S_ord + 2.0 * k2);
        }
        ppw->pvecmetric[ppw->index_mt_h_prime] = _hp_gr * (1.0 - _f_vcdm);
        if (ppw->approx[ppw->index_ap_rsa] == (int)rsa_on) {
          class_call(perturbations_rsa_delta_and_theta(ppr,pba,pth,ppt,k,y,a_prime_over_a,ppw->pvecthermo,ppw,ppt->error_message),
                     ppt->error_message, ppt->error_message);
        }
        if ((pba->has_idr==_TRUE_)&&(ppw->approx[ppw->index_ap_rsa_idr] == (int)rsa_idr_on)) {
          class_call(perturbations_rsa_idr_delta_and_theta(ppr,pba,pth,ppt,k,y,a_prime_over_a,ppw->pvecthermo,ppw,ppt->error_message),
                     ppt->error_message, ppt->error_message);
          ppw->rho_plus_p_theta += 4./3.*ppw->pvecback[pba->index_bg_rho_idr]*ppw->rsa_theta_idr;
        }
        const double _etap_gr = (1.5 * a2 * ppw->rho_plus_p_theta + 0.5 * pba->K * ppw->pvecmetric[ppw->index_mt_h_prime]) / k2 / s2_squared;
        ppw->pvecmetric[ppw->index_mt_eta_prime] = _etap_gr + (1.0 / 6.0) * _f_vcdm * _hp_gr;
        ppw->pvecmetric[ppw->index_mt_einstein00] = -a_prime_over_a/a2 * _hp_gr + 2.*k2/a2*s2_squared*y[ppw->pv->index_pt_eta] + 3.*ppw->delta_rho;
        ppw->pvecmetric[ppw->index_mt_h_prime_prime] = -2.*a_prime_over_a*ppw->pvecmetric[ppw->index_mt_h_prime] + 2.*k2*s2_squared*y[ppw->pv->index_pt_eta] - 9.*a2*ppw->delta_p;
        if (ppt->get_h_from_trace == _TRUE_) {
          ppw->pvecmetric[ppw->index_mt_h_prime_prime] += a*a*ppr->einstein00_friction*ppw->pvecmetric[ppw->index_mt_einstein00];
        }
        ppw->pvecmetric[ppw->index_mt_alpha] = (ppw->pvecmetric[ppw->index_mt_h_prime] + 6.*ppw->pvecmetric[ppw->index_mt_eta_prime]) / 2. / k2;
        if (ppw->approx[ppw->index_ap_tca] == (int)tca_on) {
          shear_g = 16./45./ppw->pvecthermo[pth->index_th_dkappa]*(y[ppw->pv->index_pt_theta_g]+k2*ppw->pvecmetric[ppw->index_mt_alpha]);
          ppw->rho_plus_p_shear += 4./3.*ppw->pvecback[pba->index_bg_rho_g]*shear_g;
        }
        ppw->pvecmetric[ppw->index_mt_alpha_prime] = -2.*a_prime_over_a*ppw->pvecmetric[ppw->index_mt_alpha] + y[ppw->pv->index_pt_eta] - 4.5*(a2/k2)*ppw->rho_plus_p_shear;
      }
      ''' + orig_block
    s = s[:i0] + vcdm_einstein + s[i1:]

    pert_o = compile_unit("vcdm_perturbations", s, cpp=True)
    exe_tmp = link_exe("vcdm_class.tmp", {"input.o": inp_o, "background.o": bg_o, "perturbations.opp": pert_o})
    exe = OUT_DIR / "vcdm_class"
    os.replace(exe_tmp, exe)
    gr_exe = link_exe("gr_class", {})
    meta = dict(
        vcdm_class_sha256=sha256_file(exe),
        gr_class_sha256=sha256_file(gr_exe),
        mochi_src=str(MOCHI_SRC),
    )
    (OUT_DIR / "vcdm_class.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {exe} and {gr_exe} cleanly!", flush=True)


if __name__ == "__main__":
    main()
