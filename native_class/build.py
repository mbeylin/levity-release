from local import *
D=OUT/'engine';D.mkdir(exist_ok=True)
obj={f.name:f for f in (SRC/'build').iterdir() if f.suffix in ('.o','.opp')}
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def compile_unit(name,text,cpp=False):
    f=D/(name+'.c');f.write_text(text);o=D/(name+('.opp' if cpp else '.o'))
    inc=[OUT,SRC/'include',SRC/'gravity_smg/include',*(SRC/'external').glob('*')]
    flags=['-O2','-DHYREC','-DHI_CLASS_PATH',f'-D__CLASSDIR__="{SRC}"',*['-I'+str(x) for x in inc if x.is_dir()]]
    subprocess.run(['clang++' if cpp else 'clang',*(['-x','c++','-std=c++11','-Wno-writable-strings'] if cpp else []),*flags,'-w','-c',str(f),'-o',str(o)],check=True)
    return o
def link(name,mods):
    objects=obj|mods;e=D/name
    subprocess.run(['clang++',*map(str,objects.values()),'-o',str(e)],check=True)
    dump(D/(name+'.json'),dict(binary_sha=sha(e),objects={k:sha(v) for k,v in objects.items()},kernel=sha(OUT/'rt.h')))
def build():
    main=(SRC/'main/class.c').read_text();anchor='  if (background_init('
    probe=compile_unit('probe',replace(main,anchor,'  printf("NULL %.17g %.17g\\n",ba.Omega0_lambda*pow(ba.H0,2),ba.Omega0_ncdm_tot);return 0;\n'+anchor));link('probe',{'class.o':probe})
    s=(SRC/'source/input.c').read_text();anchor='  /* ** END OF BUDGET EQUATION ** */'
    s=replace(s,anchor,'''  if(getenv("RT_BIND_TABLE")){
      class_test(!flag1 || param1!=0 || pba->Omega0_k!=0,pba->error_message,"RT requires explicit zero Lambda and flat space");
      pba->Omega0_lambda=0.;pba->Omega0_fld=0.; /* flat closure is supplied by RT */
    }
'''+anchor);inp=compile_unit('input',s)
    s=(SRC/'source/background.c').read_text();anchor='  /* fluid with CPL'; pos=s.index('  if (pba->has_fld == _TRUE_)',s.index('rho_de += pvecback[pba->index_bg_rho_lambda]'))
    s=s[:pos]+'''  if(getenv("RT_BIND_TABLE")){
      Track r=track(a);rho_tot+=r.v[4];p_tot+=r.v[5];rho_de+=r.v[4];dp_dloga+=r.pn;
    }
'''+s[pos:];bg=compile_unit('background','#include "table.h"\n'+s)
    s=(SRC/'source/perturbations.c').read_text()
    anchor='    class_define_index(ppv->index_pt_delta_cdm,pba->has_cdm,index_pt,1); /* cdm density */'
    s=replace(s,anchor,anchor+'\n    if(getenv("RT_BIND_TABLE"))index_pt+=6;')
    anchor='''        ppv->y[ppv->index_pt_delta_cdm] =
          ppw->pv->y[ppw->pv->index_pt_delta_cdm];'''
    s=replace(s,anchor,anchor+'\n        if(getenv("RT_BIND_TABLE"))for(int j=1;j<=6;j++)ppv->y[ppv->index_pt_delta_cdm+j]=ppw->pv->y[ppw->pv->index_pt_delta_cdm+j];')
    anchor='int perturbations_einstein('
    s=replace(s,anchor,'''static Tangent rt_state(struct background *ba,struct perturbations_workspace *pw,const double *y,
        double k,double hp,double alpha,Epoch *epoch,Mode *mode){
      double *pb=pw->pvecback;double a=pb[ba->index_bg_a],h=a*pb[ba->index_bg_H];Track r=track(a);
      Epoch b={a,h,h*h+a*pb[ba->index_bg_H_prime],r.v[0],r.v[1],r.v[2],r.v[3],r.w,r.wn,
           pb[ba->index_bg_rho_b],pars[4],pars[5],response(r.v[0],pars[6],pars[7],pars[8],pars[9],pars[10],pars[3]==3)};
      const double *v=y+pw->pv->index_pt_delta_cdm+1;
      Mode m={v[0],v[1]*U100,v[2]/U100,v[3],v[4]/(U100*U100),v[5]/U100};
      if(epoch)*epoch=b;if(mode)*mode=m;
      return rt_rhs(b,m,k,y[pw->pv->index_pt_delta_b],y[pw->pv->index_pt_theta_b],hp,alpha,rtbias);
    }

'''+anchor)
    anchor='        /* first equation involving total density fluctuation (not only _smg) */'
    s=replace(s,anchor,'''        if(getenv("RT_BIND_TABLE")){
          Tangent t=rt_state(pba,ppw,y,k,0,0,NULL,NULL);
          ppw->delta_rho+=t.dr;ppw->rho_plus_p_theta+=t.mom;
        }
'''+anchor)
    pos=s.index('        /* eventually, infer radiation streaming approximation for',s.index(anchor))
    s=s[:pos]+'''        if(getenv("RT_BIND_TABLE"))ppw->delta_p+=rt_state(pba,ppw,y,k,ppw->pvecmetric[ppw->index_mt_h_prime],0,NULL,NULL).dp;
'''+s[pos:]
    anchor='        /* fourth equation involving total shear */'
    idx=s.index(anchor,s.index('/* Here we are storing deviations'))
    s=s[:idx]+'''        if(getenv("RT_BIND_TABLE"))ppw->rho_plus_p_shear+=rt_state(pba,ppw,y,k,ppw->pvecmetric[ppw->index_mt_h_prime],ppw->pvecmetric[ppw->index_mt_alpha],NULL,NULL).shear;
'''+s[idx:]
    anchor='        dy[pv->index_pt_delta_cdm] = -metric_continuity; /* cdm density */'
    s=replace(s,anchor,anchor+'''
        if(getenv("RT_BIND_TABLE")){
          double *dv=dy+pv->index_pt_delta_cdm+1;Mode m;
          Tangent t=rt_state(pba,ppw,y,k,pvecmetric[ppw->index_mt_h_prime],pvecmetric[ppw->index_mt_alpha],NULL,&m);
          dv[0]=m.up;dv[1]=t.upp/U100;dv[2]=m.vp*U100;dv[3]=t.vpp;
          dv[4]=m.sp*U100*U100;dv[5]=t.spp*U100;
          if(ppt->get_h_from_trace)dy[pv->index_pt_h_prime_from_trace]=pvecmetric[ppw->index_mt_h_prime_prime];
        }''')
    anchor='  a = pvecback[pba->index_bg_a];'
    i=s.index(anchor,s.index('/** - update metric perturbations in this point */',s.index('int perturbations_print_variables(')))
    s=s[:i]+(OUT/'mode_tap.inc').read_text()+s[i:]
    # Use exactly the same RHS in the production branch and the emitted-wave diagnostic.
    s=replace(s,'-2.*a_prime_over_a*y[ppw->pv->index_pt_gwdot]-(k2+2.*pba->K)*y[ppw->pv->index_pt_gw]+ppw->gw_source', 'levity_tensor_rhs(a,a_prime_over_a,k2+2.*pba->K,y[ppw->pv->index_pt_gw],y[ppw->pv->index_pt_gwdot],ppw->gw_source,getenv("RT_BIND_TABLE")!=NULL)')
    s='#include "tensor.h"'+chr(10)+s
    pert=compile_unit('perturbations','#include "table.h"\n'+s,True)
    link('rt_class',{'input.o':inp,'background.o':bg,'perturbations.opp':pert})
    link('bare_gr',{'input.o':inp})
    link('gr_class',{})
if __name__=='__main__':build()
