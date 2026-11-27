from build import *
def make():
    old=ROOT/'btg_levity_v4_hardening/engine'
    for label,source,overrides in [
            ('qb_class','perturbations',dict(input=D/'input.o',background=D/'background.o')),
            ('qb_modes','rt_primitive_tap',dict(input=D/'input.o',background=D/'thermal_derivative.o',
                **{'class':D/'three_modes.o','evolver_rkck':D/'rk_trace_output.o'}))]:
        s=(old/(source+'.c')).read_text()
        needle='return rt_rhs(b,m,k,y[pw->pv->index_pt_delta_b],y[pw->pv->index_pt_theta_b],hp,alpha,rtbias);'
        s=replace(s,needle,'''double tb=y[pw->pv->index_pt_theta_b];
      Tangent t=rt_rhs(b,m,k,y[pw->pv->index_pt_delta_b],tb,hp,alpha,rtbias);
      if(pars[3]==6){
        // Only upp consumes the late, fully assembled total density.
        double rho=pb[ba->index_bg_rho_tot],p=pb[ba->index_bg_p_tot];
        t.upp+=qb_density_term(b,k,tb,pw->delta_rho,rho,p);
      }
      if(pars[3]==7)t.upp+=3*a*a*(pw->delta_rho-3*pw->delta_p);
      return t;''')
        if source=='rt_primitive_tap':
            anchor='if(fwrite(row,sizeof(double),sizeof(row)/sizeof(*row),sink)!=sizeof(row)/sizeof(*row))abort();'
            s=replace(s,anchor,anchor+"""
    static FILE *momentum=NULL;
    if(!momentum){momentum=fopen(getenv("V6_MOMENTUM"),"wb");if(!momentum)abort();}
    double rhs_m=1.5*a2*ppw->rho_plus_p_theta;
    double record[]={k,tau,b.a,eta,k2*dy[ppw->pv->index_pt_eta],rhs_m};
    if(fwrite(record,sizeof(double),6,momentum)!=6)abort();""")
        o=compile_unit('v6_'+source,s,True)
        link(label,{k+'.o':v for k,v in overrides.items()}|{'perturbations.opp':o})
    subprocess.run(['clang','-O2','-shared',str(D/'background_rk.c'),'-o',str(D/'background_rk.dylib')],check=True)
if __name__=='__main__':make()
