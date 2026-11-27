"""Lie-differentiate FLRW tensors and compare with the compiled production kernel."""
from local import *
from history import H100
import ctypes as ct
D=ct.c_double
def struct(name,fields):
    return type(name,(ct.Structure,),dict(_fields_=fields))
def ds(s):return [(k,D) for k in s.split()]
F=struct('Response',ds('f fu fuu'))
E=struct('Epoch',ds('a h hp u up W Wp w wn rb m2 mu2')+[('f',F)])
Y=struct('Mode',ds('u up v vp s sp'))
T=struct('Tangent',ds('dr dp mom shear upp vpp spp'))
def run(hist,tag,biases):
    work=OUT/"source_gates"/tag;work.mkdir(parents=True,exist_ok=True)
    (work/'gauge_kernel.c').write_text('#include "rt.h"\nResponse evalf(double u,double s,double p,double a,double v,double n,int c){return response(u,s,p,a,v,n,c);}\nTangent eval(Epoch b,Mode y,double k,double db,double tb,double hp,double alpha,double bias){Tangent t=rt_rhs(b,y,k,db,tb,hp,alpha,bias);double rho=b.h*b.h/(b.a*b.a),enthalpy=2*(b.h*b.h-b.hp)/(3*b.a*b.a);t.upp+=qb_density_term(b,k,tb,(-3*b.h*enthalpy)*(-alpha),rho,enthalpy-rho);return t;}\n')
    lib=work/'gauge_kernel.dylib';subprocess.run(['clang','-O2','-shared','-I'+str(OUT),str(work/'gauge_kernel.c'),'-o',str(lib)],check=True)
    so=ct.CDLL(str(lib));so.eval.argtypes=[E,Y]+[D]*6;so.eval.restype=T
    so.evalf.argtypes=[D]*6+[ct.c_int];so.evalf.restype=F
    ret={}
    for pt in (read(hist/'history.json')['model'],):
        b=np.load(hist/'background.npz');p=read(hist/'history.json')['params']
        ws,wns=b['w'],b['wn']
        maxima={};cases=0
        for i in np.unique(np.r_[np.where(b['N']>=-np.log1p(1000))[0][::97],len(b['N'])-1]):
            a=np.exp(b['N'][i]);h=b['hc'][i]*H100;hp=b['hcp'][i]*H100**2;u=b['U'][i];up=b['Up'][i]*H100
            W=b['W'][i]/H100;Wp=b['Wp'][i];w=ws[i];wn=wns[i];rb=p['WB']*H100**2/a**3
            fu=so.evalf(u,p['U_sat'],p['alpha'],p['gamma'],0.,0.,0)
            m=p['m2']*H100**2/9;mu=p['M_mem2']*H100**2
            upp=3*a*a*rb*w-2*h*up-a*a*mu*u
            wpp=(hp+4*h*h)*W-.5*a*a*fu.fu*up
            u3=3*a*a*rb*h*(wn-w)-2*hp*up-2*h*upp-a*a*mu*(2*h*u+up)
            K=Wp-h*W;Kp=wpp-hp*W-h*Wp
            Kpp=8*h*hp*W+(4*h*h-hp)*Wp-h*wpp-a*a/2*(2*h*fu.fu*up+fu.fuu*up*up+fu.fu*upp)
            fr=fu.fu*up
            rhop=m*(fr+2/a**2*(wpp-hp*W-h*Wp-2*h*K))
            pp=-m*(fr+2/a**2*((hp-2*h*h)*W+h*Wp));enthalpy=2*m/a**2*(Wp-2*h*W)
            bg=E(a,h,hp,u,up,W,Wp,w,wn,rb,9*m,mu,fu)
            for k0 in (.001,.05,.2):
                k=k0*b['H'][-1];k2=k*k
                for A0 in (1e-4,1e-4/a):
                    dy=Y(up*A0,(upp-h*up)*A0,K*A0,(Kp-h*K)*A0,W*A0,K*A0)
                    ht=(6*(hp-h*h)-2*k2)*A0;db=-3*h*A0;tb=k2*A0
                    for bias in biases:
                        t=so.eval(bg,dy,k,db,tb,ht,-A0,bias);cases+=1
                        targets=[rhop*A0,pp*A0,enthalpy*tb,0,(u3-2*h*upp+(h*h-hp)*up)*A0,(Kpp-2*h*Kp+(h*h-hp)*K)*A0,(Kp-h*K)*A0]
                        # Sum of magnitudes before cancellation on each side, including the exact zero-shear identity.
                        scales=[m*(abs(fu.fu*dy.u)+2/a**2*(abs(dy.vp)+abs(h*dy.v))),
                          m*(abs(fu.fu*dy.u)+(2*abs(h*dy.v)+2*k2*abs(dy.s)/3+abs(ht*W)/3)/a**2),
                          m*k2/a**2*(abs(dy.v)+abs(dy.sp)+2*h*abs(dy.s)),
                          4*m*k2/(3*a**2)*(abs(dy.s)+abs(A0*W)),
                          2*h*abs(dy.up)+(k2+a*a*mu)*abs(dy.u)+abs(up*ht)/2+3*a*a*rb*(abs(w*db)+abs(h*wn*A0)+abs(bias)*w*(abs(db)+abs(3*h*tb/k2))),
                          (abs(hp)+4*h*h)*abs(dy.v)+a*a/2*(abs(fu.fuu*up*dy.u)+abs(fu.fu*dy.up))+k2/2*(abs(dy.v)+abs(dy.sp)+4*h*abs(dy.s))+(abs(Wp)+3*h*abs(W))*abs(ht)/2,
                          (2*abs(hp)+4*h*h+2*k2)*abs(dy.s)+abs(dy.vp)+4*h*abs(dy.v)+a*a*abs(fu.fu*dy.u)+(abs(ht)+4*k2*A0)*abs(W)/3]
                        for (label,_),target,scale in zip(T._fields_,targets,scales):
                            val=getattr(t,label);den=scale+abs(target);err=abs(val-target)/den if den else float(val!=target)
                            maxima[label]=max(maxima.get(label,0),err)
        ret[pt]=dict(cases=cases,maxima=maxima,passed=max(maxima.values())<1e-14)
    dump(work/'gauge.json',ret)
    if not all(r['passed'] for r in ret.values()):raise ArithmeticError('Pure gauge check failed: '+tag)
