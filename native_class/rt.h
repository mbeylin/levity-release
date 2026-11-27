#ifndef RT_BIND_H
#define RT_BIND_H
#include <math.h>
/* All conformal derivatives and wavenumbers in Mpc units; densities in CLASS units. */
typedef struct { double F,Fu,Fuu; } Response;
typedef struct { double a,h,hp,U,Up,W,Wp,w,wn,rb,m2,mu2; Response f; } Epoch;
typedef struct { double u,up,v,vp,s,sp; } Mode;
typedef struct { double dr,dp,mom,shear,upp,vpp,spp; } Tangent;
static inline void sat(double u,double scale,double n,double *t,double *d,double *dd){
    double y=pow(u/scale,n),z=exp(-2*y),sech=4*z/((1+z)*(1+z));
    *t=tanh(y);double yp=n*y/u;
    *d=sech*yp;*dd=sech*((n-1)*yp/u-2*(*t)*yp*yp);
}
static inline Response response(double u,double satU,double a,double g,double unused1,double unused2,int constant){
    Response f={0,0,0};
    if(a==0 && g==-2){f.F=u;f.Fu=1.;return f;}
    if(constant){f.F=1;return f;}
    if(u <= -0.5*satU)return f;
    double x=u/satU, d=1.0+x, d2=d*d;
    if(a==1 && g==0){f.F=x/d;f.Fu=1./(satU*d2);f.Fuu=-2./(satU*satU*d2*d);return f;}
    if(a!=1 || g!=1){
        if(a<1 || floor(a)!=a || g<0){f.F=f.Fu=f.Fuu=NAN;return f;}
        double b=a+g,n=g?.25/(pow(a/b,a)*pow(g/b,g)):.25;
        double v=pow(x,a),v1=a*pow(x,a-1),v2=a>=2?a*(a-1)*pow(x,a-2):0;
        double factor=n/pow(d,b);
        f.F=factor*v;f.Fu=factor*(v1-b*v/d)/satU;
        f.Fuu=factor*(v2-2*b*v1/d+b*(b+1)*v/d2)/(satU*satU);return f;
    }
    f.F   = x/d2;
    f.Fu  = (1.0-x)/(satU*d2*d);
    f.Fuu = 2.0*(x-2.0)/(satU*satU*d2*d2);
    return f;
}
static inline double qb_density_term(Epoch b,double k,double tb,double dr,double rho,double p){
    double rest_total=(dr+3*b.h*(rho+p)*tb/(k*k))/rho;
    return -1.5*b.a*b.a*b.rb*b.w*rest_total;
}
static inline Tangent rt_rhs(Epoch b,Mode y,double k,double db,double tb,double hpmet,double alpha,double bias){
    double a2=b.a*b.a,k2=k*k,m=b.m2/9,h=b.h;
    double dw=b.h*b.wn*tb/k2+bias*b.w*(db+3*h*tb/k2);
    double df=b.f.Fu*y.u, dfp=b.f.Fuu*b.Up*y.u+b.f.Fu*y.up;
    Tangent t;
    t.dr=m*(df+2*(y.vp-h*y.v)/a2);
    t.dp=-m*(df+(2*h*y.v+2*k2*y.s/3+hpmet*b.W/3)/a2);
    t.mom=m*k2/a2*(y.v+y.sp-2*h*y.s);
    t.shear=4*m*k2/(3*a2)*(y.s+alpha*b.W);
    t.upp=-2*h*y.up-(k2+a2*b.mu2)*y.u-b.Up*hpmet/2+3*a2*b.rb*(b.w*db+dw);
    t.vpp=(b.hp+4*h*h)*y.v-a2*dfp/2-k2*(y.v+y.sp-4*h*y.s)/2-(b.Wp-3*h*b.W)*hpmet/2;
    t.spp=(2*b.hp+4*h*h-2*k2)*y.s-y.vp-4*h*y.v-a2*df-(hpmet+4*k2*alpha)*b.W/3;
    return t;
}
#endif
