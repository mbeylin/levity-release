#include "rt.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define U100 (100./299792.458)
static double pars[11],*coeff,*force,rtbias;
static pthread_once_t rt_table_once = PTHREAD_ONCE_INIT;
static void rt_table_init(void){
    FILE *f=fopen(getenv("RT_BIND_TABLE"),"rb");if(!f||fread(pars,8,11,f)!=11)abort();
    size_t n=(size_t)pars[0];coeff=(double*)calloc(n*24,8);force=(double*)calloc((2*n+1)*2,8);
    if(!coeff||!force||fread(coeff,8,n*24,f)!=n*24||fread(force,8,(2*n+1)*2,f)!=(2*n+1)*2)abort();
    fclose(f);rtbias=getenv("RT_BIND_BIAS")?atof(getenv("RT_BIND_BIAS")):0;
}
typedef struct {double v[6],pn,w,wn;} Track;
static Track track(double a){
    int j;
    pthread_once(&rt_table_once, rt_table_init);
    int n=(int)pars[0];double step=pars[2],x=(log(a)-pars[1])/step;Track r={0};
    if(x>=0){
        int i=(int)fmin(floor(x),n-1);double h=fmin(1.,x-i)*step;const double *c=coeff+i*24;
        for(j=0;j<6;++j)r.v[j]=((c[j]*h+c[j+6])*h+c[j+12])*h+c[j+18];
        r.pn=(3*c[5]*h+2*c[11])*h+c[17];
        i=(int)fmin(floor(x*2),2*n-1);double t=fmin(1.,2*x-i),dt=step/2;
        const double *s=force+i*2;
        double d=s[2]-s[0],c2=3*d-dt*(2*s[1]+s[3]),c3=-2*d+dt*(s[1]+s[3]);
        r.w=s[0]+t*(dt*s[1]+t*(c2+t*c3));r.wn=s[1]+t*(2*c2+3*t*c3)/dt;
    }
    if(pars[3]==3){r.v[4]=pars[4]/9;r.v[5]=-r.v[4];r.pn=0;}
    return r;
}
