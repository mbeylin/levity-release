/* CLASS conformal units. K contributes only through the original gradient. */
static inline double levity_tensor_rhs(double a,double hc,double gradient,
                                       double h,double hp,double source,int active){
    if(active){
        const Track data=track(a);
        hc+=(pars[4]/3.)*data.v[2];
    }
    return -2.*hc*hp-gradient*h+source;
}
