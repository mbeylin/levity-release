"""Strictly k = 6 Fully Causal Covariant Cattaneo Filtering-Mass model registry."""

MODEL_SPEC = {
    'K6_CausalFilter_Walther': {
        'mass_mode': 'filtering', 'temp_mode': 'walther', 'mass_mult': 1.0, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'causal_pert': True,
        'desc': 'Primary k=6: Linear Gnedin (2000) M_F(z) + Walther T0(z) + exact critically damped covariant Cattaneo (-Box+3ThD+4Th^2)P=4Th^2 p_F',
    },
    'K6_CausalFilter_T6500': {
        'mass_mode': 'filtering', 'temp_mode': 'const6500', 'mass_mult': 1.0, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'causal_pert': True,
        'desc': 'Thermal ablation: Constant T0 = 6500 K + Gnedin M_F(z) + exact causal Cattaneo',
    },
    'K6_CausalFilter_0p5x': {
        'mass_mode': 'filtering', 'temp_mode': 'walther', 'mass_mult': 0.5, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'causal_pert': True,
        'desc': 'Scale bracket: 0.5x Gnedin M_F(z) + exact causal Cattaneo',
    },
    'K6_CausalFilter_2p0x': {
        'mass_mode': 'filtering', 'temp_mode': 'walther', 'mass_mult': 2.0, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'causal_pert': True,
        'desc': 'Scale bracket: 2.0x Gnedin M_F(z) + exact causal Cattaneo',
    },
    'K6_CausalFilter_H2': {
        'mass_mode': 'filtering', 'temp_mode': 'walther', 'mass_mult': 1.0, 'kernel': 'shannon',
        'c1': 9.0, 'c2': 36.0, 'causal_pert': True,
        'desc': 'Kernel alternative: Binary Shannon entropy H2(P)/(4 ln 2) + exact causal Cattaneo',
    },
    'K6_CausalFilter_ColdPreReio': {
        'mass_mode': 'filtering', 'temp_mode': 'cold_prereio', 'mass_mult': 1.0, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'causal_pert': True,
        'desc': 'Pre-reionization cold neutral IGM (adiabatic T, mu=1.22 above dynamic z_re(tau), converged M>=1e3 Msun, kmax=300/500)',
    },
    'K6_CausalFilter_ColdPreReio_vbc': {
        'mass_mode': 'filtering', 'temp_mode': 'cold_prereio_vbc', 'mass_mult': 1.0, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'causal_pert': True,
        'desc': 'Pre-reionization cold neutral IGM + Tseliakhovich-Hirata (2010) baryon-DM streaming velocity v_bc(z)',
    },
}

MODELS = list(MODEL_SPEC.keys())

def has_history(model):
    return model in MODEL_SPEC

def has_sat(model):
    return False
