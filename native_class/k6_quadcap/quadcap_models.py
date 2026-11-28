"""Strictly k = 6 Pure-Metric Quadratic Horizon Capacitor (QuadCap_RT) model registry.

Field equation:
  G_{mu nu} - M_RT^2 [ -g_{mu nu} chi(P) + nabla_mu S_nu + nabla_nu S_mu
                       - beta_1 (S_mu S_nu - g_{mu nu} S_alpha S^alpha) ] = 8 pi G T_{mu nu}^{mat}
with beta_1 = 2 M_RT^2 / |delta_{M,cap}| (strictly k = 6 at natural unit horizon capacity |delta_{M,cap}| = 1).
Zero Theta or u_m^mu inside T_{mu nu}; identically vanishing UV Jordan-block splitting C_split = 0;
globally positive tensor kinetic/friction factor 3 + 2 delta_M(a) >= 3 - 2|delta_{M,cap}| > 0 for all a -> infinity.
"""

MODEL_SPEC = {
    'K6_QuadCap_Walther': {
        'mass_mode': 'filtering', 'temp_mode': 'walther', 'mass_mult': 1.0, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'cap': 1.0, 'causal_pert': True,
        'desc': 'Primary strictly k=6 QuadCap_RT (|delta_M,cap|=1, beta_1=2 M_RT^2, Walther T0, Gnedin M_F, critically damped Cattaneo)',
    },
    'K6_QuadCap_Walther_cap1p2': {
        'mass_mode': 'filtering', 'temp_mode': 'walther', 'mass_mult': 1.0, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'cap': 1.2, 'causal_pert': True,
        'desc': 'Sensitivity bracket: QuadCap_RT with |delta_M,cap|=1.2 (min 3+2 delta_M = +0.60 > 0 forever)',
    },
    'K6_QuadCap_ColdPreReio': {
        'mass_mode': 'filtering', 'temp_mode': 'cold_prereio', 'mass_mult': 1.0, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'cap': 1.0, 'causal_pert': True,
        'desc': 'Pre-reionization cold neutral IGM check for QuadCap_RT (|delta_M,cap|=1, dynamic z_re(tau))',
    },
    'K6_QuadCap_T6500': {
        'mass_mode': 'filtering', 'temp_mode': 'const6500', 'mass_mult': 1.0, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'cap': 1.0, 'causal_pert': True,
        'desc': 'Thermal ablation: Constant T0 = 6500 K + QuadCap_RT (|delta_M,cap|=1)',
    },
    'K6_QuadCap_BareRT_RegTest': {
        'mass_mode': 'filtering', 'temp_mode': 'walther', 'mass_mult': 1.0, 'kernel': 'fisher',
        'c1': 9.0, 'c2': 36.0, 'cap': None, 'causal_pert': True,
        'desc': 'Regression test only: inv_cap = 0.0 inside pars[3]==10 must reproduce bare RT (pars[3]==9) identically',
    },
}

MODELS = list(MODEL_SPEC.keys())

def has_history(model):
    return model in MODEL_SPEC

def has_sat(model):
    return False
