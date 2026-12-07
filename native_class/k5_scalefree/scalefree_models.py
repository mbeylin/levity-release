"""Five-parameter scale-free Cosmic Levity (v3.0) model registry.

Two covariant zero-Lambda, zero-M_RT charging laws (with q = Q/9 = (8 pi G / 3) rho_q):
  1. mode='weyl3_atom'  (sf_mode == 12, promoted v3.0 law):
       u_m^mu (nabla_mu - 3 A_mu) q + nabla_mu J_Q^mu
         = kappa (8 pi G rho_b / 3) (Theta R_{F,phys} / v_atom) chi(P) [u_m^mu nabla_mu P]_+
     with v_atom = c * sqrt(Ry / (m_p c^2)) = 36.10 km/s, unit capacity |delta_{M,cap}| = 1,
     and default kappa = 1.0 (five free cosmological parameters, zero dark-energy parameters).
  2. mode='const_gamma' (sf_mode == 11, earlier constant-rate comparison law):
       u_m^mu nabla_mu q + (gamma/3) Theta q + nabla_mu J_Q^mu
         = kappa_b (8 pi G rho_b / 3) chi(P) [u_m^mu nabla_mu P]_+
"""

MODEL_SPEC = {
    # --- Canonical v4.0 Hermetic Five-Parameter Law (mode='weyl3_action_v4', sf_mode=12) ---
    # Zero v_atom, zero factor-of-4, zero k_p, zero 6000 K floor, zero Theta<0 failure, zero omega_0 dial:
    #   S_micro = (1/2) rho_b * (pi / (2 sqrt(2))) * [v_circ(M_cool) / (c sigma_R(k_H))] * 6 p (1-p) [dp/dt]_+
    #   Weyl-charge-conserving flux relaxed at exact virial rate omega_0 = 1/tau_ff^vir = 6*sqrt(2)*omega_ff.
    'K5_Weyl3_Action_ColdAtomic': {
        'mode': 'weyl3_action_v4', 'temp_mode': 'cold_prereio_atomic_v4', 'mass_mult': 1.0,
        'c1': 9.0, 'c2': 36.0, 'cw_wff': 6.0 * (2.0 ** 0.5),
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': 1.0, 'k_params': 5,
        'desc': 'Canonical v4.0 Hermetic k=5 law (Action_tff_kH, Cold+AtomicCool, 6*sqrt(2)*omega_ff, kappa=1)',
    },
    'K6_Weyl3_Action_ColdAtomic': {
        'mode': 'weyl3_action_v4', 'temp_mode': 'cold_prereio_atomic_v4', 'mass_mult': 1.0,
        'c1': 9.0, 'c2': 36.0, 'cw_wff': 6.0 * (2.0 ** 0.5),
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': None, 'k_params': 6,
        'desc': 'Free-kappa (k=6) consistency check of v4.0 Hermetic law (verifies kappa -> 1.00)',
    },
    # --- Historical v3.0--v3.3 Five-Parameter Law (mode='weyl3_atom', sf_mode=12) ---
    'K5_Weyl3_Atom_Walther': {
        'mode': 'weyl3_atom', 'temp_mode': 'walther', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': 1.0, 'k_params': 5,
        'desc': 'Primary strictly k=5 Cosmic Levity law (kappa=1, w=3, v_atom=36.10 km/s, Lambda=0, no M_RT)',
    },
    'K6_Weyl3_Atom_Walther': {
        'mode': 'weyl3_atom', 'temp_mode': 'walther', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': None, 'k_params': 6,
        'desc': 'Free-kappa (k=6) consistency check on post-reionization baseline (verifies kappa -> 1.00)',
    },
    'K5_Weyl3_Atom_ColdNoFloor': {
        'mode': 'weyl3_atom', 'temp_mode': 'cold_prereio', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': 1.0, 'k_params': 5,
        'desc': 'Strictly k=5 (kappa=1) on unheated adiabatic pre-reionization IGM',
    },
    'K6_Weyl3_Atom_ColdNoFloor': {
        'mode': 'weyl3_atom', 'temp_mode': 'cold_prereio', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': None, 'k_params': 6,
        'desc': 'Free-kappa (k=6) on unheated adiabatic pre-reionization IGM',
    },
    'K5_Weyl3_Atom_2xMF': {
        'mode': 'weyl3_atom', 'temp_mode': 'walther', 'mass_mult': 2.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': 1.0, 'k_params': 5,
        'desc': 'Strictly k=5 (kappa=1) at 2.0x filtering-mass bracket',
    },
    'K5_Weyl3_Atom_0p5xMF': {
        'mode': 'weyl3_atom', 'temp_mode': 'walther', 'mass_mult': 0.5, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': 1.0, 'k_params': 5,
        'desc': 'Strictly k=5 (kappa=1) at 0.5x filtering-mass bracket',
    },
    'K5_Weyl3_Atom_ColdVbc': {
        'mode': 'weyl3_atom', 'temp_mode': 'cold_prereio_vbc', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': 1.0, 'k_params': 5,
        'desc': 'Strictly k=5 (kappa=1) on cold pre-reionization IGM + Tseliakhovich-Hirata v_bc',
    },
    'K6_Weyl3_Atom_ColdVbc': {
        'mode': 'weyl3_atom', 'temp_mode': 'cold_prereio_vbc', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': None, 'k_params': 6,
        'desc': 'Free-kappa (k=6) on cold pre-reionization IGM + Tseliakhovich-Hirata v_bc',
    },
    'K5_Weyl3_Atom_AtomicCool': {
        'mode': 'weyl3_atom', 'temp_mode': 'cold_prereio_atomic', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': 1.0, 'k_params': 5,
        'desc': 'Strictly k=5 (kappa=1) on cold pre-reionization IGM + T_vir=1e4 K atomic-cooling floor',
    },
    'K6_Weyl3_Atom_AtomicCool': {
        'mode': 'weyl3_atom', 'temp_mode': 'cold_prereio_atomic', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 3.0, 'kappa_fixed': None, 'k_params': 6,
        'desc': 'Free-kappa (k=6) on cold pre-reionization IGM + T_vir=1e4 K atomic-cooling floor',
    },
    'K6_Weyl2_Atom_Walther': {
        'mode': 'weyl3_atom', 'temp_mode': 'walther', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 2.0, 'kappa_fixed': None, 'k_params': 6,
        'desc': 'Free-kappa (k=6) Weyl weight w=2 comparison',
    },
    'K6_Weyl4_Atom_Walther': {
        'mode': 'weyl3_atom', 'temp_mode': 'walther', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 4.0, 'kappa_fixed': None, 'k_params': 6,
        'desc': 'Free-kappa (k=6) Weyl weight w=4 comparison',
    },
    # --- Earlier Constant-Rate Comparison Law (mode='const_gamma', sf_mode=11) ---
    'K5_ScaleFree_Walther': {
        'mode': 'const_gamma', 'temp_mode': 'walther', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 0.5, 'kappa_fixed': 2.0, 'k_params': 5,
        'desc': 'Constant-rate comparison law without W_F factor (gamma=1/2, kappa_b=2)',
    },
    'K6_ScaleFree_Walther': {
        'mode': 'const_gamma', 'temp_mode': 'walther', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 0.5, 'kappa_fixed': None, 'k_params': 6,
        'desc': 'Free-kappa constant-rate comparison law (gamma=1/2)',
    },
    'K5_ScaleFree_NormBit': {
        'mode': 'const_gamma', 'temp_mode': 'walther', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 2.0 / 3.0, 'kappa_fixed': 2.25, 'k_params': 5,
        'desc': 'Constant-rate 2nd-cumulant bit-transfer comparison (gamma=2/3, kappa_b=9/4)',
    },
    'K5_ScaleFree_ColdVbc': {
        'mode': 'const_gamma', 'temp_mode': 'cold_prereio_vbc', 'mass_mult': 1.0, 'c1': 9.0, 'c2': 36.0,
        'cap': 1.0, 'gamma': 0.5, 'kappa_fixed': 2.0, 'k_params': 5,
        'desc': 'Constant-rate cold pre-reionization + v_bc comparison diagnostic',
    },
}

MODELS = list(MODEL_SPEC.keys())


def has_history(model):
    return model in MODEL_SPEC


def has_sat(model):
    return False
