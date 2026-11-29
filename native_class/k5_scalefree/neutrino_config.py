"""Single shared neutrino & CMB-temperature prescription for Cosmic Levity v3.1.

Matches both the bundled thermal.npz radiation/neutrino table (to ~1e-12) and the locked
six-block CLASS grid (seeds/grid.json): three degenerate 0.02 eV massive neutrinos with
exact N_eff = 3.04400 and sum(m_nu) = 0.06 eV.
"""

NEUTRINO_CFG = dict(
    N_ur=0,
    N_ncdm=1,
    deg_ncdm=3,
    m_ncdm=0.02,
    T_ncdm=(4.0 / 11.0) ** (1.0 / 3.0) * (3.044 / 3.0) ** 0.25,
    T_cmb=2.7255,
)
