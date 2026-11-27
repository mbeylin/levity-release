"""Frozen k = 6 Baryon-Jeans Cosmic-Web models & sensitivity arms (Paper 2)."""
RHO_CRIT_H2 = 2.77536627e11  # M_sun Mpc^-3 / h^2

K6_JEANS_WALTHER      = 'K6_Jeans_Walther'
K6_JEANS_WALTHER_0P5X = 'K6_Jeans_Walther_0p5x'
K6_JEANS_WALTHER_2P0X = 'K6_Jeans_Walther_2p0x'
K6_JEANS_WALTHER_H2   = 'K6_Jeans_Walther_H2'
K6_JEANS_T6500        = 'K6_Jeans_T6500'
K6_FILTER_WALTHER     = 'K6_Filter_Walther'
LCDM                  = 'LCDM'

NONLOCAL_MODELS = {
    K6_JEANS_WALTHER,
    K6_JEANS_WALTHER_0P5X,
    K6_JEANS_WALTHER_2P0X,
    K6_JEANS_WALTHER_H2,
    K6_JEANS_T6500,
    K6_FILTER_WALTHER,
}

# Frozen model specification table (locked before any 6-block optimization):
#   mass_mult : multiplicative scale factor on textbook adiabatic Jeans mass (sphere of diameter lambda_J, gamma=5/3)
#   temp_mode : 'walther' (Walther 2018 + Walther et al. 2019 PCHIP) or 'const6500' (Claude f=0.80 benchmark)
#   mass_mode : 'jeans' (instantaneous textbook Jeans) or 'filter' (Gnedin 2000 Eq. 5 time-integrated filtering mass, R_F=pi/k_F)
#   kernel    : '4p1mp' (F = p(1-p)) or 'H2' (F = H_2(p)/(4 ln 2), same unit peak 1/4 at p=1/2)
MODEL_SPEC = {
    K6_JEANS_WALTHER:      dict(mass_mult=1.0, temp_mode='walther',   mass_mode='jeans',  kernel='4p1mp'),
    K6_JEANS_WALTHER_0P5X: dict(mass_mult=0.5, temp_mode='walther',   mass_mode='jeans',  kernel='4p1mp'),
    K6_JEANS_WALTHER_2P0X: dict(mass_mult=2.0, temp_mode='walther',   mass_mode='jeans',  kernel='4p1mp'),
    K6_JEANS_WALTHER_H2:   dict(mass_mult=1.0, temp_mode='walther',   mass_mode='jeans',  kernel='H2'),
    K6_JEANS_T6500:        dict(mass_mult=1.0, temp_mode='const6500', mass_mode='jeans',  kernel='4p1mp'),
    K6_FILTER_WALTHER:     dict(mass_mult=1.0, temp_mode='walther',   mass_mode='filter', kernel='4p1mp'),
}
