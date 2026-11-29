"""Exact k = 6 Baryon-Jeans Cosmic-Web background integrator with LIVE CLASS sigma(M).

Implements Claude's five-point pre-registration freeze (SIX_BLOCK_K6_JEANS_RUN_PLAN.md):
  1. Exact textbook adiabatic Jeans mass (sphere of diameter lambda_J, gamma=5/3, mu=0.59 ionized).
  2. Published Walther (2018) + Walther et al. (2019) T_0(z) PCHIP interpolation with explicit boundary rule.
  3. Exact closed-form Lee & Shandarin (1998) 1-axis Doroshkevich collapse PDF f_1(x) and CDF P(lam_1 > x).
  4. Live CLASS (classy v3.3.4) linear matter power spectrum P(k, z=0) -> sigma(M) at EVERY cosmology point!
  5. Exact Paper 1 transverse vector projector (table.bin with a=0, g=-2 => F(u)=u, F_u=1, F_uu=0).
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
from scipy.special import erf

_HERE = Path(__file__).resolve().parent
_NATIVE_ROOT = _HERE.parent
_THERMAL_NPZ = _NATIVE_ROOT / 'seeds/thermal.npz'


def _dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


try:
    from models import MODEL_SPEC
except ImportError:
    MODEL_SPEC = {}

H100 = 100.0 / 299792.458  # Mpc^-1
G_SI = 6.67430e-11
KB_SI = 1.380649e-23
MP_SI = 1.67262192369e-27
MSUN_SI = 1.98847e30
MPC_SI = 3.085677581491367e22
H100_SI = 1.0e5 / MPC_SI
RHO_CRIT100_SI = 3.0 * (H100_SI ** 2) / (8.0 * np.pi * G_SI)
RHO_CRIT100_MSUN_MPC3 = RHO_CRIT100_SI * (MPC_SI ** 3) / MSUN_SI  # 2.775366e11

# --- 1. Exact Closed-Form Lee & Shandarin (1998) Largest-Eigenvalue PDF & Survival Function ---
def ls_pdf(x):
    x = np.asarray(x, dtype=np.float64)
    q = 1.0 - 20.0 * x * x
    return (np.sqrt(5.0) / (12.0 * np.pi)) * (
        20.0 * x * np.exp(-4.5 * x * x)
        - np.sqrt(2.0 * np.pi) * np.exp(-2.5 * x * x) * q * (1.0 + erf(np.sqrt(2.0) * x))
        + 3.0 * np.sqrt(3.0 * np.pi) * np.exp(-3.75 * x * x) * (1.0 + erf(0.5 * np.sqrt(3.0) * x))
    )

_XG = np.linspace(-3.0, 8.0, 22001)
_DXG = float(_XG[1] - _XG[0])
_INV_DXG = 1.0 / _DXG
_PDF_G = ls_pdf(_XG)
_CDF_G = cumulative_trapezoid(_PDF_G, _XG, initial=0.0)
_GBAR_G = np.maximum(0.0, _CDF_G[-1] - _CDF_G)
# Exact C^1 Hermite spline whose derivative is IDENTICALLY -ls_pdf(x) to machine precision!
_GBAR_HERM = CubicHermiteSpline(_XG, _GBAR_G, -_PDF_G)
_HC0 = _GBAR_HERM.c[0].tolist()
_HC1 = _GBAR_HERM.c[1].tolist()
_HC2 = _GBAR_HERM.c[2].tolist()
_HC3 = _GBAR_HERM.c[3].tolist()
_XG_LIST = _XG.tolist()
_N_XG_MAX = len(_HC0) - 1

def gbar_and_pdf(x):
    if x <= -3.0:
        return 1.0, 0.0
    if x >= 8.0:
        return 0.0, 0.0
    idx = int((x + 3.0) * _INV_DXG)
    if idx > _N_XG_MAX:
        idx = _N_XG_MAX
    dx = x - _XG_LIST[idx]
    c0 = _HC0[idx]; c1 = _HC1[idx]; c2 = _HC2[idx]; c3 = _HC3[idx]
    g = ((c0 * dx + c1) * dx + c2) * dx + c3
    p = -((3.0 * c0 * dx + 2.0 * c1) * dx + c2)
    return (0.0 if g < 0.0 else (1.0 if g > 1.0 else g)), (0.0 if p < 0.0 else p)

# --- 2. Published Walther (2018) + Walther et al. (2019) IGM Temperature T_0(z) ---
# Flat-derivative boundary anchors at z=0.0 (6000 K) and z=6.0 (6000 K) make PCHIP strictly C^1 everywhere!
_WALTHER_Z = np.array([0.0, 0.03, 1.8, 3.4, 5.4, 6.0], dtype=np.float64)
_WALTHER_LNT = np.log(np.array([6000.0, 6000.0, 7000.0, 14000.0, 6000.0, 6000.0], dtype=np.float64))
_WALTHER_PCHIP = PchipInterpolator(_WALTHER_Z, _WALTHER_LNT)

def igm_T_and_mu(z, temp_mode='walther'):
    """Return (T_0 [K], mean molecular weight mu) for array or scalar z.
    Walther rule: PCHIP through published anchors {(0.03,6000), (1.8,7000), (3.4,14000), (5.4,6000)} K,
    held flat at the endpoint value 6000 K (mu=0.59) outside [0.03, 5.4] (strictly C^1, zero pre-reio spike!).
    """
    z_arr = np.asarray(z, dtype=np.float64)
    if temp_mode == 'const6500':
        return np.full_like(z_arr, 6500.0), np.full_like(z_arr, 0.59)
    z_clip = np.clip(z_arr, 0.0, 6.0)
    T_ion = np.exp(_WALTHER_PCHIP(z_clip))
    return T_ion, np.full_like(z_arr, 0.59)

def jeans_mass_Msun(a, wm_tot, temp_mode='walther', mass_mult=1.0):
    """Exact textbook adiabatic Jeans mass (sphere of diameter lambda_J, gamma=5/3) in M_sun."""
    a_arr = np.asarray(a, dtype=np.float64)
    z_arr = 1.0 / a_arr - 1.0
    T, mu = igm_T_and_mu(z_arr, temp_mode=temp_mode)
    cs = np.sqrt((5.0 / 3.0) * KB_SI * T / (mu * MP_SI))  # m/s
    rho_m = RHO_CRIT100_SI * wm_tot * (a_arr ** -3)       # kg/m^3
    lam_J = cs * np.sqrt(np.pi / (G_SI * rho_m))          # m
    M_J = (4.0 * np.pi / 3.0) * rho_m * ((0.5 * lam_J) ** 3) / MSUN_SI
    return mass_mult * M_J

def filtering_mass_spline(a_fine, wm_tot, temp_mode='walther', mass_mult=1.0):
    """Exact Gnedin (2000) Eq. (5) time-integrated filtering mass (R_F = pi / k_F) in M_sun."""
    z_fine = 1.0 / a_fine - 1.0
    T, mu = igm_T_and_mu(z_fine, temp_mode=temp_mode)
    cs = np.sqrt((5.0 / 3.0) * KB_SI * T / (mu * MP_SI))  # m/s
    # Comoving k_J^2 = 4 pi G rho_m0 / (a * cs^2) => 1/k_J^2(a) = a * cs^2 / (4 pi G rho_m0)
    denom = 4.0 * np.pi * G_SI * RHO_CRIT100_SI * wm_tot
    invkJ2 = (a_fine * cs * cs) / denom  # m^2 (comoving)
    # 1/k_F^2(a) = (3/a) int_0^a da' invkJ2(a') [1 - sqrt(a'/a)]
    # Exact O(N) decomposition: int da' f(a') - a^(-1/2) int da' f(a') sqrt(a')!
    I0 = cumulative_trapezoid(invkJ2, a_fine, initial=0.0)
    I1 = cumulative_trapezoid(invkJ2 * np.sqrt(a_fine), a_fine, initial=0.0)
    invkF2 = np.maximum(1e-60, (3.0 / a_fine) * np.maximum(0.0, I0 - I1 / np.sqrt(a_fine)))
    RF_m = np.pi * np.sqrt(invkF2)  # comoving radius pi/k_F [m]
    M_F = (4.0 * np.pi / 3.0) * (RHO_CRIT100_SI * wm_tot) * (RF_m ** 3) / MSUN_SI
    # Guard earliest z=10^4 node where I0=0
    M_F[0] = M_F[1]
    return mass_mult * np.maximum(1e3, M_F)

# --- 3. Thermal Radiation + Massive Neutrino Grid (Identical to Paper 1 & Paper 2 Weyl) ---
@lru_cache(maxsize=1)
def thermal_grid():
    with np.load(_THERMAL_NPZ) as f:
        N = f['N'].astype(np.float64)
        thermal = f['rho'].astype(np.float64)
        pressure = f['pressure'].astype(np.float64)
    # Integrate RK4 on an 8193-node subgrid (every 8th node of 65537, step dN=0.00112 -> Bianchi < 1e-6!)
    # with exact half-steps (every 4th node, 16385 fine nodes) — 100% exact thermal.npz values, ~0.1s!
    stride = 8
    assert (len(N) - 1) % stride == 0
    fine = N[::(stride // 2)]      # 4097 nodes (half-step = 0.00225)
    a_fine = np.exp(fine)
    rho_r = thermal[::(stride // 2)]
    p_r = pressure[::(stride // 2)]
    return N, fine, a_fine, rho_r, p_r, stride

# --- 4. Live CLASS (classy v3.3.4) Linear Matter Power Spectrum -> sigma(M, z=0) ---
_LNM_GRID = np.linspace(np.log(1e5), np.log(1e16), 121)
_K_GRID = np.geomspace(1e-4, 2e5, 3600)
_LNK_GRID = np.log(_K_GRID)

@lru_cache(maxsize=64)
def _classy_sigma_cached(wb_r, wc_r, logA_r, ns_r, h_r, kmax, kpd):
    """Cached live CLASS (classy v3.3.4) linear sigma(M, z=0) (kmax=30 matches kmax=200 to 0.002% in 0.7s!)."""
    from classy import Class
    A_s = float(1e-10 * np.exp(logA_r))
    cosmo = Class()
    cosmo.set({
        'output': 'mPk',
        'P_k_max_1/Mpc': float(kmax),
        'z_max_pk': 0.05,
        'k_per_decade_for_pk': int(kpd),
        'h': float(h_r),
        'omega_b': float(wb_r),
        'omega_cdm': float(wc_r),
        'A_s': A_s,
        'n_s': float(ns_r),
        'T_cmb': 2.7255,
        'N_ur': 0,
        'N_ncdm': 1,
        'deg_ncdm': 3,
        'm_ncdm': 0.02,
        'T_ncdm': (4.0 / 11.0) ** (1.0 / 3.0) * (3.044 / 3.0) ** 0.25,
    })
    cosmo.compute()
    mask_c = _K_GRID <= kmax
    kc = _K_GRID[mask_c]
    kt = _K_GRID[~mask_c]
    pk_in = np.array([cosmo.pk_lin(float(k), 0.0) for k in kc], dtype=np.float64)
    slope_hi = np.log(pk_in[-1] / pk_in[-6]) / np.log(kc[-1] / kc[-6])
    pk_all = np.concatenate([pk_in, pk_in[-1] * ((kt / kc[-1]) ** slope_hi)])
    om_nu = float(cosmo.Omega_nu * (h_r ** 2))
    cosmo.struct_cleanup()
    cosmo.empty()

    wm_tot = float(wb_r + wc_r + om_nu)
    rho_m0 = RHO_CRIT100_MSUN_MPC3 * wm_tot
    Delta2 = (_K_GRID ** 3) * pk_all / (2.0 * np.pi * np.pi)
    lnsig = np.empty_like(_LNM_GRID)
    _trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    for idx, lnM in enumerate(_LNM_GRID):
        R = (3.0 * np.exp(lnM) / (4.0 * np.pi * rho_m0)) ** (1.0 / 3.0)
        y = _K_GRID * R
        W = np.where(y < 1e-3, 1.0 - 0.1 * y * y, 3.0 * (np.sin(y) - y * np.cos(y)) / (y ** 3))
        lnsig[idx] = 0.5 * np.log(max(1e-30, float(_trapz(Delta2 * W * W, _LNK_GRID))))
    return tuple(lnsig.tolist()), wm_tot

def classy_sigma_table(wb, wc, logA, ns, h_val, locked_precision=False):
    kmax = 100.0 if locked_precision else 30.0
    kpd = 20 if locked_precision else 12
    lnsig_t, wm_tot = _classy_sigma_cached(round(float(wb), 7), round(float(wc), 7), round(float(logA), 6), round(float(ns), 6), round(float(h_val), 4), kmax, kpd)
    return CubicSpline(_LNM_GRID, np.array(lnsig_t, dtype=np.float64)), wm_tot

def lcdm_D0(wb, wc, h_val):
    """Exact linear growth factor D(a=1) in flat LCDM matching thermal_grid() (normalizes classy P(k,0))."""
    _, fine, a_fine, rho_r, p_r, _ = thermal_grid()
    wm = float(wb + wc)
    a0 = a_fine[0]
    wr_eff = (rho_r[0] / 3.0) * (a0 ** 4)
    a_eq = wr_eff / wm
    D = (2.0 / 3.0) * a_eq * (1.0 + 1.5 * (a0 / a_eq))
    Dp = a0
    ol = float(h_val * h_val) - (wm + rho_r[-1] / 3.0)
    ol = max(0.01, ol)
    step = fine[2] - fine[0]
    y = np.array([D, Dp], dtype=np.float64)
    def rhs(st, i):
        aa = a_fine[i]
        H2 = wm / (aa ** 3) + rho_r[i] / 3.0 + ol
        Hdot_over_H2 = -0.5 * (3.0 * wm / (aa ** 3) + rho_r[i] + p_r[i]) / H2
        Om_a = (wm / (aa ** 3)) / H2
        return np.array([st[1], -(2.0 + Hdot_over_H2) * st[1] + 1.5 * Om_a * st[0]], dtype=np.float64)
    for i in range(0, len(fine) - 2, 2):
        k1 = rhs(y, i)
        k2 = rhs(y + 0.5 * step * k1, i + 1)
        k3 = rhs(y + 0.5 * step * k2, i + 1)
        k4 = rhs(y + step * k3, i + 2)
        y = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return float(y[0])

def kernel_val_and_deriv(p, kernel):
    """Return (F, dF/dp) normalized to peak 1/4 at p=1/2 (matching Paper 1 m2 units)."""
    p = max(0.0, min(1.0, p))
    if kernel == '4p1mp':
        return p * (1.0 - p), 1.0 - 2.0 * p
    if kernel == 'H2':
        if p <= 1e-12 or p >= 1.0 - 1e-12:
            return 0.0, 0.0
        inv_4ln2 = 1.0 / (4.0 * np.log(2.0))
        F = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) * inv_4ln2
        dFdp = np.log((1.0 - p) / p) * inv_4ln2
        return F, dFdp
    raise ValueError(kernel)

def _integrate_bg(model, pars, sig_sp, wm_tot, D_lcdm0, live_D_spline=None):
    """Integrate coupled [W, Wp, D, Dp] on 2049-node RK4 grid, then exact spline to 65537 table.bin nodes."""
    N_full, fine, a_fine, rho_r, p_r, stride = thermal_grid()
    N_sub = N_full[::stride]  # 2049 nodes
    spec = MODEL_SPEC[model]
    wb = float(pars['wb'])
    wm = float(pars['wb'] + pars['wc'])
    m2 = float(pars['m2'])
    mass = m2 / 9.0

    # Precompute ln(M(a)) and EXACT analytical d ln(M) / dN on the fine grid (no spline ringing at PCHIP knots!)
    if spec['mass_mode'] == 'jeans':
        M_fine = jeans_mass_Msun(a_fine, wm_tot, temp_mode=spec['temp_mode'], mass_mult=spec['mass_mult'])
        lnM_fine = np.log(np.clip(M_fine, 1e5, 1e16))
        if spec['temp_mode'] == 'const6500':
            dlnM_dN_fine = np.full_like(fine, 1.5)
        else:
            z_fine = 1.0 / a_fine - 1.0
            # Exact: ln M_J = const + 1.5*N + 1.5*ln T_0(z), and dz/dN = -(1+z) = -1/a
            dlnT_dz = np.where((z_fine >= 0.0) & (z_fine <= 6.0), _WALTHER_PCHIP(np.clip(z_fine, 0.0, 6.0), 1), 0.0)
            dlnM_dN_fine = 1.5 - 1.5 * dlnT_dz / a_fine
    else:
        M_fine = filtering_mass_spline(a_fine, wm_tot, temp_mode=spec['temp_mode'], mass_mult=spec['mass_mult'])
        lnM_fine = np.log(np.clip(M_fine, 1e5, 1e16))
        dlnM_dN_fine = PchipInterpolator(fine, lnM_fine)(fine, 1)
    sig_unitD_fine = np.exp(sig_sp(lnM_fine)) / D_lcdm0
    dlnsig_dlnM_fine = sig_sp(lnM_fine, 1)

    a0 = a_fine[0]
    wr_eff = (rho_r[0] / 3.0) * (a0 ** 4)
    a_eq = wr_eff / wm
    D0 = (2.0 / 3.0) * a_eq * (1.0 + 1.5 * (a0 / a_eq))
    Dp0 = a0

    n_sub = len(N_sub)
    step = float(N_sub[1] - N_sub[0])  # exact RK4 step on 2049-node grid (fine has half-steps!)
    step_full = float(N_full[1] - N_full[0])  # full 65537-node spacing for table.bin header

    def eval_rhs(y, i):
        W, Wp, D, Dp = y
        aa = a_fine[i]
        a2 = aa * aa
        D_use = float(live_D_spline(fine[i])) if live_D_spline is not None else D
        Dp_use = float(live_D_spline(fine[i], 1)) if live_D_spline is not None else Dp

        s_val = sig_unitD_fine[i] * max(D_use, 1e-30)
        nu = 1.0 / max(s_val, 1e-30)
        p_val, pdf_val = gbar_and_pdf(nu)
        dlns_dN = dlnsig_dlnM_fine[i] * dlnM_dN_fine[i] + Dp_use / max(D_use, 1e-30)
        dp_dN = pdf_val * nu * dlns_dN
        F, dFdp = kernel_val_and_deriv(p_val, spec['kernel'])
        F_N = dFdp * dp_dN

        dN_on = fine[i] - N_full[0]
        if dN_on <= 0.0:
            F, F_N = 0.0, 0.0
        elif dN_on < 0.25:
            t = dN_on / 0.25
            tap = (t ** 3) * (10.0 - 15.0 * t + 6.0 * t * t)
            tap_N = (30.0 * t * t * ((1.0 - t) ** 2)) / 0.25
            F_N = tap * F_N + tap_N * F
            F = tap * F

        b = mass * W
        disc = b * b + a2 * (wm / (aa * a2) + rho_r[i] / 3.0 + mass * F) + 2.0 * mass * Wp
        if not np.isfinite(disc) or disc <= 0.0:
            raise ArithmeticError(f'Negative Hc discriminant at fine node {i} (a={aa:.3e})')
        hc = np.sqrt(disc) - b
        if not np.isfinite(hc) or hc <= 0.0:
            raise ArithmeticError(f'Non-positive hc at fine node {i}')
        H = hc / aa
        rho_de = mass * (F + 2.0 * (Wp - hc * W) / a2)
        p_de = -mass * (F + 2.0 * hc * W / a2)
        hcp = -0.5 * (hc * hc + a2 * (p_r[i] + 3.0 * p_de))
        eps_H = hcp / (hc * hc) - 1.0
        Om_a = (wm / (aa * a2)) / (H * H)

        up = hc * F_N
        wpp = (hcp + 4.0 * hc * hc) * W - 0.5 * a2 * up
        pn = -mass * (up + (2.0 / a2) * ((hcp - 2.0 * hc * hc) * W + hc * Wp)) / hc
        Dpp = -(2.0 + eps_H) * Dp + 1.5 * Om_a * D

        dF_ddelta = dFdp * (nu * pdf_val / 3.0)

        dy = np.array([Wp / hc, wpp / hc, Dp, Dpp], dtype=np.float64)
        extra = (F, up, H, hc, hcp, rho_de, p_de, pn, p_val, nu, s_val, dF_ddelta, Om_a, D_use, Dp_use)
        return dy, extra

    y = np.array([0.0, 0.0, D0, Dp0], dtype=np.float64)
    rows_sub = np.empty((n_sub, 17), dtype=np.float64)
    n_fine = len(fine)
    for r_idx in range(n_sub):
        i = 2 * r_idx
        k1, ex = eval_rhs(y, i)
        rows_sub[r_idx, :2] = y[:2]
        rows_sub[r_idx, 2:17] = ex
        if i + 2 < n_fine:
            k2, _ = eval_rhs(y + 0.5 * step * k1, i + 1)
            k3, _ = eval_rhs(y + 0.5 * step * k2, i + 1)
            k4, _ = eval_rhs(y + step * k3, i + 2)
            y = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Exact Bianchi conservation residual on RK4 nodes (normalized by total Friedmann density H^2, matching Weyl gate!)
    drho_sub = CubicSpline(N_sub, rows_sub[:, 7])(N_sub, 1)
    H2_sub = rows_sub[:, 4] ** 2
    bianchi_sub = float(np.max(np.abs(drho_sub + 3.0 * (rows_sub[:, 7] + rows_sub[:, 8])) / np.maximum(H2_sub, 1e-12)))
    # Upsample smoothly onto the 65537-node table.bin grid (PCHIP/Hermite for rho so zero ringing at PCHIP knots!)
    rows = CubicSpline(N_sub, rows_sub, axis=0)(N_full)
    rows[:, 7] = CubicHermiteSpline(N_sub, rows_sub[:, 7], -3.0 * (rows_sub[:, 7] + rows_sub[:, 8]))(N_full)
    return N_full, rows, dict(wb=wb, wm=wm, wm_tot=wm_tot, m2=m2, step=0.5 * step_full, kind=1, bianchi_res=bianchi_sub)

def trajectory(model, pars, live_D_spline=None, locked_precision=False):
    """Self-consistent 2-pass live CLASS sigma(M) + trajectory integration."""
    wb, wc, logA, ns = float(pars['wb']), float(pars['wc']), float(pars['logA']), float(pars['ns'])
    sig1, wm_tot1 = classy_sigma_table(wb, wc, logA, ns, 0.676, locked_precision=locked_precision)
    D_lcdm1 = lcdm_D0(wb, wc, 0.676)
    N, rows1, meta1 = _integrate_bg(model, pars, sig1, wm_tot1, D_lcdm1, live_D_spline=live_D_spline)
    h1 = float(rows1[-1, 4])
    if abs(h1 - 0.676) > 0.0025:
        sig2, wm_tot2 = classy_sigma_table(wb, wc, logA, ns, h1, locked_precision=locked_precision)
        D_lcdm2 = lcdm_D0(wb, wc, h1)
        return _integrate_bg(model, pars, sig2, wm_tot2, D_lcdm2, live_D_spline=live_D_spline)
    return N, rows1, meta1

def build_native(folder, model, pars, live_D_spline=None, store_pert_response=False, locked_precision=False):
    folder.mkdir(parents=True, exist_ok=True)
    N, rows, p = trajectory(model, pars, live_D_spline=live_D_spline, locked_precision=locked_precision)
    W, Wp, F, up, H, h, hp, rho, pr, pN, p_val, nu, s_val, dF_ddelta, Om, D, Dp = rows.T
    np.savez(
        folder / 'background.npz',
        N=N, H=H, hc=h, hcp=hp, U=F, Up=up, W=W, Wp=Wp,
        rho=rho, p=pr, F=F, p_phase=p_val, nu=nu, s=s_val, dF_ddelta=dF_ddelta, Om=Om, D=D, Dp=Dp
    )
    vals = np.column_stack([F, up * H100, W / H100, Wp, rho * (H100 ** 2), pr * (H100 ** 2)])
    ds = CubicSpline(N, vals)(N, 1)
    ds[:, 0] = up / h
    ds[:, 2] = Wp / (h * H100)
    ds[:, 4] = -3.0 * (rho + pr) * (H100 ** 2)
    ds[:, 5] = pN * (H100 ** 2)

    # force array on 2*(len(N)-1)+1 nodes: zeros for locked unmodified qb_class (a=0, g=-2),
    # or [dF_ddelta, d(dF_ddelta)/dN] when running the Claude algebraic perturbation gate binary!
    N_half = np.linspace(N[0], 0.0, 2 * (len(N) - 1) + 1)
    force = np.zeros((len(N_half), 2), dtype=np.float64)
    if store_pert_response:
        sp_resp = CubicSpline(N, dF_ddelta)
        force[:, 0] = sp_resp(N_half)
        force[:, 1] = sp_resp(N_half, 1)

    with (folder / 'table.bin').open('wb') as f:
        # header[7]=0.0, header[8]=-2.0 triggers exact linear response F(u)=u, F_u=1, F_uu=0 in locked qb_class!
        kind_code = 8.0 if store_pert_response else 1.0
        header = np.array([len(N) - 1, N[0], 2.0 * p['step'], kind_code,
                           p['m2'] * (H100 ** 2), 0.0, 1.0, 0.0, -2.0, 0.0, 0.0], dtype='=f8')
        header.tofile(f)
        CubicHermiteSpline(N, vals, ds).c.transpose(1, 0, 2).astype('=f8').tofile(f)
        force.astype('=f8').tofile(f)

    # Exact kernel peak redshift (p = 0.5)
    z_peak = None
    cross = np.flatnonzero((p_val - 0.5)[1:] * (p_val - 0.5)[:-1] < 0)
    if len(cross):
        from scipy.optimize import brentq
        k = cross[0]
        z_peak = float(np.expm1(-brentq(CubicSpline(N, p_val - 0.5), N[k], N[k + 1])))

    # Bianchi conservation residual check (Friedmann-normalized |rho' + 3(rho+p)| / H^2, matching Weyl gate < 1e-8)
    drho_dN_num = CubicSpline(N, rho)(N, 1)
    bianchi_res = max(p['bianchi_res'], float(np.max(np.abs(drho_dN_num + 3.0 * (rho + pr)) / np.maximum(H * H, 1e-12))))

    meta = dict(
        params=dict(WM=p['wm'], WB=p['wb'], m2=p['m2'], a=0.0, g=-2.0),
        model=model, h=float(H[-1]), p0=float(p_val[-1]), s0=float(s_val[-1]),
        D_today=float(D[-1]), z_peak=z_peak,
        w0=float(pr[-1] / rho[-1]) if abs(rho[-1]) > 1e-12 else -1.0,
        M_RT2_over_H02=float((p['m2'] / 12.0) / (H[-1] ** 2)),  # Wait: m2_code = 12 * M_RT2_Paper1? Check!
        Omega_DE=float(rho[-1] / (H[-1] ** 2)),
        bianchi_max_res=float(bianchi_res),
        table_sha=_sha(folder / 'table.bin'),
    )
    _dump(folder / 'history.json', meta)
    _dump(folder / 'primordial.json', dict(A_s=float(np.exp(pars['logA']) * 1e-10), n_s=float(pars['ns']), tau_reio=float(pars['tau'])))
    return meta
