"""Exact k = 6 Fully Causal Covariant Cattaneo Filtering-Mass background integrator with LIVE CLASS sigma(M).

Portable, self-contained module for the public release repository (no hardcoded host paths).
Evolves the strictly k = 6, zero-free-lag-parameter, critically damped covariant Cattaneo PDE:
  (-Box_ret + 3*Theta*D + 4*Theta^2) P = 4*Theta^2 p_F,   Theta = 3 H_geom
In FLRW (N = ln a):
  P_NN + (12 + eps_H) P_N + 36 (P - p_F) = 0,   eps_H = H_N / H = hcp / hc^2 - 1.
Writes table.bin including the appended Hermite channel for pFbar' = d(pF_bar)/dtau [Mpc^-1]
so that delta(p_F) = b_F * Delta_m + pFbar' * (theta_m / k^2) transforms covariantly under
residual synchronous-gauge time shifts.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(NATIVE / 'k6_jeans') not in sys.path:
    sys.path.insert(0, str(NATIVE / 'k6_jeans'))

from causal_models import MODEL_SPEC
from jeans_history import (
    H100, G_SI, KB_SI, MP_SI, MSUN_SI, RHO_CRIT100_SI, RHO_CRIT100_MSUN_MPC3,
    gbar_and_pdf, igm_T_and_mu, filtering_mass_spline, classy_sigma_table, lcdm_D0, thermal_grid
)

LN2 = float(np.log(2.0))
_LNM_GRID_COLD = np.linspace(np.log(1e3), np.log(1e16), 161)
_K_GRID_COLD = np.geomspace(1e-4, 2e5, 4200)
_LNK_GRID_COLD = np.log(_K_GRID_COLD)


def _dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=64)
def _classy_sigma_cold_cached(wb_r, wc_r, logA_r, ns_r, tau_r, h_r, kmax, kpd):
    """Converged live CLASS sigma(M, z=0) down to M = 10^3 M_sun (kmax = 300/500 Mpc^-1) + exact z_re(tau)."""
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
        'tau_reio': float(tau_r),
        'YHe': 'BBN',
        'T_cmb': 2.7255,
        'N_ur': 0,
        'N_ncdm': 1,
        'deg_ncdm': 3,
        'm_ncdm': 0.02,
        'T_ncdm': (4.0 / 11.0) ** (1.0 / 3.0) * (3.044 / 3.0) ** 0.25,
    })
    cosmo.compute()
    z_re = float(cosmo.get_current_derived_parameters(['z_reio'])['z_reio'])
    mask_c = _K_GRID_COLD <= kmax
    kc = _K_GRID_COLD[mask_c]
    kt = _K_GRID_COLD[~mask_c]
    pk_in = np.array([cosmo.pk_lin(float(k), 0.0) for k in kc], dtype=np.float64)
    slope_hi = np.log(pk_in[-1] / pk_in[-6]) / np.log(kc[-1] / kc[-6])
    pk_all = np.concatenate([pk_in, pk_in[-1] * ((kt / kc[-1]) ** slope_hi)])
    om_nu = float(cosmo.Omega_nu * (h_r ** 2))
    cosmo.struct_cleanup()
    cosmo.empty()

    wm_tot = float(wb_r + wc_r + om_nu)
    rho_m0 = RHO_CRIT100_MSUN_MPC3 * wm_tot
    Delta2 = (_K_GRID_COLD ** 3) * pk_all / (2.0 * np.pi * np.pi)
    lnsig = np.empty_like(_LNM_GRID_COLD)
    _trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    for idx, lnM in enumerate(_LNM_GRID_COLD):
        R = (3.0 * np.exp(lnM) / (4.0 * np.pi * rho_m0)) ** (1.0 / 3.0)
        y = _K_GRID_COLD * R
        W = np.where(y < 1e-3, 1.0 - 0.1 * y * y, 3.0 * (np.sin(y) - y * np.cos(y)) / (y ** 3))
        lnsig[idx] = 0.5 * np.log(max(1e-30, float(_trapz(Delta2 * W * W, _LNK_GRID_COLD))))
    return tuple(lnsig.tolist()), wm_tot, z_re


_OFFLINE_CACHE_NOTICED = False


def _load_offline_sigma_cache(wb, wc, logA, ns, tau):
    """Offline fallback using bundled data/v40_sigma_cache.json when classy is unavailable (F9)."""
    global _OFFLINE_CACHE_NOTICED
    cache_path = NATIVE.parent / 'data' / 'v40_sigma_cache.json'
    if not cache_path.is_file():
        return None
    data = json.loads(cache_path.read_text()).get('entries', {})
    best_e, best_d, best_k = None, 1e9, None
    for key, e in data.items():
        parts = [float(x) for x in key.split('_')]
        if len(parts) != 5:
            continue
        dist = abs(wb - parts[0]) / 1e-4 + abs(wc - parts[1]) / 1e-3 + abs(logA - parts[2]) / 1e-2 + abs(ns - parts[3]) / 1e-2 + abs(tau - parts[4]) / 1e-2
        if dist < best_d:
            best_d, best_e, best_k = dist, e, key
    if best_e is not None and best_d < 0.05:
        if not _OFFLINE_CACHE_NOTICED:
            print(f"[offline] classy unavailable; using bundled data/v40_sigma_cache.json (nearest tuple {best_k}, dist={best_d:.4g}).", file=sys.stderr)
            _OFFLINE_CACHE_NOTICED = True
        sp = CubicSpline(np.array(best_e['lnM'], dtype=np.float64), np.array(best_e['ln_sigma'], dtype=np.float64))
        return sp, float(best_e['wm_tot']), float(best_e['z_re'])
    return None


def classy_sigma_table_cold(wb, wc, logA, ns, tau, h_val, locked_precision=False):
    kmax = 500.0 if locked_precision else 40.0
    kpd = 20 if locked_precision else 15
    try:
        lnsig_t, wm_tot, z_re = _classy_sigma_cold_cached(
            round(float(wb), 7), round(float(wc), 7), round(float(logA), 6),
            round(float(ns), 6), round(float(tau), 5), round(float(h_val), 4), kmax, kpd
        )
        return CubicSpline(_LNM_GRID_COLD, np.array(lnsig_t, dtype=np.float64)), wm_tot, z_re
    except ImportError:
        cached = _load_offline_sigma_cache(float(wb), float(wc), float(logA), float(ns), float(tau))
        if cached is not None:
            return cached
        raise


def filtering_mass_cold_prereio(a_fine, wm_tot, z_re, include_vbc=False, mass_mult=1.0):
    """Gnedin (2000) Eq. (5) filtering mass with cold neutral pre-reionization IGM above dynamic z_re(tau),
    smooth tanh reionization transition (dz = 0.5), and optional Tseliakhovich-Hirata (2010) streaming velocity."""
    z_fine = 1.0 / a_fine - 1.0
    T_ion, _ = igm_T_and_mu(z_fine, temp_mode='walther')
    z_dec = 150.0
    T_cmb_dec = 2.7255 * (1.0 + z_dec)
    T_cold = np.where(z_fine >= z_dec, 2.7255 * (1.0 + z_fine), T_cmb_dec * (((1.0 + z_fine) / (1.0 + z_dec)) ** 2))
    x_ion = 0.5 * (1.0 - np.tanh((z_fine - float(z_re)) / 0.5))
    T_arr = x_ion * T_ion + (1.0 - x_ion) * T_cold
    mu_arr = x_ion * 0.59 + (1.0 - x_ion) * 1.22
    cs2 = (5.0 / 3.0) * KB_SI * T_arr / (mu_arr * MP_SI)
    if include_vbc:
        v_bc = np.where(z_fine < 1090.0, 30000.0 * (1.0 + z_fine) / 1090.0, 0.0)
        cs2 = cs2 + v_bc * v_bc
    denom = 4.0 * np.pi * G_SI * RHO_CRIT100_SI * wm_tot
    invkJ2 = (a_fine * cs2) / denom
    I0 = cumulative_trapezoid(invkJ2, a_fine, initial=0.0)
    I1 = cumulative_trapezoid(invkJ2 * np.sqrt(a_fine), a_fine, initial=0.0)
    invkF2 = np.maximum(1e-60, (3.0 / a_fine) * np.maximum(0.0, I0 - I1 / np.sqrt(a_fine)))
    RF_m = np.pi * np.sqrt(invkF2)
    M_F = (4.0 * np.pi / 3.0) * (RHO_CRIT100_SI * wm_tot) * (RF_m ** 3) / MSUN_SI
    M_F[0] = M_F[1]
    return mass_mult * np.maximum(1e3, M_F)


def _kernel_F_dF(P, kernel):
    Pc = 0.0 if P < 0.0 else (1.0 if P > 1.0 else P)
    if kernel == 'shannon':
        if Pc <= 1e-12 or Pc >= 1.0 - 1e-12:
            return 0.0, 0.0
        inv_4ln2 = 1.0 / (4.0 * LN2)
        F = -(Pc * np.log(Pc) + (1.0 - Pc) * np.log(1.0 - Pc)) * inv_4ln2
        dF = np.log((1.0 - Pc) / Pc) * inv_4ln2
        return float(F), float(dF)
    return float(Pc * (1.0 - Pc)), float(1.0 - 2.0 * Pc)


def _integrate_causal_bg(model, pars, sig_sp, wm_tot, D_lcdm0, live_D_spline=None, z_re=None):
    N_full, fine, a_fine, rho_r, p_r, stride = thermal_grid()
    N_sub = N_full[::stride]
    spec = MODEL_SPEC[model]
    wb = float(pars['wb'])
    wm = float(pars['wb'] + pars['wc'])
    m2 = float(pars['m2'])
    mass = m2 / 9.0
    c1 = float(spec['c1'])
    c2 = float(spec['c2'])
    kernel = spec['kernel']

    if spec['temp_mode'] in ('cold_prereio', 'cold_prereio_vbc'):
        M_fine = filtering_mass_cold_prereio(
            a_fine, wm_tot, z_re=float(z_re),
            include_vbc=(spec['temp_mode'] == 'cold_prereio_vbc'),
            mass_mult=spec['mass_mult'],
        )
        lnM_fine = np.log(np.clip(M_fine, 1e3, 1e16))
    else:
        M_fine = filtering_mass_spline(a_fine, wm_tot, temp_mode=spec['temp_mode'], mass_mult=spec['mass_mult'])
        lnM_fine = np.log(np.clip(M_fine, 1e5, 1e16))
    sig_unitD_fine = np.exp(sig_sp(lnM_fine)) / D_lcdm0

    a0 = float(a_fine[0])
    wr_eff = (float(rho_r[0]) / 3.0) * (a0 ** 4)
    a_eq = wr_eff / wm
    D0 = (2.0 / 3.0) * a_eq * (1.0 + 1.5 * (a0 / a_eq))
    Dp0 = a0
    D_init = float(live_D_spline(fine[0])) if live_D_spline is not None else D0
    s_init = float(sig_unitD_fine[0]) * max(D_init, 1e-30)
    p_init, _ = gbar_and_pdf(1.0 / max(s_init, 1e-30))

    n_sub = len(N_sub)
    step = float(N_sub[1] - N_sub[0])
    step_full = float(N_full[1] - N_full[0])

    def eval_rhs(y, i):
        W, Wp, P, Pp, D, Dp = y
        aa = float(a_fine[i])
        a2 = aa * aa
        D_use = float(live_D_spline(fine[i])) if live_D_spline is not None else D
        Dp_use = float(live_D_spline(fine[i], 1)) if live_D_spline is not None else Dp

        s_val = float(sig_unitD_fine[i]) * max(D_use, 1e-30)
        nu = 1.0 / max(s_val, 1e-30)
        p_src, pdf_val = gbar_and_pdf(nu)
        dp_ddelta = nu * pdf_val / 3.0

        F, dFdP = _kernel_F_dF(P, kernel)
        F_N = dFdP * Pp

        dN_on = float(fine[i] - N_full[0])
        if dN_on <= 0.0:
            F, F_N = 0.0, 0.0
        elif dN_on < 0.25:
            t = dN_on / 0.25
            tap = (t ** 3) * (10.0 - 15.0 * t + 6.0 * t * t)
            tap_N = (30.0 * t * t * ((1.0 - t) ** 2)) / 0.25
            F_N = tap * F_N + tap_N * F
            F = tap * F

        b = mass * W
        disc = b * b + a2 * (wm / (aa * a2) + float(rho_r[i]) / 3.0 + mass * F) + 2.0 * mass * Wp
        if not np.isfinite(disc) or disc <= 0.0:
            raise ArithmeticError(f'Negative Hc discriminant at fine node {i} (a={aa:.3e})')
        hc = np.sqrt(disc) - b
        if not np.isfinite(hc) or hc <= 0.0:
            raise ArithmeticError(f'Non-positive hc at fine node {i}')
        H = hc / aa
        rho_de = mass * (F + 2.0 * (Wp - hc * W) / a2)
        p_de = -mass * (F + 2.0 * hc * W / a2)
        hcp = -0.5 * (hc * hc + a2 * (float(p_r[i]) + 3.0 * p_de))
        eps_H = hcp / (hc * hc) - 1.0
        Om_a = (wm / (aa * a2)) / (H * H)

        Ppp = -(3.0 + eps_H + c1) * Pp - c2 * (P - p_src)
        up_F = hc * F_N
        wpp = (hcp + 4.0 * hc * hc) * W - 0.5 * a2 * up_F
        pn = -mass * (up_F + (2.0 / a2) * ((hcp - 2.0 * hc * hc) * W + hc * Wp)) / hc
        Dpp = -(2.0 + eps_H) * Dp + 1.5 * Om_a * D

        dy = np.array([Wp / hc, wpp / hc, Pp, Ppp, Dp, Dpp], dtype=np.float64)
        extra = (F, hc * Pp, H, hc, hcp, rho_de, p_de, pn, P, nu, s_val, dp_ddelta, Om_a, D_use, Dp_use, p_src)
        return dy, extra

    y = np.array([0.0, 0.0, p_init, 0.0, D0, Dp0], dtype=np.float64)
    rows_sub = np.empty((n_sub, 18), dtype=np.float64)
    n_fine = len(fine)
    for r_idx in range(n_sub):
        i = 2 * r_idx
        k1, ex = eval_rhs(y, i)
        rows_sub[r_idx, :2] = y[:2]
        rows_sub[r_idx, 2:18] = ex
        if i + 2 < n_fine:
            k2, _ = eval_rhs(y + 0.5 * step * k1, i + 1)
            k3, _ = eval_rhs(y + 0.5 * step * k2, i + 1)
            k4, _ = eval_rhs(y + step * k3, i + 2)
            y = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    drho_sub = CubicSpline(N_sub, rows_sub[:, 7])(N_sub, 1)
    H2_sub = rows_sub[:, 4] ** 2
    bianchi_sub = float(np.max(np.abs(drho_sub + 3.0 * (rows_sub[:, 7] + rows_sub[:, 8])) / np.maximum(H2_sub, 1e-12)))
    overshoot = float(np.max(rows_sub[:, 10] - rows_sub[:, 17]))

    rows = CubicSpline(N_sub, rows_sub, axis=0)(N_full)
    rows[:, 7] = CubicHermiteSpline(N_sub, rows_sub[:, 7], -3.0 * (rows_sub[:, 7] + rows_sub[:, 8]))(N_full)
    return N_full, rows, dict(
        wb=wb, wm=wm, wm_tot=wm_tot, m2=m2, step=0.5 * step_full,
        bianchi_res=bianchi_sub, overshoot=overshoot,
        z_re=float(z_re) if z_re is not None else None,
        M_F_min_Msun=float(np.min(M_fine[a_fine > 0.01])),
        N_sub=N_sub, p_src_sub=rows_sub[:, 17].copy(),
    )


def trajectory(model, pars, live_D_spline=None, locked_precision=False):
    wb, wc, logA, ns = float(pars['wb']), float(pars['wc']), float(pars['logA']), float(pars['ns'])
    spec = MODEL_SPEC[model]
    is_cold = spec['temp_mode'] in ('cold_prereio', 'cold_prereio_vbc')
    if is_cold:
        tau = float(pars['tau'])
        sig1, wm_tot1, z_re1 = classy_sigma_table_cold(wb, wc, logA, ns, tau, 0.676, locked_precision=locked_precision)
        D_lcdm1 = lcdm_D0(wb, wc, 0.676)
        N, rows1, meta1 = _integrate_causal_bg(model, pars, sig1, wm_tot1, D_lcdm1, live_D_spline=live_D_spline, z_re=z_re1)
        h1 = float(rows1[-1, 4])
        if abs(h1 - 0.676) > 0.0025:
            sig2, wm_tot2, z_re2 = classy_sigma_table_cold(wb, wc, logA, ns, tau, h1, locked_precision=locked_precision)
            D_lcdm2 = lcdm_D0(wb, wc, h1)
            return _integrate_causal_bg(model, pars, sig2, wm_tot2, D_lcdm2, live_D_spline=live_D_spline, z_re=z_re2)
        return N, rows1, meta1
    sig1, wm_tot1 = classy_sigma_table(wb, wc, logA, ns, 0.676, locked_precision=locked_precision)
    D_lcdm1 = lcdm_D0(wb, wc, 0.676)
    N, rows1, meta1 = _integrate_causal_bg(model, pars, sig1, wm_tot1, D_lcdm1, live_D_spline=live_D_spline)
    h1 = float(rows1[-1, 4])
    if abs(h1 - 0.676) > 0.0025:
        sig2, wm_tot2 = classy_sigma_table(wb, wc, logA, ns, h1, locked_precision=locked_precision)
        D_lcdm2 = lcdm_D0(wb, wc, h1)
        return _integrate_causal_bg(model, pars, sig2, wm_tot2, D_lcdm2, live_D_spline=live_D_spline)
    return N, rows1, meta1


def build_native(folder, model, pars, live_D_spline=None, causal_pert=True, disable_dH_term=False, locked_precision=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    spec = MODEL_SPEC[model]
    N, rows, p = trajectory(model, pars, live_D_spline=live_D_spline, locked_precision=locked_precision)
    W, Wp, F, Pp_tau, H, h, hp, rho, pr, pN, P_val, nu, s_val, dp_dd, Om, D, Dp, p_src = rows.T
    pF_tau_p = CubicSpline(p['N_sub'], p['p_src_sub'])(N, 1) * h
    np.savez(
        folder / 'background.npz',
        N=N, H=H, hc=h, hcp=hp, U=P_val, Up=Pp_tau, W=W, Wp=Wp,
        rho=rho, p=pr, F=F, P_causal=P_val, p_filter=p_src, pF_tau_p=pF_tau_p,
        nu=nu, s=s_val, dp_ddelta=dp_dd, Om=Om, D=D, Dp=Dp
    )

    N_half = np.linspace(N[0], 0.0, 2 * (len(N) - 1) + 1)
    force = np.zeros((len(N_half), 2), dtype=np.float64)
    pfp_force = None

    if causal_pert:
        vals = np.column_stack([P_val, Pp_tau * H100, W / H100, Wp, rho * (H100 ** 2), pr * (H100 ** 2)])
        ds = CubicSpline(N, vals)(N, 1)
        ds[:, 0] = Pp_tau / h
        ds[:, 1] = (-11.0 * Pp_tau - 36.0 * h * (P_val - p_src)) * H100
        ds[:, 2] = Wp / (h * H100)
        ds[:, 4] = -3.0 * (rho + pr) * (H100 ** 2)
        ds[:, 5] = pN * (H100 ** 2)
        dp_dd_sp = CubicSpline(N, dp_dd)
        force[:, 0] = dp_dd_sp(N_half)
        force[:, 1] = dp_dd_sp(N_half, 1)
        pFp_sp = CubicSpline(N, pF_tau_p * H100)
        pfp_force = np.column_stack([pFp_sp(N_half), pFp_sp(N_half, 1)])
        kind_code = 9.0
        kern_flag = 1.0 if spec['kernel'] == 'shannon' else 0.0
        dh_flag = 1.0 if disable_dH_term else 0.0
    else:
        F_tau_p = CubicSpline(N, F)(N, 1) * h
        vals = np.column_stack([F, F_tau_p * H100, W / H100, Wp, rho * (H100 ** 2), pr * (H100 ** 2)])
        ds = CubicSpline(N, vals)(N, 1)
        ds[:, 0] = F_tau_p / h
        ds[:, 2] = Wp / (h * H100)
        ds[:, 4] = -3.0 * (rho + pr) * (H100 ** 2)
        ds[:, 5] = pN * (H100 ** 2)
        kind_code = 1.0
        kern_flag = 0.0
        dh_flag = 0.0

    with (folder / 'table.bin').open('wb') as f:
        header = np.array([
            len(N) - 1, N[0], 2.0 * p['step'], kind_code,
            p['m2'] * (H100 ** 2), 0.0, 1.0, 0.0, -2.0, kern_flag, dh_flag
        ], dtype='=f8')
        header.tofile(f)
        CubicHermiteSpline(N, vals, ds).c.transpose(1, 0, 2).astype('=f8').tofile(f)
        force.astype('=f8').tofile(f)
        if pfp_force is not None:
            pfp_force.astype('=f8').tofile(f)

    z_peak = None
    cross = np.flatnonzero((P_val - 0.5)[1:] * (P_val - 0.5)[:-1] < 0)
    if len(cross):
        k = cross[0]
        z_peak = float(np.expm1(-brentq(CubicSpline(N, P_val - 0.5), N[k], N[k + 1])))

    drho_dN_num = CubicSpline(N, rho)(N, 1)
    bianchi_res = max(p['bianchi_res'], float(np.max(np.abs(drho_dN_num + 3.0 * (rho + pr)) / np.maximum(H * H, 1e-12))))

    meta = dict(
        params=dict(WM=p['wm'], WB=p['wb'], m2=p['m2'], c1=spec['c1'], c2=spec['c2']),
        model=model, causal_pert=causal_pert, h=float(H[-1]),
        P0=float(P_val[-1]), p_filter0=float(p_src[-1]), overshoot=float(p['overshoot']),
        s0=float(s_val[-1]), D_today=float(D[-1]), z_peak=z_peak,
        w0=float(pr[-1] / rho[-1]) if abs(rho[-1]) > 1e-12 else -1.0,
        M_RT2_over_H02=float((p['m2'] / 12.0) / (H[-1] ** 2)),
        Omega_DE=float(rho[-1] / (H[-1] ** 2)),
        bianchi_max_res=float(bianchi_res),
        z_re=p.get('z_re'),
        M_F_min_Msun=p.get('M_F_min_Msun'),
        table_sha=_sha(folder / 'table.bin'),
    )
    _dump(folder / 'history.json', meta)
    _dump(folder / 'primordial.json', dict(A_s=float(np.exp(pars['logA']) * 1e-10), n_s=float(pars['ns']), tau_reio=float(pars['tau'])))
    return meta
