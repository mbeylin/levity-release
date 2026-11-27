"""Exact k = 6 Fully Causal Covariant Cattaneo Filtering-Mass background integrator with LIVE CLASS sigma(M).

Matches btg_levity_p2_k6_jeans/jeans_history.py's EXACT thermal.npz conventions (rho_r/3, p_r,
wm = wb + wc, Meszaros D0/Dp0, sig_unitD_fine = exp(sig_sp)/D_lcdm0, and 65537-node table.bin upsampling),
while evolving the strictly k = 6, zero-free-lag-parameter, critically damped covariant Cattaneo PDE:
  (-Box_ret + 3*Theta*D + 4*Theta^2) P = 4*Theta^2 p_F,   Theta = 3 H_geom
In FLRW (N = ln a):
  P_NN + (12 + eps_H) P_N + 36 (P - p_F) = 0,   eps_H = H_N / H = hcp / hc^2 - 1.
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.optimize import brentq
import sys

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
if str(OUT) not in sys.path:
    sys.path.insert(0, str(OUT))
if str(ROOT / 'btg_levity_p2_k6_jeans') not in sys.path:
    sys.path.append(str(ROOT / 'btg_levity_p2_k6_jeans'))
from local import dump, sha
from causal_models import MODEL_SPEC
from jeans_history import (
    H100, gbar_and_pdf, filtering_mass_spline, classy_sigma_table, lcdm_D0, thermal_grid
)

LN2 = float(np.log(2.0))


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


def _integrate_causal_bg(model, pars, sig_sp, wm_tot, D_lcdm0, live_D_spline=None):
    N_full, fine, a_fine, rho_r, p_r, stride = thermal_grid()
    N_sub = N_full[::stride]  # 2049 RK4 nodes
    spec = MODEL_SPEC[model]
    wb = float(pars['wb'])
    wm = float(pars['wb'] + pars['wc'])
    m2 = float(pars['m2'])
    mass = m2 / 9.0
    c1 = float(spec['c1'])  # 9.0  (= 3*Theta/H)
    c2 = float(spec['c2'])  # 36.0 (= 4*Theta^2/H^2)
    kernel = spec['kernel']

    # Exact linear-theory Gnedin (2000) filtering mass M_F(a) on fine grid
    M_fine = filtering_mass_spline(a_fine, wm_tot, temp_mode=spec['temp_mode'], mass_mult=spec['mass_mult'])
    lnM_fine = np.log(np.clip(M_fine, 1e5, 1e16))
    sig_unitD_fine = np.exp(sig_sp(lnM_fine)) / D_lcdm0

    # Exact Meszaros radiation-era initial condition (identical to jeans_history.py!)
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

        # Smooth C^2 turn-on taper over first 0.25 e-fold (at z ~ 10^4 where p_src = 0 anyway)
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

        # Exact critically damped covariant Cattaneo ODE: P_NN + (3 + eps_H + c1) P_N + c2*(P - p_src) = 0
        Ppp = -(3.0 + eps_H + c1) * Pp - c2 * (P - p_src)

        up_F = hc * F_N
        wpp = (hcp + 4.0 * hc * hc) * W - 0.5 * a2 * up_F
        pn = -mass * (up_F + (2.0 / a2) * ((hcp - 2.0 * hc * hc) * W + hc * Wp)) / hc
        Dpp = -(2.0 + eps_H) * Dp + 1.5 * Om_a * D

        dy = np.array([Wp / hc, wpp / hc, Pp, Ppp, Dp, Dpp], dtype=np.float64)
        # Store: F, Pp_tau (= hc * Pp), H, hc, hcp, rho_de, p_de, pn, P, nu, s_val, dp_ddelta, Om_a, D_use, Dp_use, p_src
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

    # Upsample smoothly to 65537-node table.bin grid (identical to jeans_history.py!)
    rows = CubicSpline(N_sub, rows_sub, axis=0)(N_full)
    rows[:, 7] = CubicHermiteSpline(N_sub, rows_sub[:, 7], -3.0 * (rows_sub[:, 7] + rows_sub[:, 8]))(N_full)
    return N_full, rows, dict(
        wb=wb, wm=wm, wm_tot=wm_tot, m2=m2, step=0.5 * step_full,
        bianchi_res=bianchi_sub, overshoot=overshoot
    )


def trajectory(model, pars, live_D_spline=None, locked_precision=False):
    wb, wc, logA, ns = float(pars['wb']), float(pars['wc']), float(pars['logA']), float(pars['ns'])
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
    np.savez(
        folder / 'background.npz',
        N=N, H=H, hc=h, hcp=hp, U=P_val, Up=Pp_tau, W=W, Wp=Wp,
        rho=rho, p=pr, F=F, P_causal=P_val, p_filter=p_src, nu=nu, s=s_val, dp_ddelta=dp_dd, Om=Om, D=D, Dp=Dp
    )

    N_half = np.linspace(N[0], 0.0, 2 * (len(N) - 1) + 1)
    force = np.zeros((len(N_half), 2), dtype=np.float64)

    if causal_pert:
        vals = np.column_stack([P_val, Pp_tau * H100, W / H100, Wp, rho * (H100 ** 2), pr * (H100 ** 2)])
        ds = CubicSpline(N, vals)(N, 1)
        ds[:, 0] = Pp_tau / h
        # Exact analytic d(Pbar')/dN = Pbar'' / h = (-11 * Pp_tau - 36 * h * (P_val - p_src)) * H100
        ds[:, 1] = (-11.0 * Pp_tau - 36.0 * h * (P_val - p_src)) * H100
        ds[:, 2] = Wp / (h * H100)
        ds[:, 4] = -3.0 * (rho + pr) * (H100 ** 2)
        ds[:, 5] = pN * (H100 ** 2)
        # table.h treats force[:, 0..1] as a Cubic Hermite spline (w(N), dw/dN)
        dp_dd_sp = CubicSpline(N, dp_dd)
        force[:, 0] = dp_dd_sp(N_half)
        force[:, 1] = dp_dd_sp(N_half, 1)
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
        table_sha=sha(folder / 'table.bin'),
    )
    dump(folder / 'history.json', meta)
    dump(folder / 'primordial.json', dict(A_s=float(np.exp(pars['logA']) * 1e-10), n_s=float(pars['ns']), tau_reio=float(pars['tau'])))
    return meta
