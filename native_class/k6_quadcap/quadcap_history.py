"""Exact k = 6 Pure-Metric Quadratic Horizon Capacitor (QuadCap_RT) background integrator with LIVE CLASS sigma(M).

Exact FLRW equations (H100 units, conformal Hubble hc = a H, mass = m2 / 9, inv_cap = 1 / |delta_{M,cap}|):
  phi   = -delta_M / |delta_{M,cap}| = -m2 * W * inv_cap / (3 * hc)
  rho   = mass * [ F + (2 / a^2) * (Wp - hc * W) ]                 (identical to bare RT!)
  p     = -mass * [ F + (2 * hc * (1 - phi) * W) / a^2 ]
  W''   = [ hcp + (4 - 3 * phi) * hc^2 ] * W - 0.5 * a^2 * hc * F_N
  p_N   = -mass * [ F_N + (2 / (a^2 * hc)) * ((hcp - 2*(1-phi)*hc^2)*W + (1 - 2*phi)*hc*Wp) ]
  P_NN  = -(3 + eps_H + 9) * P_N - 36 * (P - p_F)
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent
NATIVE = OUT.parent
if str(OUT) not in sys.path:
    sys.path.insert(0, str(OUT))
if str(NATIVE / 'k6_causal') not in sys.path:
    sys.path.append(str(NATIVE / 'k6_causal'))
if str(NATIVE / 'k6_jeans') not in sys.path:
    sys.path.append(str(NATIVE / 'k6_jeans'))


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


from quadcap_models import MODEL_SPEC
from causal_history import classy_sigma_table_cold, filtering_mass_cold_prereio, _kernel_F_dF
from jeans_history import (
    H100, gbar_and_pdf, filtering_mass_spline, classy_sigma_table, lcdm_D0, thermal_grid
)


def _integrate_quadcap_bg(model, pars, sig_sp, wm_tot, D_lcdm0, live_D_spline=None, z_re=None):
    N_full, fine, a_fine, rho_r, p_r, stride = thermal_grid()
    N_sub = N_full[::stride]  # 2049 RK4 nodes
    spec = MODEL_SPEC[model]
    wb = float(pars['wb'])
    wm = float(pars['wb'] + pars['wc'])
    m2 = float(pars['m2'])
    mass = m2 / 9.0
    c1 = float(spec['c1'])
    c2 = float(spec['c2'])
    cap = spec['cap']
    inv_cap = 0.0 if (cap is None or cap <= 0.0) else (1.0 / float(cap))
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

        # QuadCap_RT (0,0) component is identical to bare RT!
        b = mass * W
        disc = b * b + a2 * (wm / (aa * a2) + float(rho_r[i]) / 3.0 + mass * F) + 2.0 * mass * Wp
        if not np.isfinite(disc) or disc <= 0.0:
            raise ArithmeticError(f'Negative Hc discriminant at fine node {i} (a={aa:.3e})')
        hc = np.sqrt(disc) - b
        if not np.isfinite(hc) or hc <= 0.0:
            raise ArithmeticError(f'Non-positive hc at fine node {i}')
        H = hc / aa

        # Horizon-capacitor saturation ratio phi = -delta_M / |delta_{M,cap}|
        phi = -(m2 * W * inv_cap) / (3.0 * hc)
        rho_de = mass * (F + 2.0 * (Wp - hc * W) / a2)
        p_de = -mass * (F + 2.0 * hc * (1.0 - phi) * W / a2)
        hcp = -0.5 * (hc * hc + a2 * (float(p_r[i]) + 3.0 * p_de))
        eps_H = hcp / (hc * hc) - 1.0
        Om_a = (wm / (aa * a2)) / (H * H)

        Ppp = -(3.0 + eps_H + c1) * Pp - c2 * (P - p_src)

        up_F = hc * F_N
        wpp = (hcp + (4.0 - 3.0 * phi) * hc * hc) * W - 0.5 * a2 * up_F
        pn = -mass * (
            up_F + (2.0 / a2) * ((hcp - 2.0 * (1.0 - phi) * hc * hc) * W + (1.0 - 2.0 * phi) * hc * Wp)
        ) / hc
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
    dp_sub = CubicSpline(N_sub, rows_sub[:, 8])(N_sub, 1)
    H2_sub = rows_sub[:, 4] ** 2
    bianchi_sub = float(np.max(np.abs(drho_sub + 3.0 * (rows_sub[:, 7] + rows_sub[:, 8])) / np.maximum(H2_sub, 1e-12)))
    pn_check = float(np.max(np.abs(dp_sub - rows_sub[:, 9]) / np.maximum(H2_sub, 1e-12)))
    overshoot = float(np.max(rows_sub[:, 10] - rows_sub[:, 17]))

    rows = CubicSpline(N_sub, rows_sub, axis=0)(N_full)
    rows[:, 7] = CubicHermiteSpline(N_sub, rows_sub[:, 7], -3.0 * (rows_sub[:, 7] + rows_sub[:, 8]))(N_full)
    return N_full, rows, dict(
        wb=wb, wm=wm, wm_tot=wm_tot, m2=m2, inv_cap=inv_cap, cap=cap, step=0.5 * step_full,
        bianchi_res=bianchi_sub, pn_check=pn_check, overshoot=overshoot,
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
        h0_g = 0.678
        sig1, wm_tot1, z_re1 = classy_sigma_table_cold(wb, wc, logA, ns, tau, h0_g, locked_precision=locked_precision)
        D_lcdm1 = lcdm_D0(wb, wc, h0_g)
        N, rows1, meta1 = _integrate_quadcap_bg(model, pars, sig1, wm_tot1, D_lcdm1, live_D_spline=live_D_spline, z_re=z_re1)
        h1 = float(rows1[-1, 4])
        if abs(h1 - h0_g) > (0.0025 if locked_precision else 0.006):
            sig2, wm_tot2, z_re2 = classy_sigma_table_cold(wb, wc, logA, ns, tau, h1, locked_precision=locked_precision)
            D_lcdm2 = lcdm_D0(wb, wc, h1)
            return _integrate_quadcap_bg(model, pars, sig2, wm_tot2, D_lcdm2, live_D_spline=live_D_spline, z_re=z_re2)
        return N, rows1, meta1
    h0_guess = 0.681 if spec['cap'] is not None else 0.676
    sig1, wm_tot1 = classy_sigma_table(wb, wc, logA, ns, h0_guess, locked_precision=locked_precision)
    D_lcdm1 = lcdm_D0(wb, wc, h0_guess)
    N, rows1, meta1 = _integrate_quadcap_bg(model, pars, sig1, wm_tot1, D_lcdm1, live_D_spline=live_D_spline)
    h1 = float(rows1[-1, 4])
    if abs(h1 - h0_guess) > 0.0025:
        sig2, wm_tot2 = classy_sigma_table(wb, wc, logA, ns, h1, locked_precision=locked_precision)
        D_lcdm2 = lcdm_D0(wb, wc, h1)
        return _integrate_quadcap_bg(model, pars, sig2, wm_tot2, D_lcdm2, live_D_spline=live_D_spline)
    return N, rows1, meta1


def build_native(folder, model, pars, live_D_spline=None, causal_pert=True, disable_dH_term=False, locked_precision=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    spec = MODEL_SPEC[model]
    N, rows, p = trajectory(model, pars, live_D_spline=live_D_spline, locked_precision=locked_precision)
    W, Wp, F, Pp_tau, H, h, hp, rho, pr, pN, P_val, nu, s_val, dp_dd, Om, D, Dp, p_src = rows.T
    pF_N_sub = CubicSpline(p['N_sub'], p['p_src_sub'])
    pF_tau_p = pF_N_sub(N, 1) * h
    delta_M = p['m2'] * W / (3.0 * h)
    phi_arr = -delta_M * p['inv_cap']
    np.savez(
        folder / 'background.npz',
        N=N, H=H, hc=h, hcp=hp, U=P_val, Up=Pp_tau, W=W, Wp=Wp,
        rho=rho, p=pr, F=F, P_causal=P_val, p_filter=p_src, pF_tau_p=pF_tau_p,
        nu=nu, s=s_val, dp_ddelta=dp_dd, Om=Om, D=D, Dp=Dp,
        delta_M=delta_M, phi=phi_arr,
    )

    N_half = np.linspace(N[0], 0.0, 2 * (len(N) - 1) + 1)
    force = np.zeros((len(N_half), 2), dtype=np.float64)

    # Always write full pars[3]==10 QuadCap_RT table format (even for homog diagnostic where dh_flag=2 disables delta P!)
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

    kind_code = 10.0
    inv_cap_slot = float(p['inv_cap'])
    kern_flag = 1.0 if spec['kernel'] == 'shannon' else 0.0
    if not causal_pert:
        dh_flag = 2.0  # homog diagnostic: delta P = 0 while retaining exact QuadCap_RT metric perturbations!
    else:
        dh_flag = 1.0 if disable_dH_term else 0.0

    with (folder / 'table.bin').open('wb') as f:
        header = np.array([
            len(N) - 1, N[0], 2.0 * p['step'], kind_code,
            p['m2'] * (H100 ** 2), inv_cap_slot, 1.0, 0.0, -2.0, kern_flag, dh_flag
        ], dtype='=f8')
        header.tofile(f)
        CubicHermiteSpline(N, vals, ds).c.transpose(1, 0, 2).astype('=f8').tofile(f)
        force.astype('=f8').tofile(f)
        pfp_force.astype('=f8').tofile(f)

    z_peak = None
    cross = np.flatnonzero((P_val - 0.5)[1:] * (P_val - 0.5)[:-1] < 0)
    if len(cross):
        k = cross[0]
        z_peak = float(np.expm1(-brentq(CubicSpline(N, P_val - 0.5), N[k], N[k + 1])))

    drho_dN_num = CubicSpline(N, rho)(N, 1)
    bianchi_res = max(p['bianchi_res'], float(np.max(np.abs(drho_dN_num + 3.0 * (rho + pr)) / np.maximum(H * H, 1e-12))))

    meta = dict(
        params=dict(WM=p['wm'], WB=p['wb'], m2=p['m2'], c1=spec['c1'], c2=spec['c2'], cap=spec['cap'], inv_cap=p['inv_cap']),
        model=model, causal_pert=causal_pert, h=float(H[-1]),
        P0=float(P_val[-1]), p_filter0=float(p_src[-1]), overshoot=float(p['overshoot']),
        s0=float(s_val[-1]), D_today=float(D[-1]), z_peak=z_peak,
        w0=float(pr[-1] / rho[-1]) if abs(rho[-1]) > 1e-12 else -1.0,
        M_RT2_over_H02=float((p['m2'] / 12.0) / (H[-1] ** 2)),
        Omega_DE=float(rho[-1] / (H[-1] ** 2)),
        delta_M0=float(delta_M[-1]),
        phi0=float(phi_arr[-1]),
        F_T0=float(3.0 + 2.0 * delta_M[-1]),
        bianchi_max_res=float(bianchi_res),
        pn_analytic_max_res=float(p['pn_check']),
        z_re=p.get('z_re'),
        M_F_min_Msun=p.get('M_F_min_Msun'),
        table_sha=sha(folder / 'table.bin'),
    )
    dump(folder / 'history.json', meta)
    dump(folder / 'primordial.json', dict(A_s=float(np.exp(pars['logA']) * 1e-10), n_s=float(pars['ns']), tau_reio=float(pars['tau'])))
    return meta
