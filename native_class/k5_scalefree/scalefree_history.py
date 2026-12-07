"""Portable exact background integrator & table.bin builder for Cosmic Levity v3.0 (k = 5).

Supports:
  - mode='weyl3_atom'  (sf_mode == 12):
      dq/dN - 3*delta_M*q = kappa * rhob * (Theta * R_{F,phys} / v_atom) * chi(P) * [dP/dN]_+
  - mode='const_gamma' (sf_mode == 11):
      dq/dN + gamma*q     = kappa_b * rhob * chi(P) * [dP/dN]_+

Includes LIVE CLASS sigma(M), exact Hermite channels (pFbar', q_bg, W_F, dln(R_{F,phys})/dN),
optional general growth-dependent Gnedin (2000) filtering ODE verification, and strictly
symmetric-hyperbolic regulator defaults (c_E = 0.25, alpha_D = 0.5).
"""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np
from scipy.integrate import cumulative_trapezoid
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

from scalefree_models import MODEL_SPEC
from causal_history import classy_sigma_table_cold, filtering_mass_cold_prereio
from jeans_history import (
    H100, G_SI, KB_SI, MP_SI, MSUN_SI, RHO_CRIT100_SI, RHO_CRIT100_MSUN_MPC3,
    gbar_and_pdf, igm_T_and_mu, filtering_mass_spline, classy_sigma_table, lcdm_D0, thermal_grid,
)

M2_REF = 12.0  # Arbitrary unit-scaling reference for W = (3 a / M2_REF) A_0; cancels identically in all observables
C_H100 = 2997.92458  # c / H100 in Mpc
V_ATOM_OVER_C = math.sqrt(13.605693122994 / 938.27208816e6)  # Exact CODATA sqrt(Ry / m_p c^2) = 1.204193e-4
PI_OVER_2SQRT2 = math.pi / (2.0 * math.sqrt(2.0))  # Exact Oppenheimer-Snyder cycloid action factor


def _cold_atomic_M_fine_v4(a_fine, wm_tot, z_re, mass_mult=1.0):
    """Exact Compton+adiabatic cold pre-reionization Gnedin M_F floored by Barkana-Loeb T_vir=1e4 K M_atom."""
    z_f = 1.0 / a_fine - 1.0
    T_wal, _ = igm_T_and_mu(z_f, temp_mode='walther')
    T_pre = np.minimum(2.7255 * (1.0 + z_f), 2.7255 * ((1.0 + z_f) ** 2) / 151.0)
    f_ion = 0.5 * (1.0 - np.tanh((z_f - float(z_re)) / 0.8))
    T_cold = f_ion * T_wal + (1.0 - f_ion) * T_pre
    mu_cold = f_ion * 0.59 + (1.0 - f_ion) * 1.22
    cs_cold = np.sqrt((5.0 / 3.0) * KB_SI * T_cold / (mu_cold * MP_SI))
    denom = 4.0 * np.pi * G_SI * RHO_CRIT100_SI * wm_tot
    invkJ2 = (a_fine * cs_cold * cs_cold) / denom
    I0 = cumulative_trapezoid(invkJ2, a_fine, initial=0.0)
    I1 = cumulative_trapezoid(invkJ2 * np.sqrt(a_fine), a_fine, initial=0.0)
    invkF2 = np.maximum(1e-60, (3.0 / a_fine) * np.maximum(0.0, I0 - I1 / np.sqrt(a_fine)))
    RF_m = np.pi * np.sqrt(invkF2)
    M_cold = np.maximum(1e3, (4.0 * np.pi / 3.0) * (RHO_CRIT100_SI * wm_tot) * (RF_m ** 3) / MSUN_SI)
    M_cold[0] = M_cold[1]
    rho_m = RHO_CRIT100_SI * wm_tot * (a_fine ** -3)
    Delta_c = 18.0 * (math.pi ** 2)
    M_atom_n = (((2.0 * KB_SI * 1.0e4) / (1.22 * MP_SI * G_SI)) ** 1.5) / np.sqrt((4.0 * math.pi / 3.0) * Delta_c * rho_m) / MSUN_SI
    M_atom_i = (((2.0 * KB_SI * 1.0e4) / (0.59 * MP_SI * G_SI)) ** 1.5) / np.sqrt((4.0 * math.pi / 3.0) * Delta_c * rho_m) / MSUN_SI
    M_atom = np.exp(f_ion * np.log(M_atom_i) + (1.0 - f_ion) * np.log(M_atom_n))
    return mass_mult * ((M_cold ** 4 + M_atom ** 4) ** 0.25)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _integrate_scalefree_bg(model, pars, sig_sp, wm_tot, D_lcdm0, live_D_spline=None, z_re=None, M_fine_override=None):
    N_full, fine, a_fine, rho_r, p_r, stride = thermal_grid()
    N_sub = N_full[::stride]  # 2049 RK4 nodes
    spec = MODEL_SPEC[model]
    mode = spec.get('mode', 'const_gamma')
    wb = float(pars['wb'])
    wm = float(pars['wb'] + pars['wc'])
    gamma_q = float(spec['gamma'])
    kappa_b = float(spec['kappa_fixed']) if spec['kappa_fixed'] is not None else float(pars['kappa_b'])
    mass = M2_REF / 9.0
    c1 = float(spec['c1'])
    c2 = float(spec['c2'])
    cap = float(spec['cap'])
    inv_cap = 1.0 / cap

    if M_fine_override is not None:
        M_fine = np.asarray(M_fine_override, dtype=np.float64)
        lnM_fine = np.log(np.clip(M_fine, 1e3, 1e16))
    elif spec['temp_mode'] == 'cold_prereio_atomic_v4':
        M_fine = _cold_atomic_M_fine_v4(a_fine, wm_tot, z_re=float(z_re), mass_mult=spec['mass_mult'])
        lnM_fine = np.log(np.clip(M_fine, 1e3, 1e16))
    elif spec['temp_mode'] in ('cold_prereio', 'cold_prereio_vbc', 'cold_prereio_atomic'):
        M_fine = filtering_mass_cold_prereio(
            a_fine, wm_tot, z_re=float(z_re),
            include_vbc=(spec['temp_mode'] == 'cold_prereio_vbc'),
            mass_mult=spec['mass_mult'],
        )
        if spec['temp_mode'] == 'cold_prereio_atomic':
            # Barkana & Loeb (2001) Eq. (26) T_vir = 1e4 K (mu=0.6) atomic-cooling floor: ~5.8e7 M_sun at z=6
            z_f = 1.0 / a_fine - 1.0
            M_cool = 3.589e7 * (((1.0 + z_f) / 10.0) ** -1.5) * ((wm_tot / 0.142) ** -0.5)
            M_fine = np.maximum(M_fine, M_cool)
        lnM_fine = np.log(np.clip(M_fine, 1e3, 1e16))
    else:
        M_fine = filtering_mass_spline(a_fine, wm_tot, temp_mode=spec['temp_mode'], mass_mult=spec['mass_mult'])
        lnM_fine = np.log(np.clip(M_fine, 1e5, 1e16))
    sig_unitD_fine = np.exp(sig_sp(lnM_fine)) / D_lcdm0

    # Comoving Gnedin filtering radius R_F(a) [Mpc] and exact d ln(R_{F,phys}) / dN = 1 + (1/3) d ln(M_F) / dN
    rho_m0_msun = RHO_CRIT100_MSUN_MPC3 * wm_tot
    RF_comov_fine = ((3.0 * M_fine) / (4.0 * math.pi * rho_m0_msun)) ** (1.0 / 3.0)
    lnRF_phys_sub = np.log(a_fine[::2] * RF_comov_fine[::2])
    dlnRF_phys_dN_sub = CubicSpline(N_sub, lnRF_phys_sub)(N_sub, 1)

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

    if mode == 'weyl3_action_v4':
        dln_sig_dN_fine = np.gradient(np.log(np.maximum(sig_unitD_fine, 1e-30)), fine)
        sqrt_As = math.sqrt(1e-10 * math.exp(float(pars['logA'])))
        ns_val = float(pars['ns'])
        cw_wff = float(spec.get('cw_wff', 6.0 * math.sqrt(2.0)))

        def eval_rhs(y, i):
            W, Wp, D, Dp, q_bg, lnPhi, FW, FWN = y
            aa = float(a_fine[i])
            a2 = aa * aa
            D_use = float(live_D_spline(fine[i])) if live_D_spline is not None else D
            Dp_use = float(live_D_spline(fine[i], 1)) if live_D_spline is not None else Dp
            s_val = float(sig_unitD_fine[i]) * max(D_use, 1e-30)
            nu = 1.0 / max(s_val, 1e-30)
            p_src, pdf_val = gbar_and_pdf(nu)
            dp_ddelta = nu * pdf_val / 3.0
            dpF_dN = nu * pdf_val * (float(dln_sig_dN_fine[i]) + Dp_use / max(D_use, 1e-30))
            dN_on = float(fine[i] - N_full[0])
            tap = 0.0 if dN_on <= 0.0 else (1.0 if dN_on >= 0.25 else ((dN_on / 0.25) ** 3) * (10.0 - 15.0 * (dN_on / 0.25) + 6.0 * ((dN_on / 0.25) ** 2)))

            b = mass * W
            disc = b * b + a2 * (wm / (aa * a2) + float(rho_r[i]) / 3.0 + max(0.0, q_bg)) + 2.0 * mass * Wp
            if not np.isfinite(disc) or disc <= 0.0:
                raise ArithmeticError(f'Negative Hc discriminant at fine node {i} (a={aa:.3e})')
            hc = math.sqrt(disc) - b
            H = hc / aa
            phi = -(M2_REF * W * inv_cap) / (3.0 * hc)
            dM = -phi / inv_cap
            rho_de = q_bg + mass * 2.0 * (Wp - hc * W) / a2
            p_de = -q_bg - mass * 2.0 * hc * (1.0 - phi) * W / a2
            hcp = -0.5 * (hc * hc + a2 * (float(p_r[i]) + 3.0 * p_de))
            eps_H = hcp / (hc * hc) - 1.0
            Om_a = (wm / (aa * a2)) / (H * H)
            rhob = wb / (aa * a2)

            kH_Mpc = (aa * H) / C_H100
            v_circ_c = math.sqrt(max(0.5 * Om_a, 1e-12)) * kH_Mpc * float(RF_comov_fine[i])
            sigR_kH = sqrt_As * ((max(kH_Mpc, 1e-12) / 0.05) ** (0.5 * (ns_val - 1.0)))
            W_F = 0.5 * PI_OVER_2SQRT2 * (v_circ_c / sigR_kH)
            dO_dN = 6.0 * p_src * (1.0 - p_src) * max(0.0, dpF_dN)
            S_N = tap * kappa_b * rhob * W_F * dO_dN
            S_N_W = math.exp(-3.0 * lnPhi) * S_N
            cw_eff = cw_wff * math.sqrt(max(Om_a, 1e-6))
            q_N = math.exp(3.0 * lnPhi) * max(0.0, FW) + gamma_q * dM * q_bg
            dFW = FWN
            dFWN = -2.0 * cw_eff * FWN - (cw_eff * cw_eff) * (FW - S_N_W)

            up_q = hc * q_N
            wpp = (hcp + (4.0 - 3.0 * phi) * hc * hc) * W - 0.5 * a2 * (up_q / mass)
            pn = -(
                up_q + mass * (2.0 / a2) * ((hcp - 2.0 * (1.0 - phi) * hc * hc) * W + (1.0 - 2.0 * phi) * hc * Wp)
            ) / hc
            Dpp = -(2.0 + eps_H) * Dp + 1.5 * Om_a * D
            dy = np.array([Wp / hc, wpp / hc, Dp, Dpp, q_N, dM, dFW, dFWN], dtype=np.float64)
            extra = (q_bg, hc * max(0.0, dpF_dN), H, hc, hcp, rho_de, p_de, pn, p_src, nu, s_val, dp_ddelta, Om_a, D_use, Dp_use, p_src, q_N, W_F)
            return dy, extra

        y = np.array([0.0, 0.0, D0, Dp0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        def eval_rhs(y, i):
            W, Wp, P, Pp, D, Dp, q_bg = y
            aa = float(a_fine[i])
            a2 = aa * aa
            D_use = float(live_D_spline(fine[i])) if live_D_spline is not None else D
            Dp_use = float(live_D_spline(fine[i], 1)) if live_D_spline is not None else Dp

            s_val = float(sig_unitD_fine[i]) * max(D_use, 1e-30)
            nu = 1.0 / max(s_val, 1e-30)
            p_src, pdf_val = gbar_and_pdf(nu)
            dp_ddelta = nu * pdf_val / 3.0

            chi = 4.0 * P * (1.0 - P)
            dN_on = float(fine[i] - N_full[0])
            if dN_on <= 0.0:
                tap = 0.0
            elif dN_on < 0.25:
                t = dN_on / 0.25
                tap = (t ** 3) * (10.0 - 15.0 * t + 6.0 * t * t)
            else:
                tap = 1.0

            b = mass * W
            disc = b * b + a2 * (wm / (aa * a2) + float(rho_r[i]) / 3.0 + max(0.0, q_bg)) + 2.0 * mass * Wp
            if not np.isfinite(disc) or disc <= 0.0:
                raise ArithmeticError(f'Negative Hc discriminant at fine node {i} (a={aa:.3e})')
            hc = math.sqrt(disc) - b
            if not np.isfinite(hc) or hc <= 0.0:
                raise ArithmeticError(f'Non-positive hc at fine node {i}')
            H = hc / aa

            phi = -(M2_REF * W * inv_cap) / (3.0 * hc)
            dM = -phi / inv_cap
            rho_de = q_bg + mass * 2.0 * (Wp - hc * W) / a2
            p_de = -q_bg - mass * 2.0 * hc * (1.0 - phi) * W / a2
            hcp = -0.5 * (hc * hc + a2 * (float(p_r[i]) + 3.0 * p_de))
            eps_H = hcp / (hc * hc) - 1.0
            Om_a = (wm / (aa * a2)) / (H * H)

            rhob = wb / (aa * a2)
            if mode == 'weyl3_atom':
                W_F = 3.0 * (aa * H * float(RF_comov_fine[i]) / C_H100) / V_ATOM_OVER_C
                q_N = tap * kappa_b * rhob * W_F * chi * max(0.0, Pp) - (-gamma_q * dM) * q_bg
            else:
                W_F = 1.0
                q_N = tap * kappa_b * rhob * chi * max(0.0, Pp) - gamma_q * q_bg

            Ppp = -(3.0 + eps_H + c1) * Pp - c2 * (P - p_src)

            up_q = hc * q_N
            wpp = (hcp + (4.0 - 3.0 * phi) * hc * hc) * W - 0.5 * a2 * (up_q / mass)
            pn = -(
                up_q + mass * (2.0 / a2) * ((hcp - 2.0 * (1.0 - phi) * hc * hc) * W + (1.0 - 2.0 * phi) * hc * Wp)
            ) / hc
            Dpp = -(2.0 + eps_H) * Dp + 1.5 * Om_a * D

            dy = np.array([Wp / hc, wpp / hc, Pp, Ppp, Dp, Dpp, q_N], dtype=np.float64)
            extra = (q_bg, hc * Pp, H, hc, hcp, rho_de, p_de, pn, P, nu, s_val, dp_ddelta, Om_a, D_use, Dp_use, p_src, q_N, W_F)
            return dy, extra

        y = np.array([0.0, 0.0, p_init, 0.0, D0, Dp0, 0.0], dtype=np.float64)
    rows_sub = np.empty((n_sub, 20), dtype=np.float64)
    n_fine = len(fine)
    for r_idx in range(n_sub):
        i = 2 * r_idx
        k1, ex = eval_rhs(y, i)
        rows_sub[r_idx, :2] = y[:2]
        rows_sub[r_idx, 2:20] = ex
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
        mode=mode, wb=wb, wm=wm, wm_tot=wm_tot, m2_ref=M2_REF, gamma=gamma_q, kappa_b=kappa_b,
        inv_cap=inv_cap, cap=cap, step=0.5 * step_full,
        bianchi_res=bianchi_sub, pn_check=pn_check, overshoot=overshoot,
        z_re=float(z_re) if z_re is not None else None,
        N_sub=N_sub, p_src_sub=rows_sub[:, 17].copy(),
        q_bg_sub=rows_sub[:, 2].copy(), q_N_sub=rows_sub[:, 18].copy(),
        W_F_sub=rows_sub[:, 19].copy(), dlnRF_sub=dlnRF_phys_dN_sub.copy(),
        M_F_sub=M_fine[::2].copy(), RF_comov_sub=RF_comov_fine[::2].copy(),
        D_lcdm0=float(D_lcdm0),
    )


def trajectory(model, pars, live_D_spline=None, locked_precision=False, M_fine_override=None):
    wb, wc, logA, ns = float(pars['wb']), float(pars['wc']), float(pars['logA']), float(pars['ns'])
    spec = MODEL_SPEC[model]
    is_cold = spec['temp_mode'] in ('cold_prereio', 'cold_prereio_vbc', 'cold_prereio_atomic', 'cold_prereio_atomic_v4')
    if is_cold:
        tau = float(pars['tau'])
        h0_g = 0.678
        sig1, wm_tot1, z_re1 = classy_sigma_table_cold(wb, wc, logA, ns, tau, h0_g, locked_precision=locked_precision)
        D_lcdm1 = lcdm_D0(wb, wc, h0_g)
        N, rows1, meta1 = _integrate_scalefree_bg(
            model, pars, sig1, wm_tot1, D_lcdm1, live_D_spline=live_D_spline, z_re=z_re1, M_fine_override=M_fine_override,
        )
        h1 = float(rows1[-1, 4])
        if abs(h1 - h0_g) > (0.0025 if locked_precision else 0.006):
            sig2, wm_tot2, z_re2 = classy_sigma_table_cold(wb, wc, logA, ns, tau, h1, locked_precision=locked_precision)
            D_lcdm2 = lcdm_D0(wb, wc, h1)
            return _integrate_scalefree_bg(
                model, pars, sig2, wm_tot2, D_lcdm2, live_D_spline=live_D_spline, z_re=z_re2, M_fine_override=M_fine_override,
            )
        return N, rows1, meta1
    sig1, wm_tot1 = classy_sigma_table(wb, wc, logA, ns, 0.676, locked_precision=locked_precision)
    D_lcdm1 = lcdm_D0(wb, wc, 0.676)
    N, rows1, meta1 = _integrate_scalefree_bg(
        model, pars, sig1, wm_tot1, D_lcdm1, live_D_spline=live_D_spline, M_fine_override=M_fine_override,
    )
    h1 = float(rows1[-1, 4])
    if abs(h1 - 0.676) > 0.0025:
        sig2, wm_tot2 = classy_sigma_table(wb, wc, logA, ns, h1, locked_precision=locked_precision)
        D_lcdm2 = lcdm_D0(wb, wc, h1)
        return _integrate_scalefree_bg(
            model, pars, sig2, wm_tot2, D_lcdm2, live_D_spline=live_D_spline, M_fine_override=M_fine_override,
        )
    return N, rows1, meta1


def build_native(folder, model, pars, live_D_spline=None, causal_pert=True, disable_dH_term=False,
                 locked_precision=False, alpha_D=0.5, c_E=0.25, M_fine_override=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    N, rows, p = trajectory(
        model, pars, live_D_spline=live_D_spline, locked_precision=locked_precision, M_fine_override=M_fine_override,
    )
    W, Wp, q_bg, Pp_tau, H, h, hp, rho, pr, pN, P_val, nu, s_val, dp_dd, Om, D, Dp, p_src, q_N, W_F = rows.T
    pF_N_sub = CubicSpline(p['N_sub'], p['p_src_sub'])
    pF_tau_p = pF_N_sub(N, 1) * h
    delta_M = p['m2_ref'] * W / (3.0 * h)
    phi_arr = -delta_M * p['inv_cap']
    M_F_full = CubicSpline(p['N_sub'], p['M_F_sub'])(N)
    RF_comov_full = CubicSpline(p['N_sub'], p['RF_comov_sub'])(N)
    np.savez(
        folder / 'background.npz',
        N=N, H=H, hc=h, hcp=hp, U=P_val, Up=Pp_tau, W=W, Wp=Wp,
        rho=rho, p=pr, q_bg=q_bg, q_N=q_N, W_F=W_F, P_causal=P_val, p_filter=p_src, pF_tau_p=pF_tau_p,
        nu=nu, s=s_val, dp_ddelta=dp_dd, Om=Om, D=D, Dp=Dp,
        delta_M=delta_M, phi=phi_arr, M_F=M_F_full, RF_comov=RF_comov_full,
        D_lcdm0=np.array([p['D_lcdm0']], dtype=np.float64),
    )

    N_half = np.linspace(N[0], 0.0, 2 * (len(N) - 1) + 1)
    force = np.zeros((len(N_half), 2), dtype=np.float64)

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
    qbg_sp = CubicHermiteSpline(p['N_sub'], p['q_bg_sub'] * (H100 ** 2), p['q_N_sub'] * (H100 ** 2))
    qbg_force = np.column_stack([qbg_sp(N_half), qbg_sp(N_half, 1)])

    is_weyl3 = p['mode'] in ('weyl3_atom', 'weyl3_action_v4')
    kind_code = 12.0 if is_weyl3 else 11.0
    dh_flag = 2.0 if not causal_pert else (1.0 if disable_dH_term else 0.0)

    with (folder / 'table.bin').open('wb') as f:
        header = np.array([
            len(N) - 1, N[0], 2.0 * p['step'], kind_code,
            p['m2_ref'] * (H100 ** 2), float(p['inv_cap']),
            float(p['gamma']), float(p['kappa_b']), float(c_E), float(alpha_D), dh_flag,
        ], dtype='=f8')
        header.tofile(f)
        CubicHermiteSpline(N, vals, ds).c.transpose(1, 0, 2).astype('=f8').tofile(f)
        force.astype('=f8').tofile(f)
        pfp_force.astype('=f8').tofile(f)
        qbg_force.astype('=f8').tofile(f)
        if is_weyl3:
            wf_sp = CubicSpline(p['N_sub'], p['W_F_sub'])
            wf_force = np.column_stack([wf_sp(N_half), wf_sp(N_half, 1)])
            rfln_sp = CubicSpline(p['N_sub'], p['dlnRF_sub'])
            rfln_force = np.column_stack([rfln_sp(N_half), rfln_sp(N_half, 1)])
            wf_force.astype('=f8').tofile(f)
            rfln_force.astype('=f8').tofile(f)

    z_peak = None
    cross = np.flatnonzero((P_val - 0.5)[1:] * (P_val - 0.5)[:-1] < 0)
    if len(cross):
        k = cross[0]
        z_peak = float(np.expm1(-brentq(CubicSpline(N, P_val - 0.5), N[k], N[k + 1])))

    drho_dN_num = CubicSpline(N, rho)(N, 1)
    bianchi_res = max(p['bianchi_res'], float(np.max(np.abs(drho_dN_num + 3.0 * (rho + pr)) / np.maximum(H * H, 1e-12))))

    meta = dict(
        model=model, mode=p['mode'], h=float(H[-1]), H0=float(H[-1] * 100.0),
        Omega_DE=float(rho[-1] / (H[-1] ** 2)), w0=float(pr[-1] / rho[-1]),
        P0=float(P_val[-1]), pF0=float(p_src[-1]), q_bg0=float(q_bg[-1]),
        W_F0=float(W_F[-1]), delta_M0=float(delta_M[-1]), phi0=float(phi_arr[-1]),
        gamma=float(p['gamma']), kappa_b=float(p['kappa_b']),
        c_E=float(c_E), alpha_D=float(alpha_D),
        z_peak=z_peak, overshoot=float(p['overshoot']),
        bianchi_max_res=bianchi_res, pn_check=float(p['pn_check']),
        table_sha=sha(folder / 'table.bin'),
    )
    dump(folder / 'history.json', meta)
    return meta
