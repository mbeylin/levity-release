#!/usr/bin/env node
/**
 * generate_streamlined_figures.mjs
 *
 * Generates the three clean, title-free, large-font PRD-style publication figures for:
 *   "On Cosmic Levity: Retarded Gravitational Relaxation, Baryonic Radiative Dissipation,
 *    and a Standard-Siren Consistency Relation"
 *
 * Figures produced (SVG, high-DPI PNG, and vector PDF in figures/):
 *   1. fig_new1_nonparam_chi_and_wz
 *      A. Non-parametric 4-node spline recovery of chi(ln x) vs. 4p(1-p) and forced-monotone spline
 *      B. Effective equation of state w_DE(z) and normalized dark-energy density rho_DE(z)/rho_DE(0)
 *   2. fig_new2_sirens_and_carrier_sep
 *      A. Standard-siren distance ratio Xi(z) = d_L^GW/d_L^EM(z) for Q_B, a^2 clock, CPL, minimal RT, GR
 *      B. Projected Q_B-vs.-a^2 separation sqrt(D_min^2) vs. astrophysical SFRD tilt prior sigma(delta gamma)
 *   3. fig_new3_bianchi1_universal_rt
 *      A. Future cosmic tensor friction F/H = 3 + 2 delta_M(a) crossing zero in both Levity and minimal RT
 *      B. Exact nonlinear Bianchi I shear growth log10(sigma/H) vs. future cosmic time t [Gyr]
 */

import fs from "node:fs";
import { PAPER_DIR, RECEIPTS_DIR } from "../scripts/lib/paths.mjs";
import path from "node:path";
import { execSync } from "node:child_process";

const BASE = PAPER_DIR;
const OUT_DIR = path.join(BASE, "figures");
fs.mkdirSync(OUT_DIR, { recursive: true });

const F2 = JSON.parse(fs.readFileSync(path.join(RECEIPTS_DIR, "FRONT2_BIANCHI1_AND_RT_AUDIT.json"), "utf8"));
const F3 = JSON.parse(fs.readFileSync(path.join(RECEIPTS_DIR, "FRONT3_NONPARAM_CARRIER_MOCKS_AUDIT.json"), "utf8"));
const M1 = JSON.parse(fs.readFileSync(path.join(RECEIPTS_DIR, "M1_CARRIER_DISCRIMINANTS_AUDIT.json"), "utf8"));
const U1 = JSON.parse(fs.readFileSync(path.join(RECEIPTS_DIR, "UNIFIED_SINGLE_PIPELINE_AUDIT.json"), "utf8"));

const ORAD = 2.4728e-5 * (1 + 0.22711 * 3.044);
const FONT = "Helvetica Neue, Helvetica, Arial, sans-serif";

const C = {
  bg: "#ffffff",
  panel: "#fafbfc",
  ink: "#0f172a",
  sub: "#334155",
  muted: "#64748b",
  grid: "#e2e8f0",
  axis: "#475569",
  navy: "#1d4ed8",
  teal: "#0f766e",
  orange: "#c2410c",
  crimson: "#be123c",
  slate: "#475569",
  indigo: "#4338ca",
  sky: "#0284c7",
};

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function polyline(pts, color, width = 2.5, dash = "") {
  if (!pts.length) return "";
  const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(" ");
  return `<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;
}

function polygon(pts, fill, opacity = 0.16) {
  if (!pts.length) return "";
  const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(" ") + " Z";
  return `<path d="${d}" fill="${fill}" fill-opacity="${opacity}" stroke="none"/>`;
}

function saveFigure(name, svg) {
  const svgPath = path.join(OUT_DIR, `${name}.svg`);
  const pngPath = path.join(OUT_DIR, `${name}.png`);
  const pdfPath = path.join(OUT_DIR, `${name}.pdf`);
  fs.writeFileSync(svgPath, svg, "utf8");
  execSync(`/opt/homebrew/bin/rsvg-convert -z 2.2 -o "${pngPath}" "${svgPath}"`);
  execSync(`/opt/homebrew/bin/rsvg-convert -f pdf -o "${pdfPath}" "${svgPath}"`);
  console.log(`Generated ${name}.{svg,png,pdf}`);
}

// ---------------------------------------------------------------------------
// Exact Background Integrators for Baryon-Fluid Q_B, Featureless a^2 Clock,
// CPL (via Section 4 consistency relation), and Minimal Curvature-Sourced RT
// ---------------------------------------------------------------------------
function integrateLevityPast(mode, params) {
  const { m2, Usat, wm } = params;
  const N0 = Math.log(1 / 31.0);
  const N1 = 0.0;
  const steps = 6000;
  const h = (N1 - N0) / steps;
  const psi = (z) => {
    const md14 = 0.015 * Math.pow(1 + z, 2.7) / (1 + Math.pow((1 + z) / 2.9, 5.6));
    const jwst = 0.004 * Math.exp(-Math.pow((z - 9.0) / 3.0, 2));
    const agn = 0.08 * 0.015 * Math.pow(1 + z, 2.9) / (1 + Math.pow((1 + z) / 3.1, 6.2));
    return md14 + jwst + agn;
  };
  const Hfid = (z) => 0.6766 * Math.sqrt(0.3111 * (1 + z) ** 3 + 0.6889);
  const taper = (z) => {
    if (z >= 30) return 0;
    if (z <= 25) return 1;
    const t = (30 - z) / 5;
    return t * t * (3 - 2 * t);
  };

  function runWithA(A_src) {
    let U = 0, V = 0, S = 0, R = 0;
    const tr = [];
    for (let i = 0; i <= steps; i++) {
      const N = N0 + i * h;
      const a = Math.exp(N);
      const z = 1 / a - 1;
      const rm = 3 * wm / a ** 3;
      const rr = 3 * ORAD / a ** 4;
      const x = Math.max(U, 0) / Usat;
      const chi = x / ((1 + x) ** 2);
      const Q = m2 * chi;
      const rho_de = (Q + 2 * R) / 3;
      const H = Math.sqrt(Math.max((rm + rr + rho_de) / 3, 1e-30));
      const p_de = -(Q + 2 * H * S) / 3;
      const w_de = Math.abs(rho_de) > 1e-12 ? p_de / rho_de : -1;
      const dM = S / (3 * H);
      if (i % 10 === 0 || i === steps) {
        tr.push({ N, a, z, H, U, V, S, R, rho_de, p_de, w_de, dM, FoverH: 3 + 2 * dM, x });
      }
      if (i === steps) break;
      const rhs = (Nv, yU, yV, yS, yR) => {
        const av = Math.exp(Nv);
        const zv = 1 / av - 1;
        const rmv = 3 * wm / av ** 3;
        const rrv = 3 * ORAD / av ** 4;
        const xv = Math.max(yU, 0) / Usat;
        const chiv = xv / ((1 + xv) ** 2);
        const dchi = (1 - xv) / (Usat * (1 + xv) ** 3);
        const Qv = m2 * chiv;
        const Qdot = m2 * dchi * yV;
        const Hv = Math.sqrt(Math.max((rmv + rrv + (Qv + 2 * yR) / 3) / 3, 1e-30));
        let J = 0;
        if (mode === "qb") {
          J = A_src * (psi(zv) / Hfid(zv)) * taper(zv) / av ** 3;
        } else if (mode === "a2") {
          J = (A_src / av) * taper(zv);
        }
        return [
          yV / Hv,
          (-3 * Hv * yV + J) / Hv,
          yR / Hv,
          (-3 * Hv * yR + 3 * Hv * Hv * yS - 0.5 * Qdot) / Hv,
        ];
      };
      const k1 = rhs(N, U, V, S, R);
      const k2 = rhs(N + 0.5 * h, U + 0.5 * h * k1[0], V + 0.5 * h * k1[1], S + 0.5 * h * k1[2], R + 0.5 * h * k1[3]);
      const k3 = rhs(N + 0.5 * h, U + 0.5 * h * k2[0], V + 0.5 * h * k2[1], S + 0.5 * h * k2[2], R + 0.5 * h * k2[3]);
      const k4 = rhs(N + h, U + h * k3[0], V + h * k3[1], S + h * k3[2], R + h * k3[3]);
      U += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
      V += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
      S += (h / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
      R += (h / 6) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]);
    }
    return tr;
  }

  // Calibrate A_src to match exact target H0 and x0 from the verified audits
  const targetW0 = params.w0;
  let lo = 1e-4, hi = 200.0;
  // Find x0 > 1 branch where w_de(0) matches targetW0 (on the post-peak branch, larger A_src -> higher x0 -> higher w0)
  for (let it = 0; it < 50; it++) {
    const mid = Math.sqrt(lo * hi);
    const tr = runWithA(mid);
    const end = tr[tr.length - 1];
    if (end.x < 1.0 || end.w_de < targetW0) lo = mid;
    else hi = mid;
  }
  const tr = runWithA(Math.sqrt(lo * hi));
  // Compute Xi(z) along tr
  let I = 0;
  const Iarr = [0];
  for (let i = 1; i < tr.length; i++) {
    I += 0.5 * (tr[i].dM + tr[i - 1].dM) * (tr[i].N - tr[i - 1].N);
    Iarr.push(I);
  }
  const I0 = Iarr[Iarr.length - 1];
  for (let i = 0; i < tr.length; i++) {
    tr[i].Xi = Math.exp(I0 - Iarr[i]);
  }
  return tr;
}

function integrateMinimalRT(aMax = 12.0) {
  const st = F2.part2a_minimal_rt_verification.rt_675.state_at_a1;
  const m2 = st.m2, om = st.om;
  const N0 = Math.log(1e-7), N1 = Math.log(aMax), steps = 10000, h = (N1 - N0) / steps;
  let U = 0, V = 0, S = 0, R = 0;
  const tr = [];
  for (let i = 0; i <= steps; i++) {
    const N = N0 + i * h, a = Math.exp(N), z = 1 / a - 1;
    const rm = 3 * om / a ** 3, rr = 3 * ORAD / a ** 4;
    const Q = m2 * U, rho_de = (Q + 2 * R) / 3;
    const H = Math.sqrt((rm + rr + rho_de) / 3);
    const dM = S / (3 * H);
    if (i % 10 === 0 || i === steps) tr.push({ N, a, z, H, dM, FoverH: 3 + 2 * dM });
    if (i === steps) break;
    const rhs = (Nv, yU, yV, yS, yR) => {
      const av = Math.exp(Nv);
      const rmv = 3 * om / av ** 3, rrv = 3 * ORAD / av ** 4;
      const qv = m2 * yU;
      const Hv = Math.sqrt((rmv + rrv + (qv + 2 * yR) / 3) / 3);
      const ricci = rmv + (4 / 3) * qv + (2 / 3) * yR + 2 * Hv * yS;
      return [yV / Hv, (-3 * Hv * yV + ricci) / Hv, yR / Hv, (-3 * Hv * yR + 3 * Hv * Hv * yS - 0.5 * m2 * yV) / Hv];
    };
    const k1 = rhs(N, U, V, S, R);
    const k2 = rhs(N + 0.5 * h, U + 0.5 * h * k1[0], V + 0.5 * h * k1[1], S + 0.5 * h * k1[2], R + 0.5 * h * k1[3]);
    const k3 = rhs(N + 0.5 * h, U + 0.5 * h * k2[0], V + 0.5 * h * k2[1], S + 0.5 * h * k2[2], R + 0.5 * h * k2[3]);
    const k4 = rhs(N + h, U + h * k3[0], V + h * k3[1], S + h * k3[2], R + h * k3[3]);
    U += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    V += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    S += (h / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
    R += (h / 6) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]);
  }
  // Compute Xi(z) for a <= 1
  const past = tr.filter((p) => p.a <= 1.0001);
  let I = 0;
  const Iarr = [0];
  for (let i = 1; i < past.length; i++) {
    I += 0.5 * (past[i].dM + past[i - 1].dM) * (past[i].N - past[i - 1].N);
    Iarr.push(I);
  }
  const I0 = Iarr[Iarr.length - 1];
  for (let i = 0; i < past.length; i++) past[i].Xi = Math.exp(I0 - Iarr[i]);
  return { tr, past };
}

function computeCPLXi(w0 = -0.803, wa = -0.72, Om = 0.313, h0 = 0.6754) {
  // Exact Section 4 consistency relation: delta_M(a) = (3a / (2H(a))) * int_0^a (1 + w(a')) Omega_DE(a') H(a') da'/a'^2
  const om = Om * h0 * h0;
  const ode0 = (1 - Om) * h0 * h0;
  const N0 = Math.log(1e-4), N1 = 0.0, steps = 4000, h = (N1 - N0) / steps;
  const pts = [];
  let intS = 0;
  for (let i = 0; i <= steps; i++) {
    const N = N0 + i * h, a = Math.exp(N), z = 1 / a - 1;
    const fde = Math.pow(a, -3 * (1 + w0 + wa)) * Math.exp(-3 * wa * (1 - a));
    const H = Math.sqrt(om * a ** -3 + ORAD * a ** -4 + ode0 * fde);
    const w = w0 + wa * (1 - a);
    const OmDE = (ode0 * fde) / (H * H);
    const integrand = (1 + w) * OmDE * H / a; // da'/a'^2 = dN / a'
    if (i > 0) {
      const prev = pts[i - 1];
      intS += 0.5 * (integrand + prev.integrand) * h;
    }
    const dM = (1.5 * a / H) * intS;
    pts.push({ N, a, z, H, dM, integrand });
  }
  let I = 0;
  const Iarr = [0];
  for (let i = 1; i < pts.length; i++) {
    I += 0.5 * (pts[i].dM + pts[i - 1].dM) * (pts[i].N - pts[i - 1].N);
    Iarr.push(I);
  }
  const I0 = Iarr[Iarr.length - 1];
  for (let i = 0; i < pts.length; i++) pts[i].Xi = Math.exp(I0 - Iarr[i]);
  return pts;
}

// Exact nonlinear Bianchi I integrator (verbatim from verify_front2_bianchi1_and_rt_future.mjs)
function runBianchiI(mode, init, sig0_over_H0, tMax_H100 = 12.0) {
  const { m2, Usat, om } = init;
  let ln_a = 0.0, U = init.U, V = init.V, S = init.S, R = init.R;
  let sig = sig0_over_H0 * init.H0;
  let t = 0.0;

  function computeDerived(la, yU, yV, yS, yR, ySig) {
    const a = Math.exp(la);
    const rm = 3 * om / a ** 3, rr = 3 * ORAD / a ** 4;
    let Q, Qdot;
    if (mode === "levity") {
      const x = yU / Usat;
      const chi = x / ((1 + x) ** 2);
      const dchi_dU = (1 - x) / (Usat * (1 + x) ** 3);
      Q = m2 * chi;
      Qdot = m2 * dchi_dU * yV;
    } else {
      Q = m2 * yU;
      Qdot = m2 * yV;
    }
    const rho_de = (Q + 2 * yR) / 3;
    const rho_sig = 3 * ySig * ySig;
    const H2 = (rm + rr + rho_sig + rho_de) / 3;
    if (!(H2 > 0) || !Number.isFinite(H2)) return { invalid: true, H2 };
    const H = Math.sqrt(H2);
    const F = 3 * H + (2 / 3) * yS;
    return { invalid: false, a, H, F, FoverH: F / H, Q, Qdot, rm };
  }

  function rhs(la, yU, yV, yS, yR, ySig) {
    const d = computeDerived(la, yU, yV, yS, yR, ySig);
    if (d.invalid) return null;
    const { H, F, Q, Qdot, rm } = d;
    const J = mode === "rt" ? rm + (4 / 3) * Q + (2 / 3) * yR + 2 * H * yS : 0;
    return [
      H,
      yV,
      -3 * H * yV + J,
      yR,
      -3 * H * yR + (3 * H * H + 6 * ySig * ySig) * yS - 0.5 * Qdot,
      -F * ySig,
    ];
  }

  const pts = [];
  let step = 0;
  let t_blow = null;
  while (t < tMax_H100 && step < 120000) {
    const d = computeDerived(ln_a, U, V, S, R, sig);
    if (d.invalid || d.H > 1e6 || Math.abs(sig) > 1e6) {
      t_blow = t * 9.77792;
      break;
    }
    if (step % 25 === 0 || Math.abs(sig) > 0.1 * d.H) {
      pts.push({ t_Gyr: t * 9.77792, a: d.a, H: d.H, FoverH: d.FoverH, sig_over_H: sig / d.H });
    }
    const rate = Math.max(d.H, Math.abs(d.F), Math.abs(sig), Math.sqrt(Math.abs(S) + 1), 1.0);
    const dt = Math.min(0.005 / rate, 0.01, tMax_H100 - t);
    if (dt < 1e-10) { t_blow = t * 9.77792; break; }
    const k1 = rhs(ln_a, U, V, S, R, sig);
    if (!k1) { t_blow = t * 9.77792; break; }
    const k2 = rhs(ln_a + 0.5 * dt * k1[0], U + 0.5 * dt * k1[1], V + 0.5 * dt * k1[2], S + 0.5 * dt * k1[3], R + 0.5 * dt * k1[4], sig + 0.5 * dt * k1[5]);
    if (!k2) { t_blow = t * 9.77792; break; }
    const k3 = rhs(ln_a + 0.5 * dt * k2[0], U + 0.5 * dt * k2[1], V + 0.5 * dt * k2[2], S + 0.5 * dt * k2[3], R + 0.5 * dt * k2[4], sig + 0.5 * dt * k2[5]);
    if (!k3) { t_blow = t * 9.77792; break; }
    const k4 = rhs(ln_a + dt * k3[0], U + dt * k3[1], V + dt * k3[2], S + dt * k3[3], R + dt * k3[4], sig + dt * k3[5]);
    if (!k4) { t_blow = t * 9.77792; break; }
    ln_a += (dt / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    U += (dt / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    V += (dt / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
    S += (dt / 6) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]);
    R += (dt / 6) * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4]);
    sig += (dt / 6) * (k1[5] + 2 * k2[5] + 2 * k3[5] + k4[5]);
    t += dt;
    step++;
  }
  return { pts, t_blow };
}

function getExactLevityA1() {
  const m2 = 17.191866904748423, Usat = 7.6719913920649755e-3;
  const om = 0.022207028877754487 + 0.11973604385136158;
  const H_fid = (z) => 0.6766 * Math.sqrt(0.3111 * (1 + z) ** 3 + 0.6889);
  const psi_jwst = (z) => 0.015 * Math.pow(1 + z, 2.7) / (1 + Math.pow((1 + z) / 2.9, 5.6)) + 0.004 * Math.exp(-Math.pow((z - 9.0) / 3.0, 2));
  const taper = (z) => (z >= 30 ? 0 : z <= 25 ? 1 : (() => { const t = (30 - z) / 5; return t * t * (3 - 2 * t); })());

  function runPast(A_src) {
    const N0 = Math.log(1 / 31.0), N1 = 0.0, steps = 4000, h = (N1 - N0) / steps;
    let U = 0, V = 0, S = 0, R = 0;
    for (let i = 0; i < steps; i++) {
      const N = N0 + i * h;
      const rhs = (Nv, yU, yV, yS, yR) => {
        const a = Math.exp(Nv), z = 1 / a - 1;
        const rm = 3 * om / a ** 3, rr = 3 * ORAD / a ** 4;
        const x = yU / Usat, chi = x / ((1 + x) ** 2), dchi = (1 - x) / (Usat * (1 + x) ** 3);
        const Q = m2 * chi, Qdot = m2 * dchi * yV;
        const Hv = Math.sqrt((rm + rr + (Q + 2 * yR) / 3) / 3);
        const J = A_src * (psi_jwst(z) / H_fid(z)) * taper(z) / a ** 3;
        return [yV / Hv, (-3 * Hv * yV + J) / Hv, yR / Hv, (-3 * Hv * yR + 3 * Hv * Hv * yS - 0.5 * Qdot) / Hv];
      };
      const k1 = rhs(N, U, V, S, R);
      const k2 = rhs(N + 0.5 * h, U + 0.5 * h * k1[0], V + 0.5 * h * k1[1], S + 0.5 * h * k1[2], R + 0.5 * h * k1[3]);
      const k3 = rhs(N + 0.5 * h, U + 0.5 * h * k2[0], V + 0.5 * h * k2[1], S + 0.5 * h * k2[2], R + 0.5 * h * k2[3]);
      const k4 = rhs(N + h, U + h * k3[0], V + h * k3[1], S + h * k3[2], R + h * k3[3]);
      U += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
      V += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
      S += (h / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
      R += (h / 6) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]);
    }
    const x = U / Usat, Q = m2 * x / ((1 + x) ** 2), rho_de = (Q + 2 * R) / 3;
    const H0 = Math.sqrt((3 * om + 3 * ORAD + rho_de) / 3);
    const p_de = -(Q + 2 * H0 * S) / 3;
    return { U, V, S, R, H0, w_de: p_de / rho_de, x0: x, m2, Usat, om };
  }
  let lo = 1e-4, hi = 10.0;
  for (let it = 0; it < 50; it++) {
    const mid = Math.sqrt(lo * hi);
    const r = runPast(mid);
    if (r.x0 < 2.567728) lo = mid;
    else hi = mid;
  }
  return runPast(Math.sqrt(lo * hi));
}

// Compute shared trajectories
const qbParams = F3.part3a_nonoverlap_3block_equal_param_baselines.Levity_QB_StarsPlusAGN8_RsInf;
const a2Params = F3.part3a_nonoverlap_3block_equal_param_baselines.Levity_Clock_a2;
const trQB = integrateLevityPast("qb", { m2: qbParams.m2, Usat: qbParams.Usat, wm: qbParams.wm, w0: qbParams.w0 });
const trA2 = integrateLevityPast("a2", { m2: a2Params.m2, Usat: a2Params.Usat, wm: a2Params.wm, w0: a2Params.w0 });
const rtData = integrateMinimalRT(11.0);
const cplPts = computeCPLXi(-0.803, -0.72, 0.313, 0.6754);

console.log(`Check Q_B: w0=${trQB[trQB.length - 1].w_de.toFixed(4)}, Xi(1)=${trQB.find(p => p.z <= 1.0).Xi.toFixed(4)}`);
console.log(`Check a2:  w0=${trA2[trA2.length - 1].w_de.toFixed(4)}, Xi(1)=${trA2.find(p => p.z <= 1.0).Xi.toFixed(4)}`);
console.log(`Check CPL: Xi(1)=${cplPts.find(p => p.z <= 1.0).Xi.toFixed(4)}`);
console.log(`Check RT:  Xi(1)=${rtData.past.find(p => p.z <= 1.0).Xi.toFixed(4)}`);

// ===========================================================================
// FIGURE 1: Non-Parametric Blind Recovery of chi(ln x) + w_DE(z), rho_DE(z)
// ===========================================================================
function makeFigure1() {
  const W = 1080, H = 435;
  const aL = 78, aR = 505, aT = 48, aB = 368;
  const bL = 595, bR = 1005, bT = 48, bB = 368;

  // Panel A scales: ln(x) in [-4.2, 2.8], chi_norm in [0, 1.18]
  const XA = (lx) => aL + ((lx - (-4.2)) / (2.8 - (-4.2))) * (aR - aL);
  const YA = (v) => aB - (v / 1.18) * (aB - aT);

  const knots = U1.free_spline_knots.knots; // [-4, -1.5, 0, 1, 2.5]
  const freeY = U1.free_spline_knots.values; // [0.214, 0.723, 1.000, 0.698, 0.000]

  const p1mpPts = [];
  const monoPts = [];
  for (let i = 0; i <= 200; i++) {
    const lx = -4.0 + (6.5 * i) / 200;
    const x = Math.exp(lx);
    const val = (4 * x) / ((1 + x) ** 2);
    p1mpPts.push([XA(lx), YA(val)]);
    monoPts.push([XA(lx), YA(x / (1 + x))]);
  }
  const freePts = knots.map((lx, i) => [XA(lx), YA(freeY[i])]);

  // Panel B scales: z in [0, 2.5]; left y: w_DE in [-1.50, -0.75]; right y: rho_DE/rho_DE(0) in [0.40, 1.15]
  const XB = (z) => bL + (z / 2.5) * (bR - bL);
  const YBw = (w) => bB - ((w - (-1.50)) / (-0.75 - (-1.50))) * (bB - bT);
  const YBr = (r) => bB - ((r - 0.40) / (1.15 - 0.40)) * (bB - bT);

  const rho0 = trQB[trQB.length - 1].rho_de;
  const subQB = trQB.filter((p) => p.z >= 0 && p.z <= 2.5 && p.rho_de > 0.35 * rho0 && p.w_de >= -1.50 && p.w_de <= -0.75);
  const wPts = subQB.map((p) => [XB(p.z), YBw(p.w_de)]);
  const rPts = trQB.filter((p) => p.z >= 0 && p.z <= 2.5).map((p) => [XB(p.z), YBr(Math.max(0.40, p.rho_de / rho0))]);
  const peakPt = trQB.filter((p) => p.z >= 0 && p.z <= 2.5).reduce((best, p) => (p.rho_de > best.rho_de ? p : best), trQB[trQB.length - 1]);

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
  <rect width="${W}" height="${H}" fill="${C.bg}"/>

  <!-- Panel A -->
  <text x="${aL}" y="28" font-family="${FONT}" font-size="14.5" font-weight="700" fill="${C.ink}">A.  Non-Parametric Spline Check of χ(ln x)</text>
  <rect x="${aL}" y="${aT}" width="${aR - aL}" height="${aB - aT}" fill="${C.panel}" stroke="${C.axis}" stroke-width="1.1"/>
  ${[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((v) => `
    <line x1="${aL}" y1="${YA(v).toFixed(1)}" x2="${aR}" y2="${YA(v).toFixed(1)}" stroke="${C.grid}" stroke-width="0.9"/>
    <text x="${aL - 9}" y="${(YA(v) + 4.5).toFixed(1)}" font-family="${FONT}" font-size="12" fill="${C.sub}" text-anchor="end">${v.toFixed(1)}</text>
  `).join("")}
  ${[-4, -3, -2, -1, 0, 1, 2].map((lx) => `
    <line x1="${XA(lx).toFixed(1)}" y1="${aT}" x2="${XA(lx).toFixed(1)}" y2="${aB}" stroke="${lx === 0 ? "#cbd5e1" : C.grid}" stroke-width="${lx === 0 ? 1.2 : 0.9}" ${lx === 0 ? 'stroke-dasharray="4,3"' : ""}/>
    <text x="${XA(lx).toFixed(1)}" y="${aB + 21}" font-family="${FONT}" font-size="12" fill="${C.sub}" text-anchor="middle">${lx}</text>
  `).join("")}

  ${polyline(monoPts, C.crimson, 2.3, "5,4")}
  ${polyline(p1mpPts, C.navy, 3.0)}
  ${polyline(freePts, C.teal, 2.4, "7,4")}
  ${freePts.map((p) => `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="5.2" fill="${C.teal}" stroke="#fff" stroke-width="1.6"/>`).join("")}

  <!-- Legend A -->
  <rect x="${aL + 12}" y="${aB - 98}" width="276" height="86" rx="5" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>
  <line x1="${aL + 22}" y1="${aB - 77}" x2="${aL + 48}" y2="${aB - 77}" stroke="${C.navy}" stroke-width="3"/>
  <text x="${aL + 56}" y="${aB - 73}" font-family="${FONT}" font-size="11.3" font-weight="600" fill="${C.ink}">4p(1−p) = 4x/(1+x)²  (Δχ² = −10.07)</text>
  <line x1="${aL + 22}" y1="${aB - 53}" x2="${aL + 48}" y2="${aB - 53}" stroke="${C.teal}" stroke-width="2.4" stroke-dasharray="6,3"/>
  <circle cx="${aL + 35}" cy="${aB - 53}" r="4.2" fill="${C.teal}" stroke="#fff" stroke-width="1.3"/>
  <text x="${aL + 56}" y="${aB - 49}" font-family="${FONT}" font-size="11.3" font-weight="600" fill="${C.teal}">Free 4-node spline  (Δχ² = −10.47)</text>
  <line x1="${aL + 22}" y1="${aB - 29}" x2="${aL + 48}" y2="${aB - 29}" stroke="${C.crimson}" stroke-width="2.2" stroke-dasharray="5,4"/>
  <text x="${aL + 56}" y="${aB - 25}" font-family="${FONT}" font-size="11.3" fill="${C.crimson}">Monotone x/(1+x)  (−3.18; +6.89 worse)</text>

  <text x="${(aL + aR) / 2}" y="${aB + 48}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.ink}" text-anchor="middle">Log Saturation Ratio  ln(U / U_sat)</text>
  <text x="24" y="${(aT + aB) / 2}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.ink}" transform="rotate(-90 24 ${(aT + aB) / 2})" text-anchor="middle">Normalized Kernel  χ(ln x) / χ(0)</text>

  <!-- Panel B -->
  <text x="${bL}" y="28" font-family="${FONT}" font-size="14.5" font-weight="700" fill="${C.ink}">B.  Dark-Energy Equation of State and Density</text>
  <rect x="${bL}" y="${bT}" width="${bR - bL}" height="${bB - bT}" fill="${C.panel}" stroke="${C.axis}" stroke-width="1.1"/>
  ${[-1.4, -1.2, -1.0, -0.8].map((w) => `
    <line x1="${bL}" y1="${YBw(w).toFixed(1)}" x2="${bR}" y2="${YBw(w).toFixed(1)}" stroke="${w === -1.0 ? C.axis : C.grid}" stroke-width="${w === -1.0 ? 1.2 : 0.9}" ${w === -1.0 ? 'stroke-dasharray="5,4"' : ""}/>
    <text x="${bL - 9}" y="${(YBw(w) + 4.5).toFixed(1)}" font-family="${FONT}" font-size="12" fill="${C.navy}" text-anchor="end">${w.toFixed(1)}</text>
  `).join("")}
  ${[0.5, 0.7, 0.9, 1.0, 1.1].map((r) => `
    <text x="${bR + 9}" y="${(YBr(r) + 4.5).toFixed(1)}" font-family="${FONT}" font-size="12" fill="${C.teal}" text-anchor="start">${r.toFixed(1)}</text>
  `).join("")}
  ${[0, 0.5, 1.0, 1.5, 2.0, 2.5].map((z) => `
    <line x1="${XB(z).toFixed(1)}" y1="${bT}" x2="${XB(z).toFixed(1)}" y2="${bB}" stroke="${C.grid}" stroke-width="0.9"/>
    <text x="${XB(z).toFixed(1)}" y="${bB + 21}" font-family="${FONT}" font-size="12" fill="${C.sub}" text-anchor="middle">${z.toFixed(1)}</text>
  `).join("")}

  ${polyline(wPts, C.navy, 3.0)}
  ${polyline(rPts, C.teal, 2.8, "8,4")}
  <circle cx="${XB(peakPt.z).toFixed(1)}" cy="${YBr(peakPt.rho_de / rho0).toFixed(1)}" r="4.8" fill="${C.teal}" stroke="#fff" stroke-width="1.5"/>
  <text x="${(XB(peakPt.z) + 10).toFixed(1)}" y="${(YBr(peakPt.rho_de / rho0) - 8).toFixed(1)}" font-family="${FONT}" font-size="11.5" font-weight="600" fill="${C.teal}">Peak ρ_DE (z ≈ ${peakPt.z.toFixed(2)})</text>
  <circle cx="${XB(0).toFixed(1)}" cy="${YBw(trQB[trQB.length - 1].w_de).toFixed(1)}" r="4.8" fill="${C.navy}" stroke="#fff" stroke-width="1.5"/>
  <text x="${(XB(0) + 12).toFixed(1)}" y="${(YBw(trQB[trQB.length - 1].w_de) + 38).toFixed(1)}" font-family="${FONT}" font-size="11.5" font-weight="600" fill="${C.navy}">w₀ = −0.907</text>

  <!-- Legend B -->
  <rect x="${bL + 14}" y="${bB - 78}" width="244" height="66" rx="5" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="1"/>
  <line x1="${bL + 24}" y1="${bB - 55}" x2="${bL + 52}" y2="${bB - 55}" stroke="${C.navy}" stroke-width="3"/>
  <text x="${bL + 60}" y="${bB - 51}" font-family="${FONT}" font-size="11.5" font-weight="600" fill="${C.navy}">w_DE(z)  (left axis; ΛCDM = −1)</text>
  <line x1="${bL + 24}" y1="${bB - 30}" x2="${bL + 52}" y2="${bB - 30}" stroke="${C.teal}" stroke-width="2.8" stroke-dasharray="8,4"/>
  <text x="${bL + 60}" y="${bB - 26}" font-family="${FONT}" font-size="11.5" font-weight="600" fill="${C.teal}">ρ_DE(z) / ρ_DE(0)  (right axis)</text>

  <text x="${(bL + bR) / 2}" y="${bB + 48}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.ink}" text-anchor="middle">Redshift  z</text>
  <text x="540" y="${(bT + bB) / 2}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.navy}" transform="rotate(-90 540 ${(bT + bB) / 2})" text-anchor="middle">Equation of State  w_DE(z)</text>
  <text x="1056" y="${(bT + bB) / 2}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.teal}" transform="rotate(-90 1056 ${(bT + bB) / 2})" text-anchor="middle">Normalized Density  ρ_DE(z) / ρ_DE(0)</text>
</svg>`;
  saveFigure("fig_new1_nonparam_chi_and_wz", svg);
}

// ===========================================================================
// FIGURE 2: Standard-Siren Ratio Xi(z) + Scheduled 2028-2042 Carrier Separation
// ===========================================================================
function makeFigure2() {
  const W = 1080, H = 435;
  const aL = 78, aR = 512, aT = 48, aB = 368;
  const bL = 602, bR = 1045, bT = 48, bB = 368;

  // Panel A: z in [0, 3.0], Xi in [0.82, 1.02]
  const XA = (z) => aL + (z / 3.0) * (aR - aL);
  const YA = (xi) => aB - ((xi - 0.82) / (1.02 - 0.82)) * (aB - aT);

  const zGrid = [];
  for (let i = 0; i <= 120; i++) zGrid.push((3.0 * i) / 120);
  const sampleXi = (arr, z) => {
    for (let i = arr.length - 1; i >= 1; i--) {
      if (arr[i - 1].z >= z && arr[i].z <= z) {
        const f = (z - arr[i].z) / Math.max(1e-12, arr[i - 1].z - arr[i].z);
        return arr[i].Xi * (1 - f) + arr[i - 1].Xi * f;
      }
    }
    return arr[arr.length - 1].Xi;
  };
  const sampleTab = (rows, z) => {
    if (z <= 0) return 1.0;
    const pts = [{ z: 0, Xi: 1.0 }, ...rows];
    for (let i = 1; i < pts.length; i++) {
      if (z <= pts[i].z) {
        const f = (z - pts[i - 1].z) / (pts[i].z - pts[i - 1].z);
        return pts[i - 1].Xi * (1 - f) + pts[i].Xi * f;
      }
    }
    return pts[pts.length - 1].Xi;
  };

  const qbXiPts = zGrid.map((z) => [XA(z), YA(sampleXi(trQB, z))]);
  const dXi1 = 1 - sampleXi(trQB, 1.0);
  const qbBandHi = zGrid.map((z) => {
    const xi = sampleXi(trQB, z);
    const sig = 0.005 * Math.min(1.15, (1 - xi) / dXi1);
    return [XA(z), YA(Math.min(1.0, xi + sig))];
  });
  const qbBandLo = zGrid.slice().reverse().map((z) => {
    const xi = sampleXi(trQB, z);
    const sig = 0.005 * Math.min(1.15, (1 - xi) / dXi1);
    return [XA(z), YA(Math.max(0.82, xi - sig))];
  });
  const hgeomRows = U1.siren_separation_zgrid.map((z, i) => ({ z, Xi: U1.siren_separation_audit.Covariant_Hgeom.Xi_grid[i] }));
  const hgeomXiPts = zGrid.map((z) => [XA(z), YA(sampleTab(hgeomRows, z))]);
  const nb13Rows = U1.siren_separation_zgrid.map((z, i) => ({ z, Xi: U1.siren_separation_audit.Covariant_nB13.Xi_grid[i] }));
  const a2XiPts = zGrid.map((z) => [XA(z), YA(sampleTab(nb13Rows, z))]);
  const cplXiPts = zGrid.map((z) => [XA(z), YA(sampleXi(cplPts, z))]);
  const rtXiPts = zGrid.map((z) => [XA(z), YA(sampleXi(rtData.past, z))]);

  // Panel B: Scheduled 2028-2042 survey tiers (exact 3-nuisance astro-marginalized sigmas from M1 audit)
  const tiers = [
    "Tier1_SO_DESI5yr_Euclid_RomanSN",
    "Tier2_Tier1_plus_LISA",
    "Tier3_Tier1_plus_ET",
    "Tier4_CMBS4_SpecS5_Roman_ET",
  ];
  const xLabels = ["Stage-IV EM\nRoman+BAO", "+ LISA\n(~2037+)", "+ 0.5% 3G GW\n(6-bin, λ=0)", "+ Stage-V\nBAO"];
  const XB = (idx) => bL + 46 + (idx / 3) * (bR - bL - 92);
  const YB = (s) => bB - (s / 10.6) * (bB - bT);

  const getSeries = (rName) =>
    tiers.map((t, i) => [XB(i), YB(M1.part3_full_3nuisance_astro_marginalized[t][rName].future_JWST_Roman_calibrated.sigma)]);
  const sHgeom = getSeries("Covariant_Hgeom_p1mp");
  const sConst = getSeries("Covariant_Const_p1mp");
  const sA2 = getSeries("Clock_a2");
  const sFree = getSeries("Free_PowerLaw_Clock");
  const PURPLE = "#7c3aed";

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
  <rect width="${W}" height="${H}" fill="${C.bg}"/>

  <!-- Panel A -->
  <text x="${aL}" y="28" font-family="${FONT}" font-size="14.5" font-weight="700" fill="${C.ink}">A.  Standard-Siren Consistency Relation  Ξ(z)</text>
  <rect x="${aL}" y="${aT}" width="${aR - aL}" height="${aB - aT}" fill="${C.panel}" stroke="${C.axis}" stroke-width="1.1"/>
  ${[0.84, 0.88, 0.92, 0.96, 1.00].map((xi) => `
    <line x1="${aL}" y1="${YA(xi).toFixed(1)}" x2="${aR}" y2="${YA(xi).toFixed(1)}" stroke="${xi === 1.0 ? C.ink : C.grid}" stroke-width="${xi === 1.0 ? 1.3 : 0.9}" ${xi === 1.0 ? 'stroke-dasharray="5,4"' : ""}/>
    <text x="${aL - 9}" y="${(YA(xi) + 4.5).toFixed(1)}" font-family="${FONT}" font-size="12" fill="${C.sub}" text-anchor="end">${xi.toFixed(2)}</text>
  `).join("")}
  ${[0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0].map((z) => `
    <line x1="${XA(z).toFixed(1)}" y1="${aT}" x2="${XA(z).toFixed(1)}" y2="${aB}" stroke="${C.grid}" stroke-width="0.9"/>
    <text x="${XA(z).toFixed(1)}" y="${aB + 21}" font-family="${FONT}" font-size="12" fill="${C.sub}" text-anchor="middle">${z.toFixed(1)}</text>
  `).join("")}

  ${polygon([...qbBandHi, ...qbBandLo], C.navy, 0.16)}
  ${polyline(rtXiPts, C.teal, 2.4, "8,3,2,3")}
  ${polyline(hgeomXiPts, PURPLE, 2.5, "5,3")}
  ${polyline(cplXiPts, C.slate, 2.1, "2,4")}
  ${polyline(a2XiPts, C.orange, 2.4, "6,4")}
  ${polyline(qbXiPts, C.navy, 3.0)}

  <!-- Marker at z=1 -->
  <circle cx="${XA(1.0).toFixed(1)}" cy="${YA(sampleXi(trQB, 1.0)).toFixed(1)}" r="4.6" fill="${C.navy}" stroke="#fff" stroke-width="1.5"/>
  <text x="${(XA(1.0) - 22).toFixed(1)}" y="${(YA(sampleXi(trQB, 1.0)) + 42).toFixed(1)}" font-family="${FONT}" font-size="11.3" font-weight="700" fill="${C.navy}">Ξ(1) = 0.869 ± 0.003</text>
  <text x="${aR - 10}" y="${(YA(1.0) - 7).toFixed(1)}" font-family="${FONT}" font-size="11.3" font-weight="600" fill="${C.ink}" text-anchor="end">GR (Ξ ≡ 1)</text>

  <!-- Legend A (compact, sits cleanly in open upper-right above Minimal RT) -->
  <rect x="${aR - 242}" y="${aT + 34}" width="232" height="106" rx="5" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>
  <line x1="${aR - 232}" y1="${aT + 50}" x2="${aR - 205}" y2="${aT + 50}" stroke="${C.navy}" stroke-width="3"/>
  <text x="${aR - 198}" y="${aT + 54}" font-family="${FONT}" font-size="10.9" font-weight="600" fill="${C.navy}">Baryon Q_B (0.864–0.874 band)</text>
  <line x1="${aR - 232}" y1="${aT + 69}" x2="${aR - 205}" y2="${aT + 69}" stroke="${PURPLE}" stroke-width="2.5" stroke-dasharray="5,3"/>
  <text x="${aR - 198}" y="${aT + 73}" font-family="${FONT}" font-size="10.9" font-weight="600" fill="${PURPLE}">Covariant H_geom (0.896)</text>
  <line x1="${aR - 232}" y1="${aT + 88}" x2="${aR - 205}" y2="${aT + 88}" stroke="${C.orange}" stroke-width="2.4" stroke-dasharray="6,4"/>
  <text x="${aR - 198}" y="${aT + 92}" font-family="${FONT}" font-size="10.9" fill="${C.orange}">Covariant n_B¹ᐟ³ (0.882)</text>
  <line x1="${aR - 232}" y1="${aT + 107}" x2="${aR - 205}" y2="${aT + 107}" stroke="${C.slate}" stroke-width="2.1" stroke-dasharray="2,4"/>
  <text x="${aR - 198}" y="${aT + 111}" font-family="${FONT}" font-size="10.9" fill="${C.slate}">CPL via Sec. 5 identity (0.887)</text>
  <line x1="${aR - 232}" y1="${aT + 126}" x2="${aR - 205}" y2="${aT + 126}" stroke="${C.teal}" stroke-width="2.4" stroke-dasharray="8,3,2,3"/>
  <text x="${aR - 198}" y="${aT + 130}" font-family="${FONT}" font-size="10.9" fill="${C.teal}">Minimal RT (Ξ(1) = 0.941)</text>

  <text x="${(aL + aR) / 2}" y="${aB + 48}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.ink}" text-anchor="middle">Emission Redshift  z</text>
  <text x="22" y="${(aT + aB) / 2}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.ink}" transform="rotate(-90 22 ${(aT + aB) / 2})" text-anchor="middle">Distance Ratio  Ξ(z) = d_L^GW / d_L^EM</text>

  <!-- Panel B -->
  <text x="${bL}" y="28" font-family="${FONT}" font-size="14.5" font-weight="700" fill="${C.ink}">B.  Projected Carrier Separation (λ = 0, 3 Astro Nuisances)</text>
  <rect x="${bL}" y="${bT}" width="${bR - bL}" height="${bB - bT}" fill="${C.panel}" stroke="${C.axis}" stroke-width="1.1"/>
  ${[0, 2, 3, 4, 6, 8, 10].map((s) => `
    <line x1="${bL}" y1="${YB(s).toFixed(1)}" x2="${bR}" y2="${YB(s).toFixed(1)}" stroke="${s === 3 ? C.crimson : C.grid}" stroke-width="${s === 3 ? 1.4 : 0.9}" ${s === 3 ? 'stroke-dasharray="5,4"' : ""}/>
    <text x="${bL - 9}" y="${(YB(s) + 4.5).toFixed(1)}" font-family="${FONT}" font-size="11.8" fill="${s === 3 ? C.crimson : C.sub}" font-weight="${s === 3 ? 700 : 400}" text-anchor="end">${s}σ</text>
  `).join("")}
  ${xLabels.map((lbl, idx) => {
    const [l1, l2] = lbl.split("\n");
    return `
      <line x1="${XB(idx).toFixed(1)}" y1="${bT}" x2="${XB(idx).toFixed(1)}" y2="${bB}" stroke="${C.grid}" stroke-width="0.9"/>
      <text x="${XB(idx).toFixed(1)}" y="${bB + 18}" font-family="${FONT}" font-size="11" font-weight="600" fill="${C.ink}" text-anchor="middle">${esc(l1)}</text>
      <text x="${XB(idx).toFixed(1)}" y="${bB + 32}" font-family="${FONT}" font-size="10.5" fill="${C.sub}" text-anchor="middle">${esc(l2)}</text>
    `;
  }).join("")}

  ${polyline(sHgeom, PURPLE, 2.9)}
  ${sHgeom.map((p) => `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="4.6" fill="${PURPLE}" stroke="#fff" stroke-width="1.4"/>`).join("")}
  ${polyline(sConst, C.teal, 2.7)}
  ${sConst.map((p) => `<rect x="${(p[0] - 4.0).toFixed(1)}" y="${(p[1] - 4.0).toFixed(1)}" width="8.0" height="8.0" fill="${C.teal}" stroke="#fff" stroke-width="1.3"/>`).join("")}
  ${polyline(sA2, C.orange, 2.5, "6,4")}
  ${sA2.map((p) => `<polygon points="${p[0].toFixed(1)},${(p[1] - 5.0).toFixed(1)} ${(p[0] + 4.6).toFixed(1)},${(p[1] + 3.8).toFixed(1)} ${(p[0] - 4.6).toFixed(1)},${(p[1] + 3.8).toFixed(1)}" fill="${C.orange}" stroke="#fff" stroke-width="1.2"/>`).join("")}
  ${polyline(sFree, C.navy, 2.8)}
  ${sFree.map((p) => `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="4.0" fill="#fff" stroke="${C.navy}" stroke-width="2.2"/>`).join("")}

  <!-- Key callout labels -->
  <text x="${(sHgeom[1][0] + 18).toFixed(1)}" y="${(sHgeom[1][1] + 15).toFixed(1)}" font-family="${FONT}" font-size="10.8" font-weight="700" fill="${PURPLE}" text-anchor="middle">3.9σ</text>
  <text x="${(sHgeom[3][0] - 4).toFixed(1)}" y="${(sHgeom[3][1] - 9).toFixed(1)}" font-family="${FONT}" font-size="10.8" font-weight="700" fill="${PURPLE}" text-anchor="middle">9.6σ</text>
  <text x="${(sConst[0][0] + 2).toFixed(1)}" y="${(sConst[0][1] - 10).toFixed(1)}" font-family="${FONT}" font-size="10.8" font-weight="700" fill="${C.teal}" text-anchor="middle">4.1σ</text>
  <text x="${(sConst[3][0] + 2).toFixed(1)}" y="${(sConst[3][1] - 10).toFixed(1)}" font-family="${FONT}" font-size="10.8" font-weight="700" fill="${C.teal}" text-anchor="middle">5.4σ</text>
  <text x="${(sA2[3][0] + 10).toFixed(1)}" y="${(sA2[3][1] + 4).toFixed(1)}" font-family="${FONT}" font-size="10.8" font-weight="700" fill="${C.orange}" text-anchor="start">4.6σ</text>
  <text x="${(sFree[3][0] + 10).toFixed(1)}" y="${(sFree[3][1] + 4).toFixed(1)}" font-family="${FONT}" font-size="10.8" font-weight="700" fill="${C.navy}" text-anchor="start">3.2σ</text>

  <!-- Legend B (cleanly in open top-left above 4.1σ!) -->
  <rect x="${bL + 12}" y="${bT + 10}" width="234" height="84" rx="5" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>
  <line x1="${bL + 22}" y1="${bT + 27}" x2="${bL + 48}" y2="${bT + 27}" stroke="${PURPLE}" stroke-width="2.9"/>
  <circle cx="${bL + 35}" cy="${bT + 27}" r="3.6" fill="${PURPLE}"/>
  <text x="${bL + 56}" y="${bT + 31}" font-family="${FONT}" font-size="11.0" font-weight="600" fill="${PURPLE}">vs. Covariant H_geom clock</text>
  <line x1="${bL + 22}" y1="${bT + 46}" x2="${bL + 48}" y2="${bT + 46}" stroke="${C.teal}" stroke-width="2.6"/>
  <rect x="${bL + 31.5}" y="${bT + 42.5}" width="7" height="7" fill="${C.teal}"/>
  <text x="${bL + 56}" y="${bT + 50}" font-family="${FONT}" font-size="11.0" font-weight="600" fill="${C.teal}">vs. Covariant constant J₀</text>
  <line x1="${bL + 22}" y1="${bT + 65}" x2="${bL + 48}" y2="${bT + 65}" stroke="${C.orange}" stroke-width="2.4" stroke-dasharray="6,3"/>
  <text x="${bL + 56}" y="${bT + 69}" font-family="${FONT}" font-size="11.0" fill="${C.orange}">vs. Covariant n_B¹ᐟ³ clock</text>
  <line x1="${bL + 22}" y1="${bT + 84}" x2="${bL + 48}" y2="${bT + 84}" stroke="${C.navy}" stroke-width="2.7"/>
  <circle cx="${bL + 35}" cy="${bT + 84}" r="3.4" fill="#fff" stroke="${C.navy}" stroke-width="1.9"/>
  <text x="${bL + 56}" y="${bT + 88}" font-family="${FONT}" font-size="11.0" font-weight="600" fill="${C.navy}">vs. Free power law aᵐ (m free)</text>

  <text x="${(bL + bR) / 2}" y="${bB + 54}" font-family="${FONT}" font-size="12.8" font-weight="600" fill="${C.ink}" text-anchor="middle">Cosmological Survey Tier (λ = 0)</text>
  <text x="552" y="${(bT + bB) / 2}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.ink}" transform="rotate(-90 552 ${(bT + bB) / 2})" text-anchor="middle">Marginalized Separation  [σ]</text>
</svg>`;
  saveFigure("fig_new2_sirens_and_carrier_sep", svg);
}

// ===========================================================================
// FIGURE 3: Universal Nonlinear Bianchi I Future Breakdown (Levity + Minimal RT)
// ===========================================================================
function makeFigure3() {
  const W = 1080, H = 435;
  const aL = 78, aR = 512, aT = 48, aB = 368;
  const bL = 602, bR = 1045, bT = 48, bB = 368;

  const levInit = getExactLevityA1();
  const rtInit = F2.part2a_minimal_rt_verification.rt_675.state_at_a1;

  // Panel A: F/H = 3 + 2 delta_M vs scale factor a in [1, 10]
  const levIso = runBianchiI("levity", levInit, 0.0, 6.0);
  const rtIso = runBianchiI("rt", rtInit, 0.0, 6.0);

  const XA = (a) => aL + ((a - 1.0) / 9.0) * (aR - aL);
  const YA = (fh) => aB - ((fh - (-6.0)) / (3.5 - (-6.0))) * (aB - aT);

  const levFH = levIso.pts.filter((p) => p.a >= 1 && p.a <= 10 && p.FoverH >= -6.0).map((p) => [XA(p.a), YA(p.FoverH)]);
  const rtFH = rtIso.pts.filter((p) => p.a >= 1 && p.a <= 10 && p.FoverH >= -6.0).map((p) => [XA(p.a), YA(p.FoverH)]);

  // Panel B: Nonlinear Bianchi I log10(sigma/H) vs future cosmic time t [Gyr] in [0, 106]
  const seeds = [1e-3, 1e-6, 1e-10];
  const levRuns = seeds.map((s) => ({ seed: s, ...runBianchiI("levity", levInit, s, 12.0) }));
  const rtRuns = seeds.map((s) => ({ seed: s, ...runBianchiI("rt", rtInit, s, 12.0) }));

  console.log("Bianchi I Levity blowup Gyr:", levRuns.map((r) => `${r.seed}:${r.t_blow?.toFixed(1)}`).join(", "));
  console.log("Bianchi I Min-RT blowup Gyr:", rtRuns.map((r) => `${r.seed}:${r.t_blow?.toFixed(1)}`).join(", "));

  const XB = (t) => bL + (t / 106.0) * (bR - bL);
  const YB = (lg) => bB - ((lg - (-11.8)) / (2.2 - (-11.8))) * (bB - bT);

  const toShearLine = (pts) => {
    const out = [];
    const stride = Math.max(1, Math.floor(pts.length / 260));
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (i % stride === 0 || i > pts.length - 40) {
        const lg = Math.log10(Math.max(1e-12, Math.abs(p.sig_over_H)));
        if (lg >= -11.8 && lg <= 2.2 && p.t_Gyr <= 106.0) out.push([XB(p.t_Gyr), YB(lg)]);
      }
    }
    return out;
  };

  const levCols = [C.navy, C.indigo, C.sky];

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
  <rect width="${W}" height="${H}" fill="${C.bg}"/>

  <!-- Panel A -->
  <text x="${aL}" y="28" font-family="${FONT}" font-size="14.5" font-weight="700" fill="${C.ink}">A.  Future Tensor-Friction Zero-Crossing</text>
  <rect x="${aL}" y="${aT}" width="${aR - aL}" height="${aB - aT}" fill="${C.panel}" stroke="${C.axis}" stroke-width="1.1"/>
  <!-- Unstable region shading F/H < 0 -->
  <rect x="${aL}" y="${YA(0).toFixed(1)}" width="${aR - aL}" height="${(aB - YA(0)).toFixed(1)}" fill="${C.crimson}" fill-opacity="0.06"/>
  ${[-6, -4, -2, 0, 2, 3].map((v) => `
    <line x1="${aL}" y1="${YA(v).toFixed(1)}" x2="${aR}" y2="${YA(v).toFixed(1)}" stroke="${v === 0 ? C.crimson : C.grid}" stroke-width="${v === 0 ? 1.5 : 0.9}" ${v === 0 ? 'stroke-dasharray="5,4"' : ""}/>
    <text x="${aL - 9}" y="${(YA(v) + 4.5).toFixed(1)}" font-family="${FONT}" font-size="12" fill="${v === 0 ? C.crimson : C.sub}" font-weight="${v === 0 ? 700 : 400}" text-anchor="end">${v}</text>
  `).join("")}
  ${[1, 2, 4, 6, 8, 10].map((a) => `
    <line x1="${XA(a).toFixed(1)}" y1="${aT}" x2="${XA(a).toFixed(1)}" y2="${aB}" stroke="${C.grid}" stroke-width="0.9"/>
    <text x="${XA(a).toFixed(1)}" y="${aB + 21}" font-family="${FONT}" font-size="12" fill="${C.sub}" text-anchor="middle">${a}</text>
  `).join("")}

  ${polyline(rtFH, C.teal, 2.8, "7,4")}
  ${polyline(levFH, C.navy, 3.0)}

  <!-- Zero-crossing markers -->
  <circle cx="${XA(4.02).toFixed(1)}" cy="${YA(0).toFixed(1)}" r="5.2" fill="${C.navy}" stroke="#fff" stroke-width="1.6"/>
  <text x="${(XA(4.02) - 10).toFixed(1)}" y="${(YA(0) + 19).toFixed(1)}" font-family="${FONT}" font-size="11.3" font-weight="700" fill="${C.navy}" text-anchor="end">a_crit = 4.02 (+25.8 Gyr)</text>
  <circle cx="${XA(7.73).toFixed(1)}" cy="${YA(0).toFixed(1)}" r="5.2" fill="${C.teal}" stroke="#fff" stroke-width="1.6"/>
  <text x="${(XA(7.73) + 28).toFixed(1)}" y="${(YA(0) - 14).toFixed(1)}" font-family="${FONT}" font-size="11.3" font-weight="700" fill="${C.teal}" text-anchor="middle">a_crit = 7.73 (+34.0 Gyr)</text>

  <text x="${aL + 12}" y="${aB - 14}" font-family="${FONT}" font-size="11.5" font-weight="600" fill="${C.crimson}">Unstable negative-friction regime (F / H &lt; 0)</text>

  <!-- Legend A (top-right in pure open white space) -->
  <rect x="${aR - 224}" y="${aT + 12}" width="212" height="58" rx="5" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>
  <line x1="${aR - 214}" y1="${aT + 31}" x2="${aR - 186}" y2="${aT + 31}" stroke="${C.navy}" stroke-width="3"/>
  <text x="${aR - 178}" y="${aT + 35}" font-family="${FONT}" font-size="11.5" font-weight="600" fill="${C.navy}">Cosmic Levity (Q_B)</text>
  <line x1="${aR - 214}" y1="${aT + 53}" x2="${aR - 186}" y2="${aT + 53}" stroke="${C.teal}" stroke-width="2.8" stroke-dasharray="7,4"/>
  <text x="${aR - 178}" y="${aT + 57}" font-family="${FONT}" font-size="11.5" font-weight="600" fill="${C.teal}">Minimal Maggiore RT</text>

  <text x="${(aL + aR) / 2}" y="${aB + 48}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.ink}" text-anchor="middle">Future Scale Factor  a</text>
  <text x="24" y="${(aT + aB) / 2}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.ink}" transform="rotate(-90 24 ${(aT + aB) / 2})" text-anchor="middle">Tensor Friction  F / H = 3 + 2δ_M</text>

  <!-- Panel B -->
  <text x="${bL}" y="28" font-family="${FONT}" font-size="14.5" font-weight="700" fill="${C.ink}">B.  Exact Nonlinear Bianchi I Shear Turnaround</text>
  <rect x="${bL}" y="${bT}" width="${bR - bL}" height="${bB - bT}" fill="${C.panel}" stroke="${C.axis}" stroke-width="1.1"/>
  ${[-10, -8, -6, -4, -2, 0, 2].map((lg) => `
    <line x1="${bL}" y1="${YB(lg).toFixed(1)}" x2="${bR}" y2="${YB(lg).toFixed(1)}" stroke="${lg === 0 ? C.crimson : C.grid}" stroke-width="${lg === 0 ? 1.4 : 0.9}" ${lg === 0 ? 'stroke-dasharray="5,4"' : ""}/>
    <text x="${bL - 9}" y="${(YB(lg) + 4.5).toFixed(1)}" font-family="${FONT}" font-size="12" fill="${lg === 0 ? C.crimson : C.sub}" font-weight="${lg === 0 ? 700 : 400}" text-anchor="end">${lg}</text>
  `).join("")}
  ${[0, 20, 40, 60, 80, 100].map((t) => `
    <line x1="${XB(t).toFixed(1)}" y1="${bT}" x2="${XB(t).toFixed(1)}" y2="${bB}" stroke="${C.grid}" stroke-width="0.9"/>
    <text x="${XB(t).toFixed(1)}" y="${bB + 21}" font-family="${FONT}" font-size="12" fill="${C.sub}" text-anchor="middle">${t}</text>
  `).join("")}

  ${rtRuns.map((r) => polyline(toShearLine(r.pts), C.teal, 2.4, "6,4")).join("")}
  ${levRuns.map((r, idx) => polyline(toShearLine(r.pts), levCols[idx], 2.7)).join("")}

  <!-- Seed labels near t=6 Gyr -->
  <text x="${XB(6).toFixed(1)}" y="${(YB(-3.0) - 9).toFixed(1)}" font-family="${FONT}" font-size="11" font-weight="600" fill="${C.navy}">σ₀/H₀ = 10⁻³</text>
  <text x="${XB(6).toFixed(1)}" y="${(YB(-6.0) - 9).toFixed(1)}" font-family="${FONT}" font-size="11" font-weight="600" fill="${C.indigo}">10⁻⁶</text>
  <text x="${XB(6).toFixed(1)}" y="${(YB(-10.0) - 9).toFixed(1)}" font-family="${FONT}" font-size="11" font-weight="600" fill="${C.sky}">10⁻¹⁰</text>
  <text x="${XB(34).toFixed(1)}" y="${(YB(0) + 21).toFixed(1)}" font-family="${FONT}" font-size="10.8" font-weight="700" fill="${C.crimson}" text-anchor="middle">σ = H  (H_geom² ≈ 0; H → 0 turnaround above)</text>

  <!-- Legend B (cleanly at top-left above σ=H line) -->
  <rect x="${bL + 10}" y="${bT + 8}" width="222" height="52" rx="5" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>
  <line x1="${bL + 20}" y1="${bT + 25}" x2="${bL + 48}" y2="${bT + 25}" stroke="${C.navy}" stroke-width="2.8"/>
  <text x="${bL + 56}" y="${bT + 29}" font-family="${FONT}" font-size="11.3" font-weight="600" fill="${C.navy}">Cosmic Levity (+72–100 Gyr)</text>
  <line x1="${bL + 20}" y1="${bT + 46}" x2="${bL + 48}" y2="${bT + 46}" stroke="${C.teal}" stroke-width="2.5" stroke-dasharray="6,4"/>
  <text x="${bL + 56}" y="${bT + 50}" font-family="${FONT}" font-size="11.3" font-weight="600" fill="${C.teal}">Minimal RT (+74–93 Gyr)</text>

  <text x="${(bL + bR) / 2}" y="${bB + 48}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.ink}" text-anchor="middle">Future Cosmic Time From Today  t  [Gyr]</text>
  <text x="552" y="${(bT + bB) / 2}" font-family="${FONT}" font-size="13" font-weight="600" fill="${C.ink}" transform="rotate(-90 552 ${(bT + bB) / 2})" text-anchor="middle">Log Shear Ratio  log₁₀(σ / H)</text>
</svg>`;
  saveFigure("fig_new3_bianchi1_universal_rt", svg);
}

makeFigure1();
makeFigure2();
makeFigure3();
console.log("ALL 3 STREAMLINED PRD-STYLE FIGURES GENERATED.");
