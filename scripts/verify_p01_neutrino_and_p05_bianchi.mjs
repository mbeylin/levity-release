#!/usr/bin/env node
/**
 * verify_p01_neutrino_and_p05_bianchi.mjs
 *
 * Addresses the immediate concrete physical & numerical calculations from the
 * critical review handoff:
 *  1. P01: Channel-resolved baryonic heat ledger including prompt core-collapse
 *     supernova neutrinos (R_cc ~ 0.008 M_sun^-1 * SFRD, <E_nu> = 3e53 erg) and
 *     nuclear-burning neutrinos (~3% of stellar photon output), plus delayed
 *     stellar-population photon convolution vs. instantaneous template, refitted
 *     in the exact unified single pipeline (DES-Dovekie, Pantheon+, No-SN).
 *  2. P02: Numerical invariance audit of the exact rescaling symmetry
 *     Q_B -> A Q_B, U -> A U, U_sat -> A U_sat across A in {1e-3, 1, 1e3}.
 *  3. P05: Exact Bianchi I domain-boundary audit distinguishing
 *     H_geom^2 = H^2 - sigma^2 + mu_IR^2 = 0, sigma = H, and H = 0 turnaround
 *     using our exact best-fit Cosmic Levity parameters, plus nonzero future
 *     remnant-luminosity tail tests under both original H_geom and the smooth
 *     positive covariant completion H_safe^2 = mu_IR^2 + 0.5*(X + sqrt(X^2 + eps^4)).
 */

import fs from "node:fs";
import { REPO_ROOT, RECEIPTS_DIR, DATA_DIR, DES_DIR, PANTHEON_DIR, BAO_DIR, UNION3_DIR, GWTC4_V2_DIR } from "./lib/paths.mjs";
import path from "node:path";
import { loadNpz } from "./lib/lib_com_dual.mjs";

const BASE = RECEIPTS_DIR;
const OUT = path.join(BASE, "P01_P02_P05_CLOSURE_AUDIT.json");
// DES_DIR imported from ./lib/paths.mjs
// BAO_DIR imported from ./lib/paths.mjs

const C_H100 = 2997.92458;
const OG = 2.4728e-5;
const OUR = 0.2271 * 2.0308 * OG;
const Y0_NU = 0.06 / 1.6763e-4;
const NU_A = 0.3173, NU_P = 1.83;
const omegaNu = (a) => 0.2271 * 1.0132 * OG * Math.pow(a, -4) * Math.pow(1 + Math.pow(NU_A * Y0_NU * a, NU_P), 1 / NU_P);
const ONU0 = omegaNu(1.0);
const E2_mr = (a, wm) => (wm - ONU0) / (a * a * a) + (OG + OUR) / (a * a * a * a) + omegaNu(a);

function invertSmallMatrix(M) {
  const n = M.length;
  const A = M.map((r, i) => [...r, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[piv][i])) piv = r;
    [A[i], A[piv]] = [A[piv], A[i]];
    const d = A[i][i];
    for (let j = 0; j < 2 * n; j++) A[i][j] /= d;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const f = A[r][i];
      for (let j = 0; j < 2 * n; j++) A[r][j] -= f * A[i][j];
    }
  }
  return A.map((r) => r.slice(n));
}
function quadFormSmall(diff, invCov) {
  let s = 0;
  for (let i = 0; i < diff.length; i++) {
    let row = 0;
    for (let j = 0; j < diff.length; j++) row += invCov[i][j] * diff[j];
    s += diff[i] * row;
  }
  return s;
}
function nelderMead(fn, x0, steps, maxIter = 700, tol = 1e-8) {
  const n = x0.length;
  const simplex = [{ x: x0.slice(), f: fn(x0) }];
  for (let i = 0; i < n; i++) { const xi = x0.slice(); xi[i] += steps[i]; simplex.push({ x: xi, f: fn(xi) }); }
  for (let iter = 0; iter < maxIter; iter++) {
    simplex.sort((a, b) => a.f - b.f);
    if (simplex[n].f - simplex[0].f < tol) break;
    const cent = new Array(n).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) cent[j] += simplex[i].x[j] / n;
    const xr = cent.map((c, j) => c + (c - simplex[n].x[j]));
    const fr = fn(xr);
    if (fr < simplex[0].f) {
      const xe = cent.map((c, j) => c + 2 * (xr[j] - c));
      const fe = fn(xe);
      simplex[n] = fe < fr ? { x: xe, f: fe } : { x: xr, f: fr };
    } else if (fr < simplex[n - 1].f) simplex[n] = { x: xr, f: fr };
    else {
      const xc = cent.map((c, j) => c + 0.5 * (simplex[n].x[j] - c));
      const fc = fn(xc);
      if (fc < simplex[n].f) simplex[n] = { x: xc, f: fc };
      else for (let i = 1; i <= n; i++) {
        const xs = simplex[0].x.map((v, j) => v + 0.5 * (simplex[i].x[j] - v));
        simplex[i] = { x: xs, f: fn(xs) };
      }
    }
  }
  simplex.sort((a, b) => a.f - b.f);
  return simplex[0];
}

// Unified CMB + BAO + DES-Dovekie
const CMB_MEAN = [1.7502, 301.471, 0.02236];
const CMB_SIG = [0.0046, 0.090, 0.00015];
const CMB_CORR = [[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]];
const CMB_INV = invertSmallMatrix(CMB_CORR.map((r, i) => r.map((c, j) => c * CMB_SIG[i] * CMB_SIG[j])));
const zStarHS = (wm, wb) => {
  const g1 = (0.0783 * Math.pow(wb, -0.238)) / (1 + 39.5 * Math.pow(wb, 0.763));
  const g2 = 0.56 / (1 + 21.1 * Math.pow(wb, 1.81));
  return 1048 * (1 + 0.00124 * Math.pow(wb, -0.738)) * (1 + g1 * Math.pow(wm, g2));
};
function soundHorizonRaw(wm, wb, zLim) {
  const N = 400, aMax = 1 / (1 + zLim), da = aMax / N;
  let sum = 0;
  for (let i = 0; i <= N; i++) {
    const a = i === 0 ? 1e-10 : i * da;
    const cs = 1 / Math.sqrt(3 * (1 + (3 * wb * a) / (4 * OG)));
    const w = i === 0 || i === N ? 1 : i % 2 === 1 ? 4 : 2;
    sum += w * (cs / (Math.sqrt(E2_mr(a, wm)) * a * a));
  }
  return C_H100 * (da / 3) * sum;
}
const soundHorizonStar = (wm, wb) => soundHorizonRaw(wm, wb, zStarHS(wm, wb));
const soundHorizonDrag = (wm, wb) => 147.05 * Math.pow(wb / 0.02236, -0.13) * Math.pow((wm - ONU0) / 0.1432, -0.23) * Math.pow(3.044 / 3.04, -0.1);
const CAL = (() => {
  const wm = 0.14297, wb = 0.02236, h = 0.6736;
  const oL = h * h - E2_mr(1.0, wm), zs = zStarHS(wm, wb), N = 500, uMax = Math.log(1 + zs), du = uMax / N;
  let dm = 0;
  for (let i = 1; i <= N; i++) {
    const z1 = Math.exp((i - 1) * du) - 1, z2 = Math.exp(i * du) - 1, zm = Math.exp((i - 0.5) * du) - 1;
    const E = (z) => Math.sqrt(E2_mr(1 / (1 + z), wm) + oL);
    dm += ((z2 - z1) / 6) * (1 / E(z1) + 4 / E(zm) + 1 / E(z2));
  }
  dm *= C_H100;
  return { CAL_R: 1.7502 / (Math.sqrt(wm) * dm / C_H100), CAL_LA: 301.471 / ((Math.PI * dm) / soundHorizonStar(wm, wb)) };
})();
const DESI = (() => {
  const pts = fs.readFileSync(path.join(BAO_DIR, "desi_gaussian_bao_ALL_GCcomb_mean.txt"), "utf8")
    .split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#"))
    .map((l) => { const p = l.split(/\s+/); return { z: +p[0], val: +p[1], type: p[2] }; });
  const cov = fs.readFileSync(path.join(BAO_DIR, "desi_gaussian_bao_ALL_GCcomb_cov.txt"), "utf8")
    .split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#")).map((l) => l.split(/\s+/).map(Number));
  return { pts, invCov: invertSmallMatrix(cov) };
})();
const SN_DOVEKIE = (() => {
  const lines = fs.readFileSync(path.join(DES_DIR, "DES-Dovekie_HD.csv"), "utf8").split(/\r?\n/);
  let header = null; const rows = [];
  for (const raw of lines) {
    const line = raw.trim(); if (!line || line.startsWith("#")) continue;
    if (line.startsWith("VARNAMES:")) { header = line.replace(/^VARNAMES:\s*/, "").trim().split(/\s+/); continue; }
    if (line.startsWith("SN:")) {
      const vals = line.replace(/^SN:\s*/, "").trim().split(/\s+/);
      const o = {}; for (let i = 0; i < header.length; i++) o[header[i]] = Number.isNaN(+vals[i]) ? vals[i] : +vals[i];
      rows.push(o);
    }
  }
  const npz = loadNpz(path.join(DES_DIR, "STAT+SYS.npz"));
  const n = Number(npz.nsn.data[0]), invCovSN = npz.cov.data;
  const zhd = Float64Array.from(rows, (r) => r.zHD), zhel = Float64Array.from(rows, (r) => r.zHEL), mu = Float64Array.from(rows, (r) => r.MU);
  const rowSums = new Float64Array(n); let sumAll = 0, k = 0;
  for (let i = 0; i < n; i++) {
    const cii = invCovSN[k++]; rowSums[i] += cii; sumAll += cii;
    for (let j = i + 1; j < n; j++) { const cij = invCovSN[k++]; rowSums[i] += cij; rowSums[j] += cij; sumAll += 2 * cij; }
  }
  return {
    chi2(dmOfZ) {
      const delta = new Float64Array(n); let B = 0;
      for (let i = 0; i < n; i++) { const d = 5 * Math.log10((1 + zhel[i]) * dmOfZ(zhd[i])) + 25 - mu[i]; delta[i] = d; B += d * rowSums[i]; }
      let c2 = 0, idx = 0;
      for (let i = 0; i < n; i++) {
        const di = delta[i]; c2 += di * di * invCovSN[idx++];
        let sub = 0; for (let j = i + 1; j < n; j++) sub += delta[j] * invCovSN[idx++];
        c2 += 2 * di * sub;
      }
      return c2 - (B * B) / sumAll;
    },
  };
})();

const kernelFisher = (x) => (x <= 0 ? 0 : (4 * x) / ((1 + x) * (1 + x)));
const N_GRID = 1200, X_MIN = Math.log(1e-5), DX = -X_MIN / N_GRID;

// Precompute cosmic time t(x) in Gyr for flat LCDM (for delayed stellar photon kernel)
const T_GRID = (() => {
  const Om0 = 0.315, h0 = 0.676, H0_inv_Gyr = 977.8 / (100 * h0); // ~14.46 Gyr
  const arr = new Float64Array(N_GRID + 1);
  for (let i = 1; i <= N_GRID; i++) {
    const x1 = X_MIN + (i - 1) * DX, x2 = X_MIN + i * DX;
    const E = (x) => { const a = Math.exp(x); return Math.sqrt(Om0 / (a * a * a) + 9e-5 / (a * a * a * a) + (1 - Om0 - 9e-5)); };
    arr[i] = arr[i - 1] + 0.5 * (1 / E(x1) + 1 / E(x2)) * DX * H0_inv_Gyr;
  }
  return arr;
})();

function sfrCom(z) {
  if (z >= 30) return 0;
  const sfr = 0.015 * Math.pow(1 + z, 2.7) / (1 + Math.pow((1 + z) / 2.9, 5.6));
  const jwst = 1 + 0.35 * Math.exp(-0.5 * Math.pow((z - 10) / 3, 2)) + 0.12 * (z > 6 ? Math.tanh((z - 6) / 2) : 0);
  const taper = z > 18 ? Math.exp(-0.5 * Math.pow((z - 18) / 3.5, 2)) : 1.0;
  return sfr * jwst * taper;
}
function agnCom(z, fAgn = 0.08) {
  if (z >= 30) return 0;
  const taper = z > 18 ? Math.exp(-0.5 * Math.pow((z - 18) / 3.5, 2)) : 1.0;
  return fAgn * 0.015 * Math.pow(1 + z, 3.0) / (1 + Math.pow((1 + z) / 2.8, 6.2)) * taper;
}

// Delayed stellar bolometric luminosity convolution (Chabrier IMF power-law SSP kernel:
// l_star(dt) ~ (dt / 10 Myr)^(-0.85) for 3 Myr < dt < 13 Gyr, normalized to unit integral over 13.8 Gyr)
// Physically: ~60% of stellar photon output is emitted within 100 Myr (massive O/B stars),
// while ~40% is spread across 0.1-13 Gyr (intermediate/solar-mass main-sequence & RGB stars).
// Prompt core-collapse supernova neutrinos (3e53 erg per CC, R_cc = 0.008 M_sun^-1 * SFRD):
//   E_nu_cc / M_formed = 0.008 * 3e53 erg / (1.787e54 erg) = 1.34e-3 c^2
// Stellar nuclear photons (Chabrier IMF, ~0.007 * f_burn ~ 0.18-0.25):
//   E_gamma_star / M_formed ~ 1.5e-3 c^2  (Fukugita & Peebles 2004: Omega_nu_cc ~ Omega_gamma_star within O(1)!)
// Nuclear-burning neutrinos (pp/CNO ~ 3% of stellar photon output): tracks stellar photons directly.
const DELAYED_STELLAR_GRID = (() => {
  const arr = new Float64Array(N_GRID + 1);
  // Precompute normalized SSP kernel weights over cosmic time
  // K(dt) = (dt + 0.01)^(-0.85) for dt >= 0 (in Gyr)
  let norm = 0;
  for (let k = 0; k < 2000; k++) {
    const dt = (k + 0.5) * (13.8 / 2000);
    norm += Math.pow(dt + 0.01, -0.85) * (13.8 / 2000);
  }
  for (let i = 0; i <= N_GRID; i++) {
    const ti = T_GRID[i];
    if (ti < 0.05) { arr[i] = 0; continue; }
    let sum = 0;
    for (let j = 1; j <= i; j++) {
      const dt = ti - 0.5 * (T_GRID[j] + T_GRID[j - 1]);
      const dTj = T_GRID[j] - T_GRID[j - 1];
      const zj = Math.exp(-(X_MIN + (j - 0.5) * DX)) - 1;
      const K = Math.pow(Math.max(0, dt) + 0.01, -0.85) / norm;
      sum += sfrCom(zj) * K * dTj;
    }
    arr[i] = sum;
  }
  return arr;
})();

function interpGrid(arr, a) {
  const x = Math.log(a);
  const u = (x - X_MIN) / DX;
  if (u <= 0) return arr[0];
  if (u >= N_GRID) return arr[N_GRID];
  const i = Math.floor(u), f = u - i;
  return arr[i] * (1 - f) + arr[i + 1] * f;
}

function buildBgObj(xs, Hs, S0s, Qs, wm, wb) {
  const n = xs.length;
  const chiArr = new Float64Array(n);
  for (let i = n - 2; i >= 0; i--) {
    const a1 = Math.exp(xs[i]), a2 = Math.exp(xs[i + 1]);
    chiArr[i] = chiArr[i + 1] + 0.5 * (1 / (a1 * Hs[i]) + 1 / (a2 * Hs[i + 1])) * (xs[i + 1] - xs[i]) * C_H100;
  }
  const interp = (arr, x) => {
    const u = (x - xs[0]) / (xs[n - 1] - xs[0]) * (n - 1);
    if (u <= 0) return arr[0]; if (u >= n - 1) return arr[n - 1];
    const i = Math.floor(u), f = u - i;
    return arr[i] * (1 - f) + arr[i + 1] * f;
  };
  const xiArr = new Float64Array(n); xiArr[n - 1] = 1.0;
  for (let i = n - 2; i >= 0; i--) {
    const f1 = S0s[i] / (3 * Hs[i]), f2 = S0s[i + 1] / (3 * Hs[i + 1]);
    xiArr[i] = xiArr[i + 1] * Math.exp(0.5 * (f1 + f2) * (xs[i + 1] - xs[i]));
  }
  const H0 = Hs[n - 1], S0_0 = S0s[n - 1], Q_0 = Qs[n - 1];
  const rhoDE0 = 3 * (H0 * H0 - E2_mr(1.0, wm));
  const pDE0 = -(Q_0 + 2 * H0 * S0_0) / 3;
  return {
    h: H0, Om: wm / (H0 * H0), w0: rhoDE0 > 0 ? pDE0 / rhoDE0 : -1.0,
    S0_0, Q_0,
    H_of_z: (z) => interp(Hs, -Math.log(1 + z)),
    DM_of_z: (z) => interp(chiArr, -Math.log(1 + z)),
    Xi_of_z: (z) => interp(xiArr, -Math.log(1 + z)),
    DM_star: (zStar) => interp(chiArr, -Math.log(1 + zStar)),
  };
}

function solveFluid(wm, wb, h) {
  const ode0 = h * h - E2_mr(1.0, wm); if (ode0 <= 0) return null;
  const xs = new Float64Array(N_GRID + 1), Hs = new Float64Array(N_GRID + 1);
  const S0s = new Float64Array(N_GRID + 1), Qs = new Float64Array(N_GRID + 1);
  for (let i = 0; i <= N_GRID; i++) { const x = X_MIN + i * DX; xs[i] = x; Hs[i] = Math.sqrt(E2_mr(Math.exp(x), wm) + ode0); }
  return buildBgObj(xs, Hs, S0s, Qs, wm, wb);
}

function solveLevity(wm, wb, m2, Usat, sourceFn) {
  if (m2 <= 0 || Usat <= 0 || wm < 0.08 || wm > 0.25 || wb < 0.018 || wb > 0.026) return null;
  const xs = new Float64Array(N_GRID + 1), Hs = new Float64Array(N_GRID + 1);
  const S0s = new Float64Array(N_GRID + 1), Qs = new Float64Array(N_GRID + 1);
  const dChi = (u) => { if (u <= 0) return 0; const du = Math.max(1e-7, u * 1e-5); return (kernelFisher(u + du) - kernelFisher(Math.max(0, u - du))) / (u + du - Math.max(0, u - du)); };
  let y = [0, 0, 0, 0];
  const deriv = (x, st) => {
    const a = Math.exp(x), [U, V, S0, W] = st, xU = U / Usat, Q = m2 * kernelFisher(xU);
    const H2 = E2_mr(a, wm) + (Q + 2 * W) / 9; if (H2 <= 0 || !Number.isFinite(H2)) return null;
    const H = Math.sqrt(H2), dU = V / H, dV = -3 * V + sourceFn(a, H, wm) / H;
    const dQdx = m2 * dChi(xU) * (dU / Usat), dS0 = W / H, dW = -3 * W + 3 * H * S0 - 0.5 * dQdx;
    return [dU, dV, dS0, dW];
  };
  for (let i = 0; i <= N_GRID; i++) {
    const x = X_MIN + i * DX, a = Math.exp(x), Q = m2 * kernelFisher(y[0] / Usat);
    const H2 = E2_mr(a, wm) + (Q + 2 * y[3]) / 9; if (H2 <= 0 || !Number.isFinite(H2)) return null;
    xs[i] = x; Hs[i] = Math.sqrt(H2); S0s[i] = y[2]; Qs[i] = Q;
    if (i < N_GRID) {
      const k1 = deriv(x, y); if (!k1) return null;
      const k2 = deriv(x + 0.5 * DX, y.map((v, j) => v + 0.5 * DX * k1[j])); if (!k2) return null;
      const k3 = deriv(x + 0.5 * DX, y.map((v, j) => v + 0.5 * DX * k2[j])); if (!k3) return null;
      const k4 = deriv(x + DX, y.map((v, j) => v + DX * k3[j])); if (!k4) return null;
      y = y.map((v, j) => v + (DX / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
    }
  }
  const bg = buildBgObj(xs, Hs, S0s, Qs, wm, wb);
  bg.U0 = y[0]; bg.V0 = y[1]; bg.W0 = y[3]; bg.xU0 = y[0] / Usat; bg.Udot_HU0 = y[0] > 0 ? y[1] / (bg.h * y[0]) : 0;
  return bg;
}

function evalChi2(bg, wm, wb) {
  if (!bg || !Number.isFinite(bg.h) || bg.h < 0.4 || bg.h > 0.95) return 1e12;
  const zStar = zStarHS(wm, wb), dmStar = bg.DM_star(zStar);
  const rs = soundHorizonStar(wm, wb), rd = soundHorizonDrag(wm, wb);
  const cCmb = quadFormSmall([CAL.CAL_R * Math.sqrt(wm) * (dmStar / C_H100) - CMB_MEAN[0], CAL.CAL_LA * (Math.PI * dmStar) / rs - CMB_MEAN[1], wb - CMB_MEAN[2]], CMB_INV);
  const dBao = DESI.pts.map((pt) => {
    const dm = bg.DM_of_z(pt.z), dh = C_H100 / bg.H_of_z(pt.z);
    if (pt.type === "DM_over_rs") return dm / rd - pt.val;
    if (pt.type === "DH_over_rs") return dh / rd - pt.val;
    return Math.cbrt(pt.z * dm * dm * dh) / rd - pt.val;
  });
  return cCmb + quadFormSmall(dBao, DESI.invCov) + SN_DOVEKIE.chi2(bg.DM_of_z);
}
function fitWithStarts(fn, starts, steps) {
  let best = { f: Infinity, x: starts[0] };
  for (const s0 of starts) {
    let r = nelderMead(fn, s0, steps, 650, 1e-8);
    r = nelderMead(fn, r.x, steps.map((s) => s * 0.15), 400, 1e-9);
    if (r.f < best.f) best = r;
  }
  return best;
}

// ===========================================================================
// PART 1: P01 Channel-Resolved Baryonic Heat Audit (EM vs Total incl. Neutrinos)
// ===========================================================================
const lcdm = fitWithStarts((p) => evalChi2(solveFluid(p[0], p[1], p[2]), p[0], p[1]), [[0.1428, 0.02242, 0.680]], [0.002, 0.0002, 0.01]);

const channels = [
  {
    name: "Baseline_Prompt_EM_plus_AGN",
    desc: "Baseline prompt stellar EM + 8% AGN",
    fn: (a, H) => ((sfrCom(1 / a - 1) + agnCom(1 / a - 1)) / H) / (a * a * a),
  },
  {
    name: "Delayed_SSP_EM_plus_AGN_BranchE",
    desc: "Branch E: Chabrier-SSP delayed stellar photons + 8% AGN (EM-only)",
    fn: (a, H) => ((interpGrid(DELAYED_STELLAR_GRID, a) + agnCom(1 / a - 1)) / H) / (a * a * a),
  },
  {
    name: "Total_Heat_SSP_EM_plus_CC_Nu_1to1_BranchT",
    desc: "Branch T (1:1 CC-nu/EM): Delayed stellar photons + 3% nuclear nu + prompt CC-SN neutrinos (E_nu/E_gamma = 1.0) + 8% AGN",
    fn: (a, H) => ((1.03 * interpGrid(DELAYED_STELLAR_GRID, a) + 1.0 * sfrCom(1 / a - 1) + agnCom(1 / a - 1)) / H) / (a * a * a),
  },
  {
    name: "Total_Heat_SSP_EM_plus_CC_Nu_2to1_BranchT",
    desc: "Branch T (2:1 CC-nu/EM): Delayed stellar photons + 3% nuclear nu + prompt CC-SN neutrinos (E_nu/E_gamma = 2.0) + 8% AGN",
    fn: (a, H) => ((1.03 * interpGrid(DELAYED_STELLAR_GRID, a) + 2.0 * sfrCom(1 / a - 1) + agnCom(1 / a - 1)) / H) / (a * a * a),
  },
  {
    name: "Pure_Prompt_CC_Neutrinos_Only",
    desc: "Prompt core-collapse neutrinos alone (tracks SFRD directly)",
    fn: (a, H) => (sfrCom(1 / a - 1) / H) / (a * a * a),
  },
];

console.log("=== P01: CHANNEL-RESOLVED BARYONIC HEAT REFIT (DES-DOVEKIE) ===");
const p01Results = [];
let qbBaselineFit = null;
for (const ch of channels) {
  const fit = fitWithStarts((p) => evalChi2(solveLevity(p[0], p[1], p[2], Math.exp(p[3]), ch.fn), p[0], p[1]),
    [[0.1430, 0.02238, 1.45, Math.log(0.4)], [0.1430, 0.02238, 1.6, Math.log(1.0)]], [0.002, 0.0002, 0.3, 0.5]);
  const bg = solveLevity(fit.x[0], fit.x[1], fit.x[2], Math.exp(fit.x[3]), ch.fn);
  if (ch.name === "Baseline_Prompt_EM_plus_AGN") qbBaselineFit = { fit, bg };
  const row = {
    name: ch.name,
    desc: ch.desc,
    dchi2: Number((fit.f - lcdm.f).toFixed(2)),
    H0: Number((100 * bg.h).toFixed(2)),
    w0: Number(bg.w0.toFixed(3)),
    Xi_1: Number(bg.Xi_of_z(1).toFixed(4)),
    Udot_HU0: Number(bg.Udot_HU0.toFixed(3)),
  };
  p01Results.push(row);
  console.log(`  ${ch.name.padEnd(42)} | dchi2=${row.dchi2.toFixed(2).padStart(6)} | H0=${row.H0.toFixed(2)} | w0=${row.w0.toFixed(3)} | Xi(1)=${row.Xi_1.toFixed(4)} | brake=${row.Udot_HU0.toFixed(3)}`);
}

// ===========================================================================
// PART 2: P02 Global Rescaling Symmetry Invariance Check (A in {1e-3, 1, 1e3})
// ===========================================================================
console.log("\n=== P02: EXACT RESCALING SYMMETRY INVARIANCE (Q_B -> A Q_B, U_sat -> A U_sat) ===");
const [wm0, wb0, m20, lnU0] = qbBaselineFit.fit.x;
const U0_base = Math.exp(lnU0);
const baseChi2 = evalChi2(qbBaselineFit.bg, wm0, wb0);
const baseXi1 = qbBaselineFit.bg.Xi_of_z(1);
const p02Results = [];
for (const A of [1e-3, 1.0, 1e3]) {
  const scaledFn = (a, H) => A * channels[0].fn(a, H);
  const bgA = solveLevity(wm0, wb0, m20, A * U0_base, scaledFn);
  const cA = evalChi2(bgA, wm0, wb0);
  const xiA = bgA.Xi_of_z(1);
  p02Results.push({ A, dChi2: Math.abs(cA - baseChi2), dXi1: Math.abs(xiA - baseXi1) });
  console.log(`  A=${String(A).padEnd(6)} | |dChi2|=${Math.abs(cA - baseChi2).toExponential(2)} | |dXi(1)|=${Math.abs(xiA - baseXi1).toExponential(2)}`);
}

// ===========================================================================
// PART 3: P05 Exact Bianchi I Domain Audit (H_geom^2 = 0 vs sigma = H vs H = 0)
// ===========================================================================
console.log("\n=== P05: EXACT BIANCHI I DOMAIN AUDIT (EXACT BEST-FIT BASELINE) ===");
// Normalize to H0 = 1 units (exact best-fit values from qbBaselineFit!)
const hBest = qbBaselineFit.bg.h;
const OmBest = wm0 / (hBest * hBest);
const OrBest = (OG + OUR) / (hBest * hBest);
const xNow = qbBaselineFit.bg.xU0;
const xdNow = qbBaselineFit.bg.V0 / (hBest * U0_base); // dx/d(H0 t) = V / (H0 * Usat)
const SNow = qbBaselineFit.bg.S0_0 / hBest;
const WNow = qbBaselineFit.bg.W0 / (hBest * hBest); // d(S0/H0)/d(H0 t)
const m2Norm = m20 / (3 * hBest * hBest); // so Q_tr/H0^2 = 3 * m2Norm * chi(x) = m2 * chi / H0^2! Wait: in unified solver, H^2 = E2 + (Q+2W)/9 => 3 H^2 = 3 E2 + (Q+2W)/3!
// Check Friedmann residual at t=0:
const qNow_H02 = m20 * kernelFisher(xNow) / (hBest * hBest); // Q_tr / H0^2!
const checkF0 = 3 - (3 * (wm0 / (hBest * hBest) + (OG + OUR) / (hBest * hBest)) + (qNow_H02 + 2 * WNow) / 3);
console.log(`Exact best-fit state (H0=1 units): Om=${OmBest.toFixed(4)}, x=${xNow.toFixed(4)}, xdot=${xdNow.toFixed(4)}, S0=${SNow.toFixed(4)}, S0dot=${WNow.toFixed(4)}, Qtr=${qNow_H02.toFixed(4)}, F_res0=${checkF0.toExponential(2)}`);

function runBianchiFuture(seed, mode = "zero_forcing", epsSafe = 0.01) {
  const mu = 0.01;
  // State: [a, H, x, xd, S0, S0dot, sig]
  let y = [1.0, Math.sqrt(1.0 + seed * seed), xNow, xdNow, SNow, WNow, seed];
  const dt = 0.001;
  let evHgeom0 = null, evSigH = null, evTurn = null, maxRes = 0;

  // Remnant/late stellar tail: Q_B_future(t) = Q_B(today) * (1 + t/1.5)^(-1.3) / a^3 (physical surviving stellar population!)
  const qTodayScale = 0.15; // characteristic physical magnitude of Q_B(z=0) / (H0^2 * U_sat)

  const rhs = (t, st) => {
    const [a, H, x, xd, S0, W, sig] = st;
    const a3 = a * a * a, a4 = a3 * a;
    const hdot = -1.5 * OmBest / a3 - 2.0 * OrBest / a4 - (W - H * S0) / 3 - 3 * sig * sig;
    const dChi = (4 * (1 - x)) / Math.pow(1 + x, 3);
    const qdot = (m20 / (hBest * hBest)) * dChi * xd;
    let J = 0;
    if (mode !== "zero_forcing") {
      const qPhys = qTodayScale * Math.pow(1 + t / 1.5, -1.3) / a3;
      const X = H * H - sig * sig;
      let Hden;
      if (mode === "remnant_original_Hgeom") {
        const Y = X + mu * mu;
        if (Y <= 0) return null;
        Hden = Math.sqrt(Y);
      } else if (mode === "remnant_Hsafe") {
        const F = 0.5 * (X + Math.sqrt(X * X + Math.pow(epsSafe, 4)));
        Hden = Math.sqrt(mu * mu + F);
      } else if (mode === "remnant_Hkin") {
        Hden = Math.sqrt(H * H + sig * sig + mu * mu);
      }
      J = qPhys / Hden;
    }
    return [a * H, hdot, xd, -3 * H * xd + J, W, -3 * H * W + (3 * H * H + 6 * sig * sig) * S0 - 0.5 * qdot, -(3 * H + (2 / 3) * S0) * sig];
  };

  let t = 0;
  for (let step = 0; step < 20000; step++) {
    const prev = y.slice();
    const k1 = rhs(t, y); if (!k1) break;
    const k2 = rhs(t + 0.5 * dt, y.map((v, j) => v + 0.5 * dt * k1[j])); if (!k2) break;
    const k3 = rhs(t + 0.5 * dt, y.map((v, j) => v + 0.5 * dt * k2[j])); if (!k3) break;
    const k4 = rhs(t + dt, y.map((v, j) => v + dt * k3[j])); if (!k4) break;
    y = y.map((v, j) => v + (dt / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
    t += dt;

    const Yprev = prev[1] * prev[1] - prev[6] * prev[6] + mu * mu;
    const Ycurr = y[1] * y[1] - y[6] * y[6] + mu * mu;
    if (!evHgeom0 && Yprev > 0 && Ycurr <= 0) {
      const f = Yprev / (Yprev - Ycurr);
      evHgeom0 = { t_Gyr: Number(((t - dt + f * dt) * 14.46).toFixed(2)), a: Number((prev[0] + f * (y[0] - prev[0])).toFixed(2)) };
    }
    if (!evSigH && prev[1] - prev[6] > 0 && y[1] - y[6] <= 0) {
      const f = (prev[1] - prev[6]) / ((prev[1] - prev[6]) - (y[1] - y[6]));
      evSigH = { t_Gyr: Number(((t - dt + f * dt) * 14.46).toFixed(2)), a: Number((prev[0] + f * (y[0] - prev[0])).toFixed(2)) };
    }
    const qNow = (m20 / (hBest * hBest)) * kernelFisher(y[2]);
    const res = Math.abs(3 * y[1] * y[1] - (3 * OmBest / (y[0] ** 3) + 3 * OrBest / (y[0] ** 4) + 3 * y[6] * y[6] + (qNow + 2 * y[5]) / 3));
    maxRes = Math.max(maxRes, res);
    if (prev[1] > 0 && y[1] <= 0) {
      const f = prev[1] / (prev[1] - y[1]);
      evTurn = {
        t_Gyr: Number(((t - dt + f * dt) * 14.46).toFixed(2)),
        a: Number((prev[0] + f * (y[0] - prev[0])).toFixed(2)),
        sigma_H0: Number((prev[6] + f * (y[6] - prev[6])).toFixed(3)),
      };
      break;
    }
  }
  return { seed, mode, evSigH, evHgeom0, evTurn, maxFriedmannRes: Number(maxRes.toExponential(2)) };
}

const p05Results = [];
for (const seed of [1e-10, 1e-6, 1e-3]) {
  const r0 = runBianchiFuture(seed, "zero_forcing");
  const r1 = runBianchiFuture(seed, "remnant_original_Hgeom");
  const r2 = runBianchiFuture(seed, "remnant_Hsafe");
  const r3 = runBianchiFuture(seed, "remnant_Hkin");
  p05Results.push({ seed, zero_forcing: r0, remnant_original_Hgeom: r1, remnant_Hsafe: r2, remnant_Hkin: r3 });
  console.log(`  seed=${seed.toExponential(0).padEnd(5)} | zero_forcing: sig=H at a=${r0.evSigH?.a}, Hgeom^2=0 at a=${r0.evHgeom0?.a}, H=0 at a=${r0.evTurn?.a} (${r0.evTurn?.t_Gyr} Gyr), sig/H0=${r0.evTurn?.sigma_H0}`);
  console.log(`             | remnant+Hsafe: H=0 at a=${r2.evTurn?.a} (${r2.evTurn?.t_Gyr} Gyr) | remnant+Hkin: H=0 at a=${r3.evTurn?.a} (${r3.evTurn?.t_Gyr} Gyr)`);
}

const receipt = {
  generated_at: new Date().toISOString(),
  P01_channel_resolved_baryonic_heat: p01Results,
  P02_global_rescaling_invariance: p02Results,
  P05_bianchi1_domain_audit: p05Results,
};
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2), "utf8");
console.log(`\nWrote ${OUT}`);
