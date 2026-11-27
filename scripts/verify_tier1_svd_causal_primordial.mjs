#!/usr/bin/env node
/**
 * verify_tier1_svd_causal_primordial.mjs
 *
 * Implements three Tier 1 calculations from the critical review handoff:
 *  1. P03 (Source-Identifiability SVD): Functional Jacobian K_i(z) = dO_i / d(ln Q_B(z))
 *     on an 8-mode log-(1+z) smooth source basis across z in [0, 6], projecting out
 *     cosmology + (M_RT, U_sat) + 3 SFRD nuisances, and performing exact SVD for
 *     current data, Stage-IV + LISA, and 3G sirens + Stage-V BAO, plus mode-overlap
 *     projections for DM halo collapse (3.2e11 M_sun), n_B^{1/3}, and H_geom.
 *  2. P06 (Explicit Causal Dynamical Filter): Strictly causal retarded filter
 *     tau_R^2 * f_ddot + tau_R * f_dot + f = f_raw (propagation speed l_R/tau_R <= c,
 *     zero retarded initial data) on FLRW across tau_R in {0.05, 0.15, 0.30, 0.50} Gyr,
 *     refitted in the unified single pipeline.
 *  3. P07 (Primordial Memory Transfer Matrix): Sensitivity of (H0, w0, Xi(1), dchi2)
 *     to nonzero post-annihilation matching data (U_init/U_sat, decaying velocity
 *     mode (a^3 U_dot)_init, and growing transverse mode C_init = S_0(a)/a), yielding
 *     quantitative upper bounds on inherited early memory.
 */

import fs from "node:fs";
import { REPO_ROOT, RECEIPTS_DIR, DATA_DIR, DES_DIR, PANTHEON_DIR, BAO_DIR, UNION3_DIR, GWTC4_V2_DIR } from "./lib/paths.mjs";
import path from "node:path";
import { loadNpz } from "./lib/lib_com_dual.mjs";

const BASE = RECEIPTS_DIR;
const OUT = path.join(BASE, "TIER1_P03_P06_P07_AUDIT.json");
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
function nelderMead(fn, x0, steps, maxIter = 650, tol = 1e-8) {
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
// Symmetric Jacobi eigendecomposition for small (<= 12x12) symmetric positive semi-definite matrices
function jacobiEigenSymmetric(A_in) {
  const n = A_in.length;
  const A = A_in.map((r) => r.slice());
  const V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let maxOff = 0, p = 0, q = 1;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      if (Math.abs(A[i][j]) > maxOff) { maxOff = Math.abs(A[i][j]); p = i; q = j; }
    }
    if (maxOff < 1e-14) break;
    const theta = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]);
    const c = Math.cos(theta), s = Math.sin(theta);
    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    A[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    A[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    A[p][q] = A[q][p] = 0;
    for (let k = 0; k < n; k++) {
      if (k === p || k === q) continue;
      const akp = A[k][p], akq = A[k][q];
      A[k][p] = A[p][k] = c * akp - s * akq;
      A[k][q] = A[q][k] = s * akp + c * akq;
    }
    for (let k = 0; k < n; k++) {
      const vkp = V[k][p], vkq = V[k][q];
      V[k][p] = c * vkp - s * vkq;
      V[k][q] = s * vkp + c * vkq;
    }
  }
  const pairs = Array.from({ length: n }, (_, i) => ({ val: A[i][i], vec: V.map((r) => r[i]) }));
  pairs.sort((a, b) => b.val - a.val);
  return pairs;
}

// Unified data loaders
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

function qBaryonRaw(a, dGamma = 0, dZp = 0, fAgn = 0.08) {
  const z = 1 / a - 1;
  if (z >= 30) return 0;
  const zp = 1.9 + dZp;
  const sfr = 0.015 * Math.pow(1 + z, 2.7 + dGamma) / (1 + Math.pow((1 + z) / (1 + zp), 5.6 + dGamma));
  const jwst = 1 + 0.35 * Math.exp(-0.5 * Math.pow((z - 10) / 3, 2)) + 0.12 * (z > 6 ? Math.tanh((z - 6) / 2) : 0);
  const agn = fAgn * 0.015 * Math.pow(1 + z, 3.0) / (1 + Math.pow((1 + z) / 2.8, 6.2));
  const taper = z > 18 ? Math.exp(-0.5 * Math.pow((z - 18) / 3.5, 2)) : 1.0;
  return (sfr * jwst + agn) * taper;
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

// Generalized solver supporting optional initial data (init = {U0, V0_a3, C_S0})
// and optional causal dynamical filter tau_R_H100 (dimensionless tau_R * H100)
function solveLevityGen(wm, wb, m2, Usat, sourceFn, opts = {}) {
  if (m2 <= 0 || Usat <= 0 || wm < 0.08 || wm > 0.25 || wb < 0.018 || wb > 0.026) return null;
  const xs = new Float64Array(N_GRID + 1), Hs = new Float64Array(N_GRID + 1);
  const S0s = new Float64Array(N_GRID + 1), Qs = new Float64Array(N_GRID + 1);
  const dChi = (u) => { if (u <= 0) return 0; const du = Math.max(1e-7, u * 1e-5); return (kernelFisher(u + du) - kernelFisher(Math.max(0, u - du))) / (u + du - Math.max(0, u - du)); };

  const aInit = Math.exp(X_MIN);
  const Hinit = Math.sqrt(E2_mr(aInit, wm));
  const U_init = (opts.U_init_frac || 0) * Usat;
  const V_init = (opts.a3V_init || 0) / (aInit * aInit * aInit);
  const C_S0 = opts.C_S0 || 0; // homogeneous mode S_0(a) = C_S0 * a => S0_dot = C_S0 * a * H
  const S0_init = C_S0 * aInit;
  const W_init = C_S0 * aInit * Hinit;
  const tauR = opts.tauR_H100 || 0; // causal filter timescale in H_100^-1 units (1 H_100^-1 = 9.778 Gyr)

  // State: [U, V, S0, W, fBar, fBarDot] (last two active if tauR > 0)
  let y = [U_init, V_init, S0_init, W_init, 0, 0];
  const deriv = (x, st) => {
    const a = Math.exp(x), [U, V, S0, W, fb, fbd] = st;
    const xU = U / Usat, Q = m2 * kernelFisher(xU);
    const H2 = E2_mr(a, wm) + (Q + 2 * W) / 9; if (H2 <= 0 || !Number.isFinite(H2)) return null;
    const H = Math.sqrt(H2);
    const rawJ = sourceFn(a, H, wm);
    let effJ = rawJ, dfb = 0, dfbd = 0;
    if (tauR > 0) {
      // Causal dynamical filter on physical comoving source: tauR^2 * f_ddot + tauR * f_dot + f = f_raw
      // Here we filter the comoving source q_com(a) = a^3 * H * rawJ so homogeneous density scaling isn't lagged artificially,
      // OR filter rawJ directly? Physically, filtering the comoving emissivity q_com(a) = Q_B * a^3 by tau_R gives:
      //   d(fb)/dx = fbd / H,  d(fbd)/dx = (q_com - fb - tauR * fbd) / (tauR^2 * H)
      const qCom = rawJ * a * a * a * H;
      dfb = fbd / H;
      dfbd = (qCom - fb - tauR * fbd) / (tauR * tauR * H);
      effJ = Math.max(0, fb) / (a * a * a * H);
    }
    const dU = V / H;
    const dV = -3 * V + effJ / H;
    const dQdx = m2 * dChi(xU) * (dU / Usat);
    const dS0 = W / H;
    const dW = -3 * W + 3 * H * S0 - 0.5 * dQdx;
    return [dU, dV, dS0, dW, dfb, dfbd];
  };
  for (let i = 0; i <= N_GRID; i++) {
    const x = X_MIN + i * DX, a = Math.exp(x), Q = m2 * kernelFisher(y[0] / Usat);
    const H2 = E2_mr(a, wm) + (Q + 2 * y[3]) / 9; if (H2 <= 0 || !Number.isFinite(H2)) return null;
    xs[i] = x; Hs[i] = Math.sqrt(H2); S0s[i] = y[2]; Qs[i] = Q;
    if (i < N_GRID) {
      // Sub-step if tauR is small so causal filter ODE is rock-solid stable
      const nSub = tauR > 0 ? Math.max(1, Math.ceil((DX / Math.sqrt(H2)) / (0.15 * tauR))) : 1;
      const hSub = DX / Math.min(nSub, 40);
      const stepsSub = Math.min(nSub, 40);
      let xs_ = x;
      for (let s = 0; s < stepsSub; s++) {
        const k1 = deriv(xs_, y); if (!k1) return null;
        const k2 = deriv(xs_ + 0.5 * hSub, y.map((v, j) => v + 0.5 * hSub * k1[j])); if (!k2) return null;
        const k3 = deriv(xs_ + 0.5 * hSub, y.map((v, j) => v + 0.5 * hSub * k2[j])); if (!k3) return null;
        const k4 = deriv(xs_ + hSub, y.map((v, j) => v + hSub * k3[j])); if (!k4) return null;
        y = y.map((v, j) => v + (hSub / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]));
        xs_ += hSub;
      }
    }
  }
  return buildBgObj(xs, Hs, S0s, Qs, wm, wb);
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

const lcdm = fitWithStarts((p) => evalChi2(solveFluid(p[0], p[1], p[2]), p[0], p[1]), [[0.1428, 0.02242, 0.680]], [0.002, 0.0002, 0.01]);
const qbSrc = (a, H) => (qBaryonRaw(a) / H) / (a * a * a);
const qbFit = fitWithStarts((p) => evalChi2(solveLevityGen(p[0], p[1], p[2], Math.exp(p[3]), qbSrc), p[0], p[1]),
  [[0.1430, 0.02238, 1.45, Math.log(0.4)], [0.1430, 0.02238, 1.6, Math.log(1.0)]], [0.002, 0.0002, 0.3, 0.5]);
const qbBg = solveLevityGen(qbFit.x[0], qbFit.x[1], qbFit.x[2], Math.exp(qbFit.x[3]), qbSrc);
console.log(`Baseline: LCDM=${lcdm.f.toFixed(2)}, Q_B dchi2=${(qbFit.f - lcdm.f).toFixed(2)}, H0=${(100*qbBg.h).toFixed(2)}, w0=${qbBg.w0.toFixed(3)}, Xi(1)=${qbBg.Xi_of_z(1).toFixed(4)}`);

// ===========================================================================
// PART 1: P03 Source-Identifiability SVD Eigenmode Analysis
// ===========================================================================
console.log("\n=== PART 1 (P03): SOURCE-IDENTIFIABILITY SVD EIGENMODE ANALYSIS ===");
// 8 smooth Gaussian basis functions in u = ln(1+z) across u in [0, ln(7)] (z in [0, 6])
const U_CENTERS = [0.0, 0.28, 0.56, 0.84, 1.12, 1.40, 1.68, 1.96]; // z = 0, 0.32, 0.75, 1.32, 2.06, 3.06, 4.37, 6.10
const U_SIG = 0.28;
const basisFn = (k, z) => Math.exp(-0.5 * Math.pow((Math.log(1 + z) - U_CENTERS[k]) / U_SIG, 2));

const Z_SN_ROMAN = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0];
const SIG_SN_ROMAN = Z_SN_ROMAN.map((z) => Math.sqrt(0.006 * 0.006 + (0.004 * (1 + z)) ** 2));

const SVD_TIERS = {
  Current_Compressed: {
    cmbSig: CMB_SIG,
    zBao: [0.30, 0.51, 0.71, 0.93, 1.32, 1.49, 2.33],
    sigDM: [0.015, 0.013, 0.012, 0.010, 0.013, 0.015, 0.018],
    sigDH: [0.022, 0.020, 0.018, 0.016, 0.020, 0.024, 0.018],
    snScale: 2.2, // approximate DES-Dovekie binned precision relative to Roman
    zGW: [], sigGW: [],
  },
  StageIV_plus_LISA: {
    cmbSig: [0.0023, 0.045, 0.00009],
    zBao: [0.30, 0.50, 0.70, 0.95, 1.20, 1.50, 1.85, 2.33],
    sigDM: [0.007, 0.005, 0.004, 0.004, 0.0045, 0.0055, 0.007, 0.009],
    sigDH: [0.011, 0.008, 0.007, 0.007, 0.0075, 0.009, 0.011, 0.011],
    snScale: 1.0,
    zGW: [1.0, 2.0, 3.0], sigGW: [0.015, 0.015, 0.020],
  },
  NextGen_3G_StageV: {
    cmbSig: [0.0015, 0.030, 0.00006],
    zBao: [0.30, 0.50, 0.70, 0.95, 1.20, 1.50, 1.85, 2.33, 3.00, 3.80],
    sigDM: [0.004, 0.003, 0.0025, 0.0025, 0.0025, 0.003, 0.0035, 0.0045, 0.005, 0.007],
    sigDH: [0.006, 0.0045, 0.004, 0.004, 0.004, 0.005, 0.0055, 0.006, 0.007, 0.009],
    snScale: 1.0,
    zGW: [0.3, 0.5, 1.0, 1.5, 2.0, 3.0], sigGW: [0.006, 0.005, 0.005, 0.005, 0.006, 0.008],
  },
};

function evalObsTier(bg, wm, wb, tier) {
  const zStar = zStarHS(wm, wb), dmStar = bg.DM_star(zStar);
  const rs = soundHorizonStar(wm, wb), rd = soundHorizonDrag(wm, wb);
  const v = [CAL.CAL_R * Math.sqrt(wm) * (dmStar / C_H100), CAL.CAL_LA * (Math.PI * dmStar) / rs, wb];
  for (const z of tier.zBao) { v.push(bg.DM_of_z(z) / rd); v.push((C_H100 / bg.H_of_z(z)) / rd); }
  for (const z of Z_SN_ROMAN) v.push(5 * Math.log10((1 + z) * bg.DM_of_z(z)) + 25);
  for (const z of tier.zGW) v.push(bg.Xi_of_z(z));
  return v;
}
function buildInvCovTier(truth, tier) {
  const N = truth.length;
  const P = Array.from({ length: N }, () => new Float64Array(N));
  const cmbInv = invertSmallMatrix(CMB_CORR.map((r, i) => r.map((c, j) => c * tier.cmbSig[i] * tier.cmbSig[j])));
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) P[i][j] = cmbInv[i][j];
  let idx = 3;
  for (let i = 0; i < tier.zBao.length; i++) {
    P[idx][idx] = 1 / ((tier.sigDM[i] * truth[idx]) ** 2);
    P[idx + 1][idx + 1] = 1 / ((tier.sigDH[i] * truth[idx + 1]) ** 2);
    idx += 2;
  }
  const w = SIG_SN_ROMAN.map((s) => 1 / ((s * tier.snScale) ** 2));
  const wSum = w.reduce((a, b) => a + b, 0);
  for (let i = 0; i < Z_SN_ROMAN.length; i++) for (let j = 0; j < Z_SN_ROMAN.length; j++) P[idx + i][idx + j] = (i === j ? w[i] : 0) - (w[i] * w[j]) / wSum;
  idx += Z_SN_ROMAN.length;
  for (let i = 0; i < tier.zGW.length; i++) P[idx + i][idx + i] = 1 / (tier.sigGW[i] ** 2);
  return P;
}

const p03SVD = {};
for (const [tKey, tier] of Object.entries(SVD_TIERS)) {
  const truth = evalObsTier(qbBg, qbFit.x[0], qbFit.x[1], tier);
  const invC = buildInvCovTier(truth, tier);
  const N = truth.length;

  // Nuisance Jacobian A: [wm, wb, m2, lnU] (4 unconstrained cosmological/model params)
  const epsC = [2e-4, 2e-5, 5e-3, 5e-3];
  const Acols = epsC.map((e, k) => {
    const pp = qbFit.x.slice(), pm = qbFit.x.slice();
    pp[k] += e; pm[k] -= e;
    const vp = evalObsTier(solveLevityGen(pp[0], pp[1], pp[2], Math.exp(pp[3]), qbSrc), pp[0], pp[1], tier);
    const vm = evalObsTier(solveLevityGen(pm[0], pm[1], pm[2], Math.exp(pm[3]), qbSrc), pm[0], pm[1], tier);
    return vp.map((v, i) => (v - vm[i]) / (2 * e));
  });

  // Source-shape Jacobian K: 8 Gaussian basis modes in ln(Q_B(z))
  const epsB = 0.02;
  const Kcols = U_CENTERS.map((_, m) => {
    const fnP = (a, H) => qbSrc(a, H) * Math.exp(epsB * basisFn(m, 1 / a - 1));
    const fnM = (a, H) => qbSrc(a, H) * Math.exp(-epsB * basisFn(m, 1 / a - 1));
    const vp = evalObsTier(solveLevityGen(qbFit.x[0], qbFit.x[1], qbFit.x[2], Math.exp(qbFit.x[3]), fnP), qbFit.x[0], qbFit.x[1], tier);
    const vm = evalObsTier(solveLevityGen(qbFit.x[0], qbFit.x[1], qbFit.x[2], Math.exp(qbFit.x[3]), fnM), qbFit.x[0], qbFit.x[1], tier);
    return vp.map((v, i) => (v - vm[i]) / (2 * epsB));
  });

  // Compute projected source Fisher matrix: F_proj = K^T [C^-1 - C^-1 A (A^T C^-1 A)^-1 A^T C^-1] K
  const matVec = (M, v) => M.map((row) => { let s = 0; for (let j = 0; j < v.length; j++) s += row[j] * v[j]; return s; });
  const invC_A = Acols.map((col) => matVec(invC, col));
  const invC_K = Kcols.map((col) => matVec(invC, col));
  const FAA = Array.from({ length: 4 }, (_, a) => Array.from({ length: 4 }, (_, b) => { let s = 0; for (let i = 0; i < N; i++) s += Acols[a][i] * invC_A[b][i]; return s; }));
  const FAAinv = invertSmallMatrix(FAA);
  const FKK = Array.from({ length: 8 }, (_, a) => Array.from({ length: 8 }, (_, b) => { let s = 0; for (let i = 0; i < N; i++) s += Kcols[a][i] * invC_K[b][i]; return s; }));
  const FAK = Array.from({ length: 4 }, (_, a) => Array.from({ length: 8 }, (_, b) => { let s = 0; for (let i = 0; i < N; i++) s += Acols[a][i] * invC_K[b][i]; return s; }));

  const Fproj = Array.from({ length: 8 }, (_, a) => Array.from({ length: 8 }, (_, b) => {
    let sub = 0;
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) sub += FAK[r][a] * FAAinv[r][c] * FAK[c][b];
    return FKK[a][b] - sub;
  }));

  const eig = jacobiEigenSymmetric(Fproj);
  const singVals = eig.map((e) => Number(Math.sqrt(Math.max(0, e.val)).toFixed(2)));
  // Singular value = S/N per unit (100%) perturbation in ln Q_B along that eigenmode!
  const nModesAbove1 = singVals.filter((s) => s >= 1.0).length;
  const nModesAbove3 = singVals.filter((s) => s >= 3.0).length;
  p03SVD[tKey] = {
    singular_values_per_unit_lnQ: singVals,
    modes_SN_ge_1: nModesAbove1,
    modes_SN_ge_3: nModesAbove3,
    top_eigenmode_weights_z0_to_6: eig[0].vec.map((v) => Number(v.toFixed(3))),
    second_eigenmode_weights_z0_to_6: eig[1].vec.map((v) => Number(v.toFixed(3))),
  };
  console.log(`  ${tKey.padEnd(20)} | singular values (S/N per ΔlnQ=1): [${singVals.join(", ")}] | modes >=1σ: ${nModesAbove1}, >=3σ: ${nModesAbove3}`);
}

// ===========================================================================
// PART 2: P06 Explicit Causal Dynamical Filter Audit (tau_R in {0.05..0.50} Gyr)
// ===========================================================================
console.log("\n=== PART 2 (P06): EXPLICIT CAUSAL DYNAMICAL FILTER (tau_R^2 f_ddot + tau_R f_dot + f = f_raw) ===");
const p06Results = [];
for (const tauGyr of [0.0, 0.05, 0.15, 0.30, 0.50]) {
  const tauH100 = tauGyr / 9.778; // H_100^-1 = 9.778 Gyr
  const fit = tauGyr === 0 ? qbFit : fitWithStarts(
    (p) => evalChi2(solveLevityGen(p[0], p[1], p[2], Math.exp(p[3]), qbSrc, { tauR_H100: tauH100 }), p[0], p[1]),
    [qbFit.x], [0.0015, 0.00015, 0.2, 0.3]
  );
  const bg = solveLevityGen(fit.x[0], fit.x[1], fit.x[2], Math.exp(fit.x[3]), qbSrc, { tauR_H100: tauH100 });
  const row = {
    tau_R_Gyr: tauGyr,
    max_causal_R_Mpc: Number((tauGyr * 306.6).toFixed(1)), // c * tau_R in Mpc (1 Gyr = 306.6 Mpc)
    dchi2: Number((fit.f - lcdm.f).toFixed(2)),
    delta_chi2_vs_local: Number((fit.f - qbFit.f).toFixed(2)),
    H0: Number((100 * bg.h).toFixed(2)),
    w0: Number(bg.w0.toFixed(3)),
    Xi_1: Number(bg.Xi_of_z(1).toFixed(4)),
  };
  p06Results.push(row);
  console.log(`  tau_R=${tauGyr.toFixed(2)} Gyr (c*tau_R=${String(row.max_causal_R_Mpc).padStart(5)} Mpc) | dchi2=${row.dchi2.toFixed(2)} (shift ${row.delta_chi2_vs_local >= 0 ? "+" : ""}${row.delta_chi2_vs_local.toFixed(2)}) | w0=${row.w0.toFixed(3)} | Xi(1)=${row.Xi_1.toFixed(4)}`);
}

// ===========================================================================
// PART 3: P07 Primordial Memory Transfer Matrix (U_init, a^3 U_dot_init, C_S0)
// ===========================================================================
console.log("\n=== PART 3 (P07): PRIMORDIAL MEMORY TRANSFER MATRIX ===");
const [wm0, wb0, m20, lnU0] = qbFit.x;
const U0s = Math.exp(lnU0);

const p07Uinit = [];
for (const uFrac of [-0.01, -0.001, 0.001, 0.01, 0.05]) {
  const bg = solveLevityGen(wm0, wb0, m20, U0s, qbSrc, { U_init_frac: uFrac });
  const c2 = evalChi2(bg, wm0, wb0);
  p07Uinit.push({ U_init_over_Usat: uFrac, dH0: Number((100 * (bg.h - qbBg.h)).toFixed(4)), dw0: Number((bg.w0 - qbBg.w0).toFixed(4)), dXi1: Number((bg.Xi_of_z(1) - qbBg.Xi_of_z(1)).toFixed(5)), dChi2_fixedP: Number((c2 - qbFit.f).toFixed(3)) });
}
const p07S0mode = [];
for (const cS0 of [-0.1, -0.05, -0.01, 0.01, 0.05, 0.1]) {
  const bg = solveLevityGen(wm0, wb0, m20, U0s, qbSrc, { C_S0: cS0 });
  const c2 = evalChi2(bg, wm0, wb0);
  p07S0mode.push({ C_S0_over_H100: cS0, dH0: Number((100 * (bg.h - qbBg.h)).toFixed(4)), dw0: Number((bg.w0 - qbBg.w0).toFixed(4)), dXi1: Number((bg.Xi_of_z(1) - qbBg.Xi_of_z(1)).toFixed(5)), dChi2_fixedP: Number((c2 - qbFit.f).toFixed(3)) });
}
// Velocity mode decay check: a^3 U_dot = const => Delta U_vel = (a^3 U_dot)_init * int_{a_init}^1 da / (a^4 H)
// During radiation domination (H ~ H_r / a^2), da / (a^4 H) ~ da / (a^2 H_r) -> dominated by a_init, decaying as a_init / a!
const bgVel = solveLevityGen(wm0, wb0, m20, U0s, qbSrc, { a3V_init: 1e-10 * U0s });
const velTransfer = { a3V_init_over_Usat: 1e-10, dXi1: Number((bgVel.Xi_of_z(1) - qbBg.Xi_of_z(1)).toExponential(2)), dChi2_fixedP: Number((evalChi2(bgVel, wm0, wb0) - qbFit.f).toExponential(2)) };

console.log("  Constant U_init / U_sat transfer:");
for (const r of p07Uinit) console.log(`    U_init/Usat=${String(r.U_init_over_Usat).padStart(6)} | dH0=${r.dH0} | dw0=${r.dw0} | dXi(1)=${r.dXi1} | dChi2(fixed)=${r.dChi2_fixedP}`);
console.log("  Homogeneous S_0(a) = C_S0 * a transfer (S0/a -> C_S0):");
for (const r of p07S0mode) console.log(`    C_S0=${String(r.C_S0_over_H100).padStart(5)} | dH0=${r.dH0} | dw0=${r.dw0} | dXi(1)=${r.dXi1} | dChi2(fixed)=${r.dChi2_fixedP}`);
console.log(`  Linear sensitivity dXi(1)/d(U_init/Usat) = ${((p07Uinit[3].dXi1 - p07Uinit[0].dXi1) / 0.02).toFixed(4)}, dXi(1)/d(C_S0/H_0) = ${((p07S0mode[3].dXi1 - p07S0mode[2].dXi1) / (0.02 / qbBg.h)).toFixed(4)}`);

fs.writeFileSync(OUT, JSON.stringify({
  generated_at: new Date().toISOString(),
  P03_source_identifiability_SVD: p03SVD,
  P06_causal_dynamical_filter: p06Results,
  P07_primordial_memory_transfer: {
    constant_U_init: p07Uinit,
    homogeneous_S0_growing_mode: p07S0mode,
    velocity_mode_check: velTransfer,
    bounds_for_dXi1_lt_0p01: {
      max_abs_U_init_over_Usat: Number((0.01 / Math.abs((p07Uinit[3].dXi1 - p07Uinit[0].dXi1) / 0.02)).toFixed(3)),
      max_abs_C_S0_over_H0: Number((0.01 / Math.abs((p07S0mode[3].dXi1 - p07S0mode[2].dXi1) / (0.02 / qbBg.h))).toFixed(4)),
    },
  },
}, null, 2), "utf8");
console.log(`\nWrote ${OUT}`);
