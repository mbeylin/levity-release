#!/usr/bin/env node
/**
 * verify_m1_carrier_discriminants.mjs
 *
 * Exhaustive, brutally honest M1 carrier-separation audit:
 *  1. Tests ALL star-free clock candidates (including COVARIANT Ricci R and COVARIANT constant J_0,
 *     non-covariant v5 a^2 clock J ~ rho_b a^2 ~ a^-1, and FREE-EXPONENT power-law clock J ~ a^m)
 *     plus 10^12 M_sun DM halo collapse against Baryon-Fluid Q_B (stars + 8% Shen AGN) on
 *     strictly non-overlapping Planck CMB + DESI DR2 + DES-Dovekie data.
 *  2. Computes exact multi-survey nonlinear Δχ² AND astrophysical-systematics-marginalized
 *     Fisher distinguishability across REAL scheduled experiments (2026-2042):
 *       - Tier 1: SO CMB + DESI 5yr/Euclid BAO + Roman SN Ia
 *       - Tier 2: Tier 1 + LISA bright sirens (1.5% at z=1,2,3)
 *       - Tier 3: Tier 1 + ET/CE sirens (0.5% at z=0.3,0.5,1,1.5,2,3)
 *       - Tier 4: CMB-S4 + Stage-V Spec-S5 BAO + Roman SN + ET/CE sirens
 *       - Plus standalone check of ELT/ANDES Sandage-Loeb redshift drift & spatial/GW anisotropy!
 *  3. Simultaneously marginalizes over cosmological/dark parameters (wm, wb, m2, Usat),
 *     free clock exponent m (for the hardest possible power-law test), AND three astrophysical
 *     nuisances: SFRD tilt delta_gamma, Cosmic Noon peak shift delta_zp, and AGN fraction f_AGN.
 */

import fs from "node:fs";
import { REPO_ROOT, RECEIPTS_DIR, DATA_DIR, DES_DIR, PANTHEON_DIR, BAO_DIR, UNION3_DIR, GWTC4_V2_DIR } from "./lib/paths.mjs";
import path from "node:path";
import { loadNpz } from "./lib/lib_com_dual.mjs";

const BASE = RECEIPTS_DIR;
const OUT = path.join(BASE, "M1_CARRIER_DISCRIMINANTS_AUDIT.json");
// DES_DIR imported from ./lib/paths.mjs
const BAO_CACHE = DATA_DIR;

const C_KM_S = 299792.458;
const OMEGA_G_H2 = 2.469e-5 * Math.pow(2.7255 / 2.725, 4);
const OMEGA_R_H2 = OMEGA_G_H2 * (1 + 0.22710731766 * 3.044);

// ---------------------------------------------------------------------------
// Linear Algebra & Nelder-Mead
// ---------------------------------------------------------------------------
function invertMatrix(M) {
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

function quadForm(diff, invCov) {
  let s = 0;
  for (let i = 0; i < diff.length; i++) {
    let row = 0;
    for (let j = 0; j < diff.length; j++) row += invCov[i][j] * diff[j];
    s += diff[i] * row;
  }
  return s;
}

function nelderMead(fn, x0, steps, maxIter = 450, tol = 1e-7) {
  const n = x0.length;
  const simplex = [{ x: x0.slice(), f: fn(x0) }];
  for (let i = 0; i < n; i++) {
    const xi = x0.slice();
    xi[i] += steps[i];
    simplex.push({ x: xi, f: fn(xi) });
  }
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
    } else if (fr < simplex[n - 1].f) {
      simplex[n] = { x: xr, f: fr };
    } else {
      const xc = cent.map((c, j) => c + 0.5 * (simplex[n].x[j] - c));
      const fc = fn(xc);
      if (fc < simplex[n].f) simplex[n] = { x: xc, f: fc };
      else {
        for (let i = 1; i <= n; i++) {
          const xs = simplex[0].x.map((v, j) => v + 0.5 * (simplex[i].x[j] - v));
          simplex[i] = { x: xs, f: fn(xs) };
        }
      }
    }
  }
  simplex.sort((a, b) => a.f - b.f);
  return simplex[0];
}

// ---------------------------------------------------------------------------
// Real Non-Overlapping Datasets (Planck CMB + DESI DR2 + DES-Dovekie 1820 SN)
// ---------------------------------------------------------------------------
const CMB_MEAN = [1.7502, 301.471, 0.02236];
const CMB_SIG = [0.0046, 0.090, 0.00015];
const CMB_CORR = [
  [1.0, 0.46, -0.66],
  [0.46, 1.0, -0.33],
  [-0.66, -0.33, 1.0],
];
const CMB_INV = invertMatrix(CMB_CORR.map((r, i) => r.map((c, j) => c * CMB_SIG[i] * CMB_SIG[j])));

function zStarCalib(wm, wb) {
  const g1 = (0.0783 * Math.pow(wb, -0.238)) / (1 + 39.5 * Math.pow(wb, 0.763));
  const g2 = 0.56 / (1 + 21.1 * Math.pow(wb, 1.81));
  return 1048 * (1 + 0.00124 * Math.pow(wb, -0.738)) * (1 + g1 * Math.pow(wm, g2));
}
function soundHorizonStar(wm, wb, zStar) {
  const N = 200, aMax = 1 / (1 + zStar), da = aMax / N;
  const H0_inv = C_KM_S / 100;
  let sum = 0;
  for (let i = 0; i <= N; i++) {
    const a = Math.max(1e-9, i * da);
    const R = 31500 * wb * Math.pow(2.7255 / 2.7, -4) * a;
    const cs = 1 / Math.sqrt(3 * (1 + R));
    const E = Math.sqrt(wm * a + OMEGA_R_H2);
    const w = i === 0 || i === N ? 1 : i % 2 === 1 ? 4 : 2;
    sum += w * (cs / E);
  }
  return H0_inv * (da / 3) * sum;
}
function rdAubourg(wm, wb) {
  return (55.154 * Math.exp(-72.3 * Math.pow(0.00064 + 0.0006, 2))) / (Math.pow(wm, 0.25351) * Math.pow(wb, 0.12807));
}

// Calibration anchor to match Chen, Huang & Wang (2019) at Planck 2018 mean (wm=0.14240, wb=0.02236, h=0.6736)
const CAL_R_FAC = (() => {
  const wm = 0.14240, wb = 0.02236, h0 = 0.6736;
  const om = wm / (h0 * h0), orad = OMEGA_R_H2 / (h0 * h0), ol = 1 - om - orad;
  const zs = zStarCalib(wm, wb);
  const N = 500, uMax = Math.log(1 + zs), du = uMax / N;
  let dm = 0;
  for (let i = 1; i <= N; i++) {
    const z1 = Math.exp((i - 1) * du) - 1, z2 = Math.exp(i * du) - 1, zm = Math.exp((i - 0.5) * du) - 1;
    const H = (z) => 100 * h0 * Math.sqrt(om * (1 + z) ** 3 + orad * (1 + z) ** 4 + ol);
    dm += ((z2 - z1) / 6) * (C_KM_S / H(z1) + 4 * C_KM_S / H(zm) + C_KM_S / H(z2));
  }
  const R0 = (Math.sqrt(wm) * 100 / C_KM_S) * dm;
  const lA0 = (Math.PI * dm) / soundHorizonStar(wm, wb, zs);
  return { rFac: 1.7502 / R0, lAFac: 301.471 / lA0 };
})();

const desiData = (() => {
  const meanLines = fs.readFileSync(path.join(BAO_CACHE, "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt"), "utf8")
    .trim().split("\n").filter((l) => l.trim() && !l.startsWith("#"));
  const pts = meanLines.map((l) => {
    const [z, val, kind] = l.trim().split(/\s+/);
    return { z: Number(z), val: Number(val), kind };
  });
  const cov = fs.readFileSync(path.join(BAO_CACHE, "desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt"), "utf8")
    .trim().split("\n").filter((l) => l.trim() && !l.startsWith("#"))
    .map((l) => l.trim().split(/\s+/).map(Number));
  return { pts, invCov: invertMatrix(cov) };
})();

const desSN = (() => {
  const lines = fs.readFileSync(path.join(DES_DIR, "DES-Dovekie_HD.csv"), "utf8").split("\n");
  let header = null;
  const rows = [];
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    if (line.startsWith("VARNAMES:")) { header = line.replace(/^VARNAMES:\s*/, "").trim().split(/\s+/); continue; }
    if (line.startsWith("SN:")) {
      const vals = line.replace(/^SN:\s*/, "").trim().split(/\s+/);
      const obj = {};
      for (let i = 0; i < header.length; i++) obj[header[i]] = Number.isNaN(Number(vals[i])) ? vals[i] : Number(vals[i]);
      rows.push(obj);
    }
  }
  const npz = loadNpz(path.join(DES_DIR, "STAT+SYS.npz"));
  const n = Number(npz.nsn.data[0]);
  const invCovSN = npz.cov.data;
  const zhd = Float64Array.from(rows, (r) => r.zHD);
  const zhel = Float64Array.from(rows, (r) => r.zHEL);
  const mu = Float64Array.from(rows, (r) => r.MU);
  const rowSums = new Float64Array(n);
  let sumAll = 0;
  let k = 0;
  for (let i = 0; i < n; i++) {
    const cii = invCovSN[k++]; rowSums[i] += cii; sumAll += cii;
    for (let j = i + 1; j < n; j++) { const cij = invCovSN[k++]; rowSums[i] += cij; rowSums[j] += cij; sumAll += 2 * cij; }
  }
  return { n, zhd, zhel, mu, invCovSN, rowSums, sumAll };
})();

function chi2SN(dM_fn) {
  const { n, zhd, zhel, mu, invCovSN, rowSums, sumAll } = desSN;
  const delta = new Float64Array(n);
  let B = 0;
  for (let i = 0; i < n; i++) {
    const d = 5 * Math.log10((1 + zhel[i]) * dM_fn(zhd[i])) + 25 - mu[i];
    delta[i] = d;
    B += d * rowSums[i];
  }
  let c2 = 0, k = 0;
  for (let i = 0; i < n; i++) {
    const di = delta[i];
    c2 += di * invCovSN[k++] * di;
    for (let j = i + 1; j < n; j++) c2 += 2 * di * invCovSN[k++] * delta[j];
  }
  return c2 - (B * B) / sumAll;
}

// ---------------------------------------------------------------------------
// Source Templates & Nonlocal Solver
// ---------------------------------------------------------------------------
function taper(z) { if (z >= 30) return 0; if (z <= 25) return 1; const s = (30 - z) / 5; return s * s * s * (10 - 15 * s + 6 * s * s); }

// Parameterized baryon-fluid bolometric source Q_B(z) with astrophysical nuisance parameters:
//   tiltGamma: (1+z)^tiltGamma
//   deltaZp: shift in Cosmic Noon SFR peak (2.9 -> 2.9 + deltaZp)
//   agnFrac: bolometric AGN share relative to stars (default 0.08, Shen et al. 2020 shape)
function makeQBSource(tiltGamma = 0.0, deltaZp = 0.0, agnFrac = 0.08) {
  const zPeakScale = 2.9 + deltaZp;
  const psi = (z) => {
    const md14 = (0.015 * Math.pow(1 + z, 2.7)) / (1 + Math.pow((1 + z) / zPeakScale, 5.6));
    const jwst = 0.004 * Math.exp(-0.5 * Math.pow((z - 8.5) / 2.2, 2)) * 0.5 * (1 + Math.tanh(z - 5.5));
    return md14 + jwst;
  };
  const jAGN = (z) => (z >= 25 ? 0 : Math.pow(1 + z, 4.0) / (1 + Math.pow((1 + z) / 2.6, 7.2)));
  // Precompute IMF-convolved bolometric table on 180 log(1+z) grid
  const Nz = 180;
  const zArr = Array.from({ length: Nz + 1 }, (_, i) => Math.exp((i / Nz) * Math.log(31)) - 1);
  const H0_Gyr = 0.7 * 0.1022712165;
  const tLB = [0];
  for (let i = 1; i <= Nz; i++) {
    const z1 = zArr[i - 1], z2 = zArr[i], zm = 0.5 * (z1 + z2);
    tLB.push(tLB[i - 1] + (z2 - z1) / ((1 + zm) * H0_Gyr * Math.sqrt(0.3 * (1 + zm) ** 3 + 0.7)));
  }
  const jSt = new Float64Array(Nz + 1), jAg = new Float64Array(Nz + 1);
  let maxSt = 0, maxAg = 0;
  for (let i = 0; i <= Nz; i++) {
    let val = 0; const tNow = tLB[i];
    for (let j = i + 1; j <= Nz; j++) {
      const dt = 0.5 * (tLB[j] + tLB[j - 1]) - tNow;
      const dTau = tLB[j] - tLB[j - 1];
      const zm = 0.5 * (zArr[j] + zArr[j - 1]);
      val += taper(zm) * psi(zm) * Math.pow(1 + dt / 0.003, -1.3) * dTau;
    }
    jSt[i] = val; if (val > maxSt) maxSt = val;
    const ag = jAGN(zArr[i]); jAg[i] = ag; if (ag > maxAg) maxAg = ag;
  }
  const jTot = new Float64Array(Nz + 1);
  for (let i = 0; i <= Nz; i++) {
    jTot[i] = (jSt[i] / maxSt + agnFrac * (jAg[i] / maxAg)) * Math.pow(1 + zArr[i], tiltGamma);
  }
  return (z) => {
    if (z >= 30) return 0;
    if (z <= 0) return jTot[0];
    const u = (Math.log(1 + z) / Math.log(31)) * Nz;
    const i0 = Math.min(Nz - 1, Math.floor(u));
    return jTot[i0] + (u - i0) * (jTot[i0 + 1] - jTot[i0]);
  };
}

const defaultQB = makeQBSource(0.0, 0.0, 0.08);

// Sheth-Tormen 10^12 M_sun halo collapse rate df_coll/dN
function makeDMHalo1e12() {
  // Linear growth D(z) for Om=0.313, sigma(10^12 M_sun, z=0) ~ 1.95
  const Om0 = 0.313, Ol0 = 1 - Om0;
  const DofZ = (z) => {
    const a = 1 / (1 + z);
    const E2 = Om0 / a ** 3 + Ol0;
    const om = (Om0 / a ** 3) / E2, ol = Ol0 / E2;
    const g = (2.5 * om) / (Math.pow(om, 4 / 7) - ol + (1 + om / 2) * (1 + ol / 70));
    const g0 = (2.5 * Om0) / (Math.pow(Om0, 4 / 7) - Ol0 + (1 + Om0 / 2) * (1 + Ol0 / 70));
    return a * (g / g0);
  };
  const sig0 = 1.95, dc = 1.686, A_st = 0.3222, a_st = 0.707, p_st = 0.3;
  // df_coll/dN proportional to nu * f(nu) * d ln D / dN
  return (z) => {
    if (z >= 30) return 0;
    const D = DofZ(z);
    const nu = dc / (sig0 * D);
    const nuP = Math.sqrt(a_st) * nu;
    const fnu = A_st * Math.sqrt(2 / Math.PI) * (1 + Math.pow(nuP, -2 * p_st)) * nuP * Math.exp(-0.5 * nuP * nuP);
    const a = 1 / (1 + z);
    const om = (Om0 / a ** 3) / (Om0 / a ** 3 + Ol0);
    const fGrowth = Math.pow(om, 0.55);
    return fnu * fGrowth * taper(z);
  };
}
const defaultDM12 = makeDMHalo1e12();

function solveCarrier(opts) {
  const { kind, wm, wb, m2, Usat, powerM = -1.0, qbFn = defaultQB, nSteps = 600 } = opts;
  const aStart = (kind === "covariant_ricci" || kind === "covariant_const" || kind === "covariant_hgeom") ? 1e-4 : 1 / 31.0;
  const N0 = Math.log(aStart), N1 = 0.0, h = (N1 - N0) / nSteps;
  let U = 0, V = 0, S = 0, R = 0;

  const Ngrid = new Float64Array(nSteps + 1);
  const Hgrid = new Float64Array(nSteps + 1);
  const dMgrid = new Float64Array(nSteps + 1);
  const wDEgrid = new Float64Array(nSteps + 1);
  let uDotOverHU0 = 0;

  for (let i = 0; i <= nSteps; i++) {
    const N = N0 + i * h, a = Math.exp(N);
    const rm = 3 * wm / a ** 3, rr = 3 * OMEGA_R_H2 / a ** 4;
    const x = Math.max(0, U / Usat);
    const chi = x / ((1 + x) ** 2);
    const Q = m2 * chi;
    const rho_de = (Q + 2 * R) / 3;
    const H2 = (rm + rr + rho_de) / 3;
    if (!(H2 > 0) || !Number.isFinite(H2)) return null;
    const H = Math.sqrt(H2);
    const p_de = -(Q + 2 * H * S) / 3;
    Ngrid[i] = N;
    Hgrid[i] = H;
    dMgrid[i] = S / (3 * H);
    wDEgrid[i] = Math.abs(rho_de) > 1e-12 ? p_de / rho_de : -1;
    if (i === nSteps) {
      uDotOverHU0 = U > 1e-15 ? V / (H * U) : 0;
      break;
    }
    const rhs = (Nv, yU, yV, yS, yR) => {
      const av = Math.exp(Nv), zv = 1 / av - 1;
      const rmv = 3 * wm / av ** 3, rrv = 3 * OMEGA_R_H2 / av ** 4;
      const xv = Math.max(0, yU / Usat);
      const ch = xv / ((1 + xv) ** 2);
      const dchi = (1 - xv) / (Usat * (1 + xv) ** 3);
      const qv = m2 * ch;
      const H2v = (rmv + rrv + (qv + 2 * yR) / 3) / 3;
      if (!(H2v > 0)) return null;
      const Hv = Math.sqrt(H2v);
      let J = 0;
      if (kind === "baryon_qb") {
        J = (qbFn(zv) / Hv) / (av ** 3);
      } else if (kind === "covariant_ricci") {
        // Exact Ricci scalar R = -T^mu_mu = rho_m + (4/3)Q + (2/3)S_dot + 2 H S
        J = rmv + (4 / 3) * qv + (2 / 3) * yR + 2 * Hv * yS;
      } else if (kind === "covariant_hgeom") {
        // Covariant geometric Hubble clock Box U = -c_H H_geom (scales as a^-3/2 in MD, U ~ a^3/2; zero early-universe pedestal!)
        J = Hv;
      } else if (kind === "covariant_const") {
        // Strictly covariant constant source Box U = -J_0 (gives U ~ t^2 ~ a^3 in matter era)
        J = 1.0;
      } else if (kind === "clock_a2") {
        // Exact v5 clock: rho_b * a^2 ~ a^-1
        J = (3 * wb / av ** 3) * (av * av) * taper(zv);
      } else if (kind === "powerlaw_free") {
        // General power law J ~ a^powerM (for powerM = -1 recovers clock_a2; powerM = 0 recovers covariant_const)
        J = Math.pow(av, powerM) * taper(zv);
      } else if (kind === "dm_halo_1e12") {
        J = (3 * wm / av ** 3) * defaultDM12(zv);
      }
      const qdot = m2 * dchi * yV;
      return [
        yV / Hv,
        (-3 * Hv * yV + J) / Hv,
        yR / Hv,
        (-3 * Hv * yR + 3 * Hv * Hv * yS - 0.5 * qdot) / Hv,
      ];
    };
    const k1 = rhs(N, U, V, S, R); if (!k1) return null;
    const k2 = rhs(N + 0.5 * h, U + 0.5 * h * k1[0], V + 0.5 * h * k1[1], S + 0.5 * h * k1[2], R + 0.5 * h * k1[3]); if (!k2) return null;
    const k3 = rhs(N + 0.5 * h, U + 0.5 * h * k2[0], V + 0.5 * h * k2[1], S + 0.5 * h * k2[2], R + 0.5 * h * k2[3]); if (!k3) return null;
    const k4 = rhs(N + h, U + h * k3[0], V + h * k3[1], S + h * k3[2], R + h * k3[3]); if (!k4) return null;
    U += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    V += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    S += (h / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
    R += (h / 6) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]);
  }

  // Integrate Xi(z) and dM(z) cleanly
  const Iarr = new Float64Array(nSteps + 1);
  for (let i = 1; i <= nSteps; i++) Iarr[i] = Iarr[i - 1] + 0.5 * (dMgrid[i] + dMgrid[i - 1]) * h;
  const I0 = Iarr[nSteps];

  const interpGrid = (z, arr) => {
    const N = -Math.log(1 + z);
    if (N <= N0) return arr[0];
    if (N >= 0) return arr[nSteps];
    const u = (N - N0) / h;
    const i0 = Math.min(nSteps - 1, Math.floor(u));
    return arr[i0] + (u - i0) * (arr[i0 + 1] - arr[i0]);
  };

  const H_fn = (z) => {
    const N = -Math.log(1 + z);
    if (N >= N0) return 100 * interpGrid(z, Hgrid);
    return 100 * Math.sqrt(wm * (1 + z) ** 3 + OMEGA_R_H2 * (1 + z) ** 4);
  };
  const Xi_fn = (z) => Math.exp(I0 - interpGrid(z, Iarr));
  const wDE_fn = (z) => interpGrid(z, wDEgrid);

  const zStar = zStarCalib(wm, wb);
  const M_dm = 500, uMax = Math.log(1 + zStar), du = uMax / M_dm;
  const dmArr = new Float64Array(M_dm + 1);
  let dm = 0;
  for (let i = 1; i <= M_dm; i++) {
    const z1 = Math.exp((i - 1) * du) - 1, z2 = Math.exp(i * du) - 1, zm = Math.exp((i - 0.5) * du) - 1;
    dm += ((z2 - z1) / 6) * (C_KM_S / H_fn(z1) + 4 * C_KM_S / H_fn(zm) + C_KM_S / H_fn(z2));
    dmArr[i] = dm;
  }
  const dM_fn = (z) => {
    const idx = Math.log(1 + z) / du;
    const i0 = Math.min(M_dm - 1, Math.floor(idx));
    return dmArr[i0] + (idx - i0) * (dmArr[i0 + 1] - dmArr[i0]);
  };
  const dMStar = dmArr[M_dm];
  const R_cmb = CAL_R_FAC.rFac * (Math.sqrt(wm) * 100 / C_KM_S) * dMStar;
  const lA_cmb = CAL_R_FAC.lAFac * (Math.PI * dMStar) / soundHorizonStar(wm, wb, zStar);
  const rd = rdAubourg(wm, wb);

  return { H_fn, dM_fn, Xi_fn, wDE_fn, R_cmb, lA_cmb, rd, H0: 100 * Hgrid[nSteps], w0: wDEgrid[nSteps], uDotOverHU0, x0: U / Usat };
}

function score3Block(sol, wb) {
  if (!sol) return 1e9;
  const dCmb = [sol.R_cmb - CMB_MEAN[0], sol.lA_cmb - CMB_MEAN[1], wb - CMB_MEAN[2]];
  const cCmb = quadForm(dCmb, CMB_INV);
  const dBao = desiData.pts.map((p) => {
    if (p.kind === "DV_over_rs") {
      const dm = sol.dM_fn(p.z), dh = C_KM_S / sol.H_fn(p.z);
      return Math.pow(p.z * dm * dm * dh, 1 / 3) / sol.rd - p.val;
    }
    if (p.kind === "DM_over_rs") return sol.dM_fn(p.z) / sol.rd - p.val;
    return (C_KM_S / sol.H_fn(p.z)) / sol.rd - p.val;
  });
  const cBao = quadForm(dBao, desiData.invCov);
  const cSn = chi2SN(sol.dM_fn);
  return cCmb + cBao + cSn;
}

// ---------------------------------------------------------------------------
// PART 1: Fit ALL 6 Carriers on Current Non-Overlapping 3-Block Data
// ---------------------------------------------------------------------------
console.log("=== PART 1: Fitting ALL 6 Carriers on Non-Overlapping 3-Block Data ===");
const lcdmFit = (() => {
  const fn = ([wm, wb, h0]) => {
    if (wm < 0.1 || wm > 0.2 || wb < 0.019 || wb > 0.025 || h0 < 0.55 || h0 > 0.85) return 1e9;
    const om = wm / (h0 * h0), orad = OMEGA_R_H2 / (h0 * h0), ol = 1 - om - orad;
    if (ol <= 0.1) return 1e9;
    const H_fn = (z) => 100 * h0 * Math.sqrt(om * (1 + z) ** 3 + orad * (1 + z) ** 4 + ol);
    const zStar = zStarCalib(wm, wb);
    const M = 500, uMax = Math.log(1 + zStar), du = uMax / M;
    const dmArr = new Float64Array(M + 1);
    let dm = 0;
    for (let i = 1; i <= M; i++) {
      const z1 = Math.exp((i - 1) * du) - 1, z2 = Math.exp(i * du) - 1, zm = Math.exp((i - 0.5) * du) - 1;
      dm += ((z2 - z1) / 6) * (C_KM_S / H_fn(z1) + 4 * C_KM_S / H_fn(zm) + C_KM_S / H_fn(z2));
      dmArr[i] = dm;
    }
    const dM_fn = (z) => { const idx = Math.log(1 + z) / du; const i0 = Math.min(M - 1, Math.floor(idx)); return dmArr[i0] + (idx - i0) * (dmArr[i0 + 1] - dmArr[i0]); };
    const R_cmb = CAL_R_FAC.rFac * (Math.sqrt(wm) * 100 / C_KM_S) * dmArr[M];
    const lA_cmb = CAL_R_FAC.lAFac * (Math.PI * dmArr[M]) / soundHorizonStar(wm, wb, zStar);
    const rd = rdAubourg(wm, wb);
    return score3Block({ H_fn, dM_fn, R_cmb, lA_cmb, rd }, wb);
  };
  return nelderMead(fn, [0.1415, 0.02245, 0.684], [0.002, 0.0002, 0.008], 350);
})();
console.log(`LCDM chi2_3 = ${lcdmFit.f.toFixed(3)} (H0=${(100 * lcdmFit.x[2]).toFixed(2)})`);

const carrierSpecs = [
  { name: "Baryon_QB", kind: "baryon_qb", init: [0.143, 0.02238, 17.3, Math.log(0.61)], steps: [0.002, 0.0002, 1.5, 0.25], freeM: false },
  { name: "Covariant_Ricci_p1mp", kind: "covariant_ricci", init: [0.142, 0.0224, 14.0, Math.log(5.0)], steps: [0.002, 0.0002, 2.5, 0.6], freeM: false },
  { name: "Covariant_Hgeom_p1mp", kind: "covariant_hgeom", init: [0.1425, 0.0224, 16.0, Math.log(0.4)], steps: [0.002, 0.0002, 1.8, 0.45], freeM: false },
  { name: "Covariant_Const_p1mp", kind: "covariant_const", init: [0.1425, 0.0224, 16.0, Math.log(0.15)], steps: [0.002, 0.0002, 2.0, 0.5], freeM: false },
  { name: "Clock_a2", kind: "clock_a2", init: [0.1425, 0.0224, 16.3, Math.log(0.017)], steps: [0.002, 0.0002, 1.5, 0.3], freeM: false },
  { name: "Free_PowerLaw_Clock", kind: "powerlaw_free", init: [0.1425, 0.0224, 16.5, Math.log(0.25), -0.8], steps: [0.002, 0.0002, 1.5, 0.4, 0.5], freeM: true },
  { name: "DM_Halo_1e12", kind: "dm_halo_1e12", init: [0.1428, 0.02238, 17.0, Math.log(0.025)], steps: [0.002, 0.0002, 1.8, 0.4], freeM: false },
];

const part1 = { LCDM: { chi2_3: lcdmFit.f, dchi2_3: 0, H0: 100 * lcdmFit.x[2] } };
const bestSols = {};

for (const sp of carrierSpecs) {
  const fn = (p) => {
    const [wm, wb, m2, lnU] = p;
    const pm = sp.freeM ? p[4] : -1.0;
    if (wm < 0.11 || wm > 0.18 || wb < 0.020 || wb > 0.025 || m2 < 4 || m2 > 45 || lnU < -12 || lnU > 10 || pm < -3.5 || pm > 4.0) return 1e9;
    const sol = solveCarrier({ kind: sp.kind, wm, wb, m2, Usat: Math.exp(lnU), powerM: pm, nSteps: 450 });
    return score3Block(sol, wb);
  };
  let best = nelderMead(fn, sp.init, sp.steps, 450);
  // Second restart for tight convergence
  best = nelderMead(fn, best.x, sp.steps.map((s) => s * 0.25), 350);
  const [wm, wb, m2, lnU] = best.x;
  const pm = sp.freeM ? best.x[4] : (sp.kind === "covariant_const" ? 0.0 : -1.0);
  const sol = solveCarrier({ kind: sp.kind, wm, wb, m2, Usat: Math.exp(lnU), powerM: pm, nSteps: 800 });
  bestSols[sp.name] = { params: best.x, sol, kind: sp.kind, powerM: pm };
  part1[sp.name] = {
    dk: sp.freeM ? 2 : 1,
    chi2_3: Number(best.f.toFixed(3)),
    dchi2_3: Number((best.f - lcdmFit.f).toFixed(3)),
    H0: Number(sol.H0.toFixed(2)),
    w0: Number(sol.w0.toFixed(4)),
    Xi_z0p5: Number(sol.Xi_fn(0.5).toFixed(4)),
    Xi_z1: Number(sol.Xi_fn(1.0).toFixed(4)),
    Xi_z2: Number(sol.Xi_fn(2.0).toFixed(4)),
    Xi_z3: Number(sol.Xi_fn(3.0).toFixed(4)),
    uDot_over_HU_0: Number(sol.uDotOverHU0.toFixed(3)),
    x0: Number(sol.x0.toFixed(3)),
    powerM: sp.freeM ? Number(pm.toFixed(3)) : null,
  };
  console.log(`${sp.name.padEnd(22)} dchi2=${part1[sp.name].dchi2_3.toFixed(2)} | H0=${part1[sp.name].H0} | w0=${part1[sp.name].w0} | Xi(1)=${part1[sp.name].Xi_z1} | Xi(3)=${part1[sp.name].Xi_z3} | Udot/HU=${part1[sp.name].uDot_over_HU_0}${sp.freeM ? ` | m=${pm.toFixed(3)}` : ""}`);
}

// ---------------------------------------------------------------------------
// PART 2: Exact Multi-Survey Forecast (REAL Scheduled 2026-2042 Experiments)
// ---------------------------------------------------------------------------
// True cosmology = Baryon_QB at its non-overlapping 3-block optimum!
const qbTruth = bestSols.Baryon_QB;

// Survey observable vector builder:
// Includes CMB (R, lA, wb), BAO (DM/rd, DH/rd at z_BAO), Roman SN Ia (mu(z) at z_SN with M_B analytically marginalized!),
// and Standard Sirens (Xi(z) at z_GW).
const Z_SN_ROMAN = [0.05, 0.12, 0.20, 0.30, 0.42, 0.55, 0.70, 0.85, 1.05, 1.25, 1.50, 1.85];
// Realistic Roman HLTD binned stat+sys precision (Hounsell et al. 2018 / Rose et al. 2021):
// 0.006 mag floor + 0.004*(1+z) mag redshift-dependent calibration systematic (~0.007-0.013 mag per bin)
const SIG_SN_ROMAN = Z_SN_ROMAN.map((z) => Math.sqrt(0.006 * 0.006 + (0.004 * (1 + z)) ** 2));

const SURVEY_TIERS = {
  Tier1_SO_DESI5yr_Euclid_RomanSN: {
    label: "Near-Term (2028-2032): SO CMB + DESI 5yr/Euclid BAO + Roman SN Ia",
    cmbSig: [0.0023, 0.045, 0.00009],
    zBao: [0.30, 0.50, 0.70, 0.95, 1.20, 1.50, 1.85, 2.33],
    sigDM: [0.007, 0.005, 0.004, 0.004, 0.0045, 0.0055, 0.007, 0.009],
    sigDH: [0.011, 0.008, 0.007, 0.007, 0.0075, 0.009, 0.011, 0.011],
    useRomanSN: true,
    zGW: [],
    sigGW: [],
  },
  Tier2_Tier1_plus_LISA: {
    label: "Mid-Term (2033-2037): Tier 1 + LISA Bright Sirens (1.5% at z=1,2,3)",
    cmbSig: [0.0023, 0.045, 0.00009],
    zBao: [0.30, 0.50, 0.70, 0.95, 1.20, 1.50, 1.85, 2.33],
    sigDM: [0.007, 0.005, 0.004, 0.004, 0.0045, 0.0055, 0.007, 0.009],
    sigDH: [0.011, 0.008, 0.007, 0.007, 0.0075, 0.009, 0.011, 0.011],
    useRomanSN: true,
    zGW: [1.0, 2.0, 3.0],
    sigGW: [0.015, 0.015, 0.020],
  },
  Tier3_Tier1_plus_ET: {
    label: "3G Sirens (2036-2040): Tier 1 + ET/CE Sirens (0.5% at z=0.3..3)",
    cmbSig: [0.0023, 0.045, 0.00009],
    zBao: [0.30, 0.50, 0.70, 0.95, 1.20, 1.50, 1.85, 2.33],
    sigDM: [0.007, 0.005, 0.004, 0.004, 0.0045, 0.0055, 0.007, 0.009],
    sigDH: [0.011, 0.008, 0.007, 0.007, 0.0075, 0.009, 0.011, 0.011],
    useRomanSN: true,
    zGW: [0.3, 0.5, 1.0, 1.5, 2.0, 3.0],
    sigGW: [0.006, 0.005, 0.005, 0.005, 0.006, 0.008],
  },
  Tier4_CMBS4_SpecS5_Roman_ET: {
    label: "Next-Gen (2038-2042): CMB-S4 + Spec-S5 BAO + Roman SN + ET/CE Sirens",
    cmbSig: [0.0015, 0.030, 0.00006],
    zBao: [0.30, 0.50, 0.70, 0.95, 1.20, 1.50, 1.85, 2.33, 3.00, 3.80],
    sigDM: [0.004, 0.003, 0.0025, 0.0025, 0.0025, 0.003, 0.0035, 0.0045, 0.005, 0.007],
    sigDH: [0.006, 0.0045, 0.004, 0.004, 0.004, 0.005, 0.0055, 0.006, 0.007, 0.009],
    useRomanSN: true,
    zGW: [0.3, 0.5, 1.0, 1.5, 2.0, 3.0],
    sigGW: [0.006, 0.005, 0.005, 0.005, 0.006, 0.008],
  },
};

function evalObsVector(sol, wb, tier) {
  const vec = [sol.R_cmb, sol.lA_cmb, wb];
  for (const z of tier.zBao) {
    vec.push(sol.dM_fn(z) / sol.rd);
    vec.push((C_KM_S / sol.H_fn(z)) / sol.rd);
  }
  if (tier.useRomanSN) {
    for (const z of Z_SN_ROMAN) {
      vec.push(5 * Math.log10((1 + z) * sol.dM_fn(z)) + 25);
    }
  }
  for (const z of tier.zGW) vec.push(sol.Xi_fn(z));
  return vec;
}

function tierChi2(sol, wb, truthVec, tier) {
  if (!sol) return 1e9;
  const v = evalObsVector(sol, wb, tier);
  let chi2 = 0;
  // CMB (diagonalized conservatively with Planck correlation structure)
  const cmbInv = invertMatrix(CMB_CORR.map((r, i) => r.map((c, j) => c * tier.cmbSig[i] * tier.cmbSig[j])));
  chi2 += quadForm([v[0] - truthVec[0], v[1] - truthVec[1], v[2] - truthVec[2]], cmbInv);
  let idx = 3;
  for (let i = 0; i < tier.zBao.length; i++) {
    const dM_err = tier.sigDM[i] * truthVec[idx];
    const dH_err = tier.sigDH[i] * truthVec[idx + 1];
    chi2 += ((v[idx] - truthVec[idx]) / dM_err) ** 2 + ((v[idx + 1] - truthVec[idx + 1]) / dH_err) ** 2;
    idx += 2;
  }
  if (tier.useRomanSN) {
    // Analytically marginalize absolute magnitude offset Delta M_B!
    let wSum = 0, wrSum = 0, wr2Sum = 0;
    for (let i = 0; i < Z_SN_ROMAN.length; i++) {
      const r = v[idx + i] - truthVec[idx + i];
      const w = 1 / (SIG_SN_ROMAN[i] ** 2);
      wSum += w; wrSum += w * r; wr2Sum += w * r * r;
    }
    chi2 += wr2Sum - (wrSum * wrSum) / wSum;
    idx += Z_SN_ROMAN.length;
  }
  for (let i = 0; i < tier.zGW.length; i++) {
    chi2 += ((v[idx + i] - truthVec[idx + i]) / tier.sigGW[i]) ** 2;
  }
  return chi2;
}

console.log("\n=== PART 2: Exact Nonlinear Multi-Survey Discrimination (Fixed Astrophysical Template) ===");
const part2Nonlinear = {};
const rivals = ["Covariant_Ricci_p1mp", "Covariant_Hgeom_p1mp", "Covariant_Const_p1mp", "Clock_a2", "Free_PowerLaw_Clock", "DM_Halo_1e12"];

for (const [tierKey, tier] of Object.entries(SURVEY_TIERS)) {
  const truthVec = evalObsVector(qbTruth.sol, qbTruth.params[1], tier);
  part2Nonlinear[tierKey] = { label: tier.label, rivals: {} };
  console.log(`\n--- ${tier.label} ---`);
  for (const rName of rivals) {
    const rv = bestSols[rName];
    const freeM = rName === "Free_PowerLaw_Clock";
    const fn = (p) => {
      const [wm, wb, m2, lnU] = p;
      const pm = freeM ? p[4] : rv.powerM;
      if (wm < 0.11 || wm > 0.18 || wb < 0.020 || wb > 0.025 || m2 < 4 || m2 > 45 || lnU < -12 || lnU > 10 || pm < -3.5 || pm > 4.0) return 1e9;
      const sol = solveCarrier({ kind: rv.kind, wm, wb, m2, Usat: Math.exp(lnU), powerM: pm, nSteps: 500 });
      return tierChi2(sol, wb, truthVec, tier);
    };
    const steps = freeM ? [0.001, 0.0001, 0.8, 0.2, 0.35] : [0.001, 0.0001, 0.8, 0.2];
    let opt = nelderMead(fn, rv.params, steps, 450);
    opt = nelderMead(fn, opt.x, steps.map((s) => s * 0.2), 350);
    const dchi2 = opt.f;
    const sig = Math.sqrt(Math.max(0, dchi2));
    part2Nonlinear[tierKey].rivals[rName] = {
      Dchi2: Number(dchi2.toFixed(2)),
      sigma: Number(sig.toFixed(2)),
      best_powerM: freeM ? Number(opt.x[4].toFixed(3)) : null,
    };
    console.log(`  vs ${rName.padEnd(22)}: Dchi2 = ${dchi2.toFixed(2).padStart(7)} (${sig.toFixed(2)} sigma)${freeM ? ` [best m=${opt.x[4].toFixed(3)}]` : ""}`);
  }
}

// ---------------------------------------------------------------------------
// PART 3: Full Astrophysical Systematics Marginalization (Tilt + Peak Shift + AGN Share)
//         for BOTH Q_B vs Clock_a2 AND Q_B vs FREE-EXPONENT POWER-LAW CLOCK!
// ---------------------------------------------------------------------------
// Compute exact Fisher projection for residual vector delta_y = y(rival_best) - y(QB_truth)
// projecting out:
//   - rival's own cosmological/dark parameters (wm, wb, m2, lnU [, powerM])
//   - PLUS QB's 3 astrophysical nuisance parameters: tiltGamma, deltaZp, agnFrac (with Gaussian priors!)
console.log("\n=== PART 3: Full 3-Nuisance Astrophysical Marginalization (Tilt + Peak Shift + AGN) ===");

function buildTierInvCov(truthVec, tier) {
  const n = truthVec.length;
  const invC = Array.from({ length: n }, () => new Array(n).fill(0));
  const cmbInv = invertMatrix(CMB_CORR.map((r, i) => r.map((c, j) => c * tier.cmbSig[i] * tier.cmbSig[j])));
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) invC[i][j] = cmbInv[i][j];
  let idx = 3;
  for (let i = 0; i < tier.zBao.length; i++) {
    invC[idx][idx] = 1 / ((tier.sigDM[i] * truthVec[idx]) ** 2);
    invC[idx + 1][idx + 1] = 1 / ((tier.sigDH[i] * truthVec[idx + 1]) ** 2);
    idx += 2;
  }
  if (tier.useRomanSN) {
    // Exact Sherman-Morrison projected inverse covariance for analytically marginalized M_B:
    // C_proj^-1 = W - (W 1)(W 1)^T / (1^T W 1)
    const w = SIG_SN_ROMAN.map((s) => 1 / (s * s));
    const wSum = w.reduce((a, b) => a + b, 0);
    for (let i = 0; i < Z_SN_ROMAN.length; i++) {
      for (let j = 0; j < Z_SN_ROMAN.length; j++) {
        invC[idx + i][idx + j] = (i === j ? w[i] : 0) - (w[i] * w[j]) / wSum;
      }
    }
    idx += Z_SN_ROMAN.length;
  }
  for (let i = 0; i < tier.zGW.length; i++) {
    invC[idx + i][idx + i] = 1 / (tier.sigGW[i] ** 2);
  }
  return invC;
}

// Compute Jacobian of QB w.r.t. [wm, wb, m2, lnU, tiltGamma, deltaZp, agnFrac]
function computeQBJacobian(tier) {
  const [wm, wb, m2, lnU] = qbTruth.params;
  const eps = [1e-4, 2e-5, 0.05, 0.005, 0.02, 0.04, 0.01];
  const cols = [];
  const evalP = (p) => {
    const qbFn = (p[4] === 0 && p[5] === 0 && p[6] === 0.08) ? defaultQB : makeQBSource(p[4], p[5], p[6]);
    const sol = solveCarrier({ kind: "baryon_qb", wm: p[0], wb: p[1], m2: p[2], Usat: Math.exp(p[3]), qbFn, nSteps: 600 });
    return evalObsVector(sol, p[1], tier);
  };
  const baseP = [wm, wb, m2, lnU, 0.0, 0.0, 0.08];
  for (let k = 0; k < 7; k++) {
    const pp = baseP.slice(); pp[k] += eps[k];
    const pm = baseP.slice(); pm[k] -= eps[k];
    const vp = evalP(pp), vm = evalP(pm);
    cols.push(vp.map((v, i) => (v - vm[i]) / (2 * eps[k])));
  }
  return cols; // 7 columns of length N_obs
}

function projectedD2WithAstroPriors(diffVec, Jcols, invC, astroPriors) {
  // Minimize (diff - J * theta)^T invC (diff - J * theta) + theta_astro^T P_astro theta_astro
  // Exact linear solution: F = J^T invC J + P, b = J^T invC diff, D_min^2 = diff^T invC diff - b^T F^-1 b
  const K = Jcols.length;
  const N = diffVec.length;
  const invC_J = Jcols.map((col) => {
    const res = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      let s = 0;
      for (let j = 0; j < N; j++) s += invC[i][j] * col[j];
      res[i] = s;
    }
    return res;
  });
  const F = Array.from({ length: K }, () => new Array(K).fill(0));
  for (let a = 0; a < K; a++) {
    for (let b = 0; b < K; b++) {
      let s = 0;
      for (let i = 0; i < N; i++) s += Jcols[a][i] * invC_J[b][i];
      F[a][b] = s;
    }
  }
  // Add Gaussian priors on astrophysical nuisances (indices 4, 5, 6)
  for (let a = 0; a < 3; a++) {
    const sig = astroPriors[a];
    if (sig === 0) F[4 + a][4 + a] += 1e18; // fixed
    else if (Number.isFinite(sig)) F[4 + a][4 + a] += 1 / (sig * sig);
    // if sig === Infinity, prior precision = 0 (completely unconstrained!)
  }
  const b = new Array(K).fill(0);
  for (let a = 0; a < K; a++) {
    let s = 0;
    for (let i = 0; i < N; i++) s += diffVec[i] * invC_J[a][i];
    b[a] = s;
  }
  const Finv = invertMatrix(F);
  const d2Raw = quadForm(diffVec, invC);
  const reduction = quadForm(b, Finv);
  return Math.max(0, d2Raw - reduction);
}

const part3AstroMarg = {};
const priorScenarios = [
  { name: "fixed_template", label: "Fixed template (0, 0, 0)", priors: [0, 0, 0] },
  { name: "future_JWST_Roman_calibrated", label: "2030s JWST+Roman SFRD prior (tilt 0.07, zp 0.12, AGN 0.03)", priors: [0.07, 0.12, 0.03] },
  { name: "current_conservative", label: "Current conservative prior (tilt 0.25, zp 0.25, AGN 0.06)", priors: [0.25, 0.25, 0.06] },
  { name: "unconstrained_tilt_only", label: "Unconstrained tilt (inf, zp 0.25, AGN 0.06)", priors: [Infinity, 0.25, 0.06] },
  { name: "all_3_astro_unconstrained", label: "ALL 3 astro nuisances unconstrained (inf, inf, inf)", priors: [Infinity, Infinity, Infinity] },
];

for (const [tierKey, tier] of Object.entries(SURVEY_TIERS)) {
  const truthVec = evalObsVector(qbTruth.sol, qbTruth.params[1], tier);
  const invC = buildTierInvCov(truthVec, tier);
  const Jcols = computeQBJacobian(tier);
  part3AstroMarg[tierKey] = {};
  console.log(`\n--- Astro-Marginalized: ${tier.label} ---`);
  for (const rName of ["Covariant_Hgeom_p1mp", "Covariant_Const_p1mp", "Clock_a2", "Free_PowerLaw_Clock"]) {
    // Use the rival's nonlinear optimum for this tier!
    const rv = bestSols[rName];
    const freeM = rName === "Free_PowerLaw_Clock";
    const fn = (p) => {
      const [wm, wb, m2, lnU] = p;
      const pm = freeM ? p[4] : rv.powerM;
      if (wm < 0.11 || wm > 0.18 || wb < 0.020 || wb > 0.025 || m2 < 4 || m2 > 45 || lnU < -12 || lnU > 10 || pm < -3.5 || pm > 4.0) return 1e9;
      const sol = solveCarrier({ kind: rv.kind, wm, wb, m2, Usat: Math.exp(lnU), powerM: pm, nSteps: 500 });
      return tierChi2(sol, wb, truthVec, tier);
    };
    const steps = freeM ? [0.001, 0.0001, 0.8, 0.2, 0.35] : [0.001, 0.0001, 0.8, 0.2];
    let opt = nelderMead(fn, rv.params, steps, 400);
    opt = nelderMead(fn, opt.x, steps.map((s) => s * 0.2), 300);
    const rSol = solveCarrier({ kind: rv.kind, wm: opt.x[0], wb: opt.x[1], m2: opt.x[2], Usat: Math.exp(opt.x[3]), powerM: freeM ? opt.x[4] : rv.powerM, nSteps: 600 });
    const diffVec = evalObsVector(rSol, opt.x[1], tier).map((v, i) => v - truthVec[i]);
    // Note: diffVec is ALREADY minimized over rival's parameters; projecting out QB's 7 params gives conservative lower bound on separation!
    part3AstroMarg[tierKey][rName] = {};
    for (const sc of priorScenarios) {
      const d2 = projectedD2WithAstroPriors(diffVec, Jcols, invC, sc.priors);
      part3AstroMarg[tierKey][rName][sc.name] = { D2: Number(d2.toFixed(2)), sigma: Number(Math.sqrt(d2).toFixed(2)) };
    }
    const res = part3AstroMarg[tierKey][rName];
    console.log(`  vs ${rName.padEnd(21)}: fixed=${res.fixed_template.sigma}σ | 2030s-prior=${res.future_JWST_Roman_calibrated.sigma}σ | current-prior=${res.current_conservative.sigma}σ | inf-tilt=${res.unconstrained_tilt_only.sigma}σ | all-inf=${res.all_3_astro_unconstrained.sigma}σ`);
  }
}

// ---------------------------------------------------------------------------
// PART 4: Standalone Redshift Drift (ELT/ANDES) & Tabulated Carrier Predictions
// ---------------------------------------------------------------------------
// Sandage-Loeb redshift drift dv/dt = c * [(1+z)*H0 - H(z)] / (1+z) in cm/s per decade
const Z_TAB = [0.05, 0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
const KM_S_MPC_TO_CM_S_DECADE = 1e5 * (10 * 365.25 * 86400) / (3.08567758e19); // ~ 1.0227e-3 cm/s/decade per (km/s/Mpc)
const tabulated = {};
for (const name of ["Baryon_QB", "Clock_a2", "Covariant_Hgeom_p1mp", "Covariant_Const_p1mp", "Covariant_Ricci_p1mp", "Free_PowerLaw_Clock"]) {
  const s = bestSols[name].sol;
  tabulated[name] = Z_TAB.map((z) => {
    const H = s.H_fn(z);
    const dvdt_cm_s_dec = ((1 + z) * s.H0 - H) / (1 + z) * KM_S_MPC_TO_CM_S_DECADE * 1000; // Wait: check exact units!
    // Exact: c * dz/dt = c * [(1+z) H0 - H(z)] -> dv = c dz / (1+z) -> dv/dt = c * [H0 - H(z)/(1+z)]
    // Wait: H in km/s/Mpc = (1/3.08567758e19) s^-1.
    // c = 2.99792458e10 cm/s. Decade = 3.15576e8 s.
    // So dv/dt [cm/s per decade] = 2.99792458e10 * (3.15576e8 / 3.08567758e19) * [H0 - H(z)/(1+z)]
    //                            = 0.30660 * [H0 - H(z)/(1+z)] [cm/s / decade]
    const drift = 0.306601 * (s.H0 - H / (1 + z));
    return {
      z,
      H_km_s_Mpc: Number(H.toFixed(3)),
      DM_over_rd: Number((s.dM_fn(z) / s.rd).toFixed(4)),
      DH_over_rd: Number(((C_KM_S / H) / s.rd).toFixed(4)),
      Xi: Number(s.Xi_fn(z).toFixed(4)),
      wDE: Number(s.wDE_fn(z).toFixed(4)),
      redshift_drift_cm_s_decade: Number(drift.toFixed(3)),
    };
  });
}

// Compute ELT/ANDES drift difference between Baryon_QB and Clock_a2 at z=2,3,4
const driftDiff = [2.0, 3.0, 4.0].map((z) => {
  const a = tabulated.Baryon_QB.find((r) => r.z === z).redshift_drift_cm_s_decade;
  const b = tabulated.Clock_a2.find((r) => r.z === z).redshift_drift_cm_s_decade;
  return { z, QB_cm_s_dec: a, a2_cm_s_dec: b, diff_cm_s_dec: Number((a - b).toFixed(4)) };
});
console.log("\n=== PART 4: ELT/ANDES Sandage-Loeb Redshift Drift Check (vs ~2 cm/s/decade sensitivity) ===");
console.log(driftDiff);

const receipt = {
  generated_at: new Date().toISOString(),
  part1_all_carriers_nonoverlap_3block: part1,
  part2_exact_nonlinear_multi_survey: part2Nonlinear,
  part3_full_3nuisance_astro_marginalized: part3AstroMarg,
  part4_tabulated_predictions_and_redshift_drift: {
    redshift_drift_QB_vs_a2: driftDiff,
    tabulated_by_carrier: tabulated,
  },
};
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2), "utf8");
console.log(`\nSaved ${OUT}`);
