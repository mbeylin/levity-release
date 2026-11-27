#!/usr/bin/env node
/**
 * verify_union3_addon.mjs
 * Evaluates Union3 (22 nodes) in the EXACT same Planck-2018-calibrated unified
 * single pipeline as verify_unified_paper_tables.mjs (CAL_R=1.000132, CAL_LA=0.997916)
 * and appends the Union3 swap row cleanly to UNIFIED_SINGLE_PIPELINE_AUDIT.json.
 */
import fs from "node:fs";
import { REPO_ROOT, RECEIPTS_DIR, DATA_DIR, DES_DIR, PANTHEON_DIR, BAO_DIR, UNION3_DIR, GWTC4_V2_DIR } from "./lib/paths.mjs";
import path from "node:path";

const BASE = RECEIPTS_DIR;
const SDIR = UNION3_DIR;
// BAO_DIR imported from ./lib/paths.mjs
const AUDIT_PATH = path.join(BASE, "UNIFIED_SINGLE_PIPELINE_AUDIT.json");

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
      else for (let i = 1; i <= n; i++) { const xs = simplex[0].x.map((v, j) => v + 0.5 * (simplex[i].x[j] - v)); simplex[i] = { x: xs, f: fn(xs) }; }
    }
  }
  simplex.sort((a, b) => a.f - b.f);
  return simplex[0];
}
function multiStartFit(fn, starts, steps) {
  let best = { x: null, f: 1e30 };
  for (const s of starts) {
    const r1 = nelderMead(fn, s, steps, 650, 1e-8);
    const r2 = nelderMead(fn, r1.x, steps.map((v) => v * 0.25), 500, 1e-9);
    if (r2.f < best.f) best = r2;
  }
  const r3 = nelderMead(fn, best.x, steps.map((v) => v * 0.08), 500, 1e-10);
  return r3.f < best.f ? r3 : best;
}

const CMB_MEAN = [1.7502, 301.471, 0.02236];
const CMB_SIG = [0.0046, 0.090, 0.00015];
const CMB_CORR = [[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]];
const CMB_INV = invertSmallMatrix(CMB_CORR.map((r, i) => r.map((c, j) => c * CMB_SIG[i] * CMB_SIG[j])));
const audit = JSON.parse(fs.readFileSync(AUDIT_PATH, "utf8"));
const { CAL_R, CAL_LA } = audit.calibration;

function zStarHS(wm, wb) {
  const g1 = (0.0783 * Math.pow(wb, -0.238)) / (1 + 39.5 * Math.pow(wb, 0.763));
  const g2 = 0.56 / (1 + 21.1 * Math.pow(wb, 1.81));
  return 1048 * (1 + 0.00124 * Math.pow(wb, -0.738)) * (1 + g1 * Math.pow(wm, g2));
}
function soundHorizonStar(wm, wb) {
  const aLim = 1 / (1 + zStarHS(wm, wb)), N = 400, da = aLim / N;
  let sum = 0;
  for (let i = 0; i <= N; i++) {
    const a = i === 0 ? 1e-10 : i * da;
    const cs = 1 / Math.sqrt(3 * (1 + (3 * wb * a) / (4 * OG)));
    const w = i === 0 || i === N ? 1 : i % 2 === 1 ? 4 : 2;
    sum += (w * cs) / (a * a * Math.sqrt(E2_mr(a, wm)));
  }
  return (C_H100 * sum * da) / 3;
}
function soundHorizonDrag(wm, wb) {
  return 147.05 * Math.pow(wb / 0.02236, -0.13) * Math.pow((wm - ONU0) / 0.1432, -0.23) * Math.pow(3.044 / 3.04, -0.1);
}

// DESI DR2
const desiPts = fs.readFileSync(path.join(BAO_DIR, "desi_gaussian_bao_ALL_GCcomb_mean.txt"), "utf8").split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#")).map((l) => { const p = l.split(/\s+/); return { z: Number(p[0]), val: Number(p[1]), type: p[2] }; });
const desiInv = invertSmallMatrix(fs.readFileSync(path.join(BAO_DIR, "desi_gaussian_bao_ALL_GCcomb_cov.txt"), "utf8").split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#")).map((l) => l.split(/\s+/).map(Number)));

// Union3 (22 nodes)
const lcLines = fs.readFileSync(path.join(SDIR, "union3_lcparam_full.txt"), "utf8").split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
const u3z = lcLines.map((l) => Number(l.split(/\s+/)[1]));
const u3zhel = lcLines.map((l) => Number(l.split(/\s+/)[2]));
const u3mu = lcLines.map((l) => Number(l.split(/\s+/)[4]));
const covRaw = fs.readFileSync(path.join(SDIR, "union3_mag_covmat.txt"), "utf8").trim().split(/\s+/).map(Number);
const nU3 = covRaw[0];
const u3Cov = Array.from({ length: nU3 }, (_, i) => Array.from({ length: nU3 }, (_, j) => covRaw[1 + i * nU3 + j]));
const u3Inv = invertSmallMatrix(u3Cov);
const u3b = u3Inv.map((row) => row.reduce((a, b) => a + b, 0));
const u3e = u3b.reduce((a, b) => a + b, 0);
const SN_UNION3 = {
  chi2(dmOfZ) {
    const r = u3z.map((z, i) => u3mu[i] - (5 * Math.log10((1 + u3zhel[i]) * dmOfZ(z)) + 25));
    const a = quadFormSmall(r, u3Inv);
    const b = r.reduce((s, v, i) => s + v * u3b[i], 0);
    return a - (b * b) / u3e;
  },
};

function taperHighZ(z) { return z >= 30 ? 0 : 0.5 * (1 - Math.tanh((z - 15.0) / 2.5)); }
const qBaryonCom = (() => {
  const psi = (z) => (0.015 * Math.pow(1 + z, 2.7)) / (1 + Math.pow((1 + z) / 2.9, 5.6)) + 0.004 * Math.exp(-0.5 * Math.pow((z - 8.5) / 2.2, 2)) * 0.5 * (1 + Math.tanh(z - 5.5));
  const jAGN = (z) => (z >= 25 ? 0 : Math.pow(1 + z, 4.0) / (1 + Math.pow((1 + z) / 2.6, 7.2)));
  const Nz = 180, zArr = Array.from({ length: Nz + 1 }, (_, i) => Math.exp((i / Nz) * Math.log(31)) - 1);
  const H0_Gyr = 0.7 * 0.1022712165, tLB = [0];
  for (let i = 1; i <= Nz; i++) { const zm = 0.5 * (zArr[i] + zArr[i - 1]); tLB.push(tLB[i - 1] + (zArr[i] - zArr[i - 1]) / ((1 + zm) * H0_Gyr * Math.sqrt(0.3 * Math.pow(1 + zm, 3) + 0.7))); }
  const jSt = new Float64Array(Nz + 1), jAg = new Float64Array(Nz + 1);
  let maxSt = 0, maxAg = 0;
  for (let i = 0; i <= Nz; i++) {
    let val = 0;
    for (let j = i + 1; j <= Nz; j++) val += taperHighZ(0.5 * (zArr[j] + zArr[j - 1])) * psi(0.5 * (zArr[j] + zArr[j - 1])) * Math.pow(1 + (0.5 * (tLB[j] + tLB[j - 1]) - tLB[i]) / 0.003, -1.3) * (tLB[j] - tLB[j - 1]);
    jSt[i] = val; if (val > maxSt) maxSt = val;
    const ag = jAGN(zArr[i]); jAg[i] = ag; if (ag > maxAg) maxAg = ag;
  }
  const jTot = Float64Array.from(jSt, (v, i) => v / maxSt + 0.08 * (jAg[i] / maxAg));
  return (a) => {
    const z = 1 / a - 1;
    if (z >= 30) return 0;
    if (z <= 0) return jTot[0];
    const u = (Math.log(1 + z) / Math.log(31)) * Nz, i0 = Math.min(Nz - 1, Math.floor(u));
    return jTot[i0] + (u - i0) * (jTot[i0 + 1] - jTot[i0]);
  };
})();

const X_MIN = Math.log(1e-4), N_GRID = 1000, DX = -X_MIN / N_GRID;
function buildBgObj(xs, Hs, S0s, Qs, wm) {
  const n = xs.length;
  const chiArr = new Float64Array(n);
  for (let i = n - 2; i >= 0; i--) {
    const f1 = 1 / (Math.exp(xs[i]) * Hs[i]), f2 = 1 / (Math.exp(xs[i + 1]) * Hs[i + 1]);
    chiArr[i] = chiArr[i + 1] + 0.5 * (f1 + f2) * (xs[i + 1] - xs[i]) * C_H100;
  }
  const xiArr = new Float64Array(n); xiArr[n - 1] = 1.0;
  for (let i = n - 2; i >= 0; i--) xiArr[i] = xiArr[i + 1] * Math.exp(0.5 * (S0s[i] / (3 * Hs[i]) + S0s[i + 1] / (3 * Hs[i + 1])) * (xs[i + 1] - xs[i]));
  const interp = (arr, x) => { const u = ((x - xs[0]) / (xs[n - 1] - xs[0])) * (n - 1); if (u <= 0) return arr[0]; if (u >= n - 1) return arr[n - 1]; const i = Math.floor(u), f = u - i; return arr[i] * (1 - f) + arr[i + 1] * f; };
  const H0 = Hs[n - 1], rhoDE0 = 3 * (H0 * H0 - E2_mr(1.0, wm)), pDE0 = -(Qs[n - 1] + 2 * H0 * S0s[n - 1]) / 3;
  return { h: H0, w0: rhoDE0 > 0 ? pDE0 / rhoDE0 : -1, H_of_z: (z) => interp(Hs, -Math.log(1 + z)), DM_of_z: (z) => interp(chiArr, -Math.log(1 + z)), Xi_of_z: (z) => interp(xiArr, -Math.log(1 + z)), DM_star: (zs) => interp(chiArr, -Math.log(1 + zs)) };
}
function solveFluid(wm, wb, h, w0 = -1, wa = 0) {
  const ode0 = h * h - E2_mr(1.0, wm); if (ode0 <= 0) return null;
  const xs = new Float64Array(N_GRID + 1), Hs = new Float64Array(N_GRID + 1), S0s = new Float64Array(N_GRID + 1), Qs = new Float64Array(N_GRID + 1);
  for (let i = 0; i <= N_GRID; i++) {
    const x = X_MIN + i * DX, a = Math.exp(x); xs[i] = x;
    const H2 = E2_mr(a, wm) + ode0 * Math.pow(a, -3 * (1 + w0 + wa)) * Math.exp(-3 * wa * (1 - a));
    if (H2 <= 0 || !Number.isFinite(H2)) return null;
    Hs[i] = Math.sqrt(H2);
  }
  const bg = buildBgObj(xs, Hs, S0s, Qs, wm); bg.w0 = w0; return bg;
}
function solveLevity(wm, wb, m2, Usat, sourceType) {
  if (m2 <= 0 || Usat <= 0) return null;
  const xs = new Float64Array(N_GRID + 1), Hs = new Float64Array(N_GRID + 1), S0s = new Float64Array(N_GRID + 1), Qs = new Float64Array(N_GRID + 1);
  let y = [0, 0, 0, 0];
  const deriv = (x, st) => {
    const a = Math.exp(x), [U, V, S0, W] = st, xU = U / Usat, chi = xU > 0 ? (4 * xU) / ((1 + xU) ** 2) : 0;
    const Q = m2 * chi, H2 = E2_mr(a, wm) + (Q + 2 * W) / 9;
    if (H2 <= 0 || !Number.isFinite(H2)) return null;
    const H = Math.sqrt(H2), J = sourceType === "QB" ? (qBaryonCom(a) / H) / (a * a * a) : Math.pow(a, -1.0);
    const dChi = xU > 0 ? (4 * (1 - xU)) / Math.pow(1 + xU, 3) : 0;
    const dU = V / H, dQdx = m2 * dChi * (dU / Usat);
    return [dU, -3 * V + J / H, W / H, -3 * W + 3 * H * S0 - 0.5 * dQdx];
  };
  for (let i = 0; i <= N_GRID; i++) {
    const x = X_MIN + i * DX, a = Math.exp(x), xU = y[0] / Usat, Q = m2 * (xU > 0 ? (4 * xU) / ((1 + xU) ** 2) : 0);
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
  return buildBgObj(xs, Hs, S0s, Qs, wm);
}
function evalChi2(bg, wm, wb) {
  if (!bg || !Number.isFinite(bg.h) || bg.h < 0.4 || bg.h > 0.95) return 1e12;
  const dmStar = bg.DM_star(zStarHS(wm, wb)), rs = soundHorizonStar(wm, wb), rd = soundHorizonDrag(wm, wb);
  const cCmb = quadFormSmall([CAL_R * Math.sqrt(wm) * (dmStar / C_H100) - CMB_MEAN[0], CAL_LA * (Math.PI * dmStar) / rs - CMB_MEAN[1], wb - CMB_MEAN[2]], CMB_INV);
  const cBao = quadFormSmall(desiPts.map((pt) => { const dm = bg.DM_of_z(pt.z), dh = C_H100 / bg.H_of_z(pt.z); return (pt.type === "DM_over_rs" ? dm : pt.type === "DH_over_rs" ? dh : Math.cbrt(pt.z * dm * dm * dh)) / rd - pt.val; }), desiInv);
  return cCmb + cBao + SN_UNION3.chi2(bg.DM_of_z);
}
function fit(name, make, starts, steps) {
  const res = multiStartFit((p) => (p[0] < 0.08 || p[0] > 0.25 || p[1] < 0.018 || p[1] > 0.026) ? 1e12 : evalChi2(make(p), p[0], p[1]), starts, steps);
  const bg = make(res.x);
  return { name, chi2: res.f, H0: 100 * bg.h, w0: bg.w0, Xi1: bg.Xi_of_z(1.0) };
}

const lcdm = fit("LCDM", (p) => solveFluid(p[0], p[1], p[2]), [[0.1428, 0.02242, 0.680]], [0.002, 0.0002, 0.01]);
const mirage = fit("Mirage", (p) => solveFluid(p[0], p[1], p[2], p[3], -3.66 * (1 + p[3])), [[0.1440, 0.02238, 0.675, -0.80]], [0.002, 0.0002, 0.01, 0.05]);
const cpl = fit("CPL", (p) => solveFluid(p[0], p[1], p[2], p[3], p[4]), [[0.1442, 0.02238, 0.672, -0.75, -0.95], [0.1432, 0.02236, 0.675, -0.83, -0.63]], [0.002, 0.0002, 0.01, 0.06, 0.25]);
const qb = fit("Baryon_QB", (p) => solveLevity(p[0], p[1], p[2], Math.exp(p[3]), "QB"), [[0.1431, 0.02237, 1.5, Math.log(12.0)], [0.1430, 0.02238, 1.5, Math.log(4.0)]], [0.002, 0.0002, 0.3, 0.6]);
const nb13 = fit("Covariant_nB13", (p) => solveLevity(p[0], p[1], p[2], Math.exp(p[3]), "nB13"), [[0.1426, 0.02241, 1.5, Math.log(1.2)], [0.1430, 0.02238, 1.5, Math.log(0.4)]], [0.002, 0.0002, 0.3, 0.5]);

const row = {};
for (const m of [lcdm, mirage, cpl, qb, nb13]) row[m.name] = { chi2: m.chi2, dchi2: m.chi2 - lcdm.chi2, H0: m.H0, w0: m.w0, Xi1: m.Xi1 };
console.log(`[Union3] LCDM chi2=${lcdm.chi2.toFixed(2)} | QB=${row.Baryon_QB.dchi2.toFixed(2)} | Mirage=${row.Mirage.dchi2.toFixed(2)} | CPL=${row.CPL.dchi2.toFixed(2)} | nB13=${row.Covariant_nB13.dchi2.toFixed(2)} | QB Xi(1)=${row.Baryon_QB.Xi1.toFixed(4)}`);
audit.sn_swap_table["Union3"] = row;
fs.writeFileSync(AUDIT_PATH, JSON.stringify(audit, null, 2));
console.log("Updated UNIFIED_SINGLE_PIPELINE_AUDIT.json with Union3.");
