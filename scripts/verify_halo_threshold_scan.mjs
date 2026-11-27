#!/usr/bin/env node
/**
 * verify_halo_threshold_scan.mjs
 *
 * Exact Sheth-Tormen dark-matter halo collapse threshold scan in the unified
 * single pipeline (Planck 2018 TT,TE,EE+lowE+lensing CMB priors + DESI DR2 BAO
 * + DES-Dovekie / Pantheon+ / No-SN), plus exact Table 8 multi-survey separation
 * at the best-fit galaxy-halo mass threshold.
 *
 * Source definition:
 *   J_DM(a) = rho_m(a) * dF_ST(>M_min, a) / d(ln a)
 * where F_ST(>M_min, a) is the Sheth-Tormen collapsed mass fraction above M_min,
 * using the Eisenstein-Hu (1998) no-wiggle transfer function normalized to
 * Planck 2018 sigma_8 = 0.811 (Omega_m = 0.3153, Omega_b h^2 = 0.02237,
 * h = 0.6736, n_s = 0.9649).
 */

import fs from "node:fs";
import { REPO_ROOT, RECEIPTS_DIR, DATA_DIR, DES_DIR, PANTHEON_DIR, BAO_DIR, UNION3_DIR, GWTC4_V2_DIR } from "./lib/paths.mjs";
import path from "node:path";
import { loadNpz } from "./lib/lib_com_dual.mjs";

const BASE = RECEIPTS_DIR;
const OUT = path.join(BASE, "HALO_THRESHOLD_SCAN_AUDIT.json");
// DES_DIR imported from ./lib/paths.mjs
// PANTHEON_DIR imported from ./lib/paths.mjs
// BAO_DIR imported from ./lib/paths.mjs

const C_KM_S = 299792.458;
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

function choleskyDecomp(A, n) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i * n + j];
      for (let k = 0; k < j; k++) sum -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = i === j ? Math.sqrt(Math.max(1e-30, sum)) : sum / L[j * n + j];
    }
  }
  return L;
}

function choleskySolve(L, n, b) {
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k];
    y[i] = s / L[i * n + i];
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k];
    x[i] = s / L[i * n + i];
  }
  return x;
}

function nelderMead(fn, x0, steps, maxIter = 700, tol = 1e-8) {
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
// CMB, BAO, SN loaders (exact match to verify_unified_paper_tables.mjs)
// ---------------------------------------------------------------------------
const CMB_MEAN = [1.7502, 301.471, 0.02236];
const CMB_SIG = [0.0046, 0.090, 0.00015];
const CMB_CORR = [
  [1.0, 0.46, -0.66],
  [0.46, 1.0, -0.33],
  [-0.66, -0.33, 1.0],
];
const CMB_INV = invertSmallMatrix(CMB_CORR.map((r, i) => r.map((c, j) => c * CMB_SIG[i] * CMB_SIG[j])));

const zStarHS = (wm, wb) => {
  const g1 = (0.0783 * Math.pow(wb, -0.238)) / (1 + 39.5 * Math.pow(wb, 0.763));
  const g2 = 0.56 / (1 + 21.1 * Math.pow(wb, 1.81));
  return 1048 * (1 + 0.00124 * Math.pow(wb, -0.738)) * (1 + g1 * Math.pow(wm, g2));
};
const zDragEH = (wm, wb) => {
  const b1 = 0.313 * Math.pow(wm, -0.419) * (1 + 0.607 * Math.pow(wm, 0.674));
  const b2 = 0.238 * Math.pow(wm, 0.223);
  return (1291 * Math.pow(wm, 0.251)) / (1 + 0.659 * Math.pow(wm, 0.828)) * (1 + b1 * Math.pow(wb, b2));
};
function soundHorizonRaw(wm, wb, zLim) {
  const N = 400;
  const aMax = 1 / (1 + zLim);
  const da = aMax / N;
  let sum = 0;
  for (let i = 0; i <= N; i++) {
    const a = i === 0 ? 1e-10 : i * da;
    const R = (3 * wb * a) / (4 * OG);
    const cs = 1 / Math.sqrt(3 * (1 + R));
    const H_a2 = Math.sqrt(E2_mr(a, wm)) * a * a;
    const w = i === 0 || i === N ? 1 : i % 2 === 1 ? 4 : 2;
    sum += w * (cs / H_a2);
  }
  return C_H100 * (da / 3) * sum;
}
const soundHorizonStar = (wm, wb) => soundHorizonRaw(wm, wb, zStarHS(wm, wb));
const soundHorizonDrag = (wm, wb) => 147.05 * Math.pow(wb / 0.02236, -0.13) * Math.pow((wm - ONU0) / 0.1432, -0.23) * Math.pow(3.044 / 3.04, -0.1);

const CAL = (() => {
  const wm = 0.14297, wb = 0.02236, h = 0.6736;
  const oL = h * h - E2_mr(1.0, wm);
  const zs = zStarHS(wm, wb);
  const N = 500, uMax = Math.log(1 + zs), du = uMax / N;
  let dm = 0;
  for (let i = 1; i <= N; i++) {
    const z1 = Math.exp((i - 1) * du) - 1, z2 = Math.exp(i * du) - 1, zm = Math.exp((i - 0.5) * du) - 1;
    const E = (z) => Math.sqrt(E2_mr(1 / (1 + z), wm) + oL);
    dm += ((z2 - z1) / 6) * (1 / E(z1) + 4 / E(zm) + 1 / E(z2));
  }
  dm *= C_H100;
  const R_raw = Math.sqrt(wm) * (dm / C_H100);
  const lA_raw = (Math.PI * dm) / soundHorizonStar(wm, wb);
  return { CAL_R: 1.7502 / R_raw, CAL_LA: 301.471 / lA_raw };
})();

const DESI = (() => {
  const meanLines = fs.readFileSync(path.join(BAO_DIR, "desi_gaussian_bao_ALL_GCcomb_mean.txt"), "utf8")
    .split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
  const pts = meanLines.map((l) => { const p = l.split(/\s+/); return { z: Number(p[0]), val: Number(p[1]), type: p[2] }; });
  const cov = fs.readFileSync(path.join(BAO_DIR, "desi_gaussian_bao_ALL_GCcomb_cov.txt"), "utf8")
    .split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#")).map((l) => l.split(/\s+/).map(Number));
  return { pts, invCov: invertSmallMatrix(cov) };
})();

function loadDesDovekie() {
  const lines = fs.readFileSync(path.join(DES_DIR, "DES-Dovekie_HD.csv"), "utf8").split(/\r?\n/);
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
  let sumAll = 0, k = 0;
  for (let i = 0; i < n; i++) {
    const cii = invCovSN[k++];
    rowSums[i] += cii; sumAll += cii;
    for (let j = i + 1; j < n; j++) {
      const cij = invCovSN[k++];
      rowSums[i] += cij; rowSums[j] += cij; sumAll += 2 * cij;
    }
  }
  return {
    name: "DES-Dovekie",
    chi2(dmOfZ) {
      const delta = new Float64Array(n);
      let B = 0;
      for (let i = 0; i < n; i++) {
        const d = 5 * Math.log10((1 + zhel[i]) * dmOfZ(zhd[i])) + 25 - mu[i];
        delta[i] = d; B += d * rowSums[i];
      }
      let c2 = 0, idx = 0;
      for (let i = 0; i < n; i++) {
        const di = delta[i];
        c2 += di * di * invCovSN[idx++];
        let sub = 0;
        for (let j = i + 1; j < n; j++) sub += delta[j] * invCovSN[idx++];
        c2 += 2 * di * sub;
      }
      return c2 - (B * B) / sumAll;
    },
  };
}

function loadPantheonPlus() {
  const lines = fs.readFileSync(path.join(PANTHEON_DIR, "Pantheon+SH0ES.dat"), "utf8")
    .split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
  const header = lines[0].split(/\s+/);
  const iZhd = header.indexOf("zHD"), iZhel = header.indexOf("zHEL"), iMb = header.indexOf("m_b_corr");
  const keepIdx = [], zhd = [], zhel = [], mu = [];
  for (let i = 1; i < lines.length; i++) {
    const c = lines[i].split(/\s+/);
    const z = Number(c[iZhd]);
    if (z > 0.01) { keepIdx.push(i - 1); zhd.push(z); zhel.push(Number(c[iZhel])); mu.push(Number(c[iMb])); }
  }
  const nFull = lines.length - 1;
  const raw = fs.readFileSync(path.join(PANTHEON_DIR, "Pantheon+SH0ES_STAT+SYS.cov"), "utf8").trim().split(/\s+/);
  const n = keepIdx.length;
  const subCov = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const ri = keepIdx[i] * nFull, ti = i * n;
    for (let j = 0; j < n; j++) subCov[ti + j] = Number(raw[1 + ri + keepIdx[j]]);
  }
  const L = choleskyDecomp(subCov, n);
  const ones = new Float64Array(n).fill(1);
  const invC_1 = choleskySolve(L, n, ones);
  let sumAll = 0;
  for (let i = 0; i < n; i++) sumAll += invC_1[i];
  return {
    name: "Pantheon+",
    chi2(dmOfZ) {
      const delta = new Float64Array(n);
      let B = 0;
      for (let i = 0; i < n; i++) {
        const d = 5 * Math.log10((1 + zhel[i]) * dmOfZ(zhd[i])) + 25 - mu[i];
        delta[i] = d; B += d * invC_1[i];
      }
      const invC_d = choleskySolve(L, n, delta);
      let c2 = 0;
      for (let i = 0; i < n; i++) c2 += delta[i] * invC_d[i];
      return c2 - (B * B) / sumAll;
    },
  };
}

const SN_DOVEKIE = loadDesDovekie();
const SN_PANTHEON = loadPantheonPlus();

// ---------------------------------------------------------------------------
// Exact Eisenstein-Hu (1998) no-wiggle sigma_0(M) normalized to Planck 2018 sigma_8 = 0.811
// ---------------------------------------------------------------------------
function computeSigma0Table(massesMsun) {
  const Om0 = 0.3153, Obh2 = 0.02237, h = 0.6736, ns = 0.9649, sigma8 = 0.811;
  const Omh2 = Om0 * h * h;
  const fb = Obh2 / Omh2;
  const alphaGamma = 1 - 0.328 * Math.log(431 * Omh2) * fb + 0.38 * Math.log(22.3 * Omh2) * fb * fb;
  const sSound = 44.5 * Math.log(9.83 / Omh2) / Math.sqrt(1 + 10 * Math.pow(Obh2, 0.75));
  function T_EH_nw(kMpc) {
    const gammaEff = Omh2 * (alphaGamma + (1 - alphaGamma) / (1 + Math.pow(0.43 * kMpc * sSound, 4)));
    const q = kMpc * Math.pow(2.7255 / 2.7, 2) / gammaEff;
    const L0 = Math.log(2 * Math.E + 1.8 * q);
    const C0 = 14.2 + 731 / (1 + 62.5 * q);
    return L0 / (L0 + C0 * q * q);
  }
  function W_tophat(x) {
    if (x < 1e-4) return 1 - x * x / 10;
    return 3 * (Math.sin(x) - x * Math.cos(x)) / (x * x * x);
  }
  function rawSigma2(RMpc) {
    const N = 1600, lnkMin = Math.log(1e-5), lnkMax = Math.log(5e3), dlnk = (lnkMax - lnkMin) / N;
    let sum = 0;
    for (let i = 0; i <= N; i++) {
      const k = Math.exp(lnkMin + i * dlnk);
      const T = T_EH_nw(k), W = W_tophat(k * RMpc);
      const val = Math.pow(k, 3 + ns) * T * T * W * W;
      const w = i === 0 || i === N ? 1 : i % 2 === 1 ? 4 : 2;
      sum += w * val;
    }
    return (dlnk / 3) * sum;
  }
  const R8 = 8.0 / h;
  const norm = (sigma8 * sigma8) / rawSigma2(R8);
  const rhoM0 = 2.775366e11 * Omh2;
  const out = {};
  for (const M of massesMsun) {
    const RMpc = Math.pow((3 * M) / (4 * Math.PI * rhoM0), 1 / 3);
    out[M] = { M_Msun: M, R_Mpc: RMpc, sigma0: Math.sqrt(norm * rawSigma2(RMpc)) };
  }
  return out;
}

function growthD(a) {
  const Om0 = 0.3153, Ol0 = 1 - Om0;
  const gFn = (aa) => {
    const E2 = Om0 / (aa * aa * aa) + Ol0;
    const om = (Om0 / (aa * aa * aa)) / E2, ol = Ol0 / E2;
    return (2.5 * om) / (Math.pow(om, 4 / 7) - ol + (1 + om / 2) * (1 + ol / 70));
  };
  return a * (gFn(a) / gFn(1.0));
}

function makeShethTormenSource(sigma0, includeRhoM = true) {
  const aST = 0.707, pST = 0.3, AST = 0.3222, dc = 1.686;
  return (a, H, wm) => {
    const z = 1 / a - 1;
    if (z >= 30) return 0;
    const D = growthD(a);
    const eps = 1e-4;
    const dlnD_dlna = (Math.log(growthD(a * Math.exp(eps))) - Math.log(growthD(a * Math.exp(-eps)))) / (2 * eps);
    const nu = dc / Math.max(1e-8, sigma0 * D);
    const nuP = Math.sqrt(aST) * nu;
    const dF_dN = AST * Math.sqrt(2 / Math.PI) * (1 + Math.pow(nuP, -2 * pST)) * nuP * Math.exp(-0.5 * nuP * nuP) * dlnD_dlna;
    return includeRhoM ? (3 * wm / (a * a * a)) * dF_dN : dF_dN;
  };
}

function makeQBSource(dGamma = 0, dZp = 0, fAgn = 0.08) {
  return (a, H) => {
    const z = 1 / a - 1;
    if (z >= 30) return 0;
    const zp = 1.9 + dZp;
    const sfr = 0.015 * Math.pow(1 + z, 2.7 + dGamma) / (1 + Math.pow((1 + z) / (1 + zp), 5.6 + dGamma));
    const jwstBoost = 1 + 0.35 * Math.exp(-0.5 * Math.pow((z - 10) / 3, 2)) + 0.12 * (z > 6 ? Math.tanh((z - 6) / 2) : 0);
    const agn = fAgn * 0.015 * Math.pow(1 + z, 3.0) / (1 + Math.pow((1 + z) / 2.8, 6.2));
    const taper = z > 18 ? Math.exp(-0.5 * Math.pow((z - 18) / 3.5, 2)) : 1.0;
    return ((sfr * jwstBoost + agn) * taper / H) / (a * a * a);
  };
}

const kernelFisher = (x) => (x <= 0 ? 0 : (4 * x) / ((1 + x) * (1 + x)));

// ---------------------------------------------------------------------------
// Exact unified Levity solver
// ---------------------------------------------------------------------------
const N_GRID = 1200;
const X_MIN = Math.log(1e-5);
const DX = -X_MIN / N_GRID;

function buildBgObj(xs, Hs, S0s, Qs, wm, wb) {
  const n = xs.length;
  const chiArr = new Float64Array(n);
  chiArr[n - 1] = 0;
  for (let i = n - 2; i >= 0; i--) {
    const a1 = Math.exp(xs[i]), a2 = Math.exp(xs[i + 1]);
    chiArr[i] = chiArr[i + 1] + 0.5 * (1 / (a1 * Hs[i]) + 1 / (a2 * Hs[i + 1])) * (xs[i + 1] - xs[i]) * C_H100;
  }
  const interp = (arr, x) => {
    const u = (x - xs[0]) / (xs[n - 1] - xs[0]) * (n - 1);
    if (u <= 0) return arr[0];
    if (u >= n - 1) return arr[n - 1];
    const i = Math.floor(u), f = u - i;
    return arr[i] * (1 - f) + arr[i + 1] * f;
  };
  const xiArr = new Float64Array(n);
  xiArr[n - 1] = 1.0;
  for (let i = n - 2; i >= 0; i--) {
    const f1 = S0s[i] / (3 * Hs[i]), f2 = S0s[i + 1] / (3 * Hs[i + 1]);
    xiArr[i] = xiArr[i + 1] * Math.exp(0.5 * (f1 + f2) * (xs[i + 1] - xs[i]));
  }
  const H0 = Hs[n - 1], S0_0 = S0s[n - 1], Q_0 = Qs[n - 1];
  const rhoDE0 = 3 * (H0 * H0 - E2_mr(1.0, wm));
  const pDE0 = -(Q_0 + 2 * H0 * S0_0) / 3;
  return {
    h: H0,
    Om: wm / (H0 * H0),
    w0: rhoDE0 > 0 ? pDE0 / rhoDE0 : -1.0,
    H_of_z: (z) => interp(Hs, -Math.log(1 + z)),
    DM_of_z: (z) => interp(chiArr, -Math.log(1 + z)),
    Xi_of_z: (z) => interp(xiArr, -Math.log(1 + z)),
    DM_star: (zStar) => interp(chiArr, -Math.log(1 + zStar)),
  };
}

function solveFluid(wm, wb, h) {
  const ode0 = h * h - E2_mr(1.0, wm);
  if (ode0 <= 0) return null;
  const xs = new Float64Array(N_GRID + 1), Hs = new Float64Array(N_GRID + 1);
  const S0s = new Float64Array(N_GRID + 1), Qs = new Float64Array(N_GRID + 1);
  for (let i = 0; i <= N_GRID; i++) {
    const x = X_MIN + i * DX, a = Math.exp(x);
    xs[i] = x;
    Hs[i] = Math.sqrt(E2_mr(a, wm) + ode0);
  }
  return buildBgObj(xs, Hs, S0s, Qs, wm, wb);
}

function solveLevity(wm, wb, m2, Usat, sourceFn) {
  if (m2 <= 0 || Usat <= 0 || wm < 0.08 || wm > 0.25 || wb < 0.018 || wb > 0.026) return null;
  const xs = new Float64Array(N_GRID + 1), Hs = new Float64Array(N_GRID + 1);
  const S0s = new Float64Array(N_GRID + 1), Qs = new Float64Array(N_GRID + 1);
  const dChi = (u) => {
    if (u <= 0) return 0;
    const du = Math.max(1e-7, u * 1e-5);
    return (kernelFisher(u + du) - kernelFisher(Math.max(0, u - du))) / (u + du - Math.max(0, u - du));
  };
  let y = [0, 0, 0, 0];
  const deriv = (x, st) => {
    const a = Math.exp(x);
    const [U, V, S0, W] = st;
    const xU = U / Usat;
    const Q = m2 * kernelFisher(xU);
    const H2 = E2_mr(a, wm) + (Q + 2 * W) / 9;
    if (H2 <= 0 || !Number.isFinite(H2)) return null;
    const H = Math.sqrt(H2);
    const dU = V / H;
    const dV = -3 * V + sourceFn(a, H, wm) / H;
    const dQdx = m2 * dChi(xU) * (dU / Usat);
    const dS0 = W / H;
    const dW = -3 * W + 3 * H * S0 - 0.5 * dQdx;
    return [dU, dV, dS0, dW];
  };
  for (let i = 0; i <= N_GRID; i++) {
    const x = X_MIN + i * DX, a = Math.exp(x);
    const Q = m2 * kernelFisher(y[0] / Usat);
    const H2 = E2_mr(a, wm) + (Q + 2 * y[3]) / 9;
    if (H2 <= 0 || !Number.isFinite(H2)) return null;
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
  bg.Udot_HU0 = y[0] > 0 ? y[1] / (bg.h * y[0]) : 0;
  return bg;
}

function evalChi2(bg, wm, wb, snObj) {
  if (!bg || !Number.isFinite(bg.h) || bg.h < 0.4 || bg.h > 0.95) return 1e12;
  const zStar = zStarHS(wm, wb);
  const dmStar = bg.DM_star(zStar);
  const rs = soundHorizonStar(wm, wb);
  const rd = soundHorizonDrag(wm, wb);
  const R = CAL.CAL_R * Math.sqrt(wm) * (dmStar / C_H100);
  const lA = CAL.CAL_LA * (Math.PI * dmStar) / rs;
  const cCmb = quadFormSmall([R - CMB_MEAN[0], lA - CMB_MEAN[1], wb - CMB_MEAN[2]], CMB_INV);
  const dBao = DESI.pts.map((pt) => {
    const dm = bg.DM_of_z(pt.z), dh = C_H100 / bg.H_of_z(pt.z);
    if (pt.type === "DM_over_rs") return dm / rd - pt.val;
    if (pt.type === "DH_over_rs") return dh / rd - pt.val;
    return Math.cbrt(pt.z * dm * dm * dh) / rd - pt.val;
  });
  const cBao = quadFormSmall(dBao, DESI.invCov);
  const cSn = snObj ? snObj.chi2(bg.DM_of_z) : 0;
  return cCmb + cBao + cSn;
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

// ---------------------------------------------------------------------------
// 1. Verify LCDM and Baryon Q_B baseline match UNIFIED_SINGLE_PIPELINE_AUDIT.json
// ---------------------------------------------------------------------------
const lcdmDov = fitWithStarts((p) => evalChi2(solveFluid(p[0], p[1], p[2]), p[0], p[1], SN_DOVEKIE), [[0.1428, 0.02242, 0.680]], [0.002, 0.0002, 0.01]);
const lcdmPan = fitWithStarts((p) => evalChi2(solveFluid(p[0], p[1], p[2]), p[0], p[1], SN_PANTHEON), [[0.1428, 0.02242, 0.680]], [0.002, 0.0002, 0.01]);
const lcdmNo  = fitWithStarts((p) => evalChi2(solveFluid(p[0], p[1], p[2]), p[0], p[1], null),        [[0.1428, 0.02242, 0.680]], [0.002, 0.0002, 0.01]);

const qbFn = makeQBSource();
const qbDov = fitWithStarts((p) => evalChi2(solveLevity(p[0], p[1], p[2], Math.exp(p[3]), qbFn), p[0], p[1], SN_DOVEKIE),
  [[0.1430, 0.02238, 1.45, Math.log(0.4)], [0.1430, 0.02238, 1.7, Math.log(1.0)]], [0.002, 0.0002, 0.3, 0.5]);
const qbBg = solveLevity(qbDov.x[0], qbDov.x[1], qbDov.x[2], Math.exp(qbDov.x[3]), qbFn);
const qbPan = fitWithStarts((p) => evalChi2(solveLevity(p[0], p[1], p[2], Math.exp(p[3]), qbFn), p[0], p[1], SN_PANTHEON), [qbDov.x], [0.002, 0.0002, 0.25, 0.35]);
const qbNo  = fitWithStarts((p) => evalChi2(solveLevity(p[0], p[1], p[2], Math.exp(p[3]), qbFn), p[0], p[1], null),        [qbDov.x], [0.002, 0.0002, 0.25, 0.35]);

console.log(`Baseline check (DES-Dovekie): LCDM=${lcdmDov.f.toFixed(2)}, Q_B dchi2=${(qbDov.f - lcdmDov.f).toFixed(2)}, H0=${(100*qbBg.h).toFixed(2)}, w0=${qbBg.w0.toFixed(3)}, Xi(1)=${qbBg.Xi_of_z(1).toFixed(4)}, brake=${qbBg.Udot_HU0.toFixed(3)}`);

// ---------------------------------------------------------------------------
// 2. Full Sheth-Tormen halo mass threshold scan
// ---------------------------------------------------------------------------
const MASSES = [1e9, 1e10, 1e11, 3.2e11, 1e12, 2.3e12, 1e13];
const sigTable = computeSigma0Table(MASSES);
console.log("\n=== SHETH-TORMEN HALO MASS THRESHOLD SCAN (Planck 2018 sigma_8 = 0.811) ===");
const scanRows = [];
const bestFitsByMass = {};

for (const M of MASSES) {
  const { sigma0, R_Mpc } = sigTable[M];
  const src = makeShethTormenSource(sigma0, true);
  const fit = fitWithStarts(
    (p) => evalChi2(solveLevity(p[0], p[1], p[2], Math.exp(p[3]), src), p[0], p[1], SN_DOVEKIE),
    [[0.1430, 0.02238, 1.5, Math.log(0.05)], [0.1430, 0.02238, 1.5, Math.log(0.5)], [0.1430, 0.02238, 1.5, Math.log(5.0)], [0.1430, 0.02238, 1.5, Math.log(30.0)]],
    [0.002, 0.0002, 0.3, 0.8]
  );
  const bg = solveLevity(fit.x[0], fit.x[1], fit.x[2], Math.exp(fit.x[3]), src);
  const dchi2 = fit.f - lcdmDov.f;
  const dXi1 = 100 * (bg.Xi_of_z(1) - qbBg.Xi_of_z(1)) / qbBg.Xi_of_z(1);
  const dXi2 = 100 * (bg.Xi_of_z(2) - qbBg.Xi_of_z(2)) / qbBg.Xi_of_z(2);
  let maxDH = 0, maxDXi = 0;
  for (let z = 0.05; z <= 3.801; z += 0.05) {
    maxDH = Math.max(maxDH, 100 * Math.abs(bg.H_of_z(z) - qbBg.H_of_z(z)) / qbBg.H_of_z(z));
    maxDXi = Math.max(maxDXi, 100 * Math.abs(bg.Xi_of_z(z) - qbBg.Xi_of_z(z)) / qbBg.Xi_of_z(z));
  }
  const row = {
    M_min_Msun: M,
    R_Mpc: Number(R_Mpc.toFixed(4)),
    sigma0: Number(sigma0.toFixed(3)),
    dchi2_Dovekie: Number(dchi2.toFixed(2)),
    H0: Number((100 * bg.h).toFixed(2)),
    w0: Number(bg.w0.toFixed(3)),
    Xi_1: Number(bg.Xi_of_z(1).toFixed(4)),
    Xi_2: Number(bg.Xi_of_z(2).toFixed(4)),
    Udot_HU0: Number(bg.Udot_HU0.toFixed(3)),
    dXi1_pct_vs_QB: Number(dXi1.toFixed(2)),
    dXi2_pct_vs_QB: Number(dXi2.toFixed(2)),
    max_dH_pct_z3p8: Number(maxDH.toFixed(2)),
    max_dXi_pct_z3p8: Number(maxDXi.toFixed(2)),
    params: fit.x,
  };
  scanRows.push(row);
  bestFitsByMass[M] = { fit, bg, src };
  console.log(`  M=${M.toExponential(1).padEnd(8)} sig0=${sigma0.toFixed(2)} | dchi2=${dchi2.toFixed(2).padStart(6)} | H0=${(100*bg.h).toFixed(2)} | w0=${bg.w0.toFixed(3)} | Xi(1)=${bg.Xi_of_z(1).toFixed(4)} | brake=${bg.Udot_HU0.toFixed(3)} | dXi(1/2)=${dXi1.toFixed(2)}%/${dXi2.toFixed(2)}% | max|dH|=${maxDH.toFixed(2)}%`);
}

// Check dF/dN alone (without rho_m) at 10^12 M_sun
const srcNoRho = makeShethTormenSource(sigTable[1e12].sigma0, false);
const fitNoRho = fitWithStarts(
  (p) => evalChi2(solveLevity(p[0], p[1], p[2], Math.exp(p[3]), srcNoRho), p[0], p[1], SN_DOVEKIE),
  [[0.1430, 0.02238, 1.5, Math.log(0.05)], [0.1430, 0.02238, 1.5, Math.log(0.5)], [0.1430, 0.02238, 1.5, Math.log(5.0)]],
  [0.002, 0.0002, 0.3, 0.8]
);
console.log(`  Control check (dF/dN only, NO rho_m, 10^12 M_sun): dchi2 = +${(fitNoRho.f - lcdmDov.f).toFixed(2)} vs LCDM`);

// Pantheon+ & No-SN checks at best galaxy-halo threshold (3.2e11 M_sun)
const src32 = bestFitsByMass[3.2e11].src;
const fit32Pan = fitWithStarts((p) => evalChi2(solveLevity(p[0], p[1], p[2], Math.exp(p[3]), src32), p[0], p[1], SN_PANTHEON), [bestFitsByMass[3.2e11].fit.x], [0.002, 0.0002, 0.25, 0.35]);
const fit32No  = fitWithStarts((p) => evalChi2(solveLevity(p[0], p[1], p[2], Math.exp(p[3]), src32), p[0], p[1], null),        [bestFitsByMass[3.2e11].fit.x], [0.002, 0.0002, 0.25, 0.35]);
console.log(`\nSwap check at 3.2e11 M_sun vs Q_B:`);
console.log(`  Pantheon+: DM(3.2e11) = ${(fit32Pan.f - lcdmPan.f).toFixed(2)}  vs  Q_B = ${(qbPan.f - lcdmPan.f).toFixed(2)}`);
console.log(`  No-SN:     DM(3.2e11) = ${(fit32No.f - lcdmNo.f).toFixed(2)}  vs  Q_B = ${(qbNo.f - lcdmNo.f).toFixed(2)}`);

// ---------------------------------------------------------------------------
// 3. Exact Table 8 Multi-Survey Separation (Fixed + 3-Nuisance SFRD Marginalized)
// ---------------------------------------------------------------------------
const Z_SN_ROMAN = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0];
const SIG_SN_ROMAN = Z_SN_ROMAN.map((z) => Math.sqrt(0.006 * 0.006 + (0.004 * (1 + z)) ** 2));

const SURVEY_TIERS = {
  Tier1: {
    cmbSig: [0.0023, 0.045, 0.00009],
    zBao: [0.30, 0.50, 0.70, 0.95, 1.20, 1.50, 1.85, 2.33],
    sigDM: [0.007, 0.005, 0.004, 0.004, 0.0045, 0.0055, 0.007, 0.009],
    sigDH: [0.011, 0.008, 0.007, 0.007, 0.0075, 0.009, 0.011, 0.011],
    zGW: [], sigGW: [],
  },
  Tier2_LISA: {
    cmbSig: [0.0023, 0.045, 0.00009],
    zBao: [0.30, 0.50, 0.70, 0.95, 1.20, 1.50, 1.85, 2.33],
    sigDM: [0.007, 0.005, 0.004, 0.004, 0.0045, 0.0055, 0.007, 0.009],
    sigDH: [0.011, 0.008, 0.007, 0.007, 0.0075, 0.009, 0.011, 0.011],
    zGW: [1.0, 2.0, 3.0], sigGW: [0.015, 0.015, 0.020],
  },
  Tier4_3G_StageV: {
    cmbSig: [0.0015, 0.030, 0.00006],
    zBao: [0.30, 0.50, 0.70, 0.95, 1.20, 1.50, 1.85, 2.33, 3.00, 3.80],
    sigDM: [0.004, 0.003, 0.0025, 0.0025, 0.0025, 0.003, 0.0035, 0.0045, 0.005, 0.007],
    sigDH: [0.006, 0.0045, 0.004, 0.004, 0.004, 0.005, 0.0055, 0.006, 0.007, 0.009],
    zGW: [0.3, 0.5, 1.0, 1.5, 2.0, 3.0], sigGW: [0.006, 0.005, 0.005, 0.005, 0.006, 0.008],
  },
};

function evalObsVec(bg, wm, wb, tier) {
  const zStar = zStarHS(wm, wb);
  const dmStar = bg.DM_star(zStar);
  const rs = soundHorizonStar(wm, wb), rd = soundHorizonDrag(wm, wb);
  const vec = [CAL.CAL_R * Math.sqrt(wm) * (dmStar / C_H100), CAL.CAL_LA * (Math.PI * dmStar) / rs, wb];
  for (const z of tier.zBao) {
    vec.push(bg.DM_of_z(z) / rd);
    vec.push((C_H100 / bg.H_of_z(z)) / rd);
  }
  for (const z of Z_SN_ROMAN) vec.push(5 * Math.log10((1 + z) * bg.DM_of_z(z)) + 25);
  for (const z of tier.zGW) vec.push(bg.Xi_of_z(z));
  return vec;
}

function buildTierInvCov(truthVec, tier) {
  const N = truthVec.length;
  const invC = Array.from({ length: N }, () => new Float64Array(N));
  const cmbInv = invertSmallMatrix(CMB_CORR.map((r, i) => r.map((c, j) => c * tier.cmbSig[i] * tier.cmbSig[j])));
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) invC[i][j] = cmbInv[i][j];
  let idx = 3;
  for (let i = 0; i < tier.zBao.length; i++) {
    invC[idx][idx] = 1 / ((tier.sigDM[i] * truthVec[idx]) ** 2);
    invC[idx + 1][idx + 1] = 1 / ((tier.sigDH[i] * truthVec[idx + 1]) ** 2);
    idx += 2;
  }
  // Roman SN with marginalized M_B: P = W - (w w^T) / sum(w)
  const w = SIG_SN_ROMAN.map((s) => 1 / (s * s));
  const wSum = w.reduce((a, b) => a + b, 0);
  for (let i = 0; i < Z_SN_ROMAN.length; i++) {
    for (let j = 0; j < Z_SN_ROMAN.length; j++) {
      invC[idx + i][idx + j] = (i === j ? w[i] : 0) - (w[i] * w[j]) / wSum;
    }
  }
  idx += Z_SN_ROMAN.length;
  for (let i = 0; i < tier.zGW.length; i++) invC[idx + i][idx + i] = 1 / (tier.sigGW[i] ** 2);
  return invC;
}

function tierChi2(bg, wm, wb, truthVec, invC, tier) {
  if (!bg) return 1e9;
  const v = evalObsVec(bg, wm, wb, tier);
  const diff = v.map((val, i) => val - truthVec[i]);
  return quadFormSmall(diff, invC);
}

function computeQBJacobian(tier) {
  const baseP = [...qbDov.x, 0.0, 0.0, 0.08];
  const eps = [2e-4, 2e-5, 5e-3, 5e-3, 0.02, 0.02, 0.005];
  const evalP = (p) => evalObsVec(solveLevity(p[0], p[1], p[2], Math.exp(p[3]), makeQBSource(p[4], p[5], p[6])), p[0], p[1], tier);
  return eps.map((e, k) => {
    const pp = baseP.slice(), pm = baseP.slice();
    pp[k] += e; pm[k] -= e;
    const vp = evalP(pp), vm = evalP(pm);
    return vp.map((v, i) => (v - vm[i]) / (2 * e));
  });
}

function margSigma(diff, Jcols, invC, astroPriors) {
  const K = Jcols.length, N = diff.length;
  const invC_J = Jcols.map((col) => {
    const res = new Float64Array(N);
    for (let i = 0; i < N; i++) { let s = 0; for (let j = 0; j < N; j++) s += invC[i][j] * col[j]; res[i] = s; }
    return res;
  });
  const F = Array.from({ length: K }, () => new Array(K).fill(0));
  for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) {
    let s = 0; for (let i = 0; i < N; i++) s += Jcols[a][i] * invC_J[b][i]; F[a][b] = s;
  }
  for (let a = 0; a < 3; a++) {
    const sig = astroPriors[a];
    if (Number.isFinite(sig) && sig > 0) F[4 + a][4 + a] += 1 / (sig * sig);
  }
  const b = new Array(K).fill(0);
  for (let a = 0; a < K; a++) { let s = 0; for (let i = 0; i < N; i++) s += invC_J[a][i] * diff[i]; b[a] = s; }
  const Finv = invertSmallMatrix(F);
  const d2 = Math.max(0, quadFormSmall(diff, invC) - quadFormSmall(b, Finv));
  return Number(Math.sqrt(d2).toFixed(2));
}

console.log("\n=== TABLE 8 MULTI-SURVEY SEPARATION FOR DM HALO COLLAPSE ===");
const forecastResults = {};
for (const M of [1e11, 3.2e11, 1e12, 2.3e12]) {
  const { fit, bg, src } = bestFitsByMass[M];
  const etOnly = Number((Math.abs(100 * (bg.Xi_of_z(2) - qbBg.Xi_of_z(2)) / qbBg.Xi_of_z(2)) / 0.8).toFixed(2));
  forecastResults[M] = { ET_single_amp_sigma: etOnly };
  for (const [tKey, tier] of Object.entries(SURVEY_TIERS)) {
    const truthVec = evalObsVec(qbBg, qbDov.x[0], qbDov.x[1], tier);
    const invC = buildTierInvCov(truthVec, tier);
    const Jcols = computeQBJacobian(tier);
    const opt = fitWithStarts((p) => tierChi2(solveLevity(p[0], p[1], p[2], Math.exp(p[3]), src), p[0], p[1], truthVec, invC, tier), [fit.x], [0.001, 0.0001, 0.15, 0.2]);
    const rBg = solveLevity(opt.x[0], opt.x[1], opt.x[2], Math.exp(opt.x[3]), src);
    const diff = evalObsVec(rBg, opt.x[0], opt.x[1], tier).map((v, i) => v - truthVec[i]);
    const sigFixed = Number(Math.sqrt(Math.max(0, opt.f)).toFixed(2));
    const sigCurr = margSigma(diff, Jcols, invC, [0.25, 0.25, 0.06]);
    const sig2030 = margSigma(diff, Jcols, invC, [0.07, 0.12, 0.03]);
    forecastResults[M][tKey] = { fixed: sigFixed, curr_prior: sigCurr, prior_2030s: sig2030 };
  }
  const f = forecastResults[M];
  console.log(`  M=${M.toExponential(1).padEnd(7)} | Tier1=${f.Tier1.curr_prior}-${f.Tier1.prior_2030s}σ (fix ${f.Tier1.fixed}) | +LISA=${f.Tier2_LISA.curr_prior}-${f.Tier2_LISA.prior_2030s}σ (fix ${f.Tier2_LISA.fixed}) | ET0.8%=${f.ET_single_amp_sigma}σ | 3G+S5=${f.Tier4_3G_StageV.curr_prior}-${f.Tier4_3G_StageV.prior_2030s}σ (fix ${f.Tier4_3G_StageV.fixed})`);
}

const receipt = {
  generated_at: new Date().toISOString(),
  definition: "J_DM(a) = rho_m(a) * dF_ST(>M_min, a) / d(ln a), Eisenstein-Hu (1998) no-wiggle sigma_0(M) normalized to Planck 2018 sigma_8 = 0.811",
  baseline_check: {
    LCDM_chi2_Dovekie: Number(lcdmDov.f.toFixed(2)),
    QB_dchi2_Dovekie: Number((qbDov.f - lcdmDov.f).toFixed(2)),
    QB_dchi2_Pantheon: Number((qbPan.f - lcdmPan.f).toFixed(2)),
    QB_dchi2_NoSN: Number((qbNo.f - lcdmNo.f).toFixed(2)),
  },
  threshold_scan: scanRows,
  dF_dN_only_no_rhoM_1e12_dchi2: Number((fitNoRho.f - lcdmDov.f).toFixed(2)),
  swaps_at_3p2e11_Msun: {
    Pantheon_dchi2: Number((fit32Pan.f - lcdmPan.f).toFixed(2)),
    NoSN_dchi2: Number((fit32No.f - lcdmNo.f).toFixed(2)),
  },
  table8_forecasts: forecastResults,
};
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2), "utf8");
console.log(`\nWrote ${OUT}`);
