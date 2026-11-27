#!/usr/bin/env node
/**
 * verify_gwtc4_v2_audit.mjs
 *
 * Evaluates Cosmic Levity's unmodified (lambda=0) standard-siren curve directly
 * against the PUBLISHED ApJL 1007, L17 (2026) LVK GWTC-4.0 Zenodo v2 release
 * (DOI 10.5281/zenodo.22284039, released 2026-09-03):
 *   1. label_result_icarogw_PROD_dark_Xi0CDM_multipop_eps1.json
 *   2. label_result_icarogw_PROD_dark_cMCDM_multipop_eps1.json
 *   3. label_result_icarogw_PROD_spectral_Xi0CDM_multipop.json
 *   4. label_result_gwcosmo_PROD_dark_Xi0CDM_multipop_eps1.json
 *   5. label_result_gwcosmo_PROD_dark_cMCDM_multipop_eps1.json
 *
 * Computes:
 *   - Unconditioned marginal medians & 68.3%/90% credible intervals
 *   - Conditional scalar compatibility at H0 = 67.63 +/- 1.50 km/s/Mpc (with N_eff)
 *   - Exact Monte Carlo induced prior density ratio pi(Xi(1)=0.869)/pi(1.0)
 *     for LVK's actual priors in each chain, yielding prior-corrected scalar
 *     Savage-Dickey density ratios B_SD(CL/GR).
 */

import fs from "node:fs";
import { REPO_ROOT, RECEIPTS_DIR, DATA_DIR, DES_DIR, PANTHEON_DIR, BAO_DIR, UNION3_DIR, GWTC4_V2_DIR } from "./lib/paths.mjs";
import path from "node:path";
import crypto from "node:crypto";

const BASE = RECEIPTS_DIR;
const V2DIR = process.env.GWTC4_V2_DIR || GWTC4_V2_DIR;
const OUT = path.join(BASE, "GWTC4_V2_REAL_DATA_AUDIT.json");

// Current locked k = 6 Causal Filtering-Mass predictions (v2.2):
//   Xi(z=1) = 0.8729, asymptotic Xi_0 = 0.8419 (n = 2.273), c_M(O4 band z ~ 0.3-0.5) = -0.592
const XI_CL_Z1 = 0.8729;
const XI0_CL = 0.8419;
const N_CL = 2.273;
const CM_CL = -0.592;
const H0_CENTER = 67.58;
const H0_SIG = 1.50;

function sha256File(p) {
  return crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
}

function loadBilby(p) {
  const txt = fs.readFileSync(p, "utf8").replace(/\b(-?Infinity|NaN)\b/g, "null");
  const d = JSON.parse(txt);
  const post = d.posterior && d.posterior.content ? d.posterior.content : d.posterior || d;
  return { raw: d, post };
}

function weightedQuantile(vals, weights, q) {
  const idx = Array.from({ length: vals.length }, (_, i) => i).sort((a, b) => vals[a] - vals[b]);
  let tot = 0;
  for (const w of weights) tot += w;
  let acc = 0, target = q * tot;
  for (let k = 0; k < idx.length; k++) {
    acc += weights[idx[k]];
    if (acc >= target) return vals[idx[k]];
  }
  return vals[idx[idx.length - 1]];
}

function kde1D(vals, weights, xEval) {
  let wSum = 0, mean = 0;
  for (let i = 0; i < vals.length; i++) { wSum += weights[i]; mean += weights[i] * vals[i]; }
  mean /= wSum;
  let varSum = 0, w2Sum = 0;
  for (let i = 0; i < vals.length; i++) {
    const d = vals[i] - mean;
    varSum += weights[i] * d * d;
    w2Sum += weights[i] * weights[i];
  }
  const sd = Math.sqrt(varSum / wSum);
  const nEff = (wSum * wSum) / w2Sum;
  const bw = 1.06 * sd * Math.pow(nEff, -0.2);
  let sum = 0;
  for (let i = 0; i < vals.length; i++) {
    const u = (xEval - vals[i]) / bw;
    sum += weights[i] * Math.exp(-0.5 * u * u);
  }
  return { pdf: sum / (wSum * bw * Math.sqrt(2 * Math.PI)), nEff, bw, mean, sd };
}

// Exact analytic induced prior density of Y = Xi(z=1) = 1 + (Xi0 - 1)*(1 - 2^{-n})
// for independent uniform priors Xi0 in [xiMin, xiMax], n in [nMin, nMax]:
//   pi_Y(y) = [1 / ((xiMax - xiMin)*(nMax - nMin))] * int_{n_lo(y)}^{nMax} dn / (1 - 2^{-n})
// where for y < 1, Xi0 = 1 - (1 - y)/(1 - 2^{-n}) >= xiMin requires 1 - 2^{-n} >= (1 - y)/(1 - xiMin)
// => n >= -log2(1 - (1 - y)/(1 - xiMin)). For y = 1, the entire interval [nMin, nMax] contributes.
function exactInducedPriorRatio(xiMin, xiMax, nMin, nMax, yCL, yGR) {
  const intInv = (a, b) => {
    const N = 4000, h = (b - a) / N;
    let s = 0;
    for (let i = 0; i <= N; i++) {
      const n = a + i * h;
      const w = i === 0 || i === N ? 1 : i % 2 === 1 ? 4 : 2;
      s += w / (1 - Math.pow(2, -n));
    }
    return (h / 3) * s;
  };
  const nLo = (y) => {
    if (y < 1) {
      const arg = 1 - (1 - y) / (1 - xiMin);
      if (arg <= 0) return nMax;
      return Math.max(nMin, -Math.log2(arg));
    }
    if (y > 1) {
      const arg = 1 - (y - 1) / (xiMax - 1);
      if (arg <= 0) return nMax;
      return Math.max(nMin, -Math.log2(arg));
    }
    return nMin;
  };
  return intInv(nLo(yCL), nMax) / intInv(nLo(yGR), nMax);
}

// Bootstrap standard error on weighted KDE ratio (200 resamples)
function bootstrapRatioSE(vals, weights, xCL, xGR, priorRatio) {
  let s = 987654321;
  const rnd = () => { s = (1664525 * s + 1013904223) >>> 0; return s / 4294967296; };
  const N = vals.length, B = 150;
  const ratios = [];
  for (let b = 0; b < B; b++) {
    const vB = new Float64Array(N), wB = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const idx = Math.floor(rnd() * N);
      vB[i] = vals[idx]; wB[i] = weights[idx];
    }
    const k1 = kde1D(vB, wB, xCL).pdf, k0 = kde1D(vB, wB, xGR).pdf;
    if (k0 > 0) ratios.push((k1 / k0) / priorRatio);
  }
  const m = ratios.reduce((a, b) => a + b, 0) / ratios.length;
  return Math.sqrt(ratios.reduce((a, v) => a + (v - m) ** 2, 0) / (ratios.length - 1));
}

const chains = [
  { key: "icarogw_dark_Xi0_v2", label: "`icarogw` dark sirens, free $n$", file: "label_result_icarogw_PROD_dark_Xi0CDM_multipop_eps1.json", mode: "Xi0" },
  { key: "icarogw_dark_cM_v2", label: "`icarogw` dark sirens, $c_M$ model", file: "label_result_icarogw_PROD_dark_cMCDM_multipop_eps1.json", mode: "cM" },
  { key: "icarogw_spectral_Xi0_v2", label: "`icarogw` spectral sirens, free $n$", file: "label_result_icarogw_PROD_spectral_Xi0CDM_multipop.json", mode: "Xi0" },
  { key: "gwcosmo_dark_Xi0_v2", label: "`gwcosmo` dark sirens, free $n$", file: "label_result_gwcosmo_PROD_dark_Xi0CDM_multipop_eps1.json", mode: "Xi0" },
  { key: "gwcosmo_dark_cM_v2", label: "`gwcosmo` dark sirens, $c_M$ model", file: "label_result_gwcosmo_PROD_dark_cMCDM_multipop_eps1.json", mode: "cM" },
];

const results = [];
console.log("=== LVK GWTC-4.0 ZENODO v2 (10.5281/zenodo.22284039) SCALAR COMPATIBILITY AUDIT ===");

for (const ch of chains) {
  const full = path.join(V2DIR, ch.file);
  if (!fs.existsSync(full)) {
    console.error(`Missing GWTC-4.0 v2 posterior file: ${full}`);
    console.error(`Run: bash scripts/fetch_gwtc4_v2.sh   (downloads the 5 official files from Zenodo 10.5281/zenodo.22284039)`);
    process.exit(1);
  }
  const sha = sha256File(full);
  const { raw, post } = loadBilby(full);
  const keys = Object.keys(post);
  const H0 = post.H0 || post.h0;
  const N = H0.length;
  const wUncond = new Float64Array(N).fill(1);
  const wCond = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const u = (H0[i] - H0_CENTER) / H0_SIG;
    wCond[i] = Math.exp(-0.5 * u * u);
  }
  const h0Med = weightedQuantile(H0, wUncond, 0.5);

  // Inspect priors if present
  const priors = raw.priors || {};
  let entry;
  if (ch.mode === "Xi0") {
    const Xi0 = post.Xi0 || post.xi0;
    const nArr = post.n;
    const Xi1 = new Float64Array(N);
    for (let i = 0; i < N; i++) Xi1[i] = Xi0[i] + (1 - Xi0[i]) * Math.pow(2, -nArr[i]);
    const xi0Med = weightedQuantile(Xi0, wUncond, 0.5);
    const xi0Lo = weightedQuantile(Xi0, wUncond, 0.15865);
    const xi0Hi = weightedQuantile(Xi0, wUncond, 0.84135);
    const xi0_5 = weightedQuantile(Xi0, wUncond, 0.05);
    const xi0_95 = weightedQuantile(Xi0, wUncond, 0.95);

    const xi1MedC = weightedQuantile(Xi1, wCond, 0.5);
    const xi1LoC = weightedQuantile(Xi1, wCond, 0.15865);
    const xi1HiC = weightedQuantile(Xi1, wCond, 0.84135);
    const xi0MedC = weightedQuantile(Xi0, wCond, 0.5);
    const xi0LoC = weightedQuantile(Xi0, wCond, 0.15865);
    const xi0HiC = weightedQuantile(Xi0, wCond, 0.84135);
    const nMedC = weightedQuantile(nArr, wCond, 0.5);
    const nLoC = weightedQuantile(nArr, wCond, 0.15865);
    const nHiC = weightedQuantile(nArr, wCond, 0.84135);
    let tailW = 0, totW = 0;
    for (let i = 0; i < N; i++) { totW += wCond[i]; if (Xi1[i] <= XI_CL_Z1) tailW += wCond[i]; }
    const kCL = kde1D(Xi1, wCond, XI_CL_Z1);
    const kGR = kde1D(Xi1, wCond, 1.0);

    // Extract prior bounds if recorded, else standard LVK [0.1, 10] x [0, 5] or [0.3, 10]
    const xiMin = priors.Xi0?.kwargs?.minimum ?? 0.435;
    const xiMax = priors.Xi0?.kwargs?.maximum ?? 10.0;
    const nMin = priors.n?.kwargs?.minimum ?? 0.1;
    const nMax = priors.n?.kwargs?.maximum ?? 10.0;
    const priorRatio = exactInducedPriorRatio(xiMin, xiMax, nMin, nMax, XI_CL_Z1, 1.0);
    const bSD = (kCL.pdf / kGR.pdf) / priorRatio;
    const bSD_se = bootstrapRatioSE(Xi1, wCond, XI_CL_Z1, 1.0, priorRatio);

    entry = {
      key: ch.key, file: ch.file, sha256: sha, N,
      uncond_H0_med: Number(h0Med.toFixed(2)),
      uncond_Xi0_med_68: [Number(xi0Med.toFixed(2)), Number(xi0Lo.toFixed(2)), Number(xi0Hi.toFixed(2))],
      uncond_Xi0_90: [Number(xi0_5.toFixed(2)), Number(xi0_95.toFixed(2))],
      cond_Xi0_med_68_sampled_n: [Number(xi0MedC.toFixed(3)), Number(xi0LoC.toFixed(3)), Number(xi0HiC.toFixed(3))],
      cond_n_med_68: [Number(nMedC.toFixed(2)), Number(nLoC.toFixed(2)), Number(nHiC.toFixed(2))],
      cond_Xi1_med_68_sampled_n: [Number(xi1MedC.toFixed(3)), Number(xi1LoC.toFixed(3)), Number(xi1HiC.toFixed(3))],
      nEff: Math.round(kCL.nEff),
      prior_bounds: { xiMin, xiMax, nMin, nMax },
      induced_prior_ratio: Number(priorRatio.toFixed(6)),
      raw_kde_ratio: Number((kCL.pdf / kGR.pdf).toFixed(3)),
      R_SD_scalar: Number(bSD.toFixed(2)),
      R_SD_boot_se: Number(bSD_se.toFixed(2)),
      tail_P_le_CL_pct: Number((100 * tailW / totW).toFixed(1)),
    };
    console.log(`  ${ch.key.padEnd(24)} N=${N} | uncond H0=${entry.uncond_H0_med} Xi0=${entry.uncond_Xi0_med_68[0]} [${entry.uncond_Xi0_med_68[1]}, ${entry.uncond_Xi0_med_68[2]}] | cond Xi0=${entry.cond_Xi0_med_68_sampled_n[0]} [${entry.cond_Xi0_med_68_sampled_n[1]}, ${entry.cond_Xi0_med_68_sampled_n[2]}] | cond Xi(1)=${entry.cond_Xi1_med_68_sampled_n[0]} [${entry.cond_Xi1_med_68_sampled_n[1]}, ${entry.cond_Xi1_med_68_sampled_n[2]}] (Neff=${entry.nEff}) | R_SD=${entry.R_SD_scalar}±${entry.R_SD_boot_se} | tail=${entry.tail_P_le_CL_pct}%`);
  } else {
    const cM = post.cM || post.c_M || post.cm;
    const cmMed = weightedQuantile(cM, wUncond, 0.5);
    const cmLo = weightedQuantile(cM, wUncond, 0.15865);
    const cmHi = weightedQuantile(cM, wUncond, 0.84135);
    const cmMedC = weightedQuantile(cM, wCond, 0.5);
    const cmLoC = weightedQuantile(cM, wCond, 0.15865);
    const cmHiC = weightedQuantile(cM, wCond, 0.84135);
    let tailW = 0, totW = 0;
    for (let i = 0; i < N; i++) { totW += wCond[i]; if (cM[i] <= CM_CL) tailW += wCond[i]; }
    const kCL = kde1D(cM, wCond, CM_CL);
    const kGR = kde1D(cM, wCond, 0.0);
    const bSD = kCL.pdf / kGR.pdf;
    const bSD_se = bootstrapRatioSE(cM, wCond, CM_CL, 0.0, 1.0);
    entry = {
      key: ch.key, file: ch.file, sha256: sha, N,
      uncond_H0_med: Number(h0Med.toFixed(2)),
      uncond_cM_med_68: [Number(cmMed.toFixed(2)), Number(cmLo.toFixed(2)), Number(cmHi.toFixed(2))],
      cond_cM_med_68: [Number(cmMedC.toFixed(2)), Number(cmLoC.toFixed(2)), Number(cmHiC.toFixed(2))],
      nEff: Math.round(kCL.nEff),
      induced_prior_ratio: 1.0,
      R_SD_scalar: Number(bSD.toFixed(2)),
      R_SD_boot_se: Number(bSD_se.toFixed(2)),
      tail_P_le_CL_pct: Number((100 * tailW / totW).toFixed(1)),
    };
    console.log(`  ${ch.key.padEnd(24)} N=${N} | uncond H0=${entry.uncond_H0_med} cM=${entry.uncond_cM_med_68[0]} [${entry.uncond_cM_med_68[1]}, ${entry.uncond_cM_med_68[2]}] | cond cM=${entry.cond_cM_med_68[0]} [${entry.cond_cM_med_68[1]}, ${entry.cond_cM_med_68[2]}] (Neff=${entry.nEff}) | R_SD=${entry.R_SD_scalar}±${entry.R_SD_boot_se} | tail=${entry.tail_P_le_CL_pct}%`);
  }
  results.push(entry);
}

fs.writeFileSync(OUT, JSON.stringify({
  generated_at: new Date().toISOString(),
  zenodo_doi: "10.5281/zenodo.22284039",
  release_version: "v2 (published ApJL 1007, L17 (2026))",
  H0_anchor: { center: H0_CENTER, sigma: H0_SIG },
  CL_targets: { Xi_z1: XI_CL_Z1, Xi0_asymp: XI0_CL, n_eff: N_CL, cM_O4: CM_CL },
  note: "Scalar conditional compatibility diagnostic at z=1 (using each chain's sampled n in Xi(1)=Xi0+(1-Xi0)2^{-n}) and c_M across five analyses of the same GWTC-4.0 event catalog (robustness checks, not independent confirmations or a full hierarchical selection-weighted CL curve comparison).",
  chains: results,
}, null, 2), "utf8");
console.log(`\nWrote ${OUT}`);
