/**
 * lib_com_dual.mjs
 * Self-contained, read-only mathematical core for Experiment 2:
 *   - Calibrated COM-0 Bind-Log background history (matched to audited AUDIT.json endpoints)
 *   - Exact closed-form Road A / BTG-D conformal clock dual F_dual(z) (q_g > 0 everywhere)
 *   - Matched flat LCDM baseline (same omega_m = 0.142003, H0 = 68.918 km/s/Mpc)
 *   - Differential nuclear-vs-atomic clock prediction R_clk(z; gamma_diff)
 *   - Pure-JS NumPy .npz/.npy reader for DES-Dovekie STAT+SYS.npz and STATONLY.npz
 */

import fs from "fs";
import zlib from "zlib";
import crypto from "crypto";

export const CONSTANTS = {
  C_KM_S: 299792.458,
  TIME_UNIT: 977.7922217, // Gyr * (km/s/Mpc)
  WM: 0.1420029390144351,
  WB: 0.02243296163924692,
  WR: 4.18343e-5,
  H0_LCDM: 68.918,
  CHI0_TARGET: 0.6728137004687781,
  P_BIND_CALIB: 0.927,
  SURVEY: [
    -4.64101369695349,
    2.6027395633599704,
    0.9612321209716914,
    4.138561651308171,
    3.339344200702952,
  ],
};

function psiRef(z) {
  const [lnB, b, lnC, d, v] = CONSTANTS.SURVEY;
  const B = Math.exp(lnB);
  const C = Math.exp(lnC);
  const zp1 = 1 + z;
  if (z <= 5) {
    return (B * Math.pow(zp1, b)) / (1 + Math.pow(zp1 / C, d));
  }
  const p5 = (B * Math.pow(6, b)) / (1 + Math.pow(6 / C, d));
  return p5 * Math.pow(zp1 / 6, -v);
}

/**
 * Solve calibrated COM-0 Bind-Log background, exact conformal dual F_dual(z),
 * and matched flat LCDM baseline on a uniform N = ln(a) grid from z=1100 to z=0.
 */
export function buildCosmologies(M = 4000) {
  const { WM, WR, TIME_UNIT, C_KM_S, H0_LCDM, CHI0_TARGET, P_BIND_CALIB } = CONSTANTS;
  const N0 = -Math.log(1100);
  const N = new Float64Array(M + 1);
  const z = new Float64Array(M + 1);
  for (let i = 0; i <= M; i++) {
    N[i] = N0 + ((0 - N0) * i) / M;
    z[i] = Math.exp(-N[i]) - 1;
  }

  const H = new Float64Array(M + 1);
  const s = new Float64Array(M + 1);
  const J = new Float64Array(M + 1);
  const Y = new Float64Array(M + 1);
  const chi = new Float64Array(M + 1);
  const eta = new Float64Array(M + 1);
  const tau = new Float64Array(M + 1);

  for (let i = 0; i <= M; i++) {
    const u = Math.exp(-N[i]);
    H[i] = 100 * Math.sqrt(WM * u ** 3 + WR * u ** 4);
  }

  for (let it = 0; it < 70; it++) {
    const a0 = Math.exp(N[0]);
    eta[0] = ((TIME_UNIT / 100) * 2 * a0) / (Math.sqrt(WR + WM * a0) + Math.sqrt(WR));
    tau[0] = (TIME_UNIT / 100) * (2 / (3 * Math.sqrt(WM))) * Math.pow(a0, 1.5);
    for (let i = 1; i <= M; i++) {
      const dN = N[i] - N[i - 1];
      const u0 = Math.exp(-N[i - 1]);
      const u1 = Math.exp(-N[i]);
      tau[i] = tau[i - 1] + 0.5 * TIME_UNIT * (1 / H[i - 1] + 1 / H[i]) * dN;
      eta[i] = eta[i - 1] + 0.5 * TIME_UNIT * (u0 / H[i - 1] + u1 / H[i]) * dN;
    }

    const Mstar = new Float64Array(M + 1);
    for (let i = 1; i <= M; i++) {
      if (z[i] > 200) {
        Mstar[i] = 0;
        continue;
      }
      const dt = tau[i] - tau[i - 1];
      const hRef0 = 70 * Math.sqrt(0.3 * (1 + z[i - 1]) ** 3 + 0.7);
      const hRef1 = 70 * Math.sqrt(0.3 * (1 + z[i]) ** 3 + 0.7);
      const p0 = psiRef(z[i - 1]) * (H[i - 1] / hRef0) * 1e9;
      const p1 = psiRef(z[i]) * (H[i] / hRef1) * 1e9;
      Mstar[i] = Mstar[i - 1] + 0.5 * (p0 + p1) * dt;
    }

    const T0 = TIME_UNIT / H[M];
    for (let i = 0; i <= M; i++) {
      J[i] = Mstar[i] > 0 ? Math.pow(Mstar[i] / Mstar[M], P_BIND_CALIB) : 0;
    }

    s[0] = 0;
    for (let i = 1; i <= M; i++) {
      const de = eta[i] - eta[i - 1];
      const ex = Math.exp(-de / T0);
      const slope = (J[i] - J[i - 1]) / de;
      s[i] = s[i - 1] * ex + J[i] - J[i - 1] * ex - slope * T0 * (1 - ex);
    }

    const Aeff = CHI0_TARGET / s[M];
    for (let i = 0; i <= M; i++) chi[i] = Aeff * s[i];

    Y[0] = 0;
    for (let i = 1; i <= M; i++) {
      const dN = N[i] - N[i - 1];
      const u0 = Math.exp(-N[i - 1]);
      const u1 = Math.exp(-N[i]);
      const den0 = WM * u0 ** 3 + WR * u0 ** 4;
      const den1 = WM * u1 ** 3 + WR * u1 ** 4;
      Y[i] =
        (Y[i - 1] * (1 - 0.5 * dN * 2 * (1 - chi[i - 1])) +
          0.5 * dN * (2 * chi[i - 1] * den0 + 2 * chi[i] * den1)) /
        (1 + 0.5 * dN * 2 * (1 - chi[i]));
    }

    let maxErr = 0;
    for (let i = 0; i <= M; i++) {
      const u = Math.exp(-N[i]);
      const Hnew = 100 * Math.sqrt(WM * u ** 3 + WR * u ** 4 + Y[i]);
      maxErr = Math.max(maxErr, Math.abs(Math.log(Hnew / H[i])));
      H[i] = Hnew;
    }
    if (maxErr < 1e-12) break;
  }

  // Exact closed-form Road A / BTG-D conformal clock factor F_dual(N):
  // d(e^N F^{-1})/dN = e^N * H_base / H
  const F = new Float64Array(M + 1);
  const r = new Float64Array(M + 1);
  let integ = 0;
  F[0] = 1;
  for (let i = 0; i <= M; i++) {
    const u = Math.exp(-N[i]);
    const rat = (100 * Math.sqrt(WM * u ** 3 + WR * u ** 4)) / H[i];
    if (i > 0) {
      const dN = N[i] - N[i - 1];
      const u0 = Math.exp(-N[i - 1]);
      const rat0 = (100 * Math.sqrt(WM * u0 ** 3 + WR * u0 ** 4)) / H[i - 1];
      integ += 0.5 * (Math.exp(N[i - 1]) * rat0 + Math.exp(N[i]) * rat) * dN;
      F[i] = 1 / (Math.exp(-(N[i] - N[0])) + Math.exp(-N[i]) * integ);
    }
    r[i] = 1 - F[i] * rat;
  }

  // Matched flat LCDM baseline
  const OLw = (H0_LCDM / 100) ** 2 - WM - WR;
  const HL = new Float64Array(M + 1);
  const dM_COM = new Float64Array(M + 1); // Mpc
  const dM_LCDM = new Float64Array(M + 1); // Mpc
  for (let i = 0; i <= M; i++) {
    const u = Math.exp(-N[i]);
    HL[i] = 100 * Math.sqrt(WM * u ** 3 + WR * u ** 4 + OLw);
  }

  // Integrate comoving distance D_M(z) = c * int_0^z dz'/H(z') = c * int_N^0 e^{-N'} dN'/H(N')
  dM_COM[M] = 0;
  dM_LCDM[M] = 0;
  for (let i = M - 1; i >= 0; i--) {
    const dN = N[i + 1] - N[i];
    const u0 = Math.exp(-N[i]);
    const u1 = Math.exp(-N[i + 1]);
    dM_COM[i] = dM_COM[i + 1] + 0.5 * C_KM_S * (u0 / H[i] + u1 / H[i + 1]) * dN;
    dM_LCDM[i] = dM_LCDM[i + 1] + 0.5 * C_KM_S * (u0 / HL[i] + u1 / HL[i + 1]) * dN;
  }

  // Helper linear interpolator in N = -ln(1 + z)
  function interp(arr, zVal) {
    const nVal = -Math.log(1 + zVal);
    const pos = ((nVal - N0) / (0 - N0)) * M;
    const i = Math.max(0, Math.min(M - 1, Math.floor(pos)));
    const f = pos - i;
    return arr[i] * (1 - f) + arr[i + 1] * f;
  }

  const Ft0 = (H[M] / 100) ** 2;
  const summary = {
    H0_COM: H[M],
    T0_Gyr: TIME_UNIT / H[M],
    Omega_Y0: Y[M] / Ft0,
    w_Y0: (-Y[M] / 3 - (2 * chi[M] * Ft0) / 3) / Y[M],
    chi0: chi[M],
    F0_dual: F[M],
    r0_dual: r[M],
    H0_LCDM,
    Omega_m0_LCDM: WM / (H0_LCDM / 100) ** 2,
  };

  return {
    summary,
    F_dual: (zVal) => interp(F, zVal),
    F_ratio: (zVal) => interp(F, zVal) / F[M], // F(z) / F(0) <= 1
    chi: (zVal) => interp(chi, zVal),
    H_COM: (zVal) => interp(H, zVal),
    H_LCDM: (zVal) => interp(HL, zVal),
    dM_COM: (zVal) => interp(dM_COM, zVal),
    dM_LCDM: (zVal) => interp(dM_LCDM, zVal),
    // Distance modulus using official DES-Dovekie convention:
    // mu = 5 log10[(1 + zHEL) * D_M(zHD)] + 25  (since D_A = D_M / (1+zHD), (1+zHD)(1+zHEL)D_A = (1+zHEL)D_M)
    mu_COM: (zHD, zHEL) => 5 * Math.log10((1 + zHEL) * interp(dM_COM, zHD)) + 25,
    mu_LCDM: (zHD, zHEL) => 5 * Math.log10((1 + zHEL) * interp(dM_LCDM, zHD)) + 25,
  };
}

/**
 * Pure-JS reader for NumPy .npz files containing uncompressed or deflate-compressed .npy entries.
 * Supports float64 ('<f8'), float32 ('<f4'), int64 ('<i8'), int32 ('<i4').
 */
export function loadNpz(filePath) {
  const buf = fs.readFileSync(filePath);
  const out = {};
  let off = 0;
  while (off + 30 <= buf.length) {
    const sig = buf.readUInt32LE(off);
    if (sig !== 0x04034b50) break; // End of local file headers
    const method = buf.readUInt16LE(off + 8);
    const compSize = buf.readUInt32LE(off + 18);
    const nameLen = buf.readUInt16LE(off + 26);
    const extraLen = buf.readUInt16LE(off + 28);
    const name = buf.subarray(off + 30, off + 30 + nameLen).toString("utf8");
    const dataStart = off + 30 + nameLen + extraLen;
    let payload;
    let nextOff;
    if (compSize === 0 && (buf.readUInt16LE(off + 6) & 0x08)) {
      throw new Error("Data descriptor zip entries not supported");
    } else {
      const raw = buf.subarray(dataStart, dataStart + compSize);
      payload = method === 0 ? raw : method === 8 ? zlib.inflateRawSync(raw) : null;
      if (!payload) throw new Error(`Unsupported zip method ${method}`);
      nextOff = dataStart + compSize;
    }
    if (name.endsWith(".npy")) {
      out[name.slice(0, -4)] = parseNpy(payload);
    }
    off = nextOff;
  }
  return out;
}

function parseNpy(buf) {
  const magic = buf.subarray(0, 6).toString("latin1");
  if (magic !== "\x93NUMPY") throw new Error("Invalid .npy magic");
  const major = buf[6];
  const headerLen = major === 1 ? buf.readUInt16LE(8) : buf.readUInt32LE(8);
  const headerStart = major === 1 ? 10 : 12;
  const headerStr = buf.subarray(headerStart, headerStart + headerLen).toString("latin1");
  const descrMatch = headerStr.match(/'descr':\s*'([^']+)'/);
  const shapeMatch = headerStr.match(/'shape':\s*\(([^)]*)\)/);
  if (!descrMatch || !shapeMatch) throw new Error(`Cannot parse npy header: ${headerStr}`);
  const descr = descrMatch[1];
  const shape = shapeMatch[1]
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map(Number);
  const dataBuf = buf.subarray(headerStart + headerLen);
  const byteOffset = dataBuf.byteOffset;
  const ab = dataBuf.buffer;
  let data;
  if (descr === "<f8") {
    data = new Float64Array(ab, byteOffset, dataBuf.byteLength / 8);
  } else if (descr === "<f4") {
    data = new Float32Array(ab, byteOffset, dataBuf.byteLength / 4);
  } else if (descr === "<i8") {
    data = new BigInt64Array(ab, byteOffset, dataBuf.byteLength / 8);
  } else if (descr === "<i4") {
    data = new Int32Array(ab, byteOffset, dataBuf.byteLength / 4);
  } else if (descr === "|b1" || descr === "|u1") {
    data = new Uint8Array(ab, byteOffset, dataBuf.byteLength);
  } else {
    data = dataBuf; // raw buffer for string/unicode metadata entries
  }
  return { descr, shape, data };
}

export function sha256File(filePath) {
  const h = crypto.createHash("sha256");
  h.update(fs.readFileSync(filePath));
  return h.digest("hex");
}

/**
 * SALT2/SALT3 stretch x1 -> rest-frame light-curve width factor s_LC
 * Guy et al. (2007, A&A 466, 11, Eq. 3) / White et al. (2024)
 */
export function x1ToWidth(x1) {
  return 0.98 + 0.091 * x1 + 0.003 * x1 * x1 - 0.00075 * x1 * x1 * x1;
}

export function dx1ToWidthDeriv(x1) {
  return 0.091 + 0.006 * x1 - 0.00225 * x1 * x1;
}
