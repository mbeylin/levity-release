/**
 * Portable path registry for levity-release.
 * Resolves all directories relative to the repository root so every script runs
 * cleanly on macOS or Linux without hardcoded host paths.
 */
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = path.resolve(HERE, "../..");
export const PAPER_DIR = path.join(REPO_ROOT, "paper");
export const FIGURES_DIR = path.join(PAPER_DIR, "figures");
export const SCRIPTS_DIR = path.join(REPO_ROOT, "scripts");
export const RECEIPTS_DIR = path.join(REPO_ROOT, "receipts");
export const DATA_DIR = path.join(REPO_ROOT, "data");
export const DES_DIR = path.join(DATA_DIR, "des_dovekie");
export const PANTHEON_DIR = path.join(DATA_DIR, "pantheon_plus");
export const BAO_DIR = path.join(DATA_DIR, "desi_bao_dr2");
export const UNION3_DIR = path.join(DATA_DIR, "union3");
export const GWTC4_V2_DIR = path.join(DATA_DIR, "gwtc4_v2");
export const NATIVE_CLASS_DIR = path.join(REPO_ROOT, "native_class");
