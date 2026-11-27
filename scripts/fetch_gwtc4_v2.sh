#!/usr/bin/env bash
# Downloads the 5 official LVK GWTC-4.0 Zenodo v2 (ApJL 1007, L17 (2026))
# modified-GW-propagation posterior JSON chains (~145 MB total) from:
#   https://doi.org/10.5281/zenodo.22284039
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT}/data/gwtc4_v2"
mkdir -p "${OUT_DIR}"

BASE_URL="https://zenodo.org/api/records/22284039/files"
FILES=(
  "label_result_icarogw_PROD_dark_Xi0CDM_multipop_eps1.json"
  "label_result_icarogw_PROD_dark_cMCDM_multipop_eps1.json"
  "label_result_icarogw_PROD_spectral_Xi0CDM_multipop.json"
  "label_result_gwcosmo_PROD_dark_Xi0CDM_multipop_eps1.json"
  "label_result_gwcosmo_PROD_dark_cMCDM_multipop_eps1.json"
)

for f in "${FILES[@]}"; do
  dest="${OUT_DIR}/${f}"
  if [[ -f "${dest}" ]]; then
    echo "Already present: ${f}"
  else
    echo "Downloading ${f} ..."
    curl -fL --progress-bar "${BASE_URL}/${f}/content" -o "${dest}"
  fi
done

echo "Done. Re-run the GWTC-4.0 v2 audit with:"
echo "  node scripts/verify_gwtc4_v2_audit.mjs"
