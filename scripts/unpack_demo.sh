#!/usr/bin/env bash
# Unpack the MIMIC-IV-ED demo ZIP (open access) into data/raw/mimic-iv-ed-demo-2.2/.
# Safe to re-run. Never touches credentialed data directories.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${REPO_ROOT}/data/raw/mimic-iv-ed-demo-2.2"

shopt -s nullglob
CANDIDATES=("${REPO_ROOT}"/*mimic*ed*demo*.zip "${REPO_ROOT}"/*mimic*ed*demo*.ZIP)
shopt -u nullglob

if [ ${#CANDIDATES[@]} -eq 0 ]; then
  cat <<MSG
No MIMIC-IV-ED demo ZIP found in ${REPO_ROOT}.

Download it (open access, no credentials needed):
  https://physionet.org/content/mimic-iv-ed-demo/2.2/

Then drop the .zip in the project root and run:  make data-demo
MSG
  exit 1
fi

ZIP="${CANDIDATES[0]}"
echo "Unpacking $(basename "${ZIP}") -> ${DEST}"
mkdir -p "${DEST}"
unzip -q -o "${ZIP}" -d "${DEST}"

echo "Done. Files now present:"
find "${DEST}" -type f | sed "s|${REPO_ROOT}/||" | sort
