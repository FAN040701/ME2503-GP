#!/usr/bin/env bash
# Stage 5 Oral-Grade Figure Pipeline (runs remotely on lwz ACP SPOT):
#   1. Ensures LibreOffice (`soffice`), TeX Gyre Termes / STIX serif fonts, python-pptx & PyMuPDF
#   2. Builds 4 native editable `.pptx` figures (Fig 1-4) -> LibreOffice PDF -> white-cropped PDF + 300-DPI PNG
#   3. Builds 3 upgraded Oral serif quantitative figures (Fig 5-7) at exact 6.75-in double-column width
set -euo pipefail

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1

REPO="/mnt/afs/260010004/projects/ME2503-GP"
PY="/mnt/afs/260010004/envs/robotwin5090/bin/python"
PKG_DIR="/mnt/afs/260010004/tmp/deliverables_pkgs"
export ME2503_DATA_ROOT="/mnt/afs/260010004/dataset/tless_me2503"
export ME2503_RUN_ROOT="/mnt/afs/260010004/data/me2503_runs"

AOSS_OUT="/mnt/data/tmp/me2503_gp/stage5_oral_figures"
mkdir -p "${AOSS_OUT}/ppt" "${PKG_DIR}"
LOG="${AOSS_OUT}/build.log"
exec > >(tee "${LOG}") 2>&1

echo "=== STAGE 5 ORAL FIGURES START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

cd "${REPO}"
git config --global --add safe.directory "${REPO}"
rm -f "${REPO}/.git/index.lock" || true
for _try in 1 2 3 4 5; do
  if timeout 25 git -c http.version=HTTP/1.1 fetch origin dev_lwz; then break; fi
  sleep 2
done
git checkout dev_lwz
git pull --ff-only origin dev_lwz || git reset --hard origin/dev_lwz
echo "HEAD: $(git rev-parse HEAD)"

echo ">>> [1/4] Checking python-pptx & PyMuPDF"
if ! PYTHONPATH="${PKG_DIR}" "${PY}" -c "import pptx, fitz" 2>/dev/null; then
  "${PY}" -m pip install --no-cache-dir --target "${PKG_DIR}" \
    -i https://pypi.tuna.tsinghua.edu.cn/simple python-pptx PyMuPDF
fi

echo ">>> [2/4] Ensuring LibreOffice (soffice) + TeX Gyre Termes / STIX serif fonts + poppler-utils"
NEED_APT=0
command -v soffice >/dev/null 2>&1 || NEED_APT=1
fc-list : family 2>/dev/null | grep -qi "TeX Gyre Termes" || NEED_APT=1
if [[ "${NEED_APT}" == "1" ]]; then
  echo "Installing libreoffice-impress, fonts-texgyre, fonts-stix, poppler-utils..."
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    libreoffice-impress libreoffice-common fonts-texgyre fonts-stix fonts-liberation poppler-utils
  fc-cache -f || true
fi
echo "soffice: $(command -v soffice || echo MISSING)"
echo "pdfcrop: $(command -v pdfcrop || echo 'fallback-pymupdf')"
fc-list : family | grep -iE "Termes|STIX|Liberation Serif" | sort -u | head -n 10 || true

echo ">>> [3/4] Building 4 native PPTX Oral figures -> LibreOffice PDF -> white-cropped PDF + PNG"
PYTHONPATH="${PKG_DIR}:${REPO}" "${PY}" -m me2503_gp.ext.build_oral_pptx_figures \
  --ext-dir "${REPO}/results/ext" \
  --illus-dir "${REPO}/figures/oral/illustrations" \
  --cases-json "${REPO}/figures/ext/qualitative_cases.json" \
  --out-dir "${AOSS_OUT}" \
  --setup-fontconfig

echo ">>> [4/4] Building 3 upgraded Oral quantitative serif figures (6.75 in print width)"
PYTHONPATH="${PKG_DIR}:${REPO}" "${PY}" -m me2503_gp.ext.make_oral_quant_figs \
  --ext-dir "${REPO}/results/ext" \
  --out-dir "${AOSS_OUT}"

echo "=== STAGE 5 ORAL FIGURES COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
ls -lh "${AOSS_OUT}" "${AOSS_OUT}/ppt"
