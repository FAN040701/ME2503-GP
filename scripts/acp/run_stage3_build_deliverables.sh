#!/usr/bin/env bash
# Stage 3 Deliverables Builder (runs remotely on lwz ACP SPOT):
#   1. Compiles ME2503_TSG3D_Final_Report.tex -> PDF (pdflatex or static tectonic)
#   2. Builds 16-slide ME2503_TSG3D_Final_Presentation.pptx via python-pptx
#   3. Renders every PDF page (and PPTX slides if soffice present) to PNG for visual audit
set -euo pipefail

REPO="/mnt/afs/260010004/projects/ME2503-GP"
PY="/mnt/afs/260010004/envs/robotwin5090/bin/python"
PKG_DIR="/mnt/afs/260010004/tmp/deliverables_pkgs"
AOSS_OUT="/mnt/data/tmp/me2503_gp/stage3_deliverables"
mkdir -p "${AOSS_OUT}/pdf_pages" "${AOSS_OUT}/ppt_slides" "${PKG_DIR}" /mnt/afs/260010004/tmp/tectonic_cache

LOG="${AOSS_OUT}/build.log"
exec > >(tee "${LOG}") 2>&1

echo "=== STAGE 3 DELIVERABLES BUILD START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) ==="

cd "${REPO}"
git config --global --add safe.directory "${REPO}"
rm -f "${REPO}/.git/index.lock" || true
for _try in 1 2 3 4 5; do
  if git -c http.version=HTTP/1.1 fetch origin dev_lwz; then break; fi
  sleep 3
done
git checkout dev_lwz
git pull --ff-only origin dev_lwz || git reset --hard origin/dev_lwz
echo "HEAD: $(git rev-parse HEAD)"

echo ">>> [1/4] Checking python-pptx & PyMuPDF"
if ! PYTHONPATH="${PKG_DIR}" "${PY}" -c "import pptx, fitz" 2>/dev/null; then
  "${PY}" -m pip install --no-cache-dir --target "${PKG_DIR}" \
    -i https://pypi.tuna.tsinghua.edu.cn/simple python-pptx PyMuPDF
fi

echo ">>> [2/4] Building 16-slide PPTX"
PYTHONPATH="${PKG_DIR}" "${PY}" deliverables/ppt/build_presentation.py \
  --repo-root "${REPO}" \
  --out "${AOSS_OUT}/ME2503_TSG3D_Final_Presentation.pptx"

echo ">>> [3/4] Compiling Final Report LaTeX -> PDF"
cd "${REPO}/deliverables/report"
if command -v pdflatex >/dev/null 2>&1; then
  echo "Using system pdflatex"
  pdflatex -interaction=nonstopmode -halt-on-error ME2503_TSG3D_Final_Report.tex
  pdflatex -interaction=nonstopmode -halt-on-error ME2503_TSG3D_Final_Report.tex
else
  echo "Using static tectonic + pre-warmed cache from AOSS"
  cp /mnt/data/tmp/me2503_gp/tools/tectonic /tmp/tectonic
  chmod +x /tmp/tectonic
  mkdir -p /tmp/xdg_cache
  if [[ -f /mnt/data/tmp/me2503_gp/tools/tectonic_cache.tar.gz ]]; then
    tar -xzf /mnt/data/tmp/me2503_gp/tools/tectonic_cache.tar.gz -C /tmp/xdg_cache
  fi
  # Also merge any previously downloaded files from AFS cache
  if [[ -d /mnt/afs/260010004/tmp/tectonic_cache/Tectonic ]]; then
    cp -rn /mnt/afs/260010004/tmp/tectonic_cache/Tectonic/* /tmp/xdg_cache/tectonic/ 2>/dev/null || true
  fi
  export XDG_CACHE_HOME="/tmp/xdg_cache"
  /tmp/tectonic --keep-logs ME2503_TSG3D_Final_Report.tex
fi
cp -f ME2503_TSG3D_Final_Report.pdf "${AOSS_OUT}/ME2503_TSG3D_Final_Report.pdf"

echo ">>> [4/4] Rendering PDF pages (and PPTX if soffice available) to PNG for visual audit"
PYTHONPATH="${PKG_DIR}" "${PY}" - <<'PYEOF'
import fitz
from pathlib import Path

pdf_path = Path("/mnt/data/tmp/me2503_gp/stage3_deliverables/ME2503_TSG3D_Final_Report.pdf")
out_dir = Path("/mnt/data/tmp/me2503_gp/stage3_deliverables/pdf_pages")
doc = fitz.open(str(pdf_path))
print(f"PDF page count: {len(doc)}")
for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=160)
    pix.save(str(out_dir / f"page_{i+1:02d}.png"))
PYEOF

if command -v soffice >/dev/null 2>&1 || command -v libreoffice >/dev/null 2>&1; then
  SOF=$(command -v soffice || command -v libreoffice)
  "${SOF}" --headless --convert-to pdf --outdir /tmp "${AOSS_OUT}/ME2503_TSG3D_Final_Presentation.pptx"
  PYTHONPATH="${PKG_DIR}" "${PY}" - <<'PYEOF'
import fitz
from pathlib import Path
doc = fitz.open("/tmp/ME2503_TSG3D_Final_Presentation.pdf")
out_dir = Path("/mnt/data/tmp/me2503_gp/stage3_deliverables/ppt_slides")
print(f"PPTX slide count: {len(doc)}")
for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=150)
    pix.save(str(out_dir / f"slide_{i+1:02d}.png"))
PYEOF
else
  echo "soffice not installed in container; skipping PPTX-to-PNG conversion"
fi

echo "=== STAGE 3 DELIVERABLES BUILD COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
ls -lh "${AOSS_OUT}" "${AOSS_OUT}/pdf_pages"
