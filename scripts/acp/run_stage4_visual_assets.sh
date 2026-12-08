#!/usr/bin/env bash
# Stage 4 Supplementary Qualitative Visualizations & Method Overview Assets
# Runs remotely on lwz ACP SPOT GPU (1x 5090 SPOT, ~1-2 min).
set -euo pipefail

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1

REPO="/mnt/afs/260010004/projects/ME2503-GP"
PY="/mnt/afs/260010004/envs/robotwin5090/bin/python"
export ME2503_DATA_ROOT="/mnt/afs/260010004/dataset/tless_me2503"
export ME2503_RUN_ROOT="/mnt/afs/260010004/data/me2503_runs"

AOSS_OUT="/mnt/data/tmp/me2503_gp/stage4_visual_assets"
mkdir -p "${AOSS_OUT}/assets"
LOG="${AOSS_OUT}/render.log"
exec > >(tee "${LOG}") 2>&1

echo "=== STAGE 4 VISUAL ASSETS RENDER START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) ==="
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

echo ">>> Generating qualitative figures & standalone visual assets (ONLY=${ONLY_FIGS:-all})..."
if [[ -n "${ONLY_FIGS:-}" ]]; then
  # shellcheck disable=SC2086
  "${PY}" -m me2503_gp.ext.make_qualitative_figs \
    --ext-dir "${REPO}/results/ext" \
    --out-dir "${AOSS_OUT}" \
    --only ${ONLY_FIGS}
else
  "${PY}" -m me2503_gp.ext.make_qualitative_figs \
    --ext-dir "${REPO}/results/ext" \
    --out-dir "${AOSS_OUT}"
fi

echo "=== STAGE 4 VISUAL ASSETS RENDER COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
ls -lh "${AOSS_OUT}" "${AOSS_OUT}/assets"
