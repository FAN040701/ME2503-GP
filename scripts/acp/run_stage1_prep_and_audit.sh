#!/usr/bin/env bash
# Stage 1 (1x5090 SPOT): Sync dev_lwz, run unit tests & verify_results, run Ext-0,
# prepare T-LESS dataset + sidecars + 30 CAD surfaces, cross-GPU verify bundled ckpt,
# run Ext-4 (cost benchmark), Ext-6 (T-LESS 30 CAD + synthetic geometric audit),
# and Ext-5 (stress tests on bundled 64-pt geometry checkpoints).
set -euo pipefail

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1

REPO="/mnt/afs/260010004/projects/ME2503-GP"
PY="/mnt/afs/260010004/envs/robotwin5090/bin/python"
export ME2503_DATA_ROOT="/mnt/afs/260010004/dataset/tless_me2503"
export ME2503_RUN_ROOT="/mnt/afs/260010004/data/me2503_runs"

AOSS_OUT="/mnt/data/tmp/me2503_gp/stage1_out"
mkdir -p "${AOSS_OUT}" "${ME2503_DATA_ROOT}" "${ME2503_RUN_ROOT}"
LOG="${AOSS_OUT}/stage1.log"
exec > >(tee "${LOG}") 2>&1

echo "=== STAGE 1 START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv

cd "${REPO}"
git config --global --add safe.directory "${REPO}"
for _try in 1 2 3 4 5; do
  if git -c http.version=HTTP/1.1 fetch origin dev_lwz; then break; fi
  echo "git fetch retry ${_try}..."
  sleep 3
done
git checkout dev_lwz
git pull --ff-only origin dev_lwz || git reset --hard origin/dev_lwz
echo "HEAD: $(git rev-parse HEAD)"

echo ">>> [1/8] Core verify_results & extension unit tests"
"${PY}" -m me2503_gp.verify_results
"${PY}" -m unittest discover -s tests -v

echo ">>> [2/8] Ext-0: Paired Bootstrap CIs & 30x30 Confusion on bundled 69 runs"
"${PY}" -m me2503_gp.ext.eval_stats --output-dir "${AOSS_OUT}/ext0_bundled"

echo ">>> [3/8] Download & prepare T-LESS depth archives (mirror-aware, SHA256-verified)"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
"${PY}" -m me2503_gp.ext.download_mirror --workers 8
if [ ! -f "${ME2503_DATA_ROOT}/processed/train/xyz.npy" ]; then
  "${PY}" -m me2503_gp.prepare --kind train --workers 12
fi
if [ ! -f "${ME2503_DATA_ROOT}/processed/test/xyz.npy" ]; then
  "${PY}" -m me2503_gp.prepare --kind test --workers 12
fi
for sp in train val test; do
  if [ ! -f "${ME2503_DATA_ROOT}/processed/${sp}/cc_fps.npy" ]; then
    "${PY}" -m me2503_gp.select --split "${sp}" --workers 12
  fi
done

echo ">>> [4/8] Prepare TSG-3D sidecars (2D-FPS rays, selector ablations, BOP poses, 30 CAD surfaces)"
"${PY}" -m me2503_gp.ext.prepare_ext --workers 12

echo ">>> [5/8] Re-run Ext-0 WITH real BOP visibility stratification"
"${PY}" -m me2503_gp.ext.eval_stats --output-dir "${AOSS_OUT}/ext0_with_visib"

echo ">>> [6/8] Cross-GPU parity check on bundled geometry64_seed17.pt (RTX 5090 FP32)"
"${PY}" -m me2503_gp.evaluate \
  --checkpoint checkpoints/geometry64_seed17.pt \
  --split test --device cuda:0 \
  --output "${AOSS_OUT}/parity_geometry64_seed17"

echo ">>> [7/8] Ext-4: End-to-end latency & storage benchmark"
"${PY}" -m me2503_gp.ext.benchmark_cost --device cuda:0 --out-dir "${AOSS_OUT}/ext4_cost"

echo ">>> [8/8] Ext-6: T-LESS 30 CAD geometric compatibility audit + CGES + synthetic audit & Ext-5 bundled stress"
"${PY}" -m me2503_gp.ext.geometric_audit --device cuda:0 --out-dir "${AOSS_OUT}/ext6_audit"
"${PY}" -m me2503_gp.ext.stress_tests --device cuda:0 --only geometry64 tri_ppf_local --out-dir "${AOSS_OUT}/ext5_bundled"

echo "=== STAGE 1 COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
ls -la "${AOSS_OUT}"
