#!/usr/bin/env bash
# Stage 2 (4x5090 SPOT): Run all 69 controlled TSG-3D extension training runs
# (Tier 1 + Tier 2) across 4 GPUs, then run full Ext-5 stress tests & unified Ext-0
# Paired Bootstrap sufficiency evaluation against dense references P_512 / P_all.
set -euo pipefail

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1

REPO="/mnt/afs/260010004/projects/ME2503-GP"
PY="/mnt/afs/260010004/envs/robotwin5090/bin/python"
export ME2503_DATA_ROOT="/mnt/afs/260010004/dataset/tless_me2503"
export ME2503_RUN_ROOT="/mnt/afs/260010004/data/me2503_runs"

AOSS_OUT="/mnt/data/tmp/me2503_gp/stage2_out"
mkdir -p "${AOSS_OUT}"
LOG="${AOSS_OUT}/stage2.log"
exec > >(tee "${LOG}") 2>&1

echo "=== STAGE 2 START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) ==="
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

echo ">>> [1/3] Running all extension training jobs across visible GPUs (Tier 1 first, then Tier 2)"
"${PY}" -m me2503_gp.ext.run_ext_4gpu --tier tier1 --out-dir "${AOSS_OUT}/ext_runs"
"${PY}" -m me2503_gp.ext.run_ext_4gpu --tier tier2 --out-dir "${AOSS_OUT}/ext_runs"

echo ">>> [2/3] Ext-5: Full stress tests across bundled + newly trained extension checkpoints"
"${PY}" -m me2503_gp.ext.stress_tests --device cuda:0 --out-dir "${AOSS_OUT}/ext5_full"

echo ">>> [3/4] Unified Ext-0 Paired Bootstrap Sufficiency Audit (all 138 runs vs P_512 & P_all)"
"${PY}" -m me2503_gp.ext.eval_stats \
  --extra-metrics "${AOSS_OUT}/ext_runs/ext_test_metrics.json" \
  --extra-preds "${AOSS_OUT}/ext_runs/ext_test_predictions.npz" \
  --output-dir "${AOSS_OUT}/ext0_unified"

echo ">>> [4/4] Render all publication-quality figures from Stage 1 + Stage 2 verified outputs"
"${PY}" -m me2503_gp.ext.make_report_figs \
  --stage1-dir "/mnt/data/tmp/me2503_gp/stage1_out" \
  --stage2-dir "${AOSS_OUT}" \
  --fig-dir "${AOSS_OUT}/figs"

echo "=== STAGE 2 COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
ls -la "${AOSS_OUT}" "${AOSS_OUT}/ext_runs" "${AOSS_OUT}/ext0_unified" "${AOSS_OUT}/figs"
