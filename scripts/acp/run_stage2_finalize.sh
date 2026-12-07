#!/usr/bin/env bash
# Stage 2 Finalize (1xH100 SPOT, ~5 min): Aggregate all completed Stage 2 runs,
# execute full Ext-5 stress tests across all trained models, run unified 135-run
# Ext-0 Paired Bootstrap sufficiency audit, and render all report figures.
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
LOG="${AOSS_OUT}/finalize.log"
exec > >(tee "${LOG}") 2>&1

echo "=== STAGE 2 FINALIZE START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv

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

echo ">>> [1/4] Aggregating all completed extension runs"
"${PY}" -m me2503_gp.ext.run_ext_4gpu --aggregate-only --out-dir "${AOSS_OUT}/ext_runs"

echo ">>> [2/4] Ext-5: Full stress tests across bundled + all newly trained extension checkpoints"
if [[ -f "${AOSS_OUT}/ext5_full/ext5_stress_tests.json" && "${FORCE_EXT5:-0}" != "1" ]]; then
  echo "Skipping Ext-5 (already complete at ${AOSS_OUT}/ext5_full/ext5_stress_tests.json)"
else
  "${PY}" -m me2503_gp.ext.stress_tests --device cuda:0 --out-dir "${AOSS_OUT}/ext5_full"
fi

echo ">>> [3/4] Unified Ext-0 Paired Bootstrap Sufficiency Audit (all runs vs P_512 & P_all)"
if [[ -f "${AOSS_OUT}/ext0_unified/ext0_stats.json" && "${FORCE_EXT0:-0}" != "1" ]]; then
  echo "Skipping Ext-0 (already complete at ${AOSS_OUT}/ext0_unified/ext0_stats.json)"
else
  "${PY}" -m me2503_gp.ext.eval_stats \
    --extra-metrics "${AOSS_OUT}/ext_runs/ext_test_metrics.json" \
    --extra-preds "${AOSS_OUT}/ext_runs/ext_test_predictions.npz" \
    --output-dir "${AOSS_OUT}/ext0_unified"
fi

echo ">>> [4/4] Render all publication-quality figures (PDF + PNG)"
"${PY}" -m me2503_gp.ext.make_report_figs \
  --stage1-dir "/mnt/data/tmp/me2503_gp/stage1_out" \
  --stage2-dir "${AOSS_OUT}" \
  --fig-dir "${AOSS_OUT}/figs"

echo "=== STAGE 2 FINALIZE COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
ls -la "${AOSS_OUT}" "${AOSS_OUT}/ext_runs" "${AOSS_OUT}/ext0_unified" "${AOSS_OUT}/figs"
