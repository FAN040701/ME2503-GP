#!/usr/bin/env bash
# Parameterized 1-GPU SPOT shard runner for Stage 2.
# Pass SHARD_NAME and SHARD_GROUPS (comma-separated) via ACP --env.
set -euo pipefail

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1

SHARD_NAME="${SHARD_NAME:-shard}"
SHARD_GROUPS="${SHARD_GROUPS:-dense_ref_xyz}"
SHARD_SLICE="${SHARD_SLICE:-}"

REPO="/mnt/afs/260010004/projects/ME2503-GP"
PY="/mnt/afs/260010004/envs/robotwin5090/bin/python"
export ME2503_DATA_ROOT="/mnt/afs/260010004/dataset/tless_me2503"
export ME2503_RUN_ROOT="/mnt/afs/260010004/data/me2503_runs"

AOSS_OUT="/mnt/data/tmp/me2503_gp/stage2_shards/${SHARD_NAME}"
mkdir -p "${AOSS_OUT}"
LOG="${AOSS_OUT}/${SHARD_NAME}.log"
exec > >(tee "${LOG}") 2>&1

echo "=== STAGE 2 SHARD [${SHARD_NAME}] GROUPS=[${SHARD_GROUPS}] START $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv

cd "${REPO}"
git config --global --add safe.directory "${REPO}"
# Cross-node atomic mkdir lock on AFS (flock is node-local on distributed FS)
LOCKDIR="/mnt/afs/260010004/tmp/me2503_git_lockdir"
mkdir -p "$(dirname "${LOCKDIR}")"
_got_lock=0
for _w in $(seq 1 60); do
  if mkdir "${LOCKDIR}" 2>/dev/null; then
    _got_lock=1
    break
  fi
  # Break stale lock older than 90 seconds
  if [[ -d "${LOCKDIR}" ]] && [[ $(( $(date +%s) - $(stat -c %Y "${LOCKDIR}" 2>/dev/null || echo 0) )) -gt 90 ]]; then
    rmdir "${LOCKDIR}" 2>/dev/null || true
  fi
  sleep 2
done
if [[ "${_got_lock}" -eq 1 ]]; then
  trap 'rmdir "${LOCKDIR}" 2>/dev/null || true' EXIT
  # Clean any stale git index.lock left by a previously preempted pod
  if [[ -f "${REPO}/.git/index.lock" ]]; then
    rm -f "${REPO}/.git/index.lock"
  fi
  for _try in 1 2 3 4 5; do
    if git -c http.version=HTTP/1.1 fetch origin dev_lwz; then break; fi
    sleep 3
  done
  git checkout dev_lwz
  git pull --ff-only origin dev_lwz || git reset --hard origin/dev_lwz
  rmdir "${LOCKDIR}" 2>/dev/null || true
  trap - EXIT
fi
echo "HEAD: $(git rev-parse HEAD)"

IFS=',' read -ra GRP_ARR <<< "${SHARD_GROUPS}"
for grp in "${GRP_ARR[@]}"; do
  echo ">>> Running group: ${grp} (slice=${SHARD_SLICE:-all})"
  if [[ -n "${SHARD_SLICE}" ]]; then
    "${PY}" -m me2503_gp.ext.run_ext_4gpu --group "${grp}" --slice "${SHARD_SLICE}" --out-dir "${AOSS_OUT}/${grp}"
  else
    "${PY}" -m me2503_gp.ext.run_ext_4gpu --group "${grp}" --out-dir "${AOSS_OUT}/${grp}"
  fi
done

echo "=== STAGE 2 SHARD [${SHARD_NAME}] COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
