#!/usr/bin/env bash
set -euo pipefail
: "${ME2503_DATA_ROOT:?Set ME2503_DATA_ROOT to the prepared T-LESS dataset}"
: "${ME2503_RUN_ROOT:?Set ME2503_RUN_ROOT to the output directory}"
case "${1:-}" in
  17|42|73) seed=$1 ;;
  *) echo "Expected seed 17, 42 or 73" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")/../.." && pwd)
cd "$here"
export PYTHONHASHSEED=0
exec "${PYTHON:-python}" -m me2503_gp.ext.train_ext --model tri_ppf_large_local --budget 64 \
  --input-mode metric_xyz --selector cc_fps --recipe cell_noise --batch-size 128 \
  --epochs 240 --device cuda:0 --seed "$seed"
