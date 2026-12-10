#!/usr/bin/env bash
set -euo pipefail
seed=${1:?expected a training seed}
recipe=${2:?expected cell_noise or cell_noise_occlusion}
case "$seed" in 17|42|73) ;; *) exit 2 ;; esac
case "$recipe" in cell_noise|cell_noise_occlusion|cell_crop25_strong|cell_crop25_light|cell_crop50_light) ;; *) exit 2 ;; esac
: "${ME2503_DATA_ROOT:?set the data directory}" "${ME2503_RUN_ROOT:?set the run directory}"
cd "$(dirname "$0")/../.."
py=${PYTHON:-python}
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
if [[ "$recipe" == cell_noise_occlusion && "$seed" == 17 ]]; then
  "$py" -m experiments.occlusion_k64.check_crop
fi
"$py" -m me2503_gp.train --model tri_ppf_local --method cc_fps --budget 64 \
  --seed "$seed" --epochs 240 --batch-size 128 --device cuda:0 --recipe "$recipe"
dir="$ME2503_RUN_ROOT/$recipe/tri_ppf_local/cc_fps/k64/seed$seed"
for split in val test; do
  "$py" -m me2503_gp.evaluate --checkpoint "$dir/best.pt" --split "$split" \
    --device cuda:0 --output "$dir/$split.json"
done
