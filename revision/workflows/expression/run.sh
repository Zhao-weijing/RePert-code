#!/usr/bin/env bash
set -euo pipefail
root="$(cd "${1:?Specify the experiment root}" && pwd -P)"
cd "$root"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"
mkdir -p logs run01

trainer=(python3 -B code/fit.py prepared/fit_data.npz run01)
if [[ ! -f run01/compound_folds.json ]]; then
    "${trainer[@]}" assign
fi

echo "OOF fold fitting $(date -u --iso-8601=seconds)"
pids=()
for fold in 0 1 2 3 4; do
    if [[ ! -f "run01/fold_$fold.json" ]]; then
        "${trainer[@]}" fold --fold "$fold" >"logs/fold_$fold.log" 2>&1 &
        pids+=("$!")
    fi
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo 'One or more training folds failed. See logs/fold_*.log.' >&2
    exit 1
fi

if [[ ! -f run01/fit_complete.json ]]; then
    "${trainer[@]}" finish --score-code code/score.py | tee logs/final_fit.log
fi
echo "Estimator freeze passed $(date -u --iso-8601=seconds)"

if [[ ! -f prepared/score_materialized.json ]]; then
    python3 -B code/prepare.py score . --fit-run run01 | tee logs/score_materialize.log
fi
if [[ ! -f results/score_complete.json ]]; then
    python3 -B code/score.py . run01 results | tee logs/score.log
fi
echo "Scoring complete $(date -u --iso-8601=seconds)"
