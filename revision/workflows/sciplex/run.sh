#!/usr/bin/env bash
set -euo pipefail
root="$(cd "${1:?Specify the experiment root}" && pwd -P)"
cd "$root"

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
cells=(A549 K562 MCF7)
seeds=(42 2025 3407)
python_fit=(python3 -B code/fit.py .)
mkdir -p logs

wait_all() {
    local failed=0
    for p in "$@"; do
        wait "$p" || failed=1
    done
    return "$failed"
}

echo "Cross-fitting ReCA targets $(date -u --iso-8601=seconds)"
pids=()
for line in "${cells[@]}"; do
    [[ -f "prepared/$line/development_complete.json" ]]
    if [[ ! -f "targets/$line/targets_complete.json" ]]; then
        "${python_fit[@]}" targets --line "$line" >"logs/targets_$line.log" 2>&1 &
        pids+=("$!")
    fi
done
wait_all "${pids[@]}"

echo "Fitting chemCPA comparisons $(date -u --iso-8601=seconds)"
pids=()
for line in "${cells[@]}"; do
    for seed in "${seeds[@]}"; do
        if [[ ! -f "fit/$line/$seed/ReCA+Residual.json" ]]; then
            "${python_fit[@]}" train --line "$line" --seed "$seed" >"logs/fit_${line}_$seed.log" 2>&1 &
            pids+=("$!")
        fi
    done
done
wait_all "${pids[@]}"

if [[ ! -f fit/fit_complete.json ]]; then
    "${python_fit[@]}" freeze --scoring-script code/score.py
fi
echo "All checkpoints frozen before reading test profiles $(date -u --iso-8601=seconds)"
pids=()
for line in "${cells[@]}"; do
    if [[ ! -f "prepared/$line/test_complete.json" ]]; then
        python3 -B code/prepare.py . test --line "$line" >"logs/test_prepare_$line.log" 2>&1 &
        pids+=("$!")
    fi
done
wait_all "${pids[@]}"
if [[ ! -f results/score_complete.json ]]; then
    python3 -B code/score.py . | tee logs/score.log
fi
echo "Path B evaluation complete $(date -u --iso-8601=seconds)"
