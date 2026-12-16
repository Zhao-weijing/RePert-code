#!/usr/bin/env bash
# Run from the CCI formal directory. A route job may be resumed from its seals.
set -euo pipefail
base=$1
route=$2
cd "$base/formal_20261127"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
# Install the training dependencies in the active environment.

wait_for_group() {
    local fail=0 pid
    for pid in "$@"; do
        wait "$pid" || fail=1
    done
    return "$fail"
}

jobs=()
python -u src/eb.py "$base" "$route" >"logs/route${route}_eb_calibrated.log" 2>&1 &
jobs+=("$!")
for budget in 1 2 3 4; do
    python -u src/estimators.py neural "$base" "$route" "$budget" >"logs/route${route}_${budget}R_neural_fit.log" 2>&1 &
    jobs+=("$!")
done
wait_for_group "${jobs[@]}"

jobs=()
for budget in 1 2 3 4; do
    (
        python -u src/estimators.py freeze "$base" "$route" "$budget"
        python -u src/predict.py "$base" "$route" "$budget"
    ) >"logs/route${route}_${budget}R_student.log" 2>&1 &
    jobs+=("$!")
done
wait_for_group "${jobs[@]}"
