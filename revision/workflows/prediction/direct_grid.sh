#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run(){
 local b=$1 w=$2 count=$3
 python -u direct_calibration.py train "$FF" "$b" . "$w" "$count" >"direct-$b-$w.log" 2>&1
}
pids=()
for b in 3 4; do for w in 0 1 2; do run $b $w 3 & pids+=($!);done;done
run 2 0 1 & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done
python -u direct_calibration.py select "$FF" . |tee direct_selected.log

