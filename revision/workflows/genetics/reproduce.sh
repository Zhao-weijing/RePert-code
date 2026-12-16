#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if test -e work; then echo "Use a fresh directory without work/"; exit 1; fi
cp -R inputs work
python -B genetic_prediction.py fit work
python -B genetic_prediction.py score work
python -B single_genetic_holdout.py lock work
python -B single_genetic_holdout.py fit work
python -B single_genetic_holdout.py score work
