#!/usr/bin/env bash
# Start a new fit using the pinned splits and three public source files.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
raw=$(cd "${1:?Supply a folder of public input files}" && pwd -P)
dest=${2:?Specify a new experiment folder}
mkdir "$dest"
cd "$dest"
mkdir inputs code
cp -R "$src"/inputs/. inputs/
cp -R "$src"/upstream "$src"/*.py "$src"/run.sh code/
for file in GSM4150378_sciPlex3_pData.txt.gz GSM4150378_sciPlex3_A549_MCF7_K562_hashTable_metadata.txt.gz sciplex3.h5ad; do
    test -s "$raw/$file" || { echo "Missing $file"; exit 1; }
    ln -s "$raw/$file" "inputs/$file"
done
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python3 -B code/prepare.py . freeze
for line in A549 K562 MCF7; do
    python3 -B code/prepare.py . development --line "$line"
done
bash code/run.sh "$PWD"
python3 -B code/diagnose.py .
