#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
results_dir=${1:-"$source_dir"}
mkdir -p -- "$results_dir"
cd -- "$results_dir"
python="$source_dir/.venv/bin/python"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv > gpu-targets.csv
"$python" "$source_dir/histogram_probe.py" >histogram.log 2>&1
for mode in triton histc bincount; do
    "$python" "$source_dir/graph_probe.py" "$mode" >"graph-$mode.log" 2>&1
done
"$python" -m pip freeze >requirements-resolved.txt
