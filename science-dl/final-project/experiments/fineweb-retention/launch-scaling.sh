#!/usr/bin/env bash
# Score a FineWeb shard on a released physical GPU with the pinned runtime.
set -euo pipefail

if [[ "$#" -lt 6 ]]; then
  echo "Usage: launch-scaling.sh SCORER_DIR PLAN OUTPUT HOST INDEX UUID [--qualify] ARMS..." >&2
  exit 2
fi
source_dir=$(realpath "$1")
plan=$(realpath "$2")
output=$3
host=$4
index=$5
uuid=$6
shift 6
root=/millcreek/home/sunil/nyu-artifacts/science-dl
core="$root/scaling/truthfulqa-tf-followup-2026-11-01/sources/1cedfd5eac9e42ccbf686baa1618ac9fd20dc56c"
lease_root="$root/scaling/device-leases"

[[ "$(hostname -s)" == "$host" ]]
[[ "$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
export PATH=/millcreek/home/sunil/.local/bin:$PATH
export UV_PROJECT_ENVIRONMENT="$root/scaling/runtimes/floodcity-peft-0.21.0-r1"
export CUDA_VISIBLE_DEVICES=$uuid PYTHONPATH=$core PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$core"
exec flock -xn "$lease_root/worker-$host-$uuid.lock" \
  uv run --no-sync --locked --with pyarrow==19.0.1 python \
  "$source_dir/evaluate_fineweb_scaling.py" run "$plan" "$output" "$host" "$uuid" "$@"
