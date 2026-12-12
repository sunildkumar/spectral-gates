#!/usr/bin/env bash
# Run this from the frozen copy accompanying evaluate.py.
set -euo pipefail

root=/millcreek/home/sunil/nyu-artifacts/science-dl
source_dir=$(cd "$(dirname "$0")" && pwd)
shard=$1
device=$2
output=$3
host=$(hostname -s)
[[ "$device" =~ ^[0-3]$ ]]
case "$host" in
    bumbershoot1)
        [[ "$shard" =~ ^[0-3]$ && $# == 3 ]]
        report=()
        ;;
    floodcity)
        [[ "$shard" =~ ^[4-7]$ && $# == 4 && "$4" =~ ^[0-9a-f]{64}$ ]]
        report=(--report-4b "$4")
        ;;
    *)
        exit 2
        ;;
esac
uuid=$(nvidia-smi -i "$device" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" =~ ^GPU-[[:xdigit:]-]+$ ]]
exec 9>>"$root/scaling/device-leases/worker-$host-$uuid.lock"
flock --exclusive --nonblock 9

cd "$root/ticket036/source-1.7b-3d30923-r2"
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="$root/scaling/runtimes/floodcity-peft-0.21.0-r1"
export UV_CACHE_DIR=/tmp/sunil-sdl-unseen-uv
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$root/ticket013/inputs/huggingface"
export HF_DATASETS_CACHE=/tmp/sunil-sdl-unseen-datasets
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="$uuid"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

mkdir "$output"
uv run --no-sync --locked --with lm-eval==0.4.12 python -u "$source_dir/evaluate.py" \
    --worker "$shard" --device "$device" --output "$output" "${report[@]}"
