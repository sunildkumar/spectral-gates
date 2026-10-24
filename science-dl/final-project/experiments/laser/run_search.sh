#!/usr/bin/env bash
# Edit this file before running, then commit it as the record of your command.
set -euo pipefail

if (( $# != 0 )); then
  printf 'This script takes no arguments. Edit the settings in run_search.sh.\n' >&2
  exit 2
fi

# Resolve paths from this file so it can be invoked from any working directory.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."

export CUDA_VISIBLE_DEVICES=0,1
export UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser"
export UV_CACHE_DIR="${TMPDIR:-/tmp}/nyu-final-project-uv-cache"
export UV_LINK_MODE=symlink
export PYTHONPYCACHEPREFIX="${TMPDIR:-/tmp}/nyu-final-project-pycache"
export HF_HOME="$PWD/.build/huggingface"
export HF_HUB_DISABLE_XET=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/nyu-final-project-matplotlib"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

# Use a new output directory for a new run.
# Resume the existing two-GPU run, evaluating the latest pending layers first.
exec uv run --project science-dl/final-project --locked --no-default-groups --group laser python \
  science-dl/final-project/experiments/laser/parallel_search.py \
  --data .build/laser/counterfact.json \
  --output .build/laser/parallel-sweep \
  --resume --layer-order descending \
  --batch-size 128 \
  --layers {0..27} \
  --projections gate_proj up_proj down_proj \
  --ranks 0.9 0.8 0.6 0.2 0.1 0.05 0.01
