#!/usr/bin/env bash
# Score one matched FEVER intervention on the original FineWeb corpus.
set -euo pipefail

if [[ "$#" != 5 ]]; then
  echo 'Usage: launch-lora-bs1.sh FINEWEB_SOURCE NEW_OUTPUT PHYSICAL_INDEX SCORER_SOURCE ARM' >&2
  exit 2
fi
src=$(realpath "$1")
output=$2
index=$3
host=bumbershoot1
case "$index" in
  0) uuid=GPU-9d7d0333-b823-a27a-69fc-70ce1a017cb4; prior=043/fineweb-lora ;;
  1) uuid=GPU-d6f4515f-7164-b3ca-620a-ac9b718e9219; prior=043/fineweb-lora ;;
  2) uuid=GPU-f5853a3d-11f2-4eb8-a689-e62bc471e8dc; prior=043/fineweb-lora ;;
  3) uuid=GPU-f7e4ab6a-cbae-86d5-300c-d0acd872e784; prior=043/fineweb-lora ;;
  *) exit 2 ;;
esac
[[ "$(hostname -s)" == "$host" ]]
[[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$index")" == "$uuid" ]]
root=/millcreek/home/sunil/nyu-artifacts/science-dl
lease_root="$root/scaling/device-leases"
export PATH=/millcreek/home/sunil/.local/bin:$PATH
export CUDA_VISIBLE_DEVICES=$uuid OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="$root/scaling/runtimes/floodcity-peft-0.21.0-r1"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$root/ticket013/inputs/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$(realpath "$4"):$src"
cd "$src"
exec flock -xn "$lease_root/worker-$host-$uuid.lock" \
  uv run --no-sync --locked --with pyarrow==19.0.1 python - \
  "$output" "$lease_root" "$host" "$uuid" "$prior" "$5" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from evaluate_fineweb_matched import run, selected_checkpoint
from gate_evaluation import write_json
from supervised_campaign import lease

output, lease_root = map(Path, sys.argv[1:3])
host, uuid, prior, arm = sys.argv[3:]
entry = json.loads((lease_root / "leases.json").read_text()).get(f"{host}/{uuid}", {})
if entry.get("status") != "released" or entry.get("job") != prior:
    raise SystemExit("Waiting for the expected completed job's device release")
if Path(f"/proc/{entry['pid']}").exists():
    raise SystemExit("Previous release PID is still live")
command = ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
if subprocess.check_output(command, text=True).strip():
    raise SystemExit("Assigned GPU has a live compute process")
selected_checkpoint(arm)
output.mkdir()
write_json(output / "handoff.json", {"host": host, "uuid": uuid, "previous_lease": entry,
                                   "pid": os.getpid(), "arm": arm})
torch.set_num_threads(1)
with lease(lease_root, {"host": host, "uuid": uuid}, "043/fineweb-matched"):
    run(output, arm, host=host, uuid=uuid)
PY
