#!/usr/bin/env bash
# Score the frozen corpus under the specific BS1 GPU1 handoff from Ticket 039.
set -euo pipefail

if [[ "$#" != 3 && "$#" != 4 ]]; then
  echo "Usage: launch-bs1.sh SOURCE_ROOT NEW_OUTPUT_DIR FROZEN_PLAN [REVIEWED_RELEASE]" >&2
  exit 2
fi
src=$(realpath "$1")
output=$2
root=/millcreek/home/sunil/nyu-artifacts/science-dl
plan=$(realpath "$3")
recovery=${4:-"$root/ticket043/uuid-check-failure-release.json"}
lease_root="$root/scaling/device-leases"
host=bumbershoot1
uuid=GPU-d6f4515f-7164-b3ca-620a-ac9b718e9219
index=1
runtime="$root/scaling/runtimes/floodcity-peft-0.21.0-r1"

[[ "$(hostname -s)" == "$host" ]]
[[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$index")" == "$uuid" ]]
export PATH=/millcreek/home/sunil/.local/bin:$PATH
export CUDA_VISIBLE_DEVICES=$uuid OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT=$runtime PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$root/ticket013/inputs/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
mkdir "$output"
cp "$0" "$output/launch.sh"
cd "$src"
exec flock -xn "$lease_root/worker-$host-$uuid.lock" \
  uv run --no-sync --locked --with pyarrow==19.0.1 python - \
  "$plan" "$output" "$lease_root" "$host" "$uuid" "$recovery" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluate_fineweb_retention import read_bound_plan, run
from supervised_campaign import lease

plan, output, lease_root = map(Path, sys.argv[1:4])
host, uuid, recovery_path = sys.argv[4:]
entry = json.loads((lease_root / "leases.json").read_text()).get(f"{host}/{uuid}", {})
if entry.get("status") != "released":
    raise SystemExit("Waiting for a verified device release")
if entry.get("job") == "039/full-v1/independent/0":
    original_release = entry
elif entry.get("job") == "043/fineweb-retention":
    recovery = json.loads(Path(recovery_path).read_text())
    if recovery["released"] != entry or recovery["verified_gpu_uuid"] != uuid:
        raise SystemExit("Ticket 043 retry lacks exact release evidence")
    original_release = recovery["ticket039_release"]
else:
    raise SystemExit("Waiting for the specific successful Ticket 039 release")
if Path(f"/proc/{entry['pid']}").exists():
    raise SystemExit("Ticket 039 release PID is still live")
command = ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
if subprocess.check_output(command, text=True).strip():
    raise SystemExit("Assigned GPU has a live compute process")
read_bound_plan(plan)
with (output / "device-handoff.json").open("x") as stream:
    json.dump({"host": host, "uuid": uuid, "ticket039_release": original_release, "previous_lease": entry,
               "pid": os.getpid(), "compute_processes_clear": True}, stream, indent=2)
with lease(lease_root, {"host": host, "uuid": uuid}, "043/fineweb-retention"):
    run(plan, output / "qualification", qualify=True, expected_hostname=host, expected_uuid=uuid)
    run(plan, output / "full", qualify=False, expected_hostname=host, expected_uuid=uuid)
PY
