#!/usr/bin/env bash
# Run one matched placement or selected reference replay under the study's BS2 leases.
set -euo pipefail

index=$1
stage=$2
seed=${3:-}
host=bumbershoot2
root=/millcreek/home/sunil/nyu-artifacts/science-dl
campaign=$root/ticket041
leases=$root/scaling/device-leases
project=$(cd "$(dirname "$0")/../.." && pwd)
cd "$project"

case "$index" in
    0) uuid=GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6; predecessor=lora-r1 ;;
    1) uuid=GPU-78f61f97-3526-216d-f682-95adf299afe8; predecessor=lora-r8 ;;
    *) exit 1 ;;
esac
test "$(hostname -s)" = "$host"
test "$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)" = "$uuid"
case "$stage" in
    early-stop-v1) [[ "$seed" =~ ^(410[123]|independent|lora-r1)$ ]] ;;
    references-v1) ;;
    *) [[ "$seed" =~ ^410[123]$ ]] ;;
esac

exec 9>>"$leases/worker-$host-$uuid.lock"
flock -xn 9
exec 8>>"$leases/leases.lock"
flock -x 8
ledger=$(jq -ce --arg key "$host/$uuid" '.[$key] | select(.status=="released")' "$leases/leases.json")
job=$(jq -r .job <<< "$ledger")
pid=$(jq -r .pid <<< "$ledger")
if kill -0 "$pid" 2>/dev/null; then
    echo "Released ledger PID is still live: $pid" >&2
    exit 1
fi
case "$job" in
    "039/full-v1/$predecessor/0") test -s "$root/ticket039/full-v1/$predecessor/result.json" ;;
    "039/full-finetune/full-finetune"|"039/full-finetune/pilot-1")
        test -s "$root/ticket039/full-finetune-v3/${job##*/}/result.json"
        ;;
    041/*) ;;
    *) echo "Unexpected released lease: $job" >&2; exit 1 ;;
esac
occupied=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
if awk -F, -v uuid="$uuid" '$1 == uuid { busy = 1 } END { exit !busy }' <<< "$occupied"; then
    echo "GPU $uuid already has a compute worker" >&2
    exit 1
fi
printf 'Verified %s / GPU %s / %s / prior lease %s\n' "$host" "$index" "$uuid" "$ledger"
flock -u 8
exec 8>&-

export UV_PROJECT_ENVIRONMENT=$root/scaling/runtimes/floodcity-peft-0.21.0-r1
export HF_HOME=$root/ticket013/inputs/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$uuid
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
common=(--source "$root/ticket022/campaign-v3/manifest.json" --manifest "$root/ticket039/fever-split-v1.json"
        --lease-root "$leases" --factors "$root/ticket016" --host "$host" --uuid "$uuid")
runtime=(/millcreek/home/sunil/.local/bin/uv run --no-sync --locked --with pyarrow==19.0.1 python)
case "$stage" in
    smoke-v1) extra=(--smoke --steps 2) ;;
    full-v1)
        jq -e --argjson seed "$seed" '
            .placement.seed == $seed and .trainable_parameters == 86016
            and .test == null and .curve[-1].step == 2 and all(.checks[]; . == true)
        ' "$campaign/smoke-v1/placement-$seed/result.json" >/dev/null
        extra=(--steps 200)
        ;;
    early-stop-v1)
        case "$seed" in
            independent|lora-r1) method=$seed; name=$seed; placement=() ;;
            *) method=lora-r1; name=placement-$seed; placement=(--placement-seed "$seed") ;;
        esac
        test ! -e "$campaign/$stage/$name"
        exec "${runtime[@]}" fever_compute.py "${common[@]}" --method "$method" \
            --output "$campaign/$stage/$name" --early-stop "${placement[@]}"
        ;;
    references-v1)
        test ! -e "$campaign/$stage"
        exec "${runtime[@]}" fever_matched_lora.py replay "${common[@]}" \
            --output "$campaign/$stage" --pins "$campaign/reference-pins-v1.json"
        ;;
    *) exit 1 ;;
esac
test ! -e "$campaign/$stage/placement-$seed"
exec "${runtime[@]}" fever_compute.py "${common[@]}" --method lora-r1 \
    --output "$campaign/$stage/placement-$seed" --placement-seed "$seed" "${extra[@]}"
