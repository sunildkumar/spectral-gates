# Parallel LASER calibration search

`parallel_search.py` starts one independent worker per visible GPU, up to the
number of pending matrices. Each worker loads its own frozen FP32 model and
evaluates assigned matrices. All requested ranks for a matrix stay on that worker
so its full reduced FP32 SVD is computed once and reused. No inter-GPU model
communication is required.

The default search covers 28 layers, all three Qwen MLP projections
(`gate_proj`, `up_proj`, `down_proj`), and seven retained fractions
(`0.9 0.8 0.6 0.2 0.1 0.05 0.01`): **84 matrices and 588 interventions**.
Five devices receive 17, 17, 17, 17, and 16 matrices. Every intervention starts
from the unchanged model. Each worker also measures an unchanged baseline.

## Invocation

For an editable record of a run, use the no-argument Bash script
[`run_search.sh`](run_search.sh). It currently sets two visible GPUs, batch
size 128, all 28 layers, all three MLP projections, the seven rank fractions,
and the data/output paths. Edit those settings in the file before running it,
then commit that file to record the command you used:

```sh
./science-dl/final-project/experiments/laser/run_search.sh
```

The script resolves the repository root from its own location, so it can also
be invoked by absolute path from another working directory. It uses `uv run
--locked --no-default-groups --group laser` to prepare the validated CUDA
environment in its own `.venv-laser`, even if the project's separate `.venv`
was last used for default CPU tests.
For an interrupted run,
edit the command to add `--resume` while keeping the scientific settings and
output path unchanged. The checked-in command now resumes the owner's interrupted
two-GPU run with `--resume --layer-order descending`. For a new run, remove
`--resume` and choose a new output path.

`--layer-order descending` schedules pending matrices from layer 27 downward.
This affects execution only: keep `--layers` unchanged so the grid identity and
stable selection tie order are preserved. Completed candidates are verified and
skipped. An interrupted candidate is repeated, and fresh workers rerun baseline
checks. Each attempt's plans record its scheduling order and dispatcher checksum.
Resume accepts the specific PR-53 dispatcher as a compatible predecessor of this
scheduling-only update, retaining the existing manifest and candidate IDs.
Evaluator/adapter code, data, software, grid, and result checksum checks remain
unchanged.

Run from the repository root with the project-local uv environment and the
cache/environment exports in [README.md](README.md#commands). For five GPUs:

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv run --project science-dl/final-project --locked --no-default-groups --group laser --no-sync python \
  science-dl/final-project/experiments/laser/parallel_search.py \
  --data .build/laser/counterfact.json \
  --output .build/laser/parallel-sweep \
  --batch-size 128
```

Change only `CUDA_VISIBLE_DEVICES` to use a different number of devices. Numeric
indices and GPU UUIDs are accepted; each fresh worker sees only its assigned
device as `cuda:0`. Alternatively pass `--devices 0,1,2,3,4`, which overrides the
environment mask. Without either mask the launcher uses all devices CUDA exposes.
The earlier bounded validation used GPU 0 only. The owner has since started
the multi-GPU search; use the devices agreed for that run rather than treating
these example device lists as authorization to consume additional GPUs.

The default batch size is **128**, following owner review of its speed and
small answer-loss differences from batch 32. The initial 512-prompt benchmark
missed a longer calibration sequence that caused OOM. The evaluator now disables
the loss pass's unused KV cache and releases logits before the next batch.
Full-calibration validation at 128 passed, peaking at about 14.76 GiB allocated
on the 24 GB RTX 4090; the longest-batch stress check reserved up to 22.01 GiB.
See the [memory fix and updated search estimates](review-fixes/REPORT.md).
Historical tuning tolerances and results remain unchanged.
The launcher also defaults `PYTORCH_CUDA_ALLOC_CONF` to
`expandable_segments:True` before importing CUDA in workers to avoid cold-start
fragmentation across different padded sequence lengths. The Bash script sets
this explicitly. The run manifest and worker metadata record the allocator
configuration.
The launcher records the chosen size and does not change it after
an out-of-memory error. Each worker needs enough VRAM for its own model, SVD, and
evaluation batch. Throughput on five 3090s has not been measured.

Preview assignments without loading data or a model, starting workers, or
allocating GPU memory:

```sh
python3 science-dl/final-project/experiments/laser/parallel_search.py \
  --devices 0,1,2,3,4 --plan-only
```

Explicit devices in a plan are hypothetical and are checked against CUDA only
when executing. A bounded smoke run can use:

```sh
CUDA_VISIBLE_DEVICES=0 \
UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv run --project science-dl/final-project --locked --no-default-groups --group laser --no-sync python \
  science-dl/final-project/experiments/laser/parallel_search.py \
  --data .build/laser/counterfact.json \
  --output .build/laser/parallel-smoke \
  --layers 27 --projections gate_proj up_proj down_proj --ranks 0.01 \
  --calibration-limit 8 --batch-size 8 --offline
```

`--offline` requires the pinned checkpoint in the local Hugging Face cache.
Otherwise the parent downloads it once before workers load it from that shared
cache. The model and tokenizer revision is fixed to
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.

## Results and interruption recovery

The output directory contains:

- `run.json` and `split.json`: immutable scientific configuration, code/data
  hashes, software versions, ordered split, and fact IDs.
- `candidates/*.json`: one metrics record per intervention, including matrix,
  fraction, retained rank, worker/device, evaluation/SVD timings, reconstruction
  error, and exact restoration checks.
- `candidates/*.jsonl`: the associated per-example completions and losses.
- `workers/attempt*/slot*/`: assignments, device/software metadata, logs, and
  each worker's unchanged baseline with per-example results.
- `results.csv` and `results.json`: the unchanged baseline and every intervention,
  in stable grid order, for retrospective analysis.
- `selection.json` and `summary.json`: calibration selection and completion
  summary, including a diagnostic for worker baseline accuracy differences.
- `status.json`: running, failed, or complete status.

Only a candidate's JSON record marks it complete. It is published after
evaluation, matrix restoration, and model integrity checks. Interrupted partial
files are recomputed. Collection verifies every expected candidate and the
checksums of its per-example results before publishing a selection. Worker
failure stops sibling workers; completed candidates remain available.

Resume with the same command and output directory plus `--resume`. The device
list may change: pending matrices are redistributed across the new visible set.
The scientific configuration, batch size, code hashes, data, and software must
match; otherwise resume fails rather than mixing results. Use a new output
directory to change those settings. A directory lock prevents concurrent
launchers from writing the same run.

Full runs evaluate only the original first 20% calibration partition. Selection
uses completion-only accuracy, then token-mean answer cross-entropy, then stable
grid order with the baseline first. Prompt-plus-completion accuracy is diagnostic.
`--calibration-limit` marks the selection as a bounded validation result; it is
not a full calibration search. The separate test command rejects selections
explicitly marked `full_calibration: false` before loading data/models or
accessing CUDA. Test data is never evaluated by this script.
The full sweep still awaits the owner's go-ahead.

## Validation

The dispatcher tests use actual CPU subprocesses with fake evaluators to check
three-worker GPU visibility isolation, complete result collection, failure
cleanup, and resuming partial results on a different number of devices. They
also check the 588-candidate grid across 1, 2, 5, and 100 hypothetical devices,
selection ties, and rejection of incomplete/corrupt checkpoints.

Run those without CUDA or model dependencies:

```sh
python3 -m unittest discover -s science-dl/final-project/tests \
  -p 'test_parallel_laser.py' -v
```

See [parallel validation evidence](parallel-validation/VALIDATION.md) for the
bounded GPU 0 smoke and resume results. Actual concurrent GPU execution and
3090 performance remain unmeasured.
