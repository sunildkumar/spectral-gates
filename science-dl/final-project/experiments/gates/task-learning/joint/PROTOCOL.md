# Joint fitting protocol

Fit gates simultaneously in zero-based layer 26 `down_proj` and layer 27
`up_proj`, in two separate runs: independent gates on physical GPU 0 and smooth
cutoffs on physical GPU 1. Use the existing full-fitting workflow, one process
per GPU, with Qwen3-0.6B-Base revision
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, original saved FP 32 factors,
all 10,518 fitting prompts and the saved 2,631-prompt validation partition.
Do not run another SVD or initialize from learned gate values. The target
configuration files bind each matrix to its saved factor checkpoint; the
runner records checkpoint bytes and exact factor tensor hashes.

Independent gates start at 0.9 in each matrix. Each cutoff starts at 922.5
(`0.9*(1024+1)`), temperature 32. Use Adam LR 0.3, betas 0.9/0.999,
epsilon 1e-8, cosine decay over the initial 1,000-update budget, microbatch 8
and accumulation 16 (effective batch up to 128; partial epoch windows are
smaller). Seeds 11/13/17 mean initialization/training/shuffling in one run per
formulation. Answer-only CE, no regularization, clipping or weight decay.

Measure full-fitting CE at step 0 and every 100 updates. Select minimum measured
fitting CE, earliest exact tie. Starting at step 300, stop if improvement in
best CE over three measurement intervals is below 0.0001. Otherwise finish
1,000 updates and examine fitting evidence before declaring any extension,
including its schedule and hypothesis. There is no wall-clock cap.
Validation is scored after selection/reload and never controls fitting.
The reserved final test is neither loaded nor scored.

Require finite per-target gradients and updates, exact gate-only optimizer
membership, frozen backbone/factors/bias, full fitting coverage, exact
multi-target checkpoint tensors and reproducible selected fitting metrics.
Zero gradients/updates on individual steps are allowed; examine persistent
inactivity and report its duration rather than failing legitimate convergence.
Run source-repeat, dense-SVD and all-open factorized controls on the saved 24
diagnostic prompts. Preserve raw strict flags and apply the existing numerical
acceptance policy without changing factors or tolerances.

After selection, score fitting/validation using the existing greedy completion
scorer (up to 10 new tokens). For each learned target, measure it with the other
gate all-open and with the other original dense matrix restored, without
retraining. Verify frozen restoration. Compare base, original LASER accuracy
winner (layer 27 `up_proj` retaining 80% of singular components), both selected
single-matrix fits, unchanged separately learned composition, and joint fit.
Reuse references only after metadata/scorer/runtime compatibility checks.
Loss and accuracy are separate outcomes; improvement is not a verification
requirement. Validation belonged to historical LASER matrix selection.

Keep large artifacts in new directories below
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket015`, without overwriting.
Use the unchanged general CUDA environment from worktree 91bb through
`uv run --no-sync --locked`; preserve `.venv-laser`. Prepare before concurrency
and recheck occupancy before launch. Record software, executed-source hashes,
cost and VRAM, fitting/measurement/evaluation exposure, and incremental versus
combined historical training cost. Historical source snapshots retain their
original identities.

Online W&B runs use project `qwen-spectral-gates`, group
`ticket015-joint-two-matrix`, with credentials supplied by the ignored project
`.env`. Log scalar training/per-target diagnostics, fitting curves, complete
initial/selected/final component tables and post-selection scores. Do not upload
raw prompts, data, backbone or credentials. Persistent local evidence remains
authoritative; report authentication/sync errors explicitly.

## Reproduction

From `science-dl/final-project`, set paths to the unchanged general environment,
ignored credential file, populated input cache and a **new** artifact root.
The recorded execution uses the root above; choose another root to reproduce
without overwriting those measurements.

```sh
export UV_PROJECT_ENVIRONMENT=/millcreek/home/sunil/.codex/worktrees/91bb/nyu/science-dl/final-project/.venv
export PROJECT_ENV_FILE=/millcreek/home/sunil/nyu/nyu/science-dl/final-project/.env
export HF_HOME=/millcreek/home/sunil/nyu-artifacts/science-dl/ticket013/inputs/huggingface
export COUNTERFACT_PATH=/millcreek/home/sunil/nyu-artifacts/science-dl/ticket013/inputs/counterfact.json
export ARTIFACT_ROOT=/path/to/new/persistent/output
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

CUDA_VISIBLE_DEVICES='' uv run --no-sync --locked python \
  experiments/gates/task-learning/report_joint_fitting.py \
  --artifact-root "$ARTIFACT_ROOT" --snapshot

CUDA_VISIBLE_DEVICES=0 uv run --no-sync --locked --env-file "$PROJECT_ENV_FILE" \
  python experiments/gates/task-learning/full_fitting.py \
  --targets experiments/gates/task-learning/joint/independent-targets.json \
  --formulation independent --physical-gpu 0 --max-steps 1000 \
  --dataset "$COUNTERFACT_PATH" --output "$ARTIFACT_ROOT/independent-v1" \
  --wandb-name joint-independent

CUDA_VISIBLE_DEVICES=1 uv run --no-sync --locked --env-file "$PROJECT_ENV_FILE" \
  python experiments/gates/task-learning/full_fitting.py \
  --targets experiments/gates/task-learning/joint/cutoff-targets.json \
  --formulation cutoff --physical-gpu 1 --max-steps 1000 \
  --dataset "$COUNTERFACT_PATH" --output "$ARTIFACT_ROOT/cutoff-v1" \
  --wandb-name joint-cutoff

CUDA_VISIBLE_DEVICES=0 uv run --no-sync --locked python \
  experiments/gates/task-learning/verify_full_fitting.py \
  --mode reload --run-report "$ARTIFACT_ROOT/independent-v1/report.json" \
  --dataset "$COUNTERFACT_PATH" --output "$ARTIFACT_ROOT/independent-reload-v1"

CUDA_VISIBLE_DEVICES=1 uv run --no-sync --locked python \
  experiments/gates/task-learning/verify_full_fitting.py \
  --mode reload --run-report "$ARTIFACT_ROOT/cutoff-v1/report.json" \
  --dataset "$COUNTERFACT_PATH" --output "$ARTIFACT_ROOT/cutoff-reload-v1"

CUDA_VISIBLE_DEVICES='' uv run --no-sync --locked --env-file "$PROJECT_ENV_FILE" python \
  experiments/gates/task-learning/report_joint_fitting.py \
  --artifact-root "$ARTIFACT_ROOT" \
  --output experiments/gates/task-learning/joint --publish-tracking
```

The fitting processes may run concurrently on their assigned GPUs; each runs its
own numerical controls, fitting and selected-checkpoint scoring sequentially.
Run each fresh-process validation replay only after that GPU's fitting process
has exited. These replays verify the selected predictions without optimization.
Reporting attaches figures and comparison/cost files to the two existing W&B
runs and verifies their uploaded scalar histories and complete gate tables;
it does not create another fit or reopen a finished run.
The reporting command verifies the recorded executed-source manifest. The
snapshot command preserves the files listed by `full_fitting.source_hashes()`
below `$ARTIFACT_ROOT/executed-source`, with a `manifest.json` mapping relative
filenames to their SHA256 hashes before launching. It also preserves the reload
verifier and its hash as an overlay in `reload-executed-source`.
Do not copy `.env` or synchronize the reused environment. Gate checkpoints,
optimizer/RNG state, exact prompts and predictions remain in the artifact root.
