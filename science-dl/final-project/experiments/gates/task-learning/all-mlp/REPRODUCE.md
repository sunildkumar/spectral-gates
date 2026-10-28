# Reproduce the all-MLP fits

Run from `science-dl/final-project`. Use the maintained general CUDA `.venv`
without synchronizing it while any jobs are active. The recorded run uses the
unchanged general environment in worktree `91bb`; `.venv-laser` is not involved.
Supply credentials through the existing ignored environment file, never through
literal tokens in commands or reports.

The input root below contains exact shared original factors, target
configurations and the numerical decision. Keep it immutable. Choose a new
output root so reproductions cannot overwrite the original evidence.

```sh
export UV_PROJECT_ENVIRONMENT=/path/to/general/.venv
export PROJECT_ENV_FILE=/path/to/ignored/.env
export INPUT_ROOT=/millcreek/home/sunil/nyu-artifacts/science-dl/ticket016
export OUTPUT_ROOT=/path/to/new/output
export HF_HOME=/millcreek/home/sunil/nyu-artifacts/science-dl/ticket013/inputs/huggingface
export COUNTERFACT_PATH=/millcreek/home/sunil/nyu-artifacts/science-dl/ticket013/inputs/counterfact.json
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
```

Verify current GPU occupancy and disk availability, and preserve an executed
source snapshot before fitting. Run the two commands concurrently only when both
physical GPUs are allocated and free. Each process sees its physical GPU as
logical `cuda:0`.

```sh
CUDA_VISIBLE_DEVICES=0 uv run --no-sync --locked --env-file "$PROJECT_ENV_FILE" \
  python experiments/gates/task-learning/full_fitting.py \
  --targets "$INPUT_ROOT/independent-targets.json" \
  --formulation independent --physical-gpu 0 --max-steps 1000 \
  --microbatch-size 8 --save-total-limit 2 \
  --monitor-validation --relative-plateau --all-mlp \
  --numerical-acceptance "$INPUT_ROOT/scientific-numerical-acceptance-v2.json" \
  --dataset "$COUNTERFACT_PATH" --output "$OUTPUT_ROOT/independent-v1" \
  --wandb-group ticket016-all-mlp --wandb-name all-mlp-independent

CUDA_VISIBLE_DEVICES=1 uv run --no-sync --locked --env-file "$PROJECT_ENV_FILE" \
  python experiments/gates/task-learning/full_fitting.py \
  --targets "$INPUT_ROOT/cutoff-targets.json" \
  --formulation cutoff --physical-gpu 1 --max-steps 1000 \
  --microbatch-size 8 --save-total-limit 2 \
  --monitor-validation --relative-plateau --all-mlp \
  --numerical-acceptance "$INPUT_ROOT/scientific-numerical-acceptance-v2.json" \
  --dataset "$COUNTERFACT_PATH" --output "$OUTPUT_ROOT/cutoff-v1" \
  --wandb-group ticket016-all-mlp --wandb-name all-mlp-cutoff
```

To resume a fitting run, use the same output/configuration/horizon and add
`--resume "$OUTPUT_ROOT/<formulation>-v1/checkpoint-<step>"`. Resume restores the
shared Trainer's optimizer, scheduler, RNG and data position. Completed monitor
records are reused only for matching gates and evaluation implementations.
Partial attempts remain intact. Resuming does not authorize extending the
optimization horizon or changing initialization.

For the separately recorded fitting-only horizon continuation policy, wait for
the initial fitting process and W&B upload to finish, then run:

```sh
CUDA_VISIBLE_DEVICES=0 uv run --no-sync --locked --env-file "$PROJECT_ENV_FILE" \
  python experiments/gates/task-learning/continue_all_mlp.py \
  --root "$OUTPUT_ROOT" --dataset "$COUNTERFACT_PATH" \
  --formulation independent --physical-gpu 0
```

Repeat for cutoff on physical GPU 1. The command assesses completed fitting
loss only, extends a reached horizon by 500 when warranted, and repeats until
the fitting criterion stops training. It uses the same optimizer/RNG/data state
but explicitly changes the cosine period. Completed segment reports and scoring
outputs remain separate. It needs the target configuration and numerical
decision beside the runs, so copy those small immutable setup files from the
input root when reproducing in a different root. Keep the original paths/hashes
in their records. Do not apply this command to an interrupted or failed segment.

After fitting completes, replay each selected checkpoint with the shared verifier:

```sh
CUDA_VISIBLE_DEVICES=0 uv run --no-sync --locked python \
  experiments/gates/task-learning/verify_full_fitting.py --mode reload \
  --dataset "$COUNTERFACT_PATH" \
  --run-report "$OUTPUT_ROOT/independent-v1/report.json" \
  --output "$OUTPUT_ROOT/independent-reload-v1"
```

Repeat on GPU 1 for cutoff, adjusting the report/output names. Verify one real
resumed update in a separate directory; choose a retained checkpoint below the
1,000-update horizon, leaving the selected scientific result unchanged:

```sh
CUDA_VISIBLE_DEVICES=0 uv run --no-sync --locked python \
  experiments/gates/task-learning/verify_all_mlp_resume.py \
  --checkpoint "$OUTPUT_ROOT/independent-v1/checkpoint-<retained-step>" \
  --dataset "$COUNTERFACT_PATH" \
  --output "$OUTPUT_ROOT/independent-resume-v1"
```

Use `rescore_all_mlp_references.py --root "$OUTPUT_ROOT" --dataset
"$COUNTERFACT_PATH" --formulation independent` on GPU 0 and `--formulation cutoff`
on GPU 1 to replay fixed validation references. Base/LASER are scored once by the
independent invocation. Historical checkpoint bytes are checked before loading;
no retraining or selection occurs.

`report_all_mlp.py --root "$OUTPUT_ROOT" --output <new-report-directory>
--verify-tracking` audits the completed run/replay/resume/reference evidence and
exports figures and compact ordered vectors. It expects the setup evidence and
executed-source manifest beside the runs; preserve or copy those small files
from the immutable input root, keeping their original hashes and source paths.
Do not relabel old source hashes as hashes of newly edited code.

## Reproduce preparation and numerical controls

`prepare_all_mlp.py --root <new-root> --dataset "$COUNTERFACT_PATH"` generates
missing original FP32 CUDA `gesvd` factors and reuses the two known historical
ones. It profiles worst-length backward and generation and retains raw strict
numerical flags. Existing factor files are loaded and validated rather than
decomposed again; a new preparation attempt uses `--attempt N`.

For the recorded all-MLP basis, two inherited two-matrix thresholds fail
narrowly. The preparatory script stops before fitting. The retained investigation
uses `check_all_mlp_roundoff.py` with `--methods source dense` on GPU 0 and
`--methods factorized --initialization` on GPU 1. It evaluates the complete
fitting split only. `diagnose_all_mlp_tokens.py --attempt 2` inspects the union
of changed dense/factorized fitting completions in their original batches.
`finalize_all_mlp_setup.py --attempt 2` records the separate scientific acceptance
decision and target configurations. All scripts take `--root` and, except the
finalizer, `--dataset`. Inspect the resulting evidence; do not bypass a failed
check or treat a historical acceptance decision as applicable to a different
basis, runtime or dataset.

The reported independent study ends at 1,500 updates by owner request. Its
attempted 2,000-update extension failed before training because Transformers
changed the in-process cuBLAS environment. The current helper restarts each
later horizon in a fresh process using its original launch environment; the
historical helper and failure remain in the executed-source archives.
Running the corrected helper to convergence would be a new execution and would
not reproduce the owner's stopping decision. See [closure.json](closure.json).

The complete [protocol](PROTOCOL.md) defines stopping, initialization and scope.
Neither preparation, fitting nor verification scores the reserved final test.
