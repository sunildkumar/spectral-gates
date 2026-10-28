# Full-fitting spectral-gate experiments

`full_fitting.py` fits configured Qwen MLP projections using either gate
formulation. It reuses `GateTrainer`, the existing ordered full-loss batching,
the answer-only collator and the shared greedy generation scorer. Historical
layer-26 drivers and archives remain unchanged; their executed source hashes
refer to those historical files.

For simultaneous fitting, `--targets path/to/targets.json` accepts a nonempty
list of declarations with `module_path`, `formulation`, initialization fields,
and `factor_checkpoint`. Each saved single-target checkpoint supplies only its
original factors; its learned logits are discarded. All configured gates share
one optimizer update. The existing `--layer`, `--projection`,
`--factor-checkpoint`, and `--verification` interface still fits one target.
See the [joint protocol and exact configurations](joint/PROTOCOL.md).

The runner now uses the shared `experiment_tracking.py` W&B sink. Online
tracking is the default: supply the ignored project `.env` with
`uv run --env-file /path/to/project/.env --no-sync --locked ...`, or set the
W&B environment variables externally. `--wandb-project`, `--wandb-group`,
`--wandb-name`, and `--wandb-mode` configure tracking; disabled/offline modes
remain available for local use. Scalar diagnostics include gradient and update
norms for every target. Initial, selected and final tables contain every
component. Validation monitoring and post-selection metrics never select gates.
Current fitting curves use `fitting/*`; historical archives labeled the same
fitting-only hook `validation/fitting_cross_entropy`. The historical name does
not denote held-out validation.

Ticket015 extends the runner and adds per-target gradient diagnostics to
`gate_training.py`. Earlier measured reports retain their original hashes.
Ticket013's executed-source snapshot remains at the persistent location in its
[artifact index](second-matrix/artifacts.json); those old measurements do not
claim to have executed the updated shared files. Every new fit records its own
complete source identities.

Use the general project-local `.venv`, with the committed `uv.lock` CUDA/dev
groups. The historical `.venv-laser` has a separate role and is not used for
training. Set `UV_PROJECT_ENVIRONMENT` when reusing an existing general
environment from another checkout; `--no-sync` prevents synchronization.
Prepare environments before GPU jobs and leave them unchanged during execution.

## Protocol

Every run uses the pinned Qwen revision and CounterFact split manifest.
Initialization, training and shuffle seeds are 11, 13 and 17; these are three
different roles in one run, not three replicate runs. Adam has initial LR 0.3,
betas 0.9/0.999 and epsilon `1e-8`. Cosine scheduling spans the declared
`--max-steps`; microbatch 8 and accumulation 16 give an effective batch up to
128. The final update of an epoch can be smaller. Weight decay, clipping,
warmup and gate regularization are disabled.

Historical single/two-target defaults start independent gates at 0.9 and
cutoffs at `0.9*(r+1)` with fixed
temperature 32. Only gate logits are optimized. Original FP32 factors,
singular values, biases and all backbone tensors remain frozen.

Full-fitting CE covers every fitting prompt and all 10,662 answer tokens at
step zero and every 100 updates. Retain the lowest measured fitting CE
(earliest step on exact ties). Starting at step 300, stop if best fitting CE
improves by less than 0.0001 over three successive measurement intervals.
Otherwise finish the declared initial budget, normally 1,000 updates. There
is no wall-clock cap. Inspect fitting progress before declaring an extension
and document its hypothesis, extra steps and schedule. Do not silently launch
another initialization or learning-rate sweep.

After training, reload the selected checkpoint and reproduce its full-fitting
CE before using the shared scorer on fitting and validation. Validation
does not select a checkpoint, stopping point or hyperparameter. The final
test partition is never loaded or scored.

## All-MLP configuration, monitoring and resume

The [all-MLP protocol](all-mlp/PROTOCOL.md) uses explicit near-open target
configurations, `--all-mlp`, `--relative-plateau`, and `--monitor-validation`.
`--all-mlp` requires all 84 canonical paths in model order and profiles each
formulation before fitting. Independent initialization is 0.99 following the
fitting-only diagnostic; cutoff configurations explicitly supply the extended
`cutoff_bound`. Legacy checkpoints retain their original mapping.

`--relative-plateau` replaces the historical absolute threshold with
`(B[t-200]-B[t])/B[t-200] < 0.001` from step 300, using best full-fitting CE.
Zero fitting loss is terminal. `--microbatch-size` must divide 128; accumulation
preserves that effective batch, apart from epoch-final partial windows.
`--save-total-limit 2` uses the existing Trainer's rolling checkpoint retention.
Validation measurements do not independently save full factor checkpoints.

`--monitor-validation` attaches the reusable `ValidationMonitor` to the shared
evaluator. Full validation runs at step 0, every 100 optimizer updates, final
without duplicate measurement, and after selected-checkpoint reload. Local
JSONL and W&B include CE, accuracy, correct count, coverage and duration. Fitting
metrics retain their own axis. See the [callback contract](../../../GATE_EVALUATION.md#monitoring-without-validation-selection).

`--resume path/to/checkpoint-N` restores optimizer, scheduler, RNG and data
position with unchanged fitting settings. Monitor history uses active gate and
implementation identities, preserves completed/partial attempts and resolves
`trainer.handle` dynamically. Cumulative token/example exposure survives resume.
The selected artifact is reconstructed from the retained fitting trajectory if
resuming an earlier checkpoint; future-attempt evidence remains in the report.

Use `--numerical-acceptance` only for a reviewed decision matching the exact
factor-source hashes. This avoids replaying completed numerical controls before
each formulation. Original strict flags and separate scientific acceptance
evidence remain preserved. Complete commands are in
[REPRODUCE.md](all-mlp/REPRODUCE.md).

## Commands

Run from `science-dl/final-project`, using populated caches and a persistent
artifact root. Every command requires a new output directory and preserves
existing runs. The examples assume the owner has assigned both GPUs:

```sh
export HF_HOME=/path/to/populated/huggingface
export COUNTERFACT_PATH=/path/to/counterfact.json
export ARTIFACT_ROOT=/path/to/persistent/ticket013
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

CUDA_VISIBLE_DEVICES=0 uv run --no-sync --locked python \
  experiments/gates/task-learning/verify_full_fitting.py \
  --mode fidelity --layer 27 --projection up_proj \
  --dataset "$COUNTERFACT_PATH" --output "$ARTIFACT_ROOT/fidelity-v1"

CUDA_VISIBLE_DEVICES='' uv run --no-sync --locked python \
  experiments/gates/task-learning/assess_full_fidelity.py \
  --report "$ARTIFACT_ROOT/fidelity-v1/report.json" \
  --output "$ARTIFACT_ROOT/fidelity-v1/numerical-acceptance-v2.json"
```

Fidelity computes the original, unscaled full reduced CUDA `gesvd` once.
Both formulations reuse that exact saved basis. It compares source repeat,
dense reconstruction and all-open factorized execution on 24 saved fitting
diagnostics, including greedy completions. The raw verifier preserves
strict elementwise flags and exits nonzero when its preliminary strict
acceptance fails. Run the separate assessor to distinguish explained FP32
roundoff from defects under the project's numerical policy; inspect its
controls and metric effects before training. A strict flag alone does not
require changing precision or replacing the production basis.

```sh
CUDA_VISIBLE_DEVICES=1 uv run --no-sync --locked python \
  experiments/gates/task-learning/verify_full_fitting.py \
  --mode references --layer 27 --projection up_proj --laser-fraction 0.8 \
  --dataset "$COUNTERFACT_PATH" --output "$ARTIFACT_ROOT/references-v1"

CUDA_VISIBLE_DEVICES=0 uv run --no-sync --locked python \
  experiments/gates/task-learning/full_fitting.py \
  --layer 27 --projection up_proj --formulation independent --physical-gpu 0 \
  --dataset "$COUNTERFACT_PATH" \
  --factor-checkpoint "$ARTIFACT_ROOT/fidelity-v1/independent-initial-gates.pt" \
  --verification "$ARTIFACT_ROOT/fidelity-v1/numerical-acceptance-v2.json" \
  --output "$ARTIFACT_ROOT/independent-v1" --max-steps 1000

CUDA_VISIBLE_DEVICES=1 uv run --no-sync --locked python \
  experiments/gates/task-learning/full_fitting.py \
  --layer 27 --projection up_proj --formulation cutoff --physical-gpu 1 \
  --dataset "$COUNTERFACT_PATH" \
  --factor-checkpoint "$ARTIFACT_ROOT/fidelity-v1/independent-initial-gates.pt" \
  --verification "$ARTIFACT_ROOT/fidelity-v1/numerical-acceptance-v2.json" \
  --output "$ARTIFACT_ROOT/cutoff-v1" --max-steps 1000

CUDA_VISIBLE_DEVICES='' uv run --no-sync --locked python \
  experiments/gates/task-learning/report_full_fitting.py \
  --artifact-root "$ARTIFACT_ROOT" \
  --output experiments/gates/task-learning/second-matrix
```

Recheck occupancy before starting a process. Independent and cutoff runs can
execute concurrently, each exposing its assigned physical GPU and using
process-local `cuda:0`. Run references before cutoff if they share GPU 1.

## Evidence contracts

The runner saves original factors, initial/selected/final gate checkpoints,
full-fitting trajectories, scalar per-update diagnostics, resumable Trainer
checkpoints and raw fitting/validation predictions. The compact JSON writer
keeps full numeric vectors on one line without rounding.

The reporter checks ordered partition/scorer identities, finite nonzero
gradients and updates, full coverage, frozen-state integrity, exact factors
and logits in saved checkpoints, selected-checkpoint replay, and agreement
with the shared scorer. Hardware-device numbering may differ; all scientific
scoring settings must agree. Learning or beating LASER is reported separately
from machinery verification. A sound negative finding is a valid outcome.

Reports identify raw and compact archive byte hashes separately, plus a
canonical parsed-data digest and explicit equality checks. The committed
fidelity archive replaces exact token arrays with hashes; their full values
remain in the persistent raw report. Keep large checkpoints and predictions
outside Git. Preserve their persistent locations and exact source/factor
identities for composition and joint-learning work.

CounterFact validation facts are excluded from gate fitting but belonged to
the historical LASER matrix-selection calibration pool. These comparisons do
not establish performance on an untouched final test.
