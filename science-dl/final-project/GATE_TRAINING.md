# Gate-training runner (ticket 008)

`gate_training.py` uses Hugging Face Trainer for single-device FP32 optimization
of declared spectral gate parameters. Model placement and factor provenance belong
to ticket 006; CounterFact manifests, tokenization and loss primitives belong to
ticket 007. Generation scoring belongs to ticket 009. No test partition is exposed
by the training CLI.

**Implemented and verified; awaiting PR review.** The
[bounded pretrained check](experiments/gates/verification-ticket008/README.md)
passed on the approved layer-0 fixture for both formulations: 20 updates,
checkpoint/reload/resume, accumulation comparisons and frozen-state checks.
CPU verification passed 193 tests and 11 subtests. Layer-27 fidelity remains
unresolved; the earlier failure is preserved with the passing fixture results.

Tickets 006 and 007 are merged. This runner is rebased on
`f35a4ef20a025a6f6e566a611e5d0b2e6f4aee54` and uses their modules directly.
Standalone tests and CI no longer need a temporary source dependency.
The earlier fixture/pretrained reports retain the exact pre-merge source
revisions they tested; merging the dependencies does not turn a failed numerical
measurement into a pass.

## Training interface

Construct a `GateTrainer` from an active ticket-006 `GatedModelHandle`, explicit
`RunConfig`, fitting examples, collator, output directory and optional validation
hook/metric sink. The model must already be on its intended device. Only
`handle.gate_parameters()` enter the optimizer; any extra trainable parameter is
an error. FP32 is required. The runner uses ordinary autograd through frozen
layers, no regularization or weight decay, eager attention in the pretrained CLI,
disabled TF32, no gradient checkpointing and no training KV cache.

The reusable Trainer accepts any one explicitly selected CUDA device, exposed
as process-local `cuda:0`; it rejects missing/ambiguous selections and multiple
processes/devices. Allocation belongs to the caller and requires its own
authorization. The ticket-008 CLI and verification launcher remain restricted
to physical GPU 1. CPU/mock tests cover a caller selecting a different device;
they do not initialize or use that GPU.

`RunConfig` requires initialization, training and shuffle seeds, learning rate,
scheduler, microbatch size, accumulation and optimizer-step budget. Initialization
values and cutoff temperature come from ticket 006's target JSON, without implicit
gate defaults. Adam and SGD are supported; Adam betas/epsilon, gradient clipping,
warmup and logging/checkpoint/validation intervals are explicit serializable
settings. Initialization is seeded before constructing the model/gates; Trainer
uses the distinct training seed and the sampler uses its own shuffle seed.

```python
from gate_data import AnswerOnlyCollator, load_partition
from gate_training import GateTrainer, RunConfig

examples = load_partition(manifest_path, dataset_path, "fitting")
collator = AnswerOnlyCollator(tokenizer, revision=revision, max_length=2048)
config = RunConfig(
    initialization_seed=11, training_seed=13, shuffle_seed=17,
    learning_rate=0.001, scheduler="constant",
    microbatch_size=1, accumulation_steps=4, max_steps=4,
)
trainer = GateTrainer(
    handle=handle, run_config=config, train_dataset=examples,
    data_collator=collator, output_dir=output_path,
    metadata=provenance, validation_hook=validation_hook,
    metric_sink=wandb_run.log,
)
trainer.train()
trainer.save_model(output_path / "final")
```

`remove_unused_columns=False` preserves ticket 007's raw examples and batch
metadata. Only model input tensors enter the causal LM, and labels are omitted
from the model forward when the shared answer-loss function computes the loss.
Its causal shift is applied exactly once. Prompt/padding masking, leading answer
spaces, token-boundary handling and overlength rejection are inherited from 007.

## Loss normalization and recovery objectives

Trainer prefetches one accumulation window at a time. `get_batch_samples` sums the
objective's count across that window. Each backward contributes its differentiable
loss sum divided by that same count; Trainer's additional microbatch averaging is
disabled. This includes short microbatches and partial windows at epoch ends.
Gradients and optimizer updates are checked against equivalent unsplit batches
through the actual Trainer path, for both gate formulations and both optimizers.

The objective contract is deliberately small:

- `name`: stable objective identity.
- `count(batch)`: number of scalar loss elements in that batch.
- `loss_sum(model, batch)`: differentiable scalar sum.

`AnswerCrossEntropy` counts answer tokens. `LayerOutputMSE(module_path)` accepts
`layer_inputs`, detached `target_outputs`, `valid_mask` and `example_ids`; it
divides by valid positions times output width. `FullModelOutputMSE` accepts
`input_ids`, `attention_mask`, detached `target_logits` and `example_ids`; it
divides by valid token positions times vocabulary size. Masks are binary and
padding is selected out before reducing squared error. Teacher construction,
FineWeb document sampling, reference caching and recovery experiments remain
ticket 010's responsibility.

## Validation and logging

The optional validation callable receives `(model, optimizer_step)` and returns
finite scalar metrics. The runner enters evaluation/no-grad mode and restores
every module's prior mode, including if the callable raises. It never collects
evaluation vocabulary logits itself.

When `primary_accuracy` and `token_mean_answer_loss` are both supplied, selection
uses highest accuracy, lowest loss, then earliest optimizer step. An improved
candidate writes a gate artifact and `selection.json` under `best/`. Hooks returning only diagnostic
metrics do not select a checkpoint. Ticket 009 will supply real generation
metrics; fixture metrics validate only the hook/selection contract.

The metric sink receives namespaced scalar dictionaries on optimizer-step axes.
The CLI uses W&B, with online/offline/disabled mode explicit. Local
`metrics.jsonl` and `run.json` preserve a verification copy. Logs include the
window's correctly reduced loss, learning rate, gate-gradient norm, gate-update
norm, gate min/mean/max/mass, cutoff where applicable, examples/input tokens/answer
tokens per second and peak allocated/reserved VRAM. Counts and throughput describe
the current process session; committed example position survives a resume.
Final diagnostics are emitted even when the last step falls between log intervals.
Window loss describes the forwards before the update; gate summaries and update
norm describe the resulting parameters. Validation metrics describe that resulting
state.

## Gate-only checkpoint and resume contract

Trainer checkpoint directories contain:

- `gates.pt`: ticket 006's versioned envelope, including selected factors,
  gate logits, temperature, configuration and factor provenance.
- `optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `trainer_state.json`:
  Trainer's optimizer, scheduler, Python/NumPy/Torch/device RNG and step state.
- `run.json`: exact run settings, software, data-content digest, ordered IDs,
  objective, target settings and supplied provenance metadata.
- `runner.json`: committed data position, explicit current permutation and
  lexicographic validation-selection state.
- `selected_gates.pt`, when validation has selected a model: the actual selected
  gate envelope, which can differ from the checkpoint's current training state.

No frozen backbone state or `save_pretrained` artifact is written. Factors are
included in each small gate checkpoint; they are necessary to preserve spectral
coordinates. Restoration validates base identity and factors through ticket 006,
then rebuilds optimizer parameter groups against the restored gates. It performs
no SVD. Default Trainer model loading and best-model loading cannot bypass this
contract.

Runner metadata uses format version 2. A relocated checkpoint preserves both the
current training state and the selected weights, without depending on the old
run directory. Resume validates both envelopes with ticket 006 and recreates
`best/` from the saved selection. Older version-1 runner checkpoints are rejected
instead of silently losing their selected model. Existing output metadata cannot
be overwritten by a different run configuration.

Save only at completed optimizer steps. An interruption inside accumulation
discards that unfinished window and replays it from the latest checkpoint.
Resume with the same total `max_steps` and scheduler horizon; use a callback to
stop an interrupted comparison early rather than shortening that horizon.
Changed settings, data contents/order, objective, target configuration, software
or supplied metadata are rejected.

The sampler uses `random.Random(shuffle_seed + epoch)` to produce a persisted
permutation, independently of training RNG. Trainer's normal batch skip is checked
against the saved cursor. A dedicated loader generator prevents iterator creation
from consuming training RNG. A plain single-device loader avoids Accelerate's
skip-wrapper resetting the sampler epoch when resuming in later epochs.

## Bounded verification

The approved script is `experiments/gates/verify_training.py`. It exposes only
physical GPU 1 as local `cuda:0`, loads
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`,
and requires an explicit `--layer` choice for its `gate_proj` fixture. The
initial layer-27 fixture failed reconstruction; its report and the subsequent
dense-versus-factorized diagnostic are preserved. The owner approved layer 0
as the infrastructure fixture, with unchanged thresholds and initialization.
This does not resolve layer-27 fidelity or change the layer-26 `down_proj`
research target in tickets 011/012.

Each formulation uses four uninterrupted updates, two interrupted plus two resumed
updates, and two one-update split/unsplit comparisons: **20 updates total**.
Independent initialization is 0.8; cutoff initialization is `0.6*(rank+1)`,
temperature 2. Seeds are 11/13/17, Adam learning rate 0.001, constant scheduler,
microbatch 1/accumulation 4 (equivalent unsplit batch 4). The manifest split seed
stays 7. At most 24 distinct diagnostic fitting examples and 32 validation-example
forward passes are allowed. Context limit is 2048 with rejection, no truncation.
No generation accuracy or test evaluation runs.

The GPU-time cap is 1800 seconds including setup, SVD, training, comparisons,
checkpoint IO and validation. Update attempts are persisted before execution;
existing output directories cannot reset the budget. Failures stop execution and
write a failed report rather than automatically retrying. Use an outer process
timeout as well. Cached model/data acquisition occurs before the GPU-time clock.

Reconstruction uses ticket 006's predefined tolerances and its owner-reviewed
masked-padding acceptance decision in `dc15f08`: weights, projection outputs,
and valid-token logits must pass. All-position logit differences and the
original strict pass/fail are retained as diagnostics. Other FP32 comparisons
use `rtol=1e-4`, `atol=1e-5`, and report measured absolute/relative discrepancies.
Checks cover gradients, updates, frozen-state integrity, reload logits, resume,
data order, checkpoint files, throughput and peak VRAM. These are machinery
checks, not controlled recovery or evidence of task-performance improvement.

## Environments and commands

Use the general `.venv`, now pinned to PyTorch 2.14.1+cu126 and Transformers
5.20.2, with Accelerate 1.11.0. The owner approved these current versions after
reviewing the initial LASER-version plan. `.venv-laser` remains pinned separately
to PyTorch 2.8.0+cu126 and Transformers 4.57.6 and is never synchronized here.
The CUDA 12.6 wheel remains compatible with the host driver. There is no third
ticket-specific environment.

Transformers 5 removed the automatically populated `config._commit_hash` metadata
that ticket 006 validates. The shared `qwen_gates.load_pretrained` helper verifies both
resolved configuration files against the immutable snapshot SHA, loads that
same explicit revision, and supplies the verified marker to 006. It changes no
target-resolution or factor/checkpoint convention. CLI resume constructs gates
directly from the saved envelope instead of running a throwaway SVD.

From `science-dl/final-project`:

Use the merged modules directly:

```sh
UV_CACHE_DIR=/tmp/nyu-final-project-uv-cache UV_LINK_MODE=symlink uv sync --locked
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked pytest -q
uv run --locked ruff check gate_training.py experiments/gates/verify_training.py tests
```

For a bounded verification, set `HF_HOME` to a valid existing pinned-model cache,
`COUNTERFACT_PATH` to the existing raw CounterFact JSON, and `VERIFY_OUTPUT` to a
new ignored output directory. Load W&B credentials through a secure environment
or uv's `--env-file`, never command-line tokens.

```sh
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  timeout --signal=TERM 1800 \
  uv run --locked python experiments/gates/verify_training.py --layer 0 \
    --manifest experiments/gates/data/counterfact-split-v1.json \
    --dataset "$COUNTERFACT_PATH" --output "$VERIFY_OUTPUT"
```

Default loading is cache-only. The owner has authorized fetching the pinned
model/tokenizer and original CounterFact source if missing, but cached artifacts
are preferred. The outer timeout is conservative: it includes Python startup
and acquisition time too. The internal report separately measures GPU setup
onward. All numerical tolerances remain fixed after a failure.
`--gpu-seconds` can reduce the internal cap below 1800 to account for time
already spent in the shared verification budget. It cannot increase that cap.

For a custom bounded command, write an explicit `RunConfig` JSON and target
JSON using ticket 006's schema, then call:

```sh
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  uv run --locked python gate_training.py \
    --targets "$TARGETS_JSON" --run-config "$RUN_JSON" \
    --manifest experiments/gates/data/counterfact-split-v1.json \
    --dataset "$COUNTERFACT_PATH" --partition diagnostics \
    --output "$NEW_RUN_DIRECTORY"
```

Add `--resume "$CHECKPOINT_DIRECTORY"` to continue the saved total step budget.
This documents the entry point; it does not authorize another experiment.
