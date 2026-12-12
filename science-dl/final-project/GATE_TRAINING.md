# Frozen-backbone gate training

`gate_training.py` trains spectral gates with Hugging Face Trainer while keeping
the language-model weights and SVD factors fixed. It supports answer-only causal
cross-entropy and masked output-matching losses on one device in FP32.

The [verification report](experiments/gates/verification-ticket008/README.md)
tests whether all-open gates reproduce the original model, accumulated gradients
match an unsplit batch, and checkpoint/resume reproduces uninterrupted training.
It records passing runner checks and a reconstruction discrepancy traced to
finite-precision arithmetic, including measured answer-loss and prediction effects.

## Constructing a run

Supply an active `qwen_gates.GatedModelHandle`, examples and collator from
`gate_data`, an explicit `RunConfig`, and an output directory. Place the model on
its intended device first. Only `handle.gate_parameters()` enter the optimizer;
an extra trainable parameter is an error.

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

Seed initialization **before** constructing the model and gates. Trainer uses the
training seed; data order uses `random.Random(shuffle_seed + epoch)`. Gate
initialization and cutoff temperature belong to the target configuration.
`RunConfig` also controls Adam/SGD, clipping, warmup, constant/linear/cosine
scheduling, and logging/checkpoint/validation intervals. `max_steps` is the total
optimizer-update budget, including updates before a resume.

Gradient checkpointing defaults to off. An explicit
`RunConfig(gradient_checkpointing=True, ...)` enables Transformers' maintained
non-reentrant checkpointing with RNG preservation. Backbone weights and SVD
factors stay frozen; frozen embedding outputs do not require gradients.
FP32, the complete valid-token loss and its
accumulation denominator stay the same. The training KV cache stays disabled.
The mode and checkpoint arguments are recorded in the run identity; resume
rejects a mode change, while older identities without the field mean off.

The Qwen CLI uses eager attention with TF32 disabled. The library accepts CPU (`cpu=True`)
or one explicitly selected CUDA device, mapped to local `cuda:0`. The ticket-008
CLI and verification script require physical GPU 1. Device selection does not
reserve a GPU or authorize its use.

Model-configured campaign settings can declare `gradient_checkpointing` per job;
it becomes the same `RunConfig` field. Qualification shape probes enter training
mode when checkpointing is enabled, then restore every module's previous mode,
including after failure. Thus the backward probe exercises recomputation rather
than the evaluation path. Tiny-Qwen CPU tests compare logits, answer-window
losses, adapter gradients and Adam updates across both modes for independent
gates, cutoff gates and PEFT LoRA, and exercise portable checkpoint replay.
These CPU checks do not establish GPU memory feasibility.

## Objectives and accumulation

Answer-only loss is the sum of causal negative log-likelihoods divided by the
number of answer tokens. Each accumulation window uses **one shared token
denominator**, including partial final microbatches. Averaging microbatch means
would incorrectly give short answers more weight. `gate_data.AnswerOnlyCollator`
owns tokenization, masking, metadata and overlength rejection; `answer_loss`
applies the causal shift once.

Custom objectives implement `name` (stable identity), `count(batch)` (scalar loss
elements), and `loss_sum(model, batch)` (differentiable scalar sum).

| Objective | Batch fields | Denominator |
| --- | --- | --- |
| `LayerOutputMSE(module_path)` | `layer_inputs`, detached `target_outputs`, binary `valid_mask`, `example_ids` | Valid positions × output width |
| `FullModelOutputMSE` | `input_ids`, `attention_mask`, detached `target_logits`, `example_ids` | Valid tokens × vocabulary size |

Both MSE objectives select valid positions before computing squared error.
Teachers, cached targets and data sampling are the caller's responsibility.

## Validation and diagnostics

The optional hook `(model, optimizer_step) -> metrics` runs in evaluation mode
without gradients and returns finite scalar metrics. Prior module modes are
restored even on failure. If both `primary_accuracy` and
`token_mean_answer_loss` are present, selection maximizes accuracy, then minimizes
loss, then favors the earliest step. Selected gates and metrics go in `best/`.
Other metrics are logged without selection. Generation scoring is supplied
separately by ticket 009.

New task-supervised runs can opt into a named primary score and exposure-based,
resumable early stopping using the [shared supervised contract](SUPERVISED_TRAINING.md).
This supports scores such as MC2 probability mass without relabeling them accuracy.

The CLI logs to W&B and `metrics.jsonl`. Each update records its loss, learning
rate **used for that update**, gate-gradient/update norms, gate min/mean/max/mass,
cutoff, throughput and peak allocated/reserved VRAM. Loss describes pre-update
forwards; gate summaries and validation describe the resulting model. Throughput
measures the current session and includes diagnostic overhead.

## Checkpoint and resume

Training checkpoints omit the frozen backbone:

| File | Contents |
| --- | --- |
| `gates.pt` | Qwen gate envelope: factors, logits, configuration and provenance |
| `optimizer.pt`, `scheduler.pt` | Optimization state |
| `rng_state.pth`, `trainer_state.json` | RNG, optimizer step and Trainer state |
| `run.json` | Settings, software, objective, data digest/order and provenance |
| `runner.json` | Committed data position/permutation and validation selection |
| `selected_gates.pt` | Selected gate envelope, when validation has selected a model |

Reload validates factors through `qwen_gates.load_gates`, performs no SVD, and
rebuilds optimizer groups against restored parameters. Runner format version 2
preserves selected weights even when only a checkpoint directory is moved.

Resume requires matching settings, data contents/order, software and provenance.
Keep the same total `max_steps` and scheduler horizon. A checkpoint that already
reached that budget is rejected. Checkpoints are saved at optimizer boundaries;
an unfinished accumulation window is replayed from the last saved boundary.
Dedicated data-order RNG and loader generators prevent iterator creation from
perturbing training RNG.

## Commands

Use the general project `.venv`; `.venv-laser` is for the original LASER
implementation. See [environment setup](README.md#python-environments).
From `science-dl/final-project`:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked pytest -q
uv run --locked ruff check gate_training.py experiments/gates/verify_training.py tests
```

For training, supply target JSON using [the Qwen schema](QWEN_GATES.md) and run
JSON using `RunConfig` fields. `COUNTERFACT_PATH` must match the data manifest;
use an ignored output directory.

```sh
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  uv run --locked python gate_training.py \
    --targets "$TARGETS_JSON" --run-config "$RUN_JSON" \
    --manifest experiments/gates/data/counterfact-split-v1.json \
    --dataset "$COUNTERFACT_PATH" --partition diagnostics \
    --output "$NEW_RUN_DIRECTORY"
```

Add `--resume "$CHECKPOINT_DIRECTORY"` to resume. Only `fitting` and `diagnostics`
partitions are exposed. Model loading is cache-only unless `--allow-download` is
supplied; `qwen_gates.load_pretrained` verifies the immutable model/tokenizer
revision. Supply W&B credentials through the environment or uv's `--env-file`.
The verification report provides the bounded comparison command.
