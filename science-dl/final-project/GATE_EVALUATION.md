# Shared CounterFact evaluation

`gate_evaluation.py` evaluates base Qwen, one fixed LASER matrix, and saved or
in-memory spectral gates on the exact IDs of a validated ticket-007 partition.
It calls the existing vendored LASER `evaluate` function, rather than copying its
scoring implementation. It does not train gates, choose a matrix/rank, or run a
search.

## Protocol and outputs

Raw prompts, leading answer spaces, and boundary-tokenization fallback are
unchanged. Generation is greedy with `max_new_tokens=10`, `min_new_tokens=1`,
left EOS padding, attention masks, and caching. Primary accuracy applies the
original stripped, lowercased substring match to the completion only.
Prompt-plus-completion accuracy is diagnostic. Answer CE comes from a separate
teacher-forced, uncached pass with right padding and per-example cropping:

- Token mean: sum of answer NLL / sum of answer-token counts.
- Example mean: mean of each example's answer NLL / its answer-token count.

The causal shift includes the final prompt position predicting the first answer
token. Prompt and padding predictions do not enter answer loss. The scorer
releases vocabulary logits each batch; returned objects contain JSON data only.

Every new output directory contains `examples.jsonl` with the original evaluator
rows (stable example/fact IDs, raw prompt/answer, completion, correctness,
summed/mean NLL, answer-token count, generated-token count, boundary mode), and
`result.json` with `schema_version`, `metadata`, and `metrics`. The Python return
also includes `rows`. All methods have the same outer schema and metric keys;
intervention-specific metadata identifies base, LASER, or learned gates.

Metadata binds the dataset and manifest digests, ordered evaluated IDs and their
digest, original scorer and entry-point source hashes, immutable model/tokenizer
revision, tokenization/scoring settings, batch size, precision, eager attention,
TF32/determinism settings, device, CUDA runtime, and package versions. LASER
records its matrix, retained rank, and SVD checks. Learned evaluation records
the checkpoint path/digest when supplied, target/factor manifest, gate-state
digests, and gate/cutoff summaries. In-memory validation has no checkpoint file
yet; its gate-state hashes identify the evaluated parameters.

Only FP32/eager, a single device, the agreed immutable
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`,
and disabled CUDA TF32 are accepted. The maintained loader verifies resolved
immutable configuration paths before marking provenance. Externally loaded
tokenizers must retain the matching commit marker or resolved immutable
vocabulary paths; a caller-supplied revision string alone is insufficient.
All module training modes, including mixed child modes, are restored on success
or failure. Temporary LASER edits and checkpoint installations are also restored;
gate parameters, gradients, and caller-owned handles are not updated.

## Commands

Run from `science-dl/final-project`. Use the standard `.venv-laser` for standalone
comparisons against the original LASER runtime, and the general `.venv` for the
training callback. Do not synchronize general groups into `.venv-laser`:

```sh
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-laser"
uv sync --locked --no-default-groups --group laser --group dev
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="/path/to/immutable/model/cache"

uv run --locked --no-default-groups --group laser python gate_evaluation.py evaluate \
  --manifest experiments/gates/data/counterfact-split-v1.json \
  --dataset /path/to/counterfact.json --partition diagnostics \
  --method base --batch-size 4 --output /tmp/evaluation-base

uv run --locked --no-default-groups --group laser python gate_evaluation.py evaluate \
  --manifest experiments/gates/data/counterfact-split-v1.json \
  --dataset /path/to/counterfact.json --partition diagnostics \
  --method laser --layer 26 --projection down_proj --fraction 0.6 \
  --batch-size 4 --output /tmp/evaluation-laser

uv run --locked --no-default-groups --group laser python gate_evaluation.py evaluate \
  --manifest experiments/gates/data/counterfact-split-v1.json \
  --dataset /path/to/counterfact.json --partition validation --limit 24 \
  --method learned --checkpoint /path/to/checkpoint-or-gates.pt \
  --batch-size 4 --output /tmp/evaluation-learned
```

Model downloads require `--allow-download`; otherwise loading uses the local
immutable cache only. Dataset download is separate. `--limit N` evaluates exactly
the first N IDs in the named partition, records them, and rejects limits beyond
the available examples. Match partitions, limits, batch sizes, token limits,
and numerical settings across methods. `max_length` defaults to 2048 for the
complete prompt plus answer; overlong examples raise instead of truncating.
Generation must also fit the model context.

Final test scoring requires the separate `test` command with `--partition test`.
The ordinary `evaluate` command rejects test before loading a model; neither
validation nor checkpoint selection invokes it. Fix configurations before
running the final comparison.

## Training callable and checkpoint ownership

The training callback interface is
`validation_hook(model, optimizer_step) -> dict[str, finite scalar]`.
Its saved `gates.pt` is exactly the ticket-006 handle checkpoint; passing either
that file or its containing directory to the evaluator works. No import of the
training runner is required.

```python
from gate_evaluation import ValidationEvaluator

trainer.validation_hook = ValidationEvaluator(
    tokenizer,
    handle=lambda: trainer.handle,
    manifest_path=manifest_path,
    dataset_path=dataset_path,
    output_dir=run_dir / "validation",
    batch_size=4,
    max_length=2048,
)
```

The lambda retrieves the current handle after the runner replaces it during
resume. Each call writes a fresh `validation/step-N/attempt-000/` (then `001`,
`002`, and so on for repeated steps) and returns scalar metrics including
`primary_accuracy`, `token_mean_answer_loss`, example-mean loss, and counts.
Completed and partial attempts remain intact. This lets training resume from an
earlier checkpoint and repeat validation after a crash without overwriting or
rejecting the prior attempt. Standalone `evaluate_partition` still refuses an
existing destination. The hook accepts validation only; its settings cannot
override the method or partition.

The runner alone owns the selected checkpoint, saves it, and resumes selection
state. Its rule maximizes primary accuracy, then minimizes token-mean answer CE,
then selects the earliest optimizer step. `checkpoint_selection_key(metrics,
step)` exposes the same stateless tuple for independent consumers/tests; the
evaluator holds no best-checkpoint state and does not duplicate the runner.
Do not pass a single composite metric to Trainer's ordinary best-model selector,
which cannot represent the lexicographic rule.

## Monitoring without validation selection

Use `ValidationMonitor` when fitting loss owns selection. It is a separate
Trainer callback; do not install its evaluator as `trainer.validation_hook`,
whose accuracy/loss keys activate the legacy validation-selection rule.

```python
from validation_monitor import ValidationMonitor

monitor = ValidationMonitor(
    ValidationEvaluator(
        tokenizer, handle=lambda: trainer.handle,
        manifest_path=manifest_path, dataset_path=dataset_path,
        output_dir=run_dir / "monitor", batch_size=16, max_length=2048,
    ),
    history_path=run_dir / "validation-history.jsonl", interval=100,
).bind(trainer)
trainer.add_callback(monitor)
```

This evaluates at training start, every 100 optimizer updates and training end.
Identical final steps reuse their completed measurement. After loading the
fitting-selected checkpoint, update `trainer.handle` and call
`monitor.measure(phase="selected_reload", step=selected_step)`.
All target counts use the same API. Records include answer-token CE, accuracy,
correct count, example/token coverage and duration, with a separate validation
step axis in local metrics and W&B.

Evaluation restores mixed module modes and Python, NumPy, CPU and initialized
CUDA RNG states on success or failure. It does not advance the training loader,
update the optimizer or select a checkpoint. Resume resolves the current handle.
Completed records are keyed by gates, manifest/factor identity, evaluator inputs
and step; started/failed attempts and per-example evidence remain intact.
Repeated validation is monitoring on reused data, not an untouched test.

## Comparison limits

The historical LASER search accessed the entire calibration partition, including
the subsequently defined gate validation subset. Its layer-26 `down_proj`,
60%-retained-rank candidate is the recorded loss-motivated reference, rather
than the sweep's accuracy-selected winner. These evaluations use a fixed
caller-specified intervention and do not make its selection validation-independent.
The 24 diagnostic fitting examples are a machinery check, not a generalization
estimate. No gate fitting or task improvement is demonstrated here.

Saved calibration predictions are not reused by this entry point: every
evaluation invokes the original scorer on validated IDs. Historical selection
access cannot be undone by resubsetting predictions.

## Verification

CPU fixtures require no model/dataset downloads:

```sh
UV_PROJECT_ENVIRONMENT="$PWD/.venv" \
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked pytest -q
UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv run --locked ruff check \
  gate_evaluation.py tests/test_gate_evaluation.py experiments/gate-evaluation/verify.py
```

These commands select the general environment explicitly, even if the standalone
commands above were run in the same shell. The integration cases use the merged
training runner and a tiny random Qwen
model to compare uninterrupted and resumed updates, validation metrics, selected
gate checkpoints, and restoration of mixed module modes. They execute on CPU.

The legacy evaluator subset can also run without GPUs in `.venv-laser`:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  UV_PROJECT_ENVIRONMENT="$PWD/.venv-laser" \
  uv run --locked --no-default-groups --group laser --group dev pytest -q \
  tests/test_gate_evaluation.py tests/test_gate_data.py \
  tests/test_qwen_gates.py tests/test_laser_qwen.py
```

Runner integration cases skip in that environment because its LASER group does
not install the training dependency Accelerate.

The bounded model check uses 24 saved diagnostic fitting examples and the first
24 validation examples, identical across base, fixed layer-26 LASER, independent
layer-0 gates, and cutoff layer-0 gates. Both gate checkpoints are reloaded and
rescored. No optimization occurs. Exact row/NLL and aggregate parity with the
original evaluator is required for base and fixed LASER; timing is excluded.
The verification command retains the original ticket-006 tolerances and strict
stop-on-failure behavior. Interpret its all-position and valid-position flags
under the current [numerical fidelity policy](AGENTS.md#numerical-fidelity-allows-documented-roundoff):
explained harmless roundoff can be accepted without rewriting the raw verdict.

```sh
timeout 1800s env CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  UV_PROJECT_ENVIRONMENT="$PWD/.venv-laser" \
  uv run --locked --no-default-groups --group laser \
  python experiments/gate-evaluation/verify.py \
  --dataset /path/to/counterfact.json \
  --manifest experiments/gates/data/counterfact-split-v1.json \
  --output /tmp/gate-evaluation-verification
```

The [verification report](experiments/gate-evaluation/README.md) explains the
expected behavior, method, measured results, and limits, with links to raw evidence.
Keep regenerable checkpoints, raw predictions, and large artifacts outside Git.
