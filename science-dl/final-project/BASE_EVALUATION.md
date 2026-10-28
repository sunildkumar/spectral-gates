# Fixed base-model measurements

The [baseline report](experiments/base-evaluation/README.md) and its
[artifact index](experiments/base-evaluation/artifacts.json) bind measurements
to the reviewed data/scorer dependency, pinned model, fixed protocols and saved
per-example outputs. The [preparation guide](EVALUATION_SUITE.md) defines the
unchanged task scoring and FineWeb chunk rules.

`base_evaluation.py freeze` creates a new suite file before measurement. It
verifies every manifest against the prepared artifact index and fixes exactly
eight primary tasks, each weighted `1/8`. TruthfulQA MC2 contributes one weight;
MC1 and LASER pointwise contribute zero. `aggregate_tasks(suite, results)`
requires every primary task and matching protocol, manifest and ordered IDs.
Missing tasks produce `macro_task_score=None` and explicit missing IDs. Invalid
coverage, nonfinite scores or mismatched identities fail. The score is
`100 * mean(primary_score)`, a **macro task score**, because MC2 measures
probability mass rather than accuracy. Do not pool task losses or perplexities.

## Standalone execution

Run from `science-dl/final-project` with the general locked CUDA runtime.
`--no-sync` reuses an already compatible environment; it must not synchronize an
environment in use. CPU source audits additionally need the locked
`recovery-data` group. The measured run's exact runtime/cache paths, commands,
device assignments and source hashes are retained in the external execution
record linked by the report. These examples require an existing pinned local
model cache and owner-approved GPU allocation.

```sh
export ARTIFACT_ROOT=/path/to/new/persistent/baseline
export HF_HOME=/path/to/existing/complete/huggingface/cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$ARTIFACT_ROOT"
uv run --no-sync python base_evaluation.py freeze \
  --prepared-index experiments/evaluation-suite/artifacts.json \
  --output "$ARTIFACT_ROOT/suite-v1.json"

CUDA_VISIBLE_DEVICES=0 uv run --no-sync python base_evaluation.py tasks \
  --suite "$ARTIFACT_ROOT/suite-v1.json" --output "$ARTIFACT_ROOT/tasks-gpu0" \
  --tasks counterfact hotpotqa wikidataqa epistemic --batch-size 4
CUDA_VISIBLE_DEVICES=1 uv run --no-sync python base_evaluation.py tasks \
  --suite "$ARTIFACT_ROOT/suite-v1.json" --output "$ARTIFACT_ROOT/tasks-gpu1" \
  --tasks fever bios_gender bios_profession truthfulqa_mc2 truthfulqa_mc1 \
    truthfulqa_laser_pointwise --batch-size 4
# Run only after the preceding job on this physical GPU has exited.
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python evaluate_lm.py \
  --suite "$ARTIFACT_ROOT/suite-v1.json" --output "$ARTIFACT_ROOT/lm" --batch-size 4

CUDA_VISIBLE_DEVICES='' uv run --no-sync python verify_base_evaluation.py sources \
  --suite "$ARTIFACT_ROOT/suite-v1.json" --output "$ARTIFACT_ROOT/source-audit.json"
CUDA_VISIBLE_DEVICES='' uv run --no-sync python verify_base_evaluation.py results \
  --suite "$ARTIFACT_ROOT/suite-v1.json" \
  --task-roots "$ARTIFACT_ROOT/tasks-gpu0" "$ARTIFACT_ROOT/tasks-gpu1" \
  --lm-root "$ARTIFACT_ROOT/lm" --source-audit "$ARTIFACT_ROOT/source-audit.json" \
  --output "$ARTIFACT_ROOT/baseline-index.json"
```

Use fresh paths for every attempt. The task worker records model-state hashes
before/after evaluation, elapsed scoring time and peak allocated/reserved CUDA
memory. Each task retains the inherited `result.json` and `examples.jsonl`,
including candidate log probabilities or generated completions, answer NLL sums
and counts, IDs, numerical settings and implementation hashes. A fixed two-row
subset is scored twice using the shared scorer and saved as `repeat.json`.
The full model hash covers every named parameter and buffer.

Source verification reconstructs all complete prepared records from pinned local
source bytes, compares them exactly, and stores literal records and prompt/answer
token IDs for the first two and last monitoring examples. CounterFact parses only
complete calibration-prefix facts; it does not decode reserved facts. Result
verification independently recomputes metrics from outputs and source labels,
validates ordered coverage, compares the first 24 validation prompts to the
historical CounterFact reference, and checks every LM chunk/count against the
prepared dataset. It emits a content-addressed baseline ID.

## Callable interface

Task evaluation uses the existing API:

```python
from suite_scoring import evaluate_manifest

result = evaluate_manifest(
    model, tokenizer, manifest_path=task_manifest, output_dir=fresh_task_output,
    subset="monitoring", method="base", batch_size=4,
)
```

The standalone worker places the pinned untouched model on the selected GPU,
disables TF32 and uses FP32/eager attention. For caller-owned learned gates use
the existing `method="learned", handle=active_handle` contract.

FineWeb evaluation is reusable independently of the CLI:

```python
from evaluate_lm import evaluate_lm

result = evaluate_lm(
    model, tokenizer, prepared=prepared_fineweb_directory,
    output_dir=fresh_lm_output, batch_size=4,
    method="learned", handle=active_handle,
)
loss = result["metrics"]["token_mean_ce"]
```

`evaluate_lm` verifies the prepared manifest, token arrays, document isolation and
chunk coverage using `load_prepared(..., partition="validation")`. It uses
`NextTokenCollator`, passes no answer-only mask, shifts logits/labels exactly
once, computes FP32 token CE, accumulates each chunk in FP64, and uses
`math.fsum(chunk_nll)/sum(valid_targets)`. Real EOS remains scored when its token
ID also serves as padding. No cross-document attention or targets are introduced.
`chunks.jsonl` retains every document/offset, CE sum and count. `result.json`
contains CE, `exp(CE)`, exact totals, protocol/software identities and cost.

Both evaluators preserve caller module modes and RNG, make no optimizer updates,
and use uncached teacher forcing. The inherited task generator uses its fixed
greedy cache settings. The evaluator does not read a training iterator or select
checkpoints. Ticket 019 should bind the suite and baseline hashes, preserve this
arithmetic and retain both primary and secondary metrics. Training selection in
020 uses LM validation loss only; downstream measurements remain diagnostics.
