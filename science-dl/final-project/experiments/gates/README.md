# CounterFact data handoff (ticket 007)

All gate formulations and shared evaluations use
[`data/counterfact-split-v1.json`](data/counterfact-split-v1.json).
The manifest stores actual assignments, ordered IDs, exclusions, dataset hashes,
preprocessing provenance, immutable model/tokenizer revision, and the fixed
24-example fitting subset. Raw JSON and tokenized caches stay outside Git.

## Agreed partitions

The owner's ticket-007 handoff specifies split seed **7**, **80% fitting / 20%
validation of eligible calibration facts**, and **24 diagnostic examples**.
These choices are independent of training initialization and dataloader shuffle
seeds. A local `random.Random(7)` shuffles eligible fact IDs in original dataset
order. Fitting takes `int(0.8 * eligible_facts)` facts; validation gets the
remainder. Example lists within each partition retain original dataset order.
Diagnostics are the first 24 fitting examples in that order (eight whole facts),
not a representative random sample or a separate evaluation partition.

| Partition | Facts | Examples | Use |
| --- | ---: | ---: | --- |
| Baseline calibration | 4,384 represented | 13,151 | Ticket-001 LASER search |
| Gate fitting | 3,506 | 10,518 | Gate optimization; fitting-only checkpoint selection in 011/013–015 |
| Gate validation | 877 | 2,631 | Held out from gate fitting; shared evaluator metrics |
| Baseline test | 17,536 represented | 52,606 | Separate, explicitly requested final comparison |
| Diagnostics | 8 fitting facts | 24 fitting examples | Fixed repeated batch (011) |

CounterFact contains 21,919 facts expanded into 65,757 examples. The baseline
split remains exactly `[0, 13151)` calibration and `[13151, 65757)` test.
There is one boundary-crossing fact: two of its examples are in calibration and
one in test. Its calibration examples are excluded from gate fitting/validation;
its test example stays in baseline test. All other test facts are also excluded
from gate fitting/validation. With three consecutive examples per fact and one
contiguous boundary, at most one fact can cross. No baseline example moves.

Both approaches adapt using the calibration portion and can be compared on the
same held-out test portion. Their use of calibration differs: LASER searches over
the whole calibration portion; gates optimize on fitting. The runner supports
validation-based selection, but ticket 011 and the plans for 013–015 select by
fitting loss and evaluate validation afterward. Validation scores for the
already-selected LASER are not independent of its selection. This does not
invalidate a comparison on untouched
test data or establish an unfair advantage. Resubsetting saved predictions does
not undo the original selection. Preserve this provenance when reporting results,
including any full-calibration evidence used to choose the matrix for gates.

## Rebuild and validate

Run from `science-dl/final-project` using the general locked `.venv`.
Use `CUDA_VISIBLE_DEVICES=''` for CPU-only checks; selecting the general CUDA
build of PyTorch does not itself authorize a GPU experiment.
Download the [original CounterFact JSON](https://rome.baulab.info/data/dsets/counterfact.json)
to a location outside Git, then generate the manifest:

```sh
uv run --locked python gate_data.py \
  --dataset /tmp/counterfact.json \
  --output experiments/gates/data/counterfact-split-v1.json \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd
```

The downloaded bytes used here match ticket 001's recorded SHA-256:
`d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f`.
The model and tokenizer commit matches
[`../laser/smoke-batch32/config.json`](../laser/smoke-batch32/config.json).
No running search configuration or process is consulted.

`read_dataset(path)` computes SHA-256 from the actual file bytes.
`load_manifest_and_validate(path, raw, digest)` also hashes canonical JSON, so
changed question/answer text is rejected even if a caller supplies a stale byte
digest. It rebuilds and compares every recorded field, including baseline ranges,
assignments, IDs, exclusions, and preprocessing provenance. A named preprocessing
version and scoped AST hash pin only `preprocess` and `split_manifest`; comments,
formatting, and unrelated evaluator changes do not invalidate the manifest.
Changes to either function require explicit provenance review and manifest refresh.
These functions currently depend only on builtins and their arguments; any new
helpers or module-level dependencies must enter the hash scope, with a version
bump. JSON assignment-map keys are strings, including when CounterFact's original
`case_id` values are integers.

`load_manifest(path)` alone only checks schema version; consumers should use the
validated loader or `load_partition`:

```python
from gate_data import load_partition

fitting = load_partition(manifest_path, dataset_path, "fitting")
validation = load_partition(manifest_path, dataset_path, "validation")
diagnostics = load_partition(manifest_path, dataset_path, "diagnostics")
# "test" is available only when explicitly requested by the final evaluator.
```

Record the manifest file digest in run/checkpoint metadata. FineWeb (010) should
reuse explicit revisions, content digests, persisted assignments, and separate
sampling/training seeds, but use its own document-grouped manifest and plain-text
objective rather than this CounterFact schema/collator.

## Answer-only batches and loss

```python
from transformers import AutoTokenizer
from gate_data import AnswerOnlyCollator, answer_loss, load_manifest

manifest = load_manifest(manifest_path)  # Dataset was validated above.
revision = manifest["model"]["tokenizer_revision"]
tokenizer = AutoTokenizer.from_pretrained(manifest["model"]["name"], revision=revision)
collator = AnswerOnlyCollator(tokenizer, revision=revision, max_length=2048)
batch = collator(diagnostics)
outputs = model(**collator.model_inputs(batch))
# For custom loss/metrics, retain batch metadata and use outputs.logits:
losses = answer_loss(outputs.logits, batch)
token_mean = losses["per_example_sum"].sum() / losses["answer_lengths"].sum()
example_mean = (losses["per_example_sum"] / losses["answer_lengths"]).mean()
```

This imports the existing LASER `answer_tokens` and `answer_nll` functions without
modifying the vendored implementation. Raw prompts, leading answer spaces,
joint-prefix tokenization, and separate-continuation fallback with exact decoded
round-trip validation remain identical. No chat template or special tokens are
added. Right padding uses the tokenizer's EOS ID unless explicitly overridden.
Prompt and padding labels are `-100`, masked by position, so a real EOS answer
token remains a target. Labels are **unshifted**: the causal LM shifts internally,
and the last prompt logit predicts the first answer token.

Batches include `example_ids`, `prompt_lengths`, and `answer_lengths` for metrics.
Only `input_ids`, `attention_mask`, and `labels` pass through `model_inputs` to
Qwen. Move those tensors to the model's device before forwarding and move the
batch tensors likewise before calling `answer_loss`; metadata lists remain on
CPU. The returned summed NLLs retain autograd and token counts use the logits'
device. Ticket 008 owns normalization over accumulated microbatches: sum answer
NLL and divide by the total answer-token count across the accumulation window,
not an unweighted mean of microbatch means. Generation metrics belong to 009.

The initial context limit is 2,048 prompt-plus-answer tokens, configurable via
`max_length`. Overlong examples raise with their ID and length; neither prompt
nor answer is truncated. This is an initial collation setting, not a measured
length bound or approved experiment budget. Persist `collator.tokenization_metadata()`
with downstream tokenized artifacts, together with the dataset/manifest digests
and example IDs. Callers must load the tokenizer from that exact revision; a
revision string on its own cannot establish the provenance of an arbitrary
supplied tokenizer object. This ticket creates no tokenized caches.

## Verification

```sh
uv run --locked pytest -q
uv run --locked ruff check gate_data.py tests/test_gate_data.py
uv run --locked ruff format --check gate_data.py tests/test_gate_data.py
```

The local CPU suite passed **108 tests and 11 subtests**, including **25 data and
collator tests** (6 subtests). Fixtures exercise aligned and crossing boundaries,
integer IDs after JSON round trips, fact grouping/test exclusion, reproducibility,
changed text and tampered metadata rejection, scoped preprocessing provenance,
named partition loading, multi-token answers, boundary fallback, positional
EOS/padding masks, causal shifting,
unequal-length loss and gradient agreement, FP16/BF16 loss and gradient parity
without a full-context FP32 copy, and context-limit rejection.
Manifest regeneration from the downloaded dataset is checked byte for byte.
The reused CPU environment has the same dependency declarations and lockfile as
this branch. No model weights, GPU experiments, test-set performance evaluation,
or interaction with the running LASER search are part of this verification.
