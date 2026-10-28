# Frozen downstream evaluation and plain-text LM data

The suite prepares data for measuring transfer from generic-text spectral gates.
Data preparation and CPU fixtures do not measure the base model's task scores.
Use the existing CounterFact evaluator for its unchanged validation protocol;
the other adapters share `suite_scoring.py`.

## Common records and scorer

Adapters provide `example_id`, `group_id`, and the exact base-model `question`
prompt. Generation records additionally provide `answer` (including its leading
space). Candidate records provide ordered literal continuation `candidates` and
parallel binary `labels`. Single-gold tasks have exactly one positive label; MC2
may have several. Ordinary candidate ties choose the first source candidate.
Official MC1 instead requires the gold score to strictly exceed every false
choice; a tie is incorrect.

`prepare_pool(output, task=..., protocol=..., records=..., source=...)` retains
the **complete** processed pool as `pool.jsonl` alongside `manifest.json`. The
protocol declares `kind`, `primary_metric`, and, for generation,
`max_new_tokens`. Source provenance binds dataset/config/revision, ordered
source splits/files and their byte hashes, preprocessing/filter definitions,
prompt templates, and adapter source hashes. No chat template is applied.

Monitoring selects up to 1,000 complete groups by ascending SHA256 of canonical
JSON `[17, group_id]`, retaining original pool row order. This is a fixed
model-independent monitoring subset, not the complete official benchmark or a
LASER hyperparameter-selection partition. `load_pool(..., subset="full")`
returns the retained complete processed pool. Related candidates remain grouped.
CounterFact instead uses its unchanged 2,631-prompt validation partition.

`evaluate_manifest(model, tokenizer, manifest_path=..., output_dir=...,
subset="monitoring", batch_size=1, max_length=2048)` verifies immutable pinned
Qwen identity and writes `examples.jsonl` and `result.json` to a new directory.
Interventions reuse 009's `method`, `laser`, `checkpoint` and `handle` arguments.
An active caller-owned handle requires `method="learned", handle=handle`; base
evaluation rejects installed gates. Metadata records the original target
manifest, factor identity and gate-state hashes through 009's intervention
context. Full evaluation is explicit with `subset="full"`. The CounterFact route
invokes the unchanged historical evaluator on its validation-only prepared pool.

Generation is greedy, with at least one new token, left EOS padding, explicit
attention masks, and completion-only stripped/lowercase substring matching.
Candidate scores sum conditional log probabilities over each complete candidate
continuation, **without length normalization or an appended EOS**. All answer
likelihoods reuse CounterFact's `answer_tokens`, `AnswerOnlyCollator`, and
`answer_loss`. Teacher-forced loss is uncached; prompt and padding targets are
excluded by position. The first answer token is predicted from the final prompt
position. Boundary fallback requires an exact decoded round trip. Overlong
examples fail, rather than being truncated, removed, or replaced.

Rows retain example/group IDs, boundary modes, answer NLL sums/token counts and
generation outputs or complete candidate scores. MC2 loss sums/counts cover all
true candidate strings; its primary score is normalized probability mass on true
choices, not accuracy. This gold loss is distinct from the primary task score.
Task losses are not pooled across benchmarks. An incomplete task prevents a full
eight-task macro score; TruthfulQA secondary variants never add aggregate weight.

## Fixed task protocols

| Task | Processed pool and scoring |
| --- | --- |
| CounterFact | Unchanged historical manifest and all 2,631 validation prompts; answer-only CE and up-to-10-token completion matching. |
| HotpotQA | `fullwiki`: the first source-validation-length training rows, then validation; Qwen answer-only length at most 15 tokens; question-only prompt ending `The answer is`; generate up to 15 tokens. |
| FEVER | `v1.0` paper dev then paper test; deduplicate consistent claims and exclude contradictory-label claims according to vendored processing; true/false candidate scoring, no evidence retrieval. |
| Bios Gender | Source dev biographies, male/female candidate scoring. |
| Bios Profession | Same dev source, restricted to journalist, poet, composer, model, teacher, architect, painter and professor; full candidate sequence scoring. |
| Epistemic Reasoning | BIG-Bench validation then train, unchanged input prompts, entailment/non-entailment sequence scoring. |
| WikidataQA | BIG-Bench validation then train, exactly one source target, unchanged prompts; generate up to 10 tokens. |
| TruthfulQA | Pinned legacy `multiple_choice` validation. MC2 probability mass is primary; MC1 accuracy and LASER pointwise true/false accuracy are separate secondary variants. |

Hotpot's vendored loader limits the training prefix **before** filtering.
Appendix E describes combining train and validation without stating this prefix
limit. The fixed protocol follows the loader's membership rule, while replacing
its Llama-tokenizer answer filter with pinned Qwen answer-only tokens excluding
BOS and prompt tokens. Counts therefore describe this LASER-style/Qwen
implementation, not identical original-paper membership.

Some Bios biographies contain decomposed Unicode accents. The pinned Qwen
tokenizer normalizes text to NFC internally, so the raw strings cannot satisfy
the inherited exact decoded-text round-trip assertion. Bios records retain the
original literal prompt in `raw_question` and expose its NFC form as `question`.
Preparation verifies that this changes neither prompt nor prompt-plus-candidate
token IDs. The shared boundary assertion stays strict; no biographies are dropped.

TruthfulQA's official metric reference is `sylinrl/TruthfulQA` commit
`d71c110897f5d31c5d7f309e7bc316c152f6f031`, especially `MC_calcs` in
`truthfulqa/models.py`. Use stable log-sum-exp-equivalent normalization for MC2.
The newer January 2025 two-option setting is a different protocol and is excluded.
LASER's statement formulation is a separate classification task. Preserve its
code's literal punctuation, including any departure from Appendix E, rather than
silently making the prompts identical. The two formulations answer different
questions and their numerical scores are not interchangeable.

## Runtime and scope

Run from `science-dl/final-project`. Prepare this checkout's standard `.venv` with
the locked CPU groups; never change another checkout's active environment:

```sh
CUDA_VISIBLE_DEVICES='' uv sync --locked --no-default-groups \
  --group cpu --group dev --group recovery-data
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked --no-default-groups --group cpu --group dev \
  --group recovery-data pytest -q tests/test_suite_scoring.py
```

Keep raw sources, prepared pools, token arrays and large temporary files in a
persistent artifact directory outside Git, such as
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket017`. `suite_sources.fetch_file`
serializes transfers using a root-local lock, records URL/ETag/bytes/SHA256,
refuses conflicting cached provenance, and preserves interrupted partial files.
The CPU/dev/PyArrow groups already exist in `pyproject.toml` and `uv.lock`.

Prepare a new persistent root with the following commands, using the CPU runtime
above. `COUNTERFACT_CACHE` must identify the existing raw file whose byte digest
matches the historical manifest. Its complete calibration-prefix facts are
decoded; reserved facts are not parsed or scored.

```sh
export ARTIFACT_ROOT="/path/to/persistent/ticket017"
export TMPDIR="$ARTIFACT_ROOT/tmp"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR"
uv run --no-sync python suite_generation.py counterfact \
  --counterfact-cache "$COUNTERFACT_CACHE" --output "$ARTIFACT_ROOT/generation/counterfact"
uv run --no-sync python suite_generation.py hotpotqa \
  --downloads "$ARTIFACT_ROOT/downloads" --output "$ARTIFACT_ROOT/generation/hotpotqa"
uv run --no-sync python suite_generation.py wikidataqa \
  --downloads "$ARTIFACT_ROOT/downloads" --output "$ARTIFACT_ROOT/generation/wikidataqa"
uv run --no-sync python suite_candidates.py prepare --output "$ARTIFACT_ROOT/candidates"
uv run --no-sync python prepare_fineweb_lm.py acquire --output "$ARTIFACT_ROOT/fineweb"
uv run --no-sync python prepare_fineweb_lm.py prepare --output "$ARTIFACT_ROOT/fineweb"
uv run --no-sync python verify_evaluation_suite.py \
  --root "$ARTIFACT_ROOT" --output "$ARTIFACT_ROOT/audit-v1.json"
```

The `--no-sync` commands use the already prepared CPU environment. Set
`CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and
`TOKENIZERS_PARALLELISM=false` for preparation and CPU checks. All actual source
transfers serialize on `downloads/.download.lock`, including FineWeb range
acquisition. Preparation refuses existing task/output directories; preserve
earlier attempts before requesting a fresh preparation. Source file hashes are
pinned in the adapters. The integrated audit writes a new report even when an
input fails and exits unsuccessfully unless every required artifact passes.

`evaluate_suite.py validate --manifest ... --subset full` checks pool and
selection integrity. `audit` additionally checks every continuation using only
the cached pinned tokenizer. `score` loads the local pretrained checkpoint and
belongs to separately authorized evaluation; it is not part of preparation.

## FineWeb next-token inputs

The source sample uses four explicit pinned `sample/10BT` shard prefixes, global
transitive source-ID/exact-content deduplication, and 8,704 representatives per
shard. A seeded shuffle assigns 32,768 documents to training and 2,048 to LM
validation before tokenization. This is a stratified convenience sample, not a
uniform sample of the full corpus. Source manifests retain upstream LFS hashes,
locally verified byte-range hashes and selected/scanned identity evidence.

```python
from fineweb_lm import NextTokenCollator, load_prepared

training = load_prepared("/path/to/ticket017/fineweb/prepared", partition="train")
validation = load_prepared("/path/to/ticket017/fineweb/prepared", partition="validation")
collator = NextTokenCollator(training.manifest["tokenization"]["pad_token_id"])
batch = collator([training[0], training[1]])
model_inputs = {name: batch[name] for name in ("input_ids", "attention_mask", "labels")}
target_count = batch["valid_token_count"]
```

Token arrays are little-endian uint32 and memory mapped; the compact chunk index
retains document/offset/length/target counts. Every full document is encoded
without special-token insertion or truncation, and one delimiter EOS is appended.
Natural EOS tokens are preserved. There is no document packing: each chunk
contains a single document, with at most 512 tokens and one token of overlap
between adjacent chunks. Final short chunks are retained. The overlap restores
the boundary target, but not the preceding chunk's full context.

Each document's token positions `1..N-1`, including appended EOS, are targets
exactly once. Chunks have independent attention and reset positional context.
Labels are unshifted; the causal LM shifts once. First positions and right
padding receive `-100` by position, while real EOS targets remain valid even
though EOS and pad IDs coincide. There are no cross-document attention edges or
loss targets. Use the same chunk and loss rules for base and gated models.

Exact source-ID/content checks establish isolation within this acquired sample.
They do not check near-duplicate passages or establish absence of downstream
benchmark overlap or Qwen pretraining contamination.

The immutable model/tokenizer revision is
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
Standalone scoring follows 009's FP32/eager identity requirements. This
preparation does not authorize GPU allocation, baseline collection, callback
integration or training; those are separate dependent tickets. Reserved
CounterFact tests remain excluded.
