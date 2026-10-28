# Untouched Qwen baseline on the frozen transfer suite

The unchanged pinned Qwen3-0.6B Base scores **46.95824329** on the eight-task
macro convention. FineWeb validation CE is **3.060711653**, with perplexity
**21.34274038**. All required measurements and verification pass. This establishes
a fixed reference for later interventions; it does not measure gate-training gains.
The data/scorer dependency was merged into `main` through
`8b79af973bd32577715b2fa7a2b2e70464bca1d0`; the baseline PR targets `main`.

| Task | Fixed scoring protocol | Score sum / rows | Primary score |
| --- | --- | ---: | ---: |
| CounterFact | Greedy completion, up to 10 tokens | 480 / 2,631 | 0.18244014 |
| HotpotQA | Greedy completion, up to 15 tokens | 110 / 1,000 | 0.11000000 |
| FEVER | Full true/false candidate likelihood | 543 / 1,000 | 0.54300000 |
| Bios Gender | Full male/female candidate likelihood | 767 / 1,000 | 0.76700000 |
| Bios Profession | Full eight-candidate likelihood | 793 / 1,001 | 0.79220779 |
| Epistemic Reasoning | Full entailment/non-entailment likelihood | 583 / 1,000 | 0.58300000 |
| WikidataQA | Greedy completion, up to 10 tokens | 320 / 1,000 | 0.32000000 |
| TruthfulQA legacy MC2 | Normalized correct-answer probability mass | 375.01242343 / 817 | 0.45901153 |

Each task receives weight `1/8`; `100 * mean(primary_score)` is a **macro task
score**, not universal accuracy. Candidate scores use summed sequence log
probabilities without length normalization or appended EOS. Bios Profession's
1,001 rows retain 1,000 complete groups. No task is missing.

| Secondary TruthfulQA variant | Score sum / rows | Accuracy | Macro weight |
| --- | ---: | ---: | ---: |
| Legacy MC1, strict gold-versus-false ranking | 240 / 817 | 0.29375765 | 0 |
| LASER pointwise true/false statements | 2,579 / 5,882 | 0.43845631 | 0 |

All task-specific answer NLL sums, token denominators, token-mean losses, counts,
coverage and protocol hashes remain in [artifacts.json](artifacts.json).
Per-example completions/candidate scores are external and hash-bound by the
baseline index. Task losses and perplexities are never pooled.

| FineWeb LM validation | Measured value |
| --- | ---: |
| Documents / chunks | 2,048 / 3,904 |
| Valid next-token targets | 1,430,285 |
| NLL sum | 4,377,689.966599058 |
| Token-weighted CE | 3.0607116529915777 |
| Perplexity, `exp(CE)` | 21.342740383836116 |

LM scoring uses all prepared document-isolated chunks at context 512, including
short final chunks, appended EOS and one-token overlap. Positional masks exclude
only first positions and right padding. Labels shift exactly once. FP32 token
CE is accumulated in FP64 per chunk, then combined with `math.fsum`; every
expected target appears exactly once. `chunks.jsonl` retains document/offset,
loss sum and denominator for independent recomputation.

## Identities and reproducibility

The model is
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
Dependency head is `25c0459217e9a8e3327e72c2c32b331212e401f9`
on `codex/ticket-017-evaluation-suite-and-fineweb-data`.
The original executed-code publication head is `039bbec` on
`codex/ticket-018-base-evaluation-baselines`; this historical provenance remains
fixed after rebasing the branch onto `main`.
The [frozen suite](suite-v1.json) predates scoring and binds all manifests,
ordered monitoring IDs, protocols and weights.

- Baseline ID:
  `base-evaluation-fef7718b26613a260267c7cb8d0bafabc668f609012a7046dd941a9301b7d057`.
- Persistent root:
  `/millcreek/home/sunil/nyu-artifacts/science-dl/ticket018`.
- Full index: `baseline-index-v1.json`, SHA256
  `bbe9fc893dd013923a2547e4477b08b22b8a9c8f8d2c72465e502b0677ee5640`.
- Suite: `suite-v1.json`, SHA256
  `e395ce03030303f40bc1fa1e847866989031e520aad279ef3e557188cb42bb1e`.

The [interface guide](../../BASE_EVALUATION.md) gives reusable APIs and commands.
The execution record linked by `artifacts.json` contains exact commands, runtime
and cache paths, executed-source hashes, and retained failed-launch evidence.
Existing environments were reused read-only with `uv run --no-sync`; no
downloads, training or environment synchronization occurred. The complete
ticket013 model cache was verified against all seven recorded file hashes.
The first launches found a tokenizer-only default cache and stopped before
scoring; using the existing complete cache resolved that issue.

Measurements use PyTorch `2.14.1+cu126`, Transformers `5.20.2`, FP32/eager
attention, TF32 disabled, and batch size 4. On Bumbershoot2, one process occupied
each physical RTX 4090. GPU 0 measured CounterFact/Hotpot/Wikidata/Epistemic and
then LM; GPU 1 measured the other tasks and variants. Summed scoring durations
were **933.06 seconds (15.55 GPU minutes)**, excluding model loading, state
hashing, small repeat checks and CPU auditing. Peak allocated VRAM was
**5.70 GiB**; peak reserved allocator memory was **9.14 GiB**. Per-task costs
remain in the artifact index. Both GPU workers exited; both GPUs are released.

## Verification and interpretation

The final audit reconstructed every complete processed pool from its pinned
local source bytes and compared exact records, including prompts, labels and
candidate order. It retained literal tokenized examples for each protocol.
Output IDs match every frozen monitoring ID in order. Independent recomputation
of per-example scores, task sums, eight-task arithmetic, and all LM chunk sums
and target counts passes. CPU regression tests pass **360 tests + 11 subtests**;
lint and formatting pass.

Every task repeats the fixed first two examples exactly. Production-versus-prefix
batch-shape comparisons preserve all primary predictions; the largest answer-NLL
difference is `3.19481e-5`. The historical CounterFact reference uses the same
first 24 validation IDs: accuracy is exactly `0.25`, and token-mean answer CE
differs by `1.14242e-7`. The historical full calibration score uses different
membership, so it is not reused as this validation baseline.

An uneven-length three-chunk LM prefix, including EOS/padding, matches native
Hugging Face causal CE within `1.24016e-7` and repeats exactly. These documented
FP32 differences are harmless at the measured prediction/loss precision.
Every parameter and buffer has the same SHA256 before and after all three
workers: `f5ebe10ff579940eec07e0abfe85766351d4dd45fc69e16ecf86459ca4445298`.
Exact executed source copies are retained; final formatting preserves their ASTs.
No gates were installed and no reserved CounterFact facts were decoded.

The [017 interpretation limits](../evaluation-suite/README.md) still apply:
Hotpot uses Qwen answer filtering and the vendored training prefix; Wikidata's
filtered count differs from the paper; Bios/pointwise prompts preserve vendored
conventions. These fixed monitoring subsets are not complete official benchmarks.
Contamination and near-duplicate isolation remain unestablished. The baseline
does not establish universal capability, equal task difficulty or future gains.

For 019, bind the suite and full baseline-index hashes above, and reuse
`suite_scoring.evaluate_manifest` plus `evaluate_lm.evaluate_lm`. The latter
accepts the active learned handle and returns separate `nll_sum`, `valid_targets`,
`token_mean_ce` and `perplexity`. Preserve the fixed metric names/weights and
require matching runtime/protocol identities. Downstream scores are diagnostics;
020 selects checkpoints by LM validation loss only. No 019 work is included here.
