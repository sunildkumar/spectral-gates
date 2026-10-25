# Ticket 001 smoke-test checkpoint

**Historical checkpoint report.** The pause statements and execution status
below describe the smoke/tuning stages. As of the owner's October 24, 2026
update, the full calibration search is running; see the
[current protocol/status](README.md). Numerical results below are unchanged.

The bounded smoke test passed on physical GPU 0, a 24 GB RTX 4090. Stop here for
owner review. No full sweep, selected configuration, learned gates, or test-set
evaluation has been run. Ticket 001 is not complete.

## Historical checkpoint: batch-size tuning

The owner authorized tuning batch size on GPU 0. The same first 512 calibration
examples were used at sizes 32, 64, and 128, with two timed repeats for both the
unchanged model and the same fixed block-27 rank-10 intervention. This is enough
data to fill the larger batches; the original 32-example smoke could not do so.
All runtime versions, FP32 settings, eager attention, SVD, scoring, ordering, and
intervention remain fixed. The evaluator itself was not changed in this step.

| Batch size | Baseline median, 512 prompts | Intervention median, 512 prompts | Peak allocated / reserved | Estimated calibration sweep |
| --- | --- | --- | --- | --- |
| 32 | 8.133 s | 8.017 s | 4.44 / 5.68 GiB | 24.10 h |
| 64 | 5.094 s | 5.064 s | 7.54 / 10.28 GiB | 15.75 h |
| 128 | **4.102 s** | **4.042 s** | **13.05 / 18.04 GiB** | **12.83 h** |

Batch 128 is the fastest tested performance candidate: about 1.98× faster
evaluation than 32 on the same sample and a 1.88× reduction in estimated sweep
time including unchanged integrity checks. Final test evaluation would add about
0.23 hours at 128, giving roughly 13.06 hours for calibration plus final testing
under the same assumptions. These are two-repeat, prefix-sample extrapolations,
not guarantees for all calibration prompt lengths or interventions.

Larger batches were stopped before an out-of-memory attempt. Extrapolating the
measured allocation to 256 gave 25,568,334,336 bytes (about 23.81 GiB), exceeding
the budget with a 4 GiB reserve. Size 512 was therefore not attempted either.
Allocated memory alone understates the practical footprint: PyTorch reserved
18.04 GiB at 128, plus driver/context allocations outside those counters. The
larger sample also raises batch-32 allocation from the prior smoke's 3.09 GiB to
4.44 GiB, showing why a short-smoke memory figure is not a capacity guarantee.

### Numerical agreement and the remaining decision

All 1,024 primary and diagnostic correctness flags agree across the three sizes.
At 128, all 1,024 generated completions also agree exactly with 32. At 64, one
intervention completion differs (`1:1`), but neither version contains the true
answer and its correctness flag remains false. All per-example outputs and losses
repeat byte-for-byte between the two trials at each fixed batch size.

| Size | Maximum baseline answer-NLL difference from 32 | Maximum intervention difference | Original strict guard |
| --- | --- | --- | --- |
| 32 | 0 | 0 | Pass |
| 64 | 4.244e-5 | 6.485e-5 | Fail |
| 128 | 6.294e-5 | 7.486e-5 | Fail |

Mean token-weighted answer CE changes by less than `1e-6` nats across sizes,
but some per-example differences exceed our predefined absolute `2e-5` /
relative `1e-5` checks. Those tolerances were not relaxed after seeing the data.
The script's `recommended_batch_size` consequently remains **32 under the
original strict guard**. **128 is the fastest memory-safe candidate if a suitably
documented numerical tolerance is accepted and independently validated.** It has
not been silently promoted to the default or authorized for the full sweep.

The three real multi-token answers in this 512-example sample are retained.
Single-matrix targeting, reconstruction, frozen parameters, and exact restoration
passed. All 12 CPU checks passed. All archived metrics, row ordering, timing
medians, and repeat agreement were independently audited. No test examples were
evaluated. The complete measurements and per-example outputs are in
[batch-tuning/](batch-tuning/), with a concise [audit](batch-tuning/audit.json).
The bounded runner is [tune_batch_size.py](tune_batch_size.py); commands are in
the [protocol](README.md). The full sweep remains paused. The previously noted
PR dependency integration conflict was still unresolved at this checkpoint.
It is now resolved through the default CPU and explicit LASER dependency groups,
preserving the benchmarked CUDA runtime; see the [current commands](README.md#commands).

## Earlier checkpoint: batched FP32 at size 32

The owner authorized one performance change: batching, followed by the same smoke
test and an updated estimate. Batch size 32 now evaluates the same first 32
calibration prompts on both configurations. FP32 execution/SVD, eager attention,
TF32-disabled settings, checkpoint revision, hardware, software versions, split,
generation limit, scoring, intervention, and whole-model integrity checks remain
unchanged. No tokenization cache, reduced precision, faster attention backend,
generation-score reuse, or search reduction was introduced.

Generation uses left padding and an explicit attention mask. Answer-loss forwards
use right padding; each row's loss excludes prompt and padding tokens. Padding
after an early EOS is excluded from that row's generated-token count. Output order
remains the original dataset order. `--batch-size` defaults to 1 for compatibility;
the measured run explicitly passed `--batch-size 32`.

| Measurement | Batch size 1 reference | Batch size 32 |
| --- | --- | --- |
| Baseline evaluation, 32 prompts | 14.175 s | 0.594 s |
| Intervention evaluation, 32 prompts | 13.889 s | 0.506 s |
| Baseline primary accuracy | 10/32 | 10/32 |
| Intervention primary accuracy | 11/32 | 11/32 |
| Peak PyTorch CUDA allocation | 2.344 GiB | 3.094 GiB |
| Estimated full calibration sweep, including measured integrity overhead | 624.575 h | **24.147 h** |

Evaluation throughput improved 23.86× for the baseline and 27.45× for the
intervention. The estimated sweep speedup is 25.87× after retaining the roughly
1.43-hour extrapolated integrity-check overhead. The batched estimate consists of
22.712 hours for evaluation, 0.0024 hours for SVD, and 1.433 hours for editing and
integrity checks. Under the same timing assumptions, final baseline/intervention
evaluation on the test partition would add about 0.50 hours; it has not been run.
Startup, preflight, and summary IO remain excluded.

All 64 completions and all discrete per-example fields match the original run
exactly, including primary and diagnostic correctness, IDs, ordering, and token
counts. Loss tolerances were fixed before inspecting the results: absolute
`2e-5`, relative `1e-5`, using `math.isclose`. Maximum per-example loss differences
were `2.575e-5` for the baseline and `2.337e-5` for the intervention, within those
combined absolute/relative criteria. Mean answer CE remains 5.990718 and 6.616801.
Configuration and split equality, saved metric consistency, frozen parameters,
single-matrix targeting, and exact restoration all passed.

All 12 CPU checks passed, including actual tiny-Qwen comparisons between batch
sizes 1 and 2 with mixed prompt/answer lengths, a partial final batch, and explicit
tests for early EOS. The real smoke still contains only single-token answers.
Artifacts are in [smoke-batch32/](smoke-batch32/); the repeatable comparison is
[compare_smoke.py](compare_smoke.py). The original artifacts below are preserved.

This is one timing sample per configuration on 32 short prompts, not a guaranteed
full-corpus runtime. Larger or more variable prompt lengths can increase padding
cost and memory use. Batch size 32 was not tuned for maximum throughput. The full
sweep and test evaluation remain paused for review.

PR integration note: `main` subsequently acquired ticket 002 with a different
PyTorch dependency requirement and CPU package source. This follow-up deliberately
retained the original runtime for the controlled comparison. The subsequent merge
resolution preserves main's default CPU workflow and this exact CUDA runtime
through mutually exclusive uv dependency groups in the shared lockfile.

## Original batch-size-1 checkpoint

## What ran

- Qwen3-0.6B Base, model and tokenizer revision
  `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
- First 32 processed calibration examples, representing 11 original facts.
  Both configurations use exactly the same prompts and scoring.
- Unchanged model and one intervention: zero-indexed block 27, `gate_proj`,
  retaining `int(1024 * 0.01) = 10` of 1024 singular components.
- FP32 execution and SVD, eager attention, TF32 disabled, deterministic algorithms,
  seed 0. CUDA SVD uses the QR-based `gesvd` driver. PyTorch 2.8.0+cu126,
  Transformers 4.57.6, CUDA runtime 12.6, NVIDIA driver 560.35.05.
- Greedy generation, maximum 10 new tokens, minimum one token. All 32 generations
  reached 10 tokens in both configurations. Completion-only matching is primary;
  prompt-plus-completion matching is diagnostic only.

The final source and commands are in the [protocol](README.md). The successful
run used output `.build/laser/smoke-gesvd`, the immutable revision above,
`OMP_NUM_THREADS=4`, and `TOKENIZERS_PARALLELISM=false`. Its intentional small
outputs are archived in [smoke/](smoke/); raw data and weights are not tracked.

## Results

| Configuration | Primary accuracy | Prompt-inclusive diagnostic | Answer CE, nats/token | Evaluation seconds |
| --- | --- | --- | --- | --- |
| Unchanged | 10/32 (31.25%) | 12/32 (37.50%) | 5.990718 | 14.175 |
| Block 27 gate projection, rank 10 | 11/32 (34.375%) | 15/32 (46.875%) | 6.616802 | 13.889 |

The intervention gained one correct prompt (+3.125 percentage points) while
answer cross-entropy worsened by about 0.626 nats/token. This tiny, correlated
calibration sample does not establish improvement or justify changing the model.
The smoke intervention was fixed in advance; it was not selected by these results.

Prompt-inclusive matching adds false positives relative to the primary metric:
example IDs `7:1` and `7:2` for the baseline, plus `10:0` and `10:1` for the
intervention. These diagnostic matches never influence selection. Completions,
targets, IDs, and answer losses are saved for inspection.

All answers in this particular 32-example sample are one Qwen token. Multi-token
loss alignment and the boundary-tokenization fallback passed isolated tests, but
this GPU sample does not exercise real multi-token CounterFact answers.

## Correctness and data fidelity

- All 54 original upstream source files match the pinned source archive
  byte-for-byte. Only local additions implement the port.
- All 65,757 processed prompt/answer pairs exactly match execution of the original
  upstream preprocessing script on the same downloaded JSON. The verification
  used an offline substitute for the URL response; no upstream code was edited.
- The dataset contains 21,919 facts. The split is processed indices `[0, 13151)`
  for calibration and `[13151, 65757)` for testing: 13,151 and 52,606 examples.
  Fact ID 4383 crosses the boundary: variants 0 and 1 are in calibration, variant 2
  is in testing. This upstream-style overlap is preserved and disclosed.
- Raw data SHA-256:
  `d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f`.
- The first GPU attempt stopped after baseline evaluation because the default
  CUDA SVD driver produced relative reconstruction error `3.0246e-4`, exceeding
  the fixed `1e-5` threshold. No intervention was evaluated in that attempt.
  See [the failure log](smoke/initial-svd-failure.txt).
- Explicit `gesvd` passed at `5.4387e-6` relative Frobenius reconstruction error.
  The tolerance was not relaxed. SVD took 0.158 seconds.
- Parameter fingerprints verified that exactly
  `model.layers.27.mlp.gate_proj.weight` changed and that every parameter was
  restored exactly after the intervention. Every parameter remained frozen.
- The baseline's saved per-example outputs and losses match exactly between the
  interrupted attempt and successful rerun.
- All nine CPU tests passed after the driver change. They cover preprocessing,
  split boundaries, scoring separation, multi-token causal loss, rectangular
  targeting/reconstruction, restoration on exceptions, and upstream file hashes.
- Archived metrics were independently recomputed from their per-example JSONL
  files and matched. No processed example at or beyond index 32 was evaluated.
- The installed dependency set passes `uv pip check`. Local changes pass
  `git diff --check`; the unfiltered check reports whitespace already present in
  the original vendored files, deliberately retained for byte-for-byte fidelity.

## Resource estimate and next decision

Peak PyTorch allocated CUDA memory was **2.344 GiB**; this excludes CUDA context,
allocator reservation, and other driver allocations. The 24 GB GPU is sufficient
for this implementation's smoke workload.

The paper-style grid has **392 interventions**: 28 layers × 2 projections × 7
retained-rank fractions, plus the unchanged baseline. Linear extrapolation to all
13,151 calibration examples gives:

| Component | Estimated GPU allocation time |
| --- | --- |
| Baseline and candidate evaluations | 623.145 hours |
| 56 full SVDs | 0.0025 hours |
| Candidate editing and integrity checks | 1.427 hours |
| Total of these components | **624.575 hours (about 26 continuous days)** |

This estimate reflects the current unbatched FP32/eager runner on this host,
including its CPU/IO stalls while the GPU is reserved. It is not a hardware
throughput limit or a guaranteed budget. It extrapolates from short, ordered
examples and one intervention. Startup, tokenization preflight, summary IO, and
final evaluation on 52,606 test examples are additional costs. GPU-side SVD is
not the bottleneck; generation dominates.

The original recommendation was to validate batching before scheduling the full
sweep. That follow-up is recorded above. The paper's split, search grid, and
scoring remain fixed. Precision and attention-backend changes have not been made;
any such change should be separately checked and recorded.
