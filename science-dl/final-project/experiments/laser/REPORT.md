# Ticket 001 smoke-test checkpoint

The bounded smoke test passed on physical GPU 0, a 24 GB RTX 4090. Stop here for
owner review. No full sweep, selected configuration, learned gates, or test-set
evaluation has been run. Ticket 001 is not complete.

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

**Recommendation for review:** validate batched evaluation against the saved
reference outputs and remeasure throughput before authorizing the full sweep.
Keep the paper's split, search grid, and scoring fixed. Any precision or attention
backend changes should be separately checked and recorded. No such optimization
or further evaluation has been performed at this checkpoint.
