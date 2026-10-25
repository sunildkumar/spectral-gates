# Ticket 008 bounded verification

**Current status: passed on the owner-approved layer-0 infrastructure fixture;
awaiting PR review.** Tickets 006/007 are merged. The runner is rebased on
`f35a4ef20a025a6f6e566a611e5d0b2e6f4aee54`; the tested executable sources match
commit `bce189b928889fba4a6312267456117ce54d9b3a` after that documentation-only
rebase (full source hashes are in the raw report). Neither tolerances nor
precision were changed.

## Passing layer-0 check, October 25, 2026

The physical GPU 1 RTX 4090 check used the same immutable Qwen revision,
general `.venv`, seeds, initializations and optimizer settings described below.
After the layer-27 failure, the owner explicitly approved zero-based layer 0
`gate_proj` as the runner fixture, conditional on passing reconstruction first.
This does not resolve layer-27 fidelity, establish general target fidelity, or
change the layer-26 `down_proj` research target in 011/012.

Both independent and cutoff formulations passed all-open weight/projection and
valid-logit checks for ordinary, left-padded and right-padded inputs using 006's
existing thresholds and masked-objective acceptance rule. The largest valid-logit
absolute difference was **8.91685e-5**. Original all-position strict flags remain
in [the raw report](layer0-report.json).

Exactly **20 optimizer updates** ran: per formulation, four continuous updates,
two interrupted plus two resumed updates, and one accumulated plus one equivalent
unsplit update. Sixteen diagnostic fitting examples were used; validation made
16 example forward passes. No test partition or generation evaluator ran.
All frozen parameters and factors remained bitwise unchanged.

| Comparison | Independent max abs. difference | Cutoff max abs. difference |
| --- | ---: | ---: |
| Checkpoint reload logits | 0 | 0 |
| Resumed final gate parameters | 0 | 0 |
| Resumed gradients, both steps | 0 | 0 |
| Accumulated versus unsplit gate parameters | 1.19209e-7 | 0 |
| Accumulated versus unsplit gradients | 3.93018e-7 | 4.76837e-7 |

Accumulated-gradient relative L2 differences were **5.28763e-6** and
**2.54677e-7**, respectively. All comparisons passed the unchanged elementwise
`atol=1e-5, rtol=1e-4` criterion. Resume data order matched exactly.
Checkpoint directories contain gates/factors, optimizer, scheduler, RNG,
identity, runner position and Trainer state, with no frozen-backbone model file.

The run took **112.28 seconds** from GPU setup, including factorization, snapshots,
comparisons, checkpoint IO and validation. Peak allocated memory was
**2,978,460,160 bytes (2.77 GiB)**; reserved memory was
**3,061,841,920 bytes (2.85 GiB)**. Continuous-run diagnostic throughput at step 4
was **1.20 examples/s, 20.11 input tokens/s** (independent) and
**2.86 examples/s, 47.72 input tokens/s** (cutoff). These tiny-run, session-level
figures include diagnostic overhead and are not scaling recommendations.

The two preceding failed/diagnostic preflights consumed about 3.94 seconds and
zero updates. Total measured GPU time across the checks was about **116.22 seconds**,
within the original 1,800-second cap. This successful invocation reduced its cap
to 1,796 seconds to account for those checks. GPU 1 was released after exit
(2 MiB used, 0% utilization).

- [Raw report](layer0-report.json): per-stage results, settings, runtime, immutable
  revision, source hashes, manifests, measured discrepancies, throughput and VRAM.
- [Budget ledger](layer0-budget.json): persisted update attempts.
- [Console](layer0-console.txt): output with whitespace normalized.
- W&B: `sunildkumar-nyu/qwen-gate-training/gu6rk4hx`, status `passed`.

The repository suite passed **193 tests and 11 subtests**, with CUDA hidden.
Actual Trainer-path fixtures cover unequal answer lengths, partial accumulation,
epoch boundaries, SGD/Adam updates, recovery-objective reductions, scheduler/RNG/
optimizer/data-order resume, validation selection, and relocation of a selected
checkpoint without its original run directory. Lint, formatting and lock checks
also pass. GPU validation exercised the loss-only callable; selection uses fixture
metrics in CPU tests. Ticket 009's generation evaluator and ticket 010's recovery
experiments remain separate work.

The command was the documented verification invocation with `--layer 0
--gpu-seconds 1796`, cached-only loading, and an outer `timeout --signal=TERM 1796`.
Source/data cache paths and output location are local; no weights, factors or
raw dataset are committed here.

## Layer-27 diagnostic on merged interfaces

[The merged-interface diagnostic](merged-main-diagnostic.json) uses one ordinary
diagnostic example and zero optimizer updates. A baseline repeat was exact.
Factorized versus original logits differed by **1.40762e-3**; dense reconstructed
SVD weight versus original differed by **1.48964e-3**; both failed the original
elementwise reconstruction threshold. Factorized versus dense SVD differed by
**1.99318e-4** and passed that same elementwise threshold. This localizes this
case's discrepancy to FP32 reconstruction propagated through the model rather
than the Trainer path; it does not establish an explanation for every target.
The original matrix was restored exactly. Runtime was **1.95 seconds**.

## Historical initial attempt: stopped before training

**Status: incomplete.** This is a provisional downstream check against the
in-progress ticket-006 interface at
`dc15f08c1fb099b6d59d3f2c47fba845c6a2a907`. It is not a ticket-006 completion
report, does not publish that ticket's results, and does not establish the cause
of the discrepancy. Ticket 008 needs a passing real-model verification before
completion and must await ticket 006's final interface and merge.

The general environment uses PyTorch **2.14.1+cu126**, Transformers **5.20.2** and
Accelerate **1.11.0**. The owner's approved upgrade superseded the initial plan to
reuse LASER's runtime. `.venv-laser` was not synchronized or used.

## What ran

Only physical GPU 1 (RTX 4090), exposed as local `cuda:0`, was used. The existing
cached `Qwen/Qwen3-0.6B-Base` model/tokenizer at
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd` and the original CounterFact file were
reused. No weights or data were downloaded.

The first stage constructed independent gates on zero-based layer 27 `gate_proj`
and checked an exact all-open diagnostic against the original model using the
first two diagnostic examples: ordinary, right-padded and left-padded inputs.
The temporary diagnostic opens all components; 0.8 was the declared training
initialization. SVD was full reduced FP32 `gesvd`. Eager attention, disabled TF32,
deterministic algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8` matched the approved
numerical settings.

The preflight failed, so **zero optimizer updates** ran. The cutoff formulation,
GPU accumulation/update comparison, checkpoint/reload/resume comparison,
validation hook, throughput measurement and gate-training VRAM measurement were
not reached. No test examples or generation metrics were evaluated.

## Measured discrepancy

Weight relative reconstruction error was **5.43869e-6**, passing the `1e-5`
criterion. Projection outputs and valid-token logits failed the original
elementwise threshold `abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)`.
The following maxima summarize the recorded comparisons; acceptance used the
elementwise test, not a comparison of the maximum against the absolute term alone.

| Input case | Valid projection max abs. difference | Valid logit max abs. difference | Valid logit relative L2 error |
| --- | ---: | ---: | ---: |
| Right padding | 2.59399e-4 | 1.50394e-3 | 1.58648e-5 |
| Left padding | 2.59399e-4 | 1.50394e-3 | 1.58659e-5 |
| Ordinary | 3.35693e-4 | 1.40762e-3 | 2.01363e-5 |

The discrepancy includes valid tokens and ordinary unpadded input. Ticket 006's
recorded padding-only rationale therefore cannot accept this result. Thresholds,
SVD procedure, target and precision were not changed to obtain a pass. This run
does not isolate the effect of the runtime upgrade, target choice, SVD or forward
arithmetic; attributing a cause would require separately reviewed diagnostics.

Elapsed time from GPU setup was **1.98 seconds**. Peak allocated memory was
**2,604,694,528 bytes (2.43 GiB)**; reserved memory was **2,667,577,344 bytes
(2.48 GiB)**. These are integration-preflight costs, not training estimates.
The process exited on failure and no further GPU experiment was launched.

An earlier startup was stopped after CPU model loading/W&B login, before the
GPU-time clock, to incorporate the newly discovered dependency update. It ran
no updates and produced no numerical report. Its ignored output directory was
preserved; the failed preflight above used a distinct directory.

## Evidence and next step

- [Raw report](report.json): unchanged process-generated numerical results.
- [Context](context.json): separately captured runtime, settings and source
  hashes; explicitly marked as captured after process exit. Hashes identify the
  executed source; later opening-docstring edits do not constitute a new run.
- [Console](console.txt): run output and failure traceback, without credentials;
  line endings and trailing whitespace normalized for review.
- W&B run: `sunildkumar-nyu/qwen-gate-training/1vdas21s`,
  status summary `failed`, attempted updates `0`.

The combined development tree passed **184 tests and 11 subtests** on CPU with
CUDA hidden, including 20 ticket-008 tests and the in-progress 006 tests.
These prove fixture behavior, not pretrained numerical fidelity. Ticket 009's
real generation evaluator and ticket 010's FineWeb recovery were not run.

After separating the main-based 008 review branch from 006's work, the branch's
own suite passed **128 tests and 11 subtests**, including all 20 training tests,
with the two pinned 006 modules supplied from a temporary source directory.
The [runner instructions](../../../GATE_TRAINING.md#environments-and-commands)
record that command. No extra environment was created. Standalone CI remains
blocked until 006's required modules reach main; this PR does not skip that
missing dependency or upstream 006's files to manufacture a passing check.

Resolve the downstream numerical criterion/interface with ticket 006 before
another GPU attempt. Additional GPU diagnosis or changed tolerances require
owner review; the remaining 20-step allowance was not used automatically.
