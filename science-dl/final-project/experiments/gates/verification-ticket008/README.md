# Ticket 008 bounded verification: stopped before training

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
