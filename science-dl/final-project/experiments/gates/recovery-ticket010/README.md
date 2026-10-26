# FineWeb recovery: stopped at valid-token fidelity

**Recovery remains blocked.** The exact FineWeb sample failed the unchanged
all-open valid-token logit check for layer 0 `gate_proj`. The run stopped before
teacher construction or optimization. No claim of pretrained known-target
recovery, convergence, or gate identification is supported by this result.
Physical GPU 1 was released after the stop: 2 MiB used, 0% utilization.

The implementation and data preparation are complete for review. CPU fixtures
exercise reachable independent/cutoff teachers, both objectives, cache integrity,
padding exclusion, actual accumulated/unsplit Trainer updates, frozen state and
the complete eight-student flow. These fixtures do not substitute for the
blocked pretrained experiment.

Final verification passed **205 tests and 11 subtests**, including 12 recovery
tests, with CUDA hidden. Ruff lint/format and offline lock checks passed. The
attempt-2 report's source hashes match the committed executable modules.

## Fixed experiment and observations

The [declared protocol](../../../QWEN_RECOVERY.md) uses 32 fitting and 8 check
FineWeb documents with one 64-token prefix each, no instruction formatting,
and saved layer-0 factors from ticket 008. The dependency is reviewed PR #64,
commit `b8ad81f73f7539d2efefb28aef97ff9e3ddf7a3f`. The attempted recovery source is
commit `51c7f03`; the [raw report](attempt2-fidelity-failure.json) records source
hashes and factor provenance. Runtime is PyTorch 2.14.1+cu126, Transformers 5.20.2,
Accelerate 1.11.0, FP32, eager attention, TF32 disabled. LASER's separate original
runtime was not changed.

The required all-open reconstruction preflight processes source documents in
order and stops on the first failure. Seven prefixes passed; the eighth failed:

- Source row: `7`, fitting partition.
- Dataset ID: `<urn:uuid:528ab539-c6ba-441e-8389-65704e6c3be1>`.
- Text SHA256: `7aedd3e49ef54087bdf645b6a4cbb8a3e9c953bb97d71f8c392c828f37bbd424`.
- All 64 token positions are valid; there is no padding in this comparison.

| Comparison on failing prefix | Measured error | Existing criterion | Result |
| --- | ---: | --- | --- |
| Matrix relative Frobenius error | `5.04970e-6` | `<=1e-5` | Pass |
| Projection output max absolute error | `2.24113e-5` | Elementwise `atol=1e-4`, `rtol=1e-4` | Pass |
| Valid-token logit max absolute error | `1.57118e-4` | Elementwise `atol=1e-4`, `rtol=1e-4` | Fail |
| Valid-token logit relative L2 error | `3.43503e-6` | Diagnostic | — |

The table's maximum absolute error is a diagnostic; the raw report's pass/fail
uses the elementwise absolute-plus-relative criterion, not a maximum-error
threshold alone. The valid-token failure cannot be discarded under the accepted
padding-only rule.

This is a newly observed exact-data failure. Ticket 008's different, shorter
fixture passed and its evidence remains valid for that fixture. No additional
GPU diagnosis was attempted, and no cause is established here. In particular,
this check does not distinguish dense SVD reconstruction effects from factorized
execution effects for this FineWeb prefix.

## Attempts and budget

| Attempt | Outcome | Updates | Measured setup/run seconds |
| --- | --- | ---: | ---: |
| 1, `be611cc` | Checkpoint path mistakenly passed to dictionary-only loader | 0 | 2.08970 |
| 2, `51c7f03` | Valid-token fidelity failure on prefix 8 | 0 | 11.76239 |
| Total | Stopped; no teacher cache or optimization | 0 | 13.85209 |

Attempt 1's adapter bug was fixed by loading the safe CPU checkpoint envelope
explicitly. A saved-checkpoint regression test confirms exact factor reuse,
original-module restoration and absence of another SVD. The original
[failure report](attempt1-loader-error.json) and [console](attempt1-console.txt)
remain unchanged apart from console whitespace normalization.

The approved cumulative GPU setup/run cap was 3,600 seconds. Attempt 2 reduced
its remaining cap to 3,597 seconds to cover attempt 1. Attempt 2 peaked at
2,715,559,936 bytes allocated (2.53 GiB) and 2,764,046,336 bytes reserved. The
remaining budget is not authorization for another diagnostic or target change.

The [attempt-2 report](attempt2-fidelity-failure.json) and
[console](attempt2-console.txt) preserve the failure. They contain no FineWeb raw
text, model weights, token arrays or teacher targets.

## Reproduction

From the repository root on the recorded recovery source, after preparing the
sample with the protocol's acquisition command:

```sh
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
HF_HOME=/millcreek/home/sunil/.codex/worktrees/7f40/nyu/.build/huggingface \
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=/tmp/nyu-final-project-uv-cache \
timeout --signal=TERM 3597 \
uv run --project science-dl/final-project --locked \
  python science-dl/final-project/qwen_recovery.py \
  --data-dir /tmp/nyu-ticket010-fineweb \
  --factor-checkpoint /millcreek/home/sunil/.codex/worktrees/fb56/nyu/.build/gate-training/ticket008-layer0-merged/independent-continuous/checkpoint-4/gates.pt \
  --output /tmp/nyu-ticket010-recovery-20261026-attempt2 \
  --gpu-seconds 3597
```

These are the exact local cache/artifact paths used; another checkout needs
equivalent validated artifacts and a fresh external output directory. A rerun
requires a new GPU handoff and budget accounting. The output paths are preserved
outside Git, while the small reports and document manifest are committed.

## Limits and next decision

No pretrained teacher caches, fitting/check recovery curves, final recovery
checkpoints, or learned parameter metrics were produced. The CPU target payload
bound is established by the explicit per-document design and fixtures, not an
empirical pretrained teacher-cache measurement. Original-model versus
same-basis recovery-floor measurements are implemented but were not reached.

Further progress requires review of the new valid-token numerical failure and
an explicitly bounded next diagnostic. Threshold relaxation, source-document
replacement, switching projections, and continuing to ticket 011 are not
automatic remedies. The declared NMSE and 100-fold-reduction criteria remain
unchanged and untested on this pretrained sample.
