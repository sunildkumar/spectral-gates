# Independent scaling training review

**DO NOT MERGE — required verification failed.** Actual 1.7B dense prediction
controls stopped on one Bios profession row: CE difference `1.0728836e-4`
exceeds the required `<1e-4`. The [failure review](dense-control-failure-r1.md)
preserves raw arithmetic and the bounded next diagnosis. Scientific acceptance
remains false. The subsequent [complete diagnostic review](actual-diagnostic-collection-r3.md)
verifies all seven forms and reproduces the same failure in both dense and
open factorized forms.
The [higher-accuracy preparation review](fp64-preparation-launch-r1.md)
accepts one fresh CPU FP64-SVD/FP32-storage build under unchanged guards;
it does not resolve the measured model CE failure.
The completed [fresh-basis review](fp64-factor-basis-review-r1.md) verifies all
84 factors and the successful actual-model CPU identity check. The
[strict launch review](fp64-strict-launch-r1.md) accepts one exact seven-form
control run after live occupancy/lease checks; actual results remain pending.

The earlier [bounded diagnostics](actual-diagnostics-review.md) retain their
gate-specific verdicts: all three 0.6B regression methods accepted, and 1.7B
short-shape numerical floor accepted with limitations. Larger-model qualification,
pilots and 48 full-fit reviews remain pending, not measured failures.

The [review requirements](review-requirements.md) predeclare correctness,
selection, precision and practical efficiency gates for tickets 027–032.
The auditor owns no training source changes or GPU allocations.

## Initial review

| Scope | Verdict | Expected / observed | Next action |
| --- | --- | --- | --- |
| Historical shared trainer | Accepted with limitation | 87 focused CPU checks passed at `305b231`; token-normalized accumulation, frozen state, selection and relocation/resume fixtures pass. These fixtures do not qualify actual larger models. | Review 027 regression and 028 actual evidence. |
| Cutoff coordinate convention | Accepted with limitation | `SpectralLinear` uses `sigmoid((c-i)/T)` for one-based absolute `i`; scaling `T`, initial `c` and bound `C` with rank preserves the fractional profile. Independent profile tests exercise initial and changed logits. | Check lead's production configuration and actual 0.6B regression. |
| Corrected loader/harness | Accepted for bounded diagnostic use | 14 focused CPU tests passed; original invalid-evidence probes reject; source seals and launch hashes match. | Preserve exact source identities for subsequent execution fixes. |
| Actual 0.6B regression | Accepted for sealed `b854bd5` | All three methods pass direct old/new and exact replay checks; counts reconstruct to 8 examples / 100 input / 14 target tokens each. | Review later source changes independently; this fixture is not full-training equivalence. |
| Actual 1.7B numerical floor | Accepted with stated limitations | Finite actual outputs/losses; CE discrepancy 3.21865e-5; frozen checks pass. Strict flags remain false and scientific acceptance remains pending. | Review all-eight-task prediction/init controls, then training/reload/long-shape qualification. |
| Prediction/fitting preflight on frozen CPU review copy | Accepted with stated limitations | 61 tests and 6 subtests pass; factor lifetime and tokenizer identity fixes are exercised; real eight-task bundle resolves to 174 continuations at the actual pinned tokenizer identity. | Preserve the reviewed source/fixture identities for actual execution. |
| Exact 1.7B prediction-control launch | Accepted with stated limitations | All 210 sealed files and declared inputs match; bundle is auditor-identical; bounded changes and 28-test production equivalence are verified. | The actual run stopped as required on the measured CE failure below. |
| Actual 1.7B prediction controls | Blocking | Dense/source CE differs by `1.0728836e-4` on `bios_profession:dev:46`; bound `<1e-4`. Complete collection also finds factorized/source CE difference `1.0347366e-4` on that row. | Preserve original criterion, false flags and factors; numerical diagnosis remains unresolved. |
| Complete r3 diagnostic collection | Integrity checks pass; scientific acceptance false | All seven forms, 40 rows per form, numerical tensors, masks/counts and frozen state reviewed. Source-repeat and zero LoRA are exact; dense/factorized predictions match source. | Collection completion cannot lift the required CE failure or permit fitting/4B qualification. |
| Fresh higher-accuracy factor preparation | Accepted for one sealed CPU build | Eight focused CPU tests pass; full FP64 SVD then FP32 cast, source/factor hashes and unchanged guard verified. Separate output and basis manifest preserve old evidence. | Preparation may launch the reviewed command under root delegation; subsequent identity and model controls need separate review. |
| Fresh 84-factor basis | Source/factor/architecture identity passes | Direct source and factor hashes, shapes, finiteness and provenance verified; maintained actual-model CPU identity passes all 84 targets. Maximum recorded residual `3.87e-7`. | Output qualification remains pending. |
| Strict new-basis control launch | Accepted for one exact run | All source/input hashes verify; bundle changes only model binding and derived identity; strict criteria, seven forms and tokenization retained. | Root/preparation may launch once on allocated B2GPU1 after live occupancy/lease checks; review actual evidence before acceptance. |
| Fit/recovery/shape recipe | Targeted source preflight passes with limits | New-basis binding, acceptance gate, all three methods, matched microbatches, portable replay and 297/2048 shape checks reviewed. Source/input/script hashes verify. | Final plan freezing waits for legitimate numerical acceptance; exact plans and GPU allocations require separate review. |
| Scaling launch readiness | Blocking: unverified | Both full model qualifications and frozen pilot/full-fit plans are pending. No new fits reviewed. | Submit evidence at each gate; no broad queue expansion on this review alone. |

The baseline trainer computes each microbatch's summed answer-token CE divided
by the **whole optimizer window's** target count. It disables extra accumulation
scaling and records committed examples at optimizer boundaries. Selection ranks
primary score, then CE, then earliest step; its meaningful-gain anchor is
independent of CE. Checkpoint state includes selected/current adapters, portable
history, cumulative exposure, data cursor and score patience, alongside Trainer
optimizer/scheduler/RNG state. Passing CPU fixtures supports these paths without
establishing actual model convergence or throughput.

Baseline code still pins 0.6B loading, LoRA shapes and FP32 execution; these are
known extension points for 027 rather than defects in the completed historical
campaign. BF16 execution is not currently supported: model validation rejects it
and backbone digest uses NumPy conversion. A future precision path must qualify
all affected state, hashing and reload code, not only cast forward activations.

The [early code review](early-code-review.md) preserves concrete failures from
the original frozen snapshot. The [launch review](regression-launch-review.md)
records their independently verified correction in sealed source `b854bd5`.
Its scope is diagnostic launch readiness, not campaign acceptance.
The [execution/control review](execution-control-review.md) separates the proposed
1.7B numerical diagnostic from larger-model offload readiness, including retired
factor ownership across restore/reload and the lead's pending fix.
The [prediction-control preflight](prediction-control-preflight.md) verifies that
fix and tokenization/recovery paths on a frozen CPU-only copy, with real fixture
membership and encodings. Its code hashes are distinct from a future GPU launch
seal; no completed diagnostic is rerun by this review.
The [exact r2 launch review](prediction-control-launch-r2.md) completes that
source/command/input/output handoff for the 1.7B control-only job.
The [r3 recovery review](diagnostic-recovery-launch-r3.md) accepts only diagnostic
collection after the measured CE failure, with all original criteria preserved.
The [fit recipe preflight](fit-recipe-preflight-r1.md) reviews the existing
worker's next qualification stage while actual strict controls remain pending.

## CPU evidence

Runtime: existing `/tmp/ticket024-peft-test`, invoked read-only with
`uv run --no-sync`, `CUDA_VISIBLE_DEVICES=''`; no environment synchronization.
Temporary files and uv cache live on NFS under ignored `.build/scaling-audit/`.
Baseline command from repository root:

```sh
UV_CACHE_DIR="$PWD/.build/scaling-audit/uv-cache" \
TMPDIR="$PWD/.build/scaling-audit/tmp" \
UV_PROJECT_ENVIRONMENT=/tmp/ticket024-peft-test CUDA_VISIBLE_DEVICES='' \
uv run --no-sync --project science-dl/final-project python -m pytest \
  science-dl/final-project/tests/test_supervised_training.py \
  science-dl/final-project/tests/test_gate_training.py \
  science-dl/final-project/tests/test_lora.py \
  science-dl/final-project/tests/test_supervised_tasks.py \
  science-dl/final-project/tests/test_supervised_campaign.py \
  -q --basetemp "$PWD/.build/scaling-audit/pytest"
```

Observed: **87 passed in 156.23 seconds**. Retained raw logs are published under
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/`.

The independent cutoff test initially demanded bitwise-equal FP64 gradient
reductions across rank 8/16. Gates matched bitwise; two gradients differed by
`4.44e-16` and `6.66e-16` because the backward reductions have different shapes.
The original failed output is retained as `profile-tests-initial.log`. This is
accepted ordinary roundoff, not a scientific gate failure: the final test keeps
bitwise profile equality and uses `rtol=atol=1e-14` only for gradient comparison.
No production tolerance changed. Small synthetic ranks test the coordinate
identity without allocating full model factors.
Final independent profile result: **5 passed in 5.09 seconds** using
`python -m pytest science-dl/final-project/tests/test_scaling_audit.py -q`
with the same read-only runtime. Package versions and raw log hashes are in
[cpu-evidence.json](cpu-evidence.json).

## Remaining campaign coverage

All 48 new full fits remain pending in [coverage.jsonl](coverage.jsonl).
No model, task or method has received a
launch, first-fit or final-coverage acceptance verdict. Future records must
identify actual evidence and limitations separately for each run.
