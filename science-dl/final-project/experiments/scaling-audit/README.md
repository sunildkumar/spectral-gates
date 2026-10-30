# Independent scaling training review

**Bounded 0.6B regression launch: accepted with stated limitations.**
The [corrected-source review](regression-launch-review.md) closes the earlier
manifest/harness findings and permits the exact 36-update diagnostic plan.
Campaign and merge readiness remain unverified pending actual regression results,
larger-model qualification, pilots and 48 full-fit reviews. Pending experiments
have not been classified as failed measurements.

The [review requirements](review-requirements.md) predeclare correctness,
selection, precision and practical efficiency gates for tickets 027–032.
The auditor owns no training source changes or GPU allocations.

## Initial review

| Scope | Verdict | Expected / observed | Next action |
| --- | --- | --- | --- |
| Historical shared trainer | Accepted with limitation | 87 focused CPU checks passed at `305b231`; token-normalized accumulation, frozen state, selection and relocation/resume fixtures pass. These fixtures do not qualify actual larger models. | Review 027 regression and 028 actual evidence. |
| Cutoff coordinate convention | Accepted with limitation | `SpectralLinear` uses `sigmoid((c-i)/T)` for one-based absolute `i`; scaling `T`, initial `c` and bound `C` with rank preserves the fractional profile. Independent profile tests exercise initial and changed logits. | Check lead's production configuration and actual 0.6B regression. |
| Corrected loader/harness | Accepted with limitations for bounded regression launch | 14 focused CPU tests passed; all three original invalid-evidence probes now reject; both source seals and all seven launch-input hashes match. | Root may run the exact reviewed diagnostic after occupancy checks; review its actual results next. |
| 1.7B control-only wrapper | Accepted with limitations for the proposed diagnostic | All 204 source files match their seal; the three exact fixture rows replay against frozen fitting membership. No GPU numerical result is implied. | Root allocates after prior release; inspect raw floor evidence before further qualification. |
| Scaling launch readiness | Blocking: unverified | Actual 0.6B regression, both model qualifications and frozen pilot/full-fit plans are pending. No new fits reviewed. | Submit evidence at each gate; no broad queue expansion on this review alone. |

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
