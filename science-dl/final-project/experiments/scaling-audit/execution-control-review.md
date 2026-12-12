# Numerical controls and restore/reload placement review

This review separates the control-only 1.7B proposal from larger-model training
readiness. The [bounded 0.6B launch verdict](regression-launch-review.md) is
unchanged; root has launched that diagnostic and the auditor launched nothing.

## 1.7B numerical-floor wrapper

**Accepted with stated limitations for the proposed control-only diagnostic**,
subject to root's allocation and prior-job release. This is source/fixture review,
not acceptance of numerical results or permission to expand a fitting queue.

Reviewed `qualification-source-v1`, combining lead `b854bd5` with preparation
`03a7f06`. Independently verified all 204 sealed files and source-manifest SHA256
`db4cea07906b7ab5f33865ecc82f2ffeb7b9e988bdcd80ffcc03f0b375306897`.
The wrapper hash is
`34a932115116077987b0c77d8fe2d839f3a3bca5101344915fa596d771d80a43`.
Plan: `scaling/preparation/handoffs/028-numerical-gpu-review-plan-v1.md`.

Expected source-repeat, reconstructed-dense and factorized all-open controls are
present in the maintained `measure_fidelity` path, under no-grad/evaluation mode.
It checks actual answer losses and valid-token layer/logit discrepancies, retains
strict flags separately, restores gate/mode state and checks frozen originals.
The wrapper preserves predetermined floor criteria and leaves
`accepted_roundoff=false`; prediction/near-open/learning/replay checks are pending.
It neither fits nor scores an assessment partition.

Independently replayed the frozen 022 contract and verified all three literal
fixture rows exactly match fitting membership, including prompt/answer/group:
`0:0`, `0:1` and `fever:paper_dev:2`. The fixture byte hash matches
`ec92c1d9df94a13e31075447706afc44f64c6b90cb580c98b0265a423aee5218`.
The shared CounterFact group is intentional; these are controls, not independent
task-level replications. Single rows plus a padded three-row batch test only
these short shapes, not full context or campaign throughput.

The roughly 16.75 GB persistent FP32 allocation forecast includes source
originals, full factors and dense control copies. It appears reasonable for this
1.7B diagnostic's small batches on the proposed 4090, but actual peak memory and
results remain unmeasured. This helper must not be reused unchanged for 4B.

A CPU negative probe found that `acceptance_summary` alone can hide a later NaN
behind an earlier finite value during Python `max` aggregation. However, the
actual wrapper first writes raw fidelity with `allow_nan=False`, which rejected
the same probe before any floor acceptance. Therefore this is **not an observed
end-to-end acceptance bypass and does not block this diagnostic**. An explicit
finite-metric check would give a clearer scientific failure than a serialization
exception; retain raw failure information if implementing that improvement.

## CPU originals across selected reload and resume

**Larger-model offload readiness remains blocked pending the corrected execution
snapshot and qualification.** A CPU ownership probe against sealed `b854bd5`
found that the original `GateTrainer` retains its inactive handle's factor
modules after `restore()`. Reload allocates a distinct second factor generation:
672 retained plus 672 new factor bytes on the tiny fixture. This demonstrates
ownership, not an actual measured GPU OOM.

For 4B's 108 rank-2560 projections, an additional complete FP32 factor generation
would occupy approximately **13,590,650,880 bytes**, beyond the already estimated
18.92 GB live factorized model. Keeping originals on CPU alone cannot fix that
duplicate factor lifetime. The active lead diff clears inactive replacements in
`restore()` and rolls back failed execution-device moves; those changes are
appropriate, but were uncommitted when reviewed and need targeted validation
and a new sealed execution identity.

The corrected codec's `execution_device` handling addresses new gate placement
after CPU-original restore. The worker also moves the restored dense base to GPU
for base assessment. Qualification must verify both numerical state and device
coherence through selected reload, repeated restore, Trainer resume and base
assessment, with peak memory across those transitions. Tokenizer-identity fixes
are also in progress and belong in that reviewed snapshot.

Compact CPU evidence: [execution-control-probes.json](execution-control-probes.json).
Reproduction scripts/logs are published under
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/review-v3/`.
No 1.7B/4B training configuration is declared qualified by this report.
