# FineWeb next-token gate fitting

**DO NOT MERGE — required scientific comparisons are incomplete.**

The experiment asks whether fresh all-MLP spectral gates trained only on generic
text improve document-disjoint LM validation and the unchanged downstream macro
score. Implementation and pretrained verification are complete. The
[measured research plan](plan.json) is running from committed source
`b4a9448030a144e606bbbd76269cc63fd15b2deb`; scientific results remain pending.
LM improvement and downstream improvement are separate outcomes.

The [runner guide](../../FINEWEB_GATE_TRAINING.md) defines objective masking,
accumulation, factor references, initialization, LM-only selection/stopping and
resume. Exact dependency: reviewed ticket019 head
`fad2645c3ae81bb2a4ee6eb6af64707c3e14872e`. The PR base is
`codex/ticket-019-multidataset-evaluation-callback`; dependencies remain unmerged.
The [artifact index](artifacts.json) retains complete compact/external evidence.

## Pretrained verification and measured plan

| Check | Result |
| --- | --- |
| CPU regression | All 398 tests and 11 subtests pass |
| Same-batch resume | All 509 independent / 593 cutoff loss, LR, target-count and per-target gate/gradient/update diagnostics reproduce exactly |
| Resume integrity | Frozen tensors, LM selection/patience, RNG/data position and earlier callback records preserved |
| Initial/final/selected reload | Complete LM coverage; selected reload reproduces selected CE exactly in both ten-update profiles |
| Batch-4 feasibility | About 6,000 valid targets/s; ten updates take 39.94 / 40.42 s; allocated peak 14.73 GB |
| Batch-shape numerical effects | Strict flags retained; normalized gate difference ≤6.04e-5, full LM CE difference ≤3.44e-7, zero changed predictions over 650 checked targets per formulation |
| Frozen inputs and scorers | Original unscaled factors, all 84 targets, exact prepared coverage, and unchanged 018/019 evaluation code/bindings |

Two fresh ten-update profiles use Adam LR 0.03 and a cosine horizon of 1,000,
effective batch 64 chunks via microbatch 1/accumulation 64. Independent LM CE
changes from 3.0626889766 to 3.0607161482; cutoff changes from 3.0609224826 to
3.0607092872. Base CE is 3.0607116530. These pilots demonstrate stable finite
learning and approximately base-level LM behavior, not a scientific gain.
Their learned gates and optimizer state are discarded.

A single microbatch-4 comparison repeats the same ten update windows, LR and
horizon, without another downstream sweep. Strict gradient/logit comparisons
fail narrowly: maximum training-CE differences are 4.84e-7 / 1.86e-7; maximum
gate-logit differences are 0.006100 / 0.000941. These raw flags and all failed
targets remain in the external records. Separate zero-update controls measure
the actual normalized gates, token predictions and complete LM holdout.
Those controls meet the declared behavioral criteria above; ordinary FP32
batch-shape/reduction effects, amplified by Adam for small gradients, are
accepted under the repository's numerical policy. No tolerance was rewritten.

Research runs therefore use microbatch 4 and accumulation 16, keeping 64 chunks
per update. Seeds are initialization/training/shuffle 11/13/17, not independent
replications. Full initial downstream evaluations cost 991 / 1,091 seconds,
versus 7.55 / 7.68 seconds per microbatch-1 update, motivating the declared
downstream interval of 250. LM validation remains every 100. The complete
1,000-update horizon is 63,949 chunks and 23,295,947 targets, or 1.0454 target
epochs. There is no wall-clock cap or automatic extension.

Minimum LM CE selects the checkpoint, with step zero eligible and earliest exact
ties. At or after 300 updates, three consecutive measurements without at least
0.1% relative CE improvement against the patience anchor stop training. Smaller
improvements can still replace the true best independently. Downstream scores
never control learning rate, stopping or selection. A verified null/negative
result completes the scientific question.

## Provenance and limits

Persistent root:
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket020`.
Each formulation retains `profile-v1`, `resume-v1`, `batch4-v1` and
`batch4-roundoff-v1` directories, executed sources, full journals and exact
factor/checkpoint identities. The pilots process 513,135 training targets per
formulation, including repeats across the two profiles and one resumed update;
their unique chunk coverage is 244,388 targets. No additional LR pilot was run.

Two resume reports initially encoded integer object keys incorrectly. Their
original bytes and hashes remain in `verification-original-invalid-keys.json`;
`serialization-repair.json` records quoting exactly three step keys, with no
numeric changes and exact comparison to the callback journal. The verifier now
emits string keys directly.

Initial all-open dense-SVD/factorized controls preserve strict elementwise logit
failures, with CE error at most 1.67e-6 and zero changed predictions over 139
diagnostic targets. This reconstruction floor is separate from the intentional
near-open perturbation and the batch-shape controls.

The initial online launch was rejected before execution because automatic
approval review considered the private-research destination unauthorized. After
the owner's clarification, a new scoped review approved the established
CoreWeave destination: `https://api.forge.coreweave.com`, entity
`sunildkumar-nyu`, project `qwen-spectral-gates`. Connectivity/scalar upload
succeeded in run `217uroy5`. Initial profiles remain offline and unsynchronized;
the batching comparisons and fresh research runs use the approved online
destination. Durable local records remain authoritative.

No reserved CounterFact tests, supervised task fitting, teacher loss,
regularization or new tasks/models enter this study. One model, one training
seed and a bounded convenience sample limit generalization. Exact document
separation does not establish pretraining purity or eliminate benchmark overlap;
historical task access remains part of the evaluation context.
The LM holdout selected checkpoints and supported pilot stability checks, so it
is validation rather than an untouched test. The downstream suite is also
repeatedly monitored, despite remaining excluded from training decisions.
