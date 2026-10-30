# 032: Compare adaptation and interference across model sizes

**Status:** Planned; specification only. **Dependencies:** Verified 030/031 and
029 final audit, plus reviewed historical 0.6B results from 023–025.

## Questions and matched evidence

Compare **0.6B, 1.7B and 4B Qwen3 Base**, separately for independent gates,
cutoff gates and rank-1 all-MLP LoRA. Predeclare these descriptive questions:

1. Does own-task improvement over each size's untouched base increase, decrease
   or disappear as the backbone grows?
2. Does mean off-diagonal interference decrease, and do severe individual
   regressions become less frequent or smaller?
3. Does the gate-versus-LoRA comparison change with scale, once parameter counts,
   validation tuning access and measured compute are disclosed?

Use frozen 025 common-transfer groups for cross-scale behavioral comparisons,
and exact matched own-task membership for own-task tables. Audit all registry,
checkpoint, row/group, prompt and scorer identities before combining archives.
Distinguish model-specific token counts from fixed semantic example membership.
Where historical headlines use different membership, select compatible archived
results rather than treating them as interchangeable. Any necessary missing
evaluation must use fixed selected checkpoints and a declared reviewed plan;
this synthesis ticket does not authorize new fits.

## Required outputs

- Per-task base, gate-init and selected absolute scores and percentage-point
  deltas across sizes. Separate learned gains from initialization effects and
  identify selected-step-zero controls. Show base ceiling/headroom alongside
  deltas; avoid unstable headroom ratios near perfect baseline performance.
- Three-family scaling figures for own-task and off-diagonal changes, with the
  underlying task/cell values available. Include worst regressions and per-source
  summaries, not just averages that hide damage. Use identical heatmap scales
  where a cross-size visual comparison is intended.
- Complete-coverage macros with one Truthful MC2 weight; keep secondary scores
  separate. Preserve paired group-level uncertainty where practical and describe
  the resampling unit. Eight different tasks are not independent experimental
  replications; do not attach a naive significance claim to a three-point curve.
- Parameter/compute table with exact total and trainable counts, LR pilot cost,
  selected exposure, fitting/evaluation GPU time, peak VRAM, factor preparation
  time/storage, hardware and precision. Rank-1 LoRA is placement-matched, not
  parameter-matched. Common data exposure is not equal FLOPs.
- Audit precision/runtime differences using 028's bridge and state remaining
  confounds. Different pretrained sizes may differ in architecture/training,
  and the comparison cannot isolate parameter count as a causal variable.

## Review and limits

Independently verify table/plot arithmetic against raw archives, baseline versus
initialization subtraction, complete coverage, labels and cross-size identities.
Visually inspect every delivered figure. Include reproducible commands, hashes
and a concise findings/limitations report with links to 029's verdicts.

These are one-seed results, not robust superiority or a fitted universal scaling
law. Report nulls and mixed outcomes honestly. No assessment-driven checkpoint
selection, new seeds, rank sweeps, observability/PCA/clustering, new models/tasks,
amplification or reserved CounterFact final-test scoring. Further replication or
8B work requires a later explicit decision. Keep the final PR unmerged for review.
