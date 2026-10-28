# 018: Establish fixed base-model evaluation baselines

**Status:** Measured and verified; awaiting PR review (unmerged).
**Dependencies:** Reviewed 017 head `25c0459217e9a8e3327e72c2c32b331212e401f9`.

The [baseline report](../experiments/base-evaluation/README.md) records all eight
primary tasks and both secondary TruthfulQA variants. Macro task score is
**46.95824329**; FineWeb validation CE is **3.060711653**, perplexity **21.34274038**,
over exactly **1,430,285** targets. Source/coverage, deterministic repeat,
CounterFact reference, native causal CE and unchanged-state checks pass.
See the [artifact index](../experiments/base-evaluation/artifacts.json) and
[reusable interface](../BASE_EVALUATION.md). Both physical GPUs are released.

## Goal

Measure the untouched pinned Qwen3-0.6B Base on every fixed downstream protocol
and the FineWeb LM holdout before interpreting generic-text gate-training gains.

## Scope

- Run all eight primary task evaluations from 017 with no gates installed.
  Also measure the separately labeled TruthfulQA scoring variants chosen in 017;
  these must not silently change the suite membership or primary metric.
- Measure next-token CE on the document-disjoint FineWeb LM holdout using the
  fixed tokenizer, tokenization/packing policy and exact target-token denominator.
  Report perplexity as `exp(token_mean_CE)` where numerically representable.
- Save per-example predictions/loss sums and counts, exact IDs/coverage, dataset
  and protocol hashes, runtime/model identities, aggregate metrics and costs.
  Raw large outputs remain outside Git; commit concise summaries and provenance.
- Reuse previous CounterFact baseline only if its inputs, scoring, batch/numerical
  settings and output identity match. Otherwise rescore; explain any difference.
  Keep generation accuracy, candidate accuracy and probability-mass scores named
  correctly. Do not average heterogeneous losses or per-dataset perplexities.
- Freeze a suite manifest specifying one primary score in [0,1] per task and
  equal weight over the eight tasks. Bios Gender/Profession count as separate
  tasks; TruthfulQA variants do not. Report `100*mean(primary_score)` as a
  **macro task score**, not universal accuracy if a probability metric is used.
  Keep each task's score/count and all secondary metrics visible. This weighting
  is a reporting convention, not evidence of equal task difficulty.

## Verification and deliverables

Check prompt/token/candidate examples against source labels, deterministic
repetition on a small fixed subset, exact manifest coverage and no model changes.
Reproduce a CounterFact reference through the shared scorer. Verify macro-score
arithmetic and token-weighted LM loss independently from saved sums/counts.

Deliver a baseline table, protocol/config records, immutable baseline artifact
ID/hashes, commands, elapsed evaluation cost and peak VRAM. Reused references
must be distinguishable from fresh measurements. A missing/failed task leaves
the full suite incomplete; never silently average a smaller denominator.

Use current assigned GPUs and the general locked runtime; no arbitrary short
wall-clock cap. This ticket performs no training, task-specific LASER search,
data-dependent protocol selection or reserved-test evaluation. Downstream suite
metrics will be diagnostics in 019/020, not checkpoint-selection objectives.
