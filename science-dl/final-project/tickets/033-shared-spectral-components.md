# 033: Measure agreement on spectral components across tasks

**Status:** CPU analysis executed on Floodcity. See the
[results, provenance, and donor-only outputs](../experiments/shared-spectral-components/results.md).
**Dependencies:** Accepted Qwen3-0.6B independent-gate checkpoints from the
eight supervised tasks. Reuse the checkpoint and factor checks from
[025](025-cross-task-transfer.md) and [026](026-layerwise-intervention-geometry.md).

## Question

Within a fixed pretrained weight matrix, do interventions fitted on different
tasks consistently attenuate or preserve the same singular components? This
extends the earlier comparisons of whole gate vectors to individual
coordinates. [034](034-held-out-shared-spectral-transfer.md) tests whether any
agreement is useful for transfer.

## Analysis

- Freeze one checkpoint per task and bind each to its selected step, its own
  saved initialization, the backbone revision, and the exact ordered SVD
  factors. Pin the accepted TruthfulQA T/F checkpoint and label the cohort.
  Compare components only within the same matrix and basis. Record missing
  artifacts or mismatches explicitly.
- Reconstruct effective gates in `[0,1]`. For each coordinate, record its
  final value and the signed change from its own initialization. Summarize
  attenuation agreement and preservation separately. An unchanged gate is
  neutral evidence about learning, even if its final value is near one.
  Declare movement thresholds before inspecting the results, and show how
  much agreement remains when any one donor is omitted.
- Compare observed agreement against a null that independently permutes each
  task's signed changes within each matrix and predeclared singular-rank band.
  This holds fixed each task's local distribution of changes. Report agreement
  by layer, projection, and rank band, alongside the null and the spread
  across tasks. Flag near-tied singular values and check whether conclusions
  survive grouping those components. Flag related tasks with overlapping data,
  especially the two Bios tasks.

## Deliverables and checks

Archive a compact coordinate-level table, a summary figure, and a reproducible
configuration with artifact hashes. Check alignment, effective-gate
reconstruction, treatment of no-op checkpoints, and deterministic permutation
results. Deliver donor-only component summaries for each held-out fold in 034.
Describe agreement as specific to the frozen basis and selected checkpoints.
Null or mixed agreement is a valid outcome. No new model scoring or training
is needed for this ticket.
