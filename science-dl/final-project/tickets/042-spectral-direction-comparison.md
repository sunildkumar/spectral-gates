# 042 · Compare task gates, LoRA, and LASER in the original SVD basis

## Question

Do task-specific gates suppress the same original singular components that
rank-1 LoRA weakens? Are the most attenuated components the low-rank tail
removed by LASER?

## Scope and inputs

- Use the pinned Qwen3-0.6B Base revision, the 84 original MLP SVDs, and the
  eight matched selected independent-gate and rank-1 LoRA checkpoints
  from the completed task campaigns. Bind checkpoint, factor, and selection
  report hashes to the frozen transfer plan.
- Use the archived CounterFact single-matrix LASER calibration grid. For each
  matrix, pick the highest calibration accuracy, break ties by lowest answer
  CE, then keep the first candidate in the archived stable grid order. Track
  whether the selected candidate strictly beats the calibration baseline.
  Keep forced per-matrix choices distinct from the original global LASER
  winner. LASER overlap has CounterFact coverage only.
- Run on CPU. Reuse existing checkpoints and factor archives. No fitting or
  evaluation and no changes to historical results or selection.

## Measurements

- For original `W = U diag(s) Vh`, compare the signed change
  `d_i = u_i^T DeltaW v_i` for LoRA with `(g_i - 1) s_i` for gates.
  Record gate change from initialization as well to separate learned change
  from attenuation present at step zero. Compute signed cosine and rank
  association, where defined. Use the original rank order and report
  attenuation magnitude by singular-rank quartile.
- For LoRA, report the squared Frobenius share and norm fraction outside
  the paired directions. The paired directions are the orthonormal outer
  products `u_i v_i^T` of the saved reduced SVD. Subtract their projected
  energy from the full update energy so the residual includes changes
  outside the reduced subspaces. Report both the off-diagonal share inside
  the reduced bases and the share outside them. Undefined zero-update ratios
  stay null.
- Use the archived retained rank as the LASER prefix cutoff. Compare the
  tail with the same number of most attenuated gate components, using stable
  original rank to break ties. Report matched count, recall, expected recall
  for a uniformly chosen equal-size set, and boundary ties. Tabulate overlap
  for all matrix choices, strict calibration improvements, and the original
  archive winner. Do not treat this as a test-set result.

## Deliverables and checks

- A reproducible CPU command, provenance manifest, compact per-matrix and
  per-task summaries, and hash-bound exact vectors stored with the run.
- Verify projection arithmetic against explicitly materialized tiny square
  and rectangular updates, including an out-of-basis component, the
  attenuation-only case, and true no-ops. Verify ordered target coverages
  and matching checkpoint data, scale, shapes, and frozen model identity.
- Report results and caveats on a feature PR. Coordinate analysis on one
  fixed basis is descriptive, particularly within nearly degenerate
  singular subspaces. Leave the PR unmerged pending owner review.

[Prior gate geometry](026-layerwise-intervention-geometry.md) ·
[Rank-one LoRA baseline](024-supervised-lora-baseline.md) ·
[Archived LASER calibration](../experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md)

Execution is complete. See [the verified CPU results](../experiments/spectral-directions/results.md)
for the matched gate–LoRA analysis, archived CounterFact overlap, and
reproduction commands.
