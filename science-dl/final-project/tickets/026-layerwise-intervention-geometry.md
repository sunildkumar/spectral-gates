# 026: Visualize task-intervention geometry within individual MLP matrices

**Status:** Executed; complete CPU analysis and figure archive in
[the results report](../experiments/intervention-geometry/results.md) and
[all-layer navigator](../experiments/intervention-geometry/index.html).
[PR #99](https://github.com/sunildkumar/nyu/pull/99) awaits review; unmerged.
**Dependencies:** Reviewed 023 selected
gate checkpoints and 025 provenance/analysis utilities. The completed 025 work
is published in [PR #97](https://github.com/sunildkumar/nyu/pull/97), reviewed at
`45906cec80b054c9f556ecddd7b3a94ff04402df`. Resolve the current published dependency
head before implementation; do not merge a dependency to start this analysis.

## Question

At a fixed layer, projection and gate family, do task-trained interventions
occupy distinguishable positions or form neighboring groups? Do these
relationships change with depth, and do they survive separating intervention
strength from intervention pattern?

The inspiration is [Figure 3 of the grokking paper](https://arxiv.org/html/2201.02177v1#S3.SS4),
which visualizes learned output-weight vectors with t-SNE. Here the points are
task-trained gate vectors, not token embeddings. Recognizable clusters are a
hypothesis, not a required outcome or evidence of mathematical/semantic structure.

## Fixed comparison and coverage

- One comparison fixes **layer n, one MLP projection (`gate_proj`, `up_proj` or
  `down_proj`), and gate family**. Its
  eight labeled points come from the existing fitting/selection-chosen models,
  one per supervised task. For example, compare layer 12 `up_proj` across all
  eight independent-gate checkpoints. Do not pool layers, projections or families.
- Required coverage is **all three MLP projections at all 28 layers**, separately
  for independent and cutoff gates: 84 fixed-matrix comparisons per family,
  168 in total. Each comparison has separate raw and normalized-pattern views.
  Do not concatenate the three matrices into one layer vector or pool them as
  observations. Do not select layers or projection types because a preliminary
  scatterplot appears to show interesting clusters.
- Each point is the 1,024 **effective gate outputs in [0,1]**, reconstructed using
  the saved formulation, temperature and cutoff bound, not logits or singular
  values. Bind every coordinate to the same ordered original singular factors
  for that exact matrix across task models. Verify model revision, target path,
  rank, factor hashes, checkpoint hashes and selected steps before comparison.
- Independent gates have 1,024 adjustable components per matrix. A cutoff's
  1,024 outputs are governed by one learned scalar with fixed saved shape
  settings. Its constrained geometry must be disclosed, not interpreted as an
  equally flexible 1,024-dimensional learned representation.
- Use the same eight tasks and selected checkpoints as 025; no checkpoint
  selection from the geometry. Bios tasks share fitting biography inputs, so
  their proximity would not isolate an abstract capability or prove domain clusters.

## Representations and projection

For each fixed matrix/family, retain both views with explicit definitions:

1. **Raw gate geometry:** stack the eight gate-output vectors as rows. Report
   exact full-dimensional pairwise RMSE (equivalently Euclidean distance divided
   by sqrt(1024)). Fit a two-component PCA after feature-wise centering across
   task rows. Do not standardize each spectral component to unit variance:
   that would change the equal-component metric and can inflate near-constant
   coordinates. Show initialization as a labeled reference, projected with the
   fitted centering/loadings without adding an extra observation to the fit.
2. **Pattern geometry:** subtract the family's shared initialization from each
   task vector and divide each nonzero change by its own RMS. Report original
   change RMS beside the normalized view. Center across the eligible task rows
   and fit a separate two-component PCA. Show zero-change models as explicitly
   undefined directions in a legend/table; never normalize them, replace their
   directions with zero, or include them in the pattern PCA/distance matrix.
   Determine this per matrix from saved values: an individual target can be a
   no-op even when its model changed elsewhere. TruthfulQA's selected step-zero
   checkpoints provide known no-op controls.

Subtracting a shared initialization does not change pairwise distances or
feature-centered PCA. The second view differs because it normalizes each task's
change magnitude. Call this RMS-normalized pattern geometry; it is not Pearson
correlation geometry because there is no per-vector component-mean subtraction.

Use a maintained PCA/SVD implementation from the existing numerical stack;
do not implement a new dimensionality-reduction algorithm. Record software,
precision, solver and determinism settings. With eight centered observations,
the data have at most seven nonzero principal components (fewer after no-op
exclusion). Numerical rank, explained-variance spectrum, PC1/PC2 percentages
and their cumulative fraction belong beside every plot. Handle fewer than two
nonzero components, coincident points and zero total variance explicitly.

PCA is a transparent first projection, not proof of clustering. Quantify its
loss: retain the full-dimensional distance matrix and compare each pair's
distance with the distance retained by the two-dimensional projection in the
same units. Report the reconstruction/residual variance and distance-distortion
summary, including undefined ratios for coincident points. Do not claim that
points close in 2D are close in the original space without checking that matrix.
Classical MDS on Euclidean distances is equivalent to centered PCA up to rigid
orientation and is not an independent confirmation. t-SNE/UMAP and automated
cluster assignments are not required in this initial analysis.

## Analysis and figures

- Provide labeled task scatterplots and exact-distance heatmaps, separately
  for raw and normalized views and for each family. Include readable layer
  small multiples and an index for all 28 layers and all three projection types;
  summaries must retain every layer/projection/family combination, not just
  visually compelling examples. Verify all 168 comparisons are accounted for,
  with any degenerate raw or pattern views explicitly recorded. Use
  collision-aware labels.
- Predeclare descriptive comparisons: the Bios pair versus other eligible
  pairs, nearest-task relationships across depth, raw-versus-pattern distance
  ordering, and whether apparent 2D neighbors remain neighbors in full space.
  Keep no-op comparisons distinct. Retain null and contradictory outcomes.
- Compare depth using within-layer distances/rankings or a layer-by-task-pair
  table. Separate PCAs have different coordinate systems, arbitrary signs and
  potentially degenerate axes: do not connect their 2D points as a common
  trajectory or attach a fixed semantic meaning to PC1 across layers.
- If discussing 025 behavioral transfer, reuse its frozen results and report
  the comparison descriptively. Do not choose a layer or normalization by its
  transfer correlation. Shared task pairs are not independent replicates;
  report all predeclared views without treating them as independent tests.

## Verification and deliverables

Reuse 025's validated checkpoint reconstruction and provenance where compatible.
Run CPU-only from a reproducible uv environment without modifying an active
shared runtime. No model forward passes or GPUs should be necessary.

Meaningful checks cover actual gate-output reconstruction; exact coordinate
alignment; shared-translation invariance; RMS scaling and per-target no-op
handling; PCA reconstruction/variance and distance arithmetic; degenerate inputs;
and exact agreement of archived coordinates/labels with the plotted values.
Use tolerances for sign/rotation ambiguity rather than requiring identical
principal-axis signs. Hash inputs before/after to confirm they remain unchanged.

Deliver a concise report with actual hypothesis outcomes, interpretation limits,
readable figures, compact numeric archives (gate references, distances, PCA
coordinates/loadings/centering, variance spectra and distortion diagnostics),
source/config hashes, CPU cost and reproducible commands. Visually inspect every
figure. An uninformative projection or absence of clusters is a valid result.

There is only one selected seed per task/family. Do not claim stable clusters,
task identity decoding, seed robustness, semantic localization or causality.
Additional seeds could later test whether within-task variation is smaller than
between-task variation; they are outside this ticket. Also excluded: new training,
models/tasks, activation studies, gate swaps, new behavioral evaluations,
suppression/amplification experiments and reserved CounterFact test scoring.

Writing this ticket does not launch its implementation or analysis. Implement
through a focused feature branch/PR and keep the PR unmerged for owner review.
