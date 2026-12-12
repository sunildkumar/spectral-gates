# Matrix identity across independent-gate interventions

Each observation remains one selected `(task, layer, projection)` intervention:
672 separate rows, each containing its original 1024 effective gate values.
No tasks, layers or projections are averaged or concatenated. This follow-up
compares spectral-rank profiles across matrices, extending the separate,
fixed-matrix analysis in Ticket026 without changing that analysis.

The descriptive hypothesis is that the same matrix learns similar spectral-rank
intervention profiles across multiple tasks. Across different matrices, a rank
index belongs to each matrix's own original singular basis; proximity cannot
establish shared semantic features or equivalent weight interventions.

Use only the frozen, hash-bound independent-gate arrays from
`ticket026/geometry-v3/geometry.jsonl`. Retain all eight tasks in the raw view.
For a separate pattern view, subtract each matrix's initialization and divide
each nonzero change by its RMS. Preserve undefined no-op directions as explicit
records; the 84 TruthfulQA no-ops are not eligible pattern observations.

Compute exact pairwise RMSE using every original component. Run exact CPU
scikit-learn t-SNE directly on that distance matrix, without preliminary PCA
truncation or component standardization. Predeclare perplexities 5, 15 and 30,
random initializations 0 and 1, and 1000 iterations, for both representations.
The primary display is perplexity 15 / initialization 0; retain all settings.
Fit a separate global two-component PCA as a transparent reference. t-SNE axes
have arbitrary units; compare neighborhoods, not unscaled plot distances.

For each embedding, show the identical coordinates colored by task and by matrix
identity (layer color plus projection marker). A portable hover viewer identifies
every individual point. Duplicate raw controls can separate in t-SNE despite
identical full-dimensional vectors; mark them and retain their identities.

Primary numerical evidence uses exact distances among the 588 nonzero
interventions:

- Across-task nearest-neighbor same-matrix share at k=1 and k=5, with all
  other-task candidates and with other-task candidates in the same projection.
  Report candidate-count baselines (1/84 and 1/28 in this balanced dataset).
- Same-matrix within-task-pair distances versus different-matrix distances
  matched on the same task pair and projection, retaining every matrix.
- Ordinary nearest-neighbor enrichment for matrix and task labels, each with
  its own candidate-count baseline; label counts differ.
- Exact-versus-embedded neighborhood agreement, including ties, and the
  maintained library's trustworthiness diagnostic. Flag duplicate-control ties.

At a k-boundary tie, distribute the remaining neighbor weight equally across
all tied candidates; do not let row ordering choose the neighbor's label.
Retain all per-point outcomes, all 84 matrix summaries, null findings and
embedding sensitivity. Descriptive means summarize measured distances and
counts only; no input vectors are averaged.

Use CPU only with two numerical-library threads. No checkpoint selection,
training, model inference, new training seeds, gate swaps or evaluations.
Archive input/source/config hashes, unchanged inputs, every point's complete
vector and identity, exact distance matrices, all embedding coordinates and
plot/coordinate audits. Keep larger arrays outside Git, with compact results
and all static figures in the repository. Validate preservation of individual
vectors, duplicate/tie handling, projection controls, distance units and plotted
point identities, and visually inspect every figure.
