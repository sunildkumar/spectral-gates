# Task intervention geometry within individual MLP matrices

Across all 84 matrices, the Bios pair is closer than the other eligible pair median in 79/84 independent-gate pattern views and 44/84 cutoff views. This is descriptive proximity, not evidence of stable clusters. The Bios tasks share fitting biography inputs. Independent-gate projections lose substantial distance information; inspect the exact heatmaps before interpreting apparent neighbors.

All 168 fixed layer/projection/family comparisons and 336 views are retained. TruthfulQA is an exact saved-output no-op in all 84 matrices of each family and is excluded from pattern geometry per matrix. Raw plots retain all eight tasks and a projected initialization reference; pattern plots have seven eligible directions.

Open [the complete navigator](index.html), its 28 layer galleries, or the [static figure index](figure-index.md). Every detailed page contains two labeled PCA scatterplots and two exact-distance heatmaps. The leader-label column avoids text collisions without moving points.

## All projections and depths

Counts below cover all 28 layers in each row. A Bios rank/direction comparison is made against all other eligible pairs separately in each view; no layer was selected from a scatterplot or transfer correlation.

| Family / projection | Bios closer, raw | Bios closer, pattern | Raw PC1+2 range | Pattern PC1+2 range | Median raw–pattern distance Spearman |
|---|---:|---:|---:|---:|---:|
| independent / gate_proj | 17/28 | 27/28 | 46.0%–72.2% | 35.4%–39.7% | -0.084 |
| independent / up_proj | 11/28 | 26/28 | 48.1%–73.2% | 35.4%–39.2% | -0.132 |
| independent / down_proj | 10/28 | 26/28 | 46.3%–77.2% | 35.6%–38.8% | -0.206 |
| cutoff / gate_proj | 15/28 | 15/28 | 92.3%–100.0% | 92.2%–100.0% | 0.733 |
| cutoff / up_proj | 14/28 | 15/28 | 96.7%–100.0% | 51.7%–100.0% | 0.733 |
| cutoff / down_proj | 16/28 | 14/28 | 92.3%–100.0% | 52.6%–100.0% | 0.932 |

Nearest sets retain ties. “Overlap” means the exact nearest set and projected nearest set share at least one task; it does not mean all projected neighbors are exact neighbors. Depth changes count adjacent-layer changes in each task’s exact nearest set. The complete pairwise distance/rank and task-neighbor records, including nulls and contradictory cases, are in [depth.jsonl](depth.jsonl).

| Family / projection | Raw nearest overlap | Pattern nearest overlap | Exact neighbor-set changes with depth, raw / pattern |
|---|---:|---:|---:|
| independent / gate_proj | 85/224 | 113/196 | 33 / 127 |
| independent / up_proj | 83/224 | 109/196 | 39 / 117 |
| independent / down_proj | 67/224 | 114/196 | 24 / 105 |
| cutoff / gate_proj | 224/224 | 177/196 | 183 / 154 |
| cutoff / up_proj | 224/224 | 186/196 | 189 / 158 |
| cutoff / down_proj | 222/224 | 168/196 | 179 / 157 |

## Method and precision

Each comparison fixes one original matrix and one family. Its coordinates are the 1,024 effective gate outputs from the same eight selection-chosen checkpoints as Ticket025. The pinned model revision is `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. The hash-bound loader verifies 84 ordered target/factor identities, model identity, checkpoint hashes and selected-step reports. Reconstruction reuses Ticket025’s saved-formula CPU FP32 implementation, including temperatures and cutoff bounds, before conversion to float64. No singular basis is recomputed.

Raw PCA feature-centers the eight task rows, without feature standardization. Pattern PCA subtracts the shared initialization, divides each nonzero change by its RMS, and feature-centers only eligible directions. No component-mean subtraction is performed within a task. Shared translation alone preserves raw pairwise distances and centered PCA. The initialization is projected through the task-fitted transform and is never an additional fitted observation.

NumPy LAPACK SVD uses `full_matrices=False`, float64 and two BLAS/torch threads, without a random solver. Centering first subtracts an observed anchor row, then the mean of the differences; this avoids cancellation for nearly identical directions. The archive retains the anchor, mean offset, ordinary mean, full singular spectrum and uncapped SVD rank. Reported numerical rank uses the usual singular-value tolerance and the centered structural bound `n−1` (at most seven raw, six pattern here). Full spectra retain discarded roundoff. PCA signs and orientations are arbitrary; separate PC axes are never joined into depth trajectories.

Exact distances are componentwise RMSE in 1024D. Plotted PCA scores are divided by √1024, so Euclidean plot distances have the same units. Pairwise retention ratios, lost distances, residual variance and per-task reconstruction RMSE quantify projection loss. Coincident-pair ratios are undefined. Each page displays PC1/PC2 fractions, full variance fractions, rank, absolute centered RMS spread and worst pair retention.

Cutoff has one learned scalar per matrix, despite its 1,024 output coordinates. Its curved family can have multiple nonzero PCA components; that does not make it equally flexible to independent gates. High explained variance in a tiny spread does not establish resolved task structure. Float64 roundoff diagnostics accompany every view. The additional [saved-FP32 diagnostic](precision-diagnostics.jsonl) compares spread with a conservative scale: float32 epsilon for raw gates, and `2 × epsilon / min(nonzero change RMS)` for patterns. This is a sensitivity flag, not an error bar, statistical test or exclusion rule. RMS normalization can magnify saved-output quantization.

- independent: 0/84 pattern views have spread at or below this conservative FP32 scale.
- cutoff: 12/84 pattern views have spread at or below this conservative FP32 scale.

## Evidence and reproduction

[geometry-views.jsonl](geometry-views.jsonl) retains every plotted coordinate/label, reference, spectrum, exact and projected distance, distortion and hypothesis result, with a digest binding the full original record. [publication.json](publication.json) gives the full durable numerical archive path and SHA256; that archive additionally retains gate arrays, means, centering anchors and loadings. The 78 MB full archive remains outside ordinary Git. [checkpoints.jsonl](checkpoints.jsonl), [coordinate-identity.json](coordinate-identity.json), [config.json](config.json), [summary.json](summary.json) and [plot-audit.jsonl](plot-audit.jsonl) retain checkpoint/selection/basis identities, software/solver/thread settings, source/config hashes, unchanged input hashes and figure/record audits.

The complete numerical CPU run took 298.0 seconds wall time and 291.3 process CPU seconds. The final presentation revision took another 287.6 seconds wall and 281.4 process CPU seconds (585.7 seconds wall / 572.7 CPU seconds combined). These figures exclude unit tests, publication and the earlier incomplete QA attempts. Two earlier incomplete layout/debugging attempts are preserved as `geometry-v1` and `geometry-v2`; they are not final evidence. No training, model inference, behavioral evaluation, GPU allocation or reserved test scoring occurred. Final validation: 23 scientific/reconstruction tests pass (also independently reproduced by the lead); both affected plot tests pass after the annotation revision; Ruff passes. The [publication audit](audit.json) independently checks all 336 full/projected distance matrices and coordinate transforms with CPU Torch, and verifies every published figure hash and full-record digest. Every figure is checked against archived artists and text bounds. All 168 figures were visually inspected through 28 layer sheets, supplemented by full-resolution checks of independent and small-scale cutoff pages; see [visual-review.json](visual-review.json).

Reproduce from the repository root using the qualified read-only runtime (choose a new output path):

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  MPLCONFIGDIR=/tmp/ticket026-mpl UV_CACHE_DIR=/tmp/ticket026-uv-cache \
  UV_PROJECT_ENVIRONMENT=/tmp/ticket024-peft-test \
  uv run --no-sync --project science-dl/final-project python \
  science-dl/final-project/intervention_geometry.py \
  --plan /millcreek/home/sunil/nyu-artifacts/science-dl/ticket025/execution-v1/plan.json \
  --output /millcreek/home/sunil/nyu-artifacts/science-dl/ticket026/NEW-RUN
```

The maintained project CPU environment can also run the same script following the project README. The final archive is `/millcreek/home/sunil/nyu-artifacts/science-dl/ticket026/geometry-v3`. Its numerical source snapshot hashes match `b0f0f3c`. Original worktree source references are historical; `source_snapshot` gives the preserved executed files. The final figures come from `figures-v4`, rendered at `6d96d74`; [render.json](render.json) binds the separate render-source hashes to unchanged numerical-record digests. Heatmap colors retain exact values, while cell labels use the explicit common scale and two decimal places; positive values below .005 scaled units show `<.01`. Re-render frozen records with `render_intervention_geometry.py --source RUN --output FIGURE-REVISION`. Publish with `publish_intervention_geometry.py --source RUN --figures FIGURE-REVISION --destination REPO-OUTPUT --contact-dir REVIEW-OUTPUT`; all destinations must be new. Audit with `audit_intervention_geometry.py REPO-OUTPUT`.

Only one selected seed exists per task/family. Task settings differ in data, prompts, labels and objectives; task pairs share observations. No stable clusters, semantic localization, task decoding, causal interpretation, Figure 3 semantic structure or seed robustness is established. Raw/pattern ordering and nearest relationships are descriptive; no automatic clusters or significance tests are used.
