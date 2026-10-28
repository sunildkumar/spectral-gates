# What the independent FineWeb gates changed

The model learns **distributed small adjustments with a sparse, strongly suppressed tail**. A majority of components reopen toward 1, while larger downward moves lower the mean gate. The saturated absolute-value heatmap hides this mixture. All 84 matrices contain both directions beyond the stated deadband; 79 have a negative mean change. This measures coefficient adaptation, not semantic knowledge.

At step 956, 52,325 gates (60.83%) reopen and 32,939 (38.29%) suppress; 752 (0.87%) stay within ±1e-4 of initialization. Median g is 0.992161, but mean g is 0.986284, below the initial value. Only 170 gates (0.198%) reach g ≥ 0.999, so most are not fully reopened under that definition.

## Definitions and aligned states

There are 86,016 normalized outputs g = sigmoid(a), ordered as 84 matrices × 1,024 original singular components. All three checkpoint manifests and factor references match exactly; every original factor file hash is verified. No SVD is recomputed, no coordinates are reordered and no model is evaluated or trained. The analysis is CPU-only (CUDA never initialized).

The nominal initialization is 0.99; its actual saved FP32 output is **0.9900000691413879**. Direction counts use the actual initial output. The requested differences from nominal 0.99 are also retained. The 6.9e-8 initialization offset is not learning. Saved GPU gate outputs are authoritative: checkpoint logits match the profiles exactly; CPU sigmoid differs by at most 1.1921e-7 (ordinary FP32 rounding).

The primary deadband is **|Δg| ≤ 1e-4** (0.01 percentage points of the multiplier). Up/down require strictly exceeding it; this is a reporting scale, not a validated functional threshold. Full sensitivity counts at 0, 1e-6, 1e-4, 1e-3, 0.01, 0.05 and 0.1 remain in the raw summary. “Near 1” means **g ≥ 0.999**, with a tighter ≥0.9999 count also reported. “Below” always means strict <.

## Magnitude and tails

| Quantile | Step-956 g | g − nominal 0.99 |
| --- | ---: | ---: |
| Minimum | 0.226983 | -0.763017 |
| 1% | 0.898075 | -0.091925 |
| 5% | 0.957274 | -0.032726 |
| 25% | 0.985657 | -0.004343 |
| Median | 0.992161 | +0.002161 |
| 75% | 0.995308 | +0.005308 |
| 95% | 0.997591 | +0.007591 |
| 99% | 0.998505 | +0.008505 |
| Maximum | 0.999510 | +0.009510 |

Quantiles use linear interpolation over components, without singular-value weighting.

| Condition | Step 400 count (%) | Step 956 count (%) |
| --- | ---: | ---: |
| g < 0.9 | 636 (0.7394%) | 895 (1.0405%) |
| g < 0.5 | 11 (0.0128%) | 10 (0.0116%) |
| g < 0.1 | 0 (0.0000%) | 0 (0.0000%) |
| g ≥ 0.999 | 24 (0.0279%) | 170 (0.1976%) |
| g ≥ 0.9999 | 0 (0.0000%) | 0 (0.0000%) |

The strongly suppressed tail is sparse: 1.04% fall below 0.9 and just 10 below 0.5. Milder suppression is broader: **13,532 (15.73%)** decrease by more than 0.01 from initialization. Thus the evidence supports both distributed adaptation and a small strong tail. It does not support a uniformly reopening mask or a claim of no learning.

## Additional movement from step 400 to 956

With the same 1e-4 deadband, 49,988 (58.11%) move up, 32,219 (37.46%) move down, and 3,809 (4.43%) remain within the band. Mean change is -0.000643407; median is +0.000367492; mean absolute change is 0.002893284. Most continuation changes are small, but 4,751 (5.52%) exceed 0.01 in absolute magnitude. Of those, 3,672 move down and 1,079 up. Counts below 0.9 grow from 636 to 895, while counts below 0.5 fall from 11 to 10; individual tail gates can move in either direction.

## Per-matrix evidence

[All 84 matrix summaries](per-matrix.jsonl) retain exact numeric summaries for both steps and their difference. The most negative means at step 956 are:

| Matrix | Mean g − actual initial | Count g < 0.9 (of 1,024) |
| --- | ---: | ---: |
| model.layers.2.mlp.gate_proj | -0.011332001 | 42 |
| model.layers.1.mlp.down_proj | -0.010510894 | 41 |
| model.layers.1.mlp.gate_proj | -0.010504953 | 36 |
| model.layers.4.mlp.gate_proj | -0.010066160 | 43 |
| model.layers.1.mlp.up_proj | -0.009977615 | 38 |

![Distributions, including full suppression tails](distributions.png)

![Diverging gate-change heatmaps](change-heatmaps.png)

Blue means suppression and red reopening. The symmetric **±0.01 linear zoom** makes small movements visible. Values beyond that scale saturate; each panel states both clipped counts. The exact tails remain in the numeric archive and full-range distributions. No significance or functional importance is encoded by color. Rows preserve layer × gate/up/down order and the original component order.

![Per-matrix movement summaries](matrix-summaries.png)

Solid lines are matrix means; dashed lines are medians. This makes the negative tail’s influence visible even where the typical component reopens.

## Relating movement to measured behavior

These are the already measured states; no new behavioral scoring was run.

| State | LM CE | Eight-task macro score |
| --- | ---: | ---: |
| Untouched base | 3.060711653 | 46.958243290 |
| Initial g≈0.99 | 3.062688977 | 47.455506727 |
| Step 400 | 3.053203555 | 47.659442663 |
| Step 956 | 3.052758077 | 47.747731981 |

Initialization alone adds **0.497263 macro points** over base while worsening LM CE. Fitting after initialization adds **0.292225 points**; **0.088289** of those arrive after step 400. The total 0.789489-point gain over base cannot all be attributed to fitting. The continuation lowers CE by another **0.000445478** after step 400. Task regressions and single-lineage/repeated-monitoring limitations remain in the [behavioral report](../continuation/RESULTS.md).

Coefficient movement shows that optimization changed a distributed mask. It cannot establish semantic function or identify which changes caused the downstream gains. Components are counted equally here; singular values, activation statistics and interactions make identical Δg values potentially very different functional interventions. No causal ablation or singular-value-weighted intervention metric is added.

## Checkpoints and exact evidence

All paths below are under `/millcreek/home/sunil/nyu-artifacts/science-dl/ticket020`. Full checkpoint/profile hashes, 84 basis references and original/continuation source identities are bound by [artifacts.json](artifacts.json) and the raw summary.

| State | Checkpoint | SHA-256 |
| --- | --- | --- |
| Initial | `independent-v1/initial-gates.pt` | `d7fcd2a2357fd7559b0400c91050ec0db04dc1919f8f83b3dcef1551142c2e00` |
| 400 | `independent-v1/checkpoint-400/gates.pt` | `ff916e99199ed88e13551b1b544a1d578872c10658843be18c45e38459e77116` |
| 956 | `independent-first-pass-v1/final/gates.pt` | `bdbf6b76589a80d189a70932ab8108ecb72ce25b729c82013dbc687db3c646cd` |

The compact readable `gate-values.jsonl` archive has one row per original matrix: the exact constant initial g plus full g400/g956 arrays. Every value round-trips exactly, with byte and canonical parsed-data digests recorded. It is retained in the persistent analysis directory rather than duplicating the existing large profiles in Git. [summary.json](summary.json) and the per-matrix archive expose the key statistics without rounding; displayed tables are rounded for readability. Two new threshold/FP32-offset tests pass. All three figures were visually inspected.
