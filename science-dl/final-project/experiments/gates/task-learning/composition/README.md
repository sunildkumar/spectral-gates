# Composition without retraining

Separately fitted interventions at zero-based layer26 `down_proj` and layer27
`up_proj` reinforce one another when installed together with no optimizer updates.
Both gate formulations improve validation answer CE and accuracy over either single.

**Independent gates**

| Model | Fitting CE ↓ | Fitting accuracy ↑ | Validation CE ↓ | Validation accuracy ↑ |
|---|---:|---:|---:|---:|
| Base | 6.349215 | 20.30% | 6.573466 | 18.24% |
| LASER search | 6.304569 | 23.96% | 6.543387 | 21.70% |
| Learned layer 26 | 5.332181 | 27.14% | 5.571027 | 25.88% |
| Learned layer 27 | 4.968766 | 29.57% | 5.184619 | 27.71% |
| Composition | 4.474647 | 32.37% | 4.690580 | 31.13% |

**Learned cutoffs**

| Model | Fitting CE ↓ | Fitting accuracy ↑ | Validation CE ↓ | Validation accuracy ↑ |
|---|---:|---:|---:|---:|
| Base | 6.349215 | 20.30% | 6.573466 | 18.24% |
| LASER search | 6.304569 | 23.96% | 6.543387 | 21.70% |
| Learned layer 26 | 6.069935 | 21.12% | 6.275024 | 19.04% |
| Learned layer 27 | 6.300584 | 21.88% | 6.529860 | 19.88% |
| Composition | 5.903014 | 23.21% | 6.118779 | 21.02% |

The independent pair adds 90 validation answers over its better single (+3.42
percentage points); the cutoff pair adds 30 (+1.14 points). The cutoff pair still
trails the original LASER accuracy winner: layer27 `up_proj` retaining 80% of
singular components (hard rank 819), labeled **LASER search** above.

Fitting covers 10,518 prompts/10,662 answer tokens; validation covers 2,631/2,640.
CE is nats per answer token; accuracy uses the existing greedy completion matcher.
Validation was excluded from gate fitting but belonged to the historical
matrix-selection pool. The reserved final test remains unscored.

![Fitting and validation loss and accuracy](comparison.png)

[PDF plot](comparison.pdf) · [Exact deltas versus each single](comparison.json) ·
[Verification, checkpoint lineage and reproduction](DETAILS.md) ·
[Artifacts](artifacts.json) · [Validation](validation.json)

All 17 scientific checks pass per formulation, including exact full-partition
reload and both single-target removal/restoration controls. Documented FP32
roundoff retains its original strict flags. Combined checkpoints are saved for
015; no joint training is performed.

[Independent evidence](independent.json) · [Cutoff evidence](cutoff.json) ·
[Lossless archive compaction and hashes](archive-formatting.json)
