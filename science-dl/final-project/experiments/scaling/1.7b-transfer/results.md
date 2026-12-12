# Cross-task transfer of frozen selected interventions

All 192 selected cells use the same eight common-transfer destinations. Each source uses its own execution scope's measured dense base and gate initialization. LoRA initialization is unmeasured; its initialization contrasts are unavailable. No checkpoint was selected or refitted from transfer scores.

Shared-base identity check: **PASS** (tolerance1e-12). Own-scope paired contrasts retain their original baselines; a failure is not waived.

| Family | Parameters | Diagonal Δ base | Off-diagonal Δ base | Off-diagonal improved / regressed |
|---|---:|---:|---:|---:|
| independent | 172,032 | +0.18936 | -0.01864 | 23 / 33 |
| cutoff | 84 | +0.07195 | -0.03112 | 16 / 39 |
| lora | 688,128 | +0.20286 | -0.00098 | 26 / 23 |

Single selected seed per source/family; tasks are heterogeneous, not independent replicates. Intervals resample paired destination groups conditional on fixed checkpoints. Assessment has historical project access; exact overlap exclusions do not prove semantic or pretraining decontamination. Positive/negative counts include tiny numerical differences and are sign counts, not significance counts.

See `cells.jsonl` for counts, losses and paired group intervals, `macros.jsonl` for complete eight-column source macros, and `summary.json` for regressions, raw report hashes and costs. `truthful-secondary.jsonl` retains separate MC1/pointwise counts, losses, deltas and paired intervals.

[Readable source macros](source-macros.md) and [secondary TruthfulQA tables](truthful-secondary.md) are available separately.
