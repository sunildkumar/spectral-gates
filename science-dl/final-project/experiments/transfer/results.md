# Cross-task transfer of frozen selected interventions

All 192 selected cells use the same eight common-transfer destinations. Three shared controls separate untouched-base, initialization and learning effects. No checkpoint was selected or refitted from transfer scores.

| Family | Parameters | Diagonal Δ base | Off-diagonal Δ base | Off-diagonal improved / regressed |
|---|---:|---:|---:|---:|
| independent | 86,016 | +0.24870 | -0.00389 | 25 / 30 |
| cutoff | 84 | +0.10709 | +0.01025 | 24 / 31 |
| lora | 344,064 | +0.25303 | +0.01445 | 28 / 21 |

The mean off-diagonal change is small compared with the improvement on each model's own task. Relative to each family's initialization, off-diagonal means are −0.01093 (independent), +0.00791 (cutoff) and +0.01445 (LoRA). The larger LoRA budget is four times the independent budget; this comparison does not isolate adaptation family from parameter count.

Small means hide large interference. The CounterFact independent model reduces Bios Profession by 0.66550 relative to base (paired 95% interval [−0.68400, −0.64808]). Both independent Bios directions regress relative to initialization: Gender → Profession −0.05651 [−0.06983, −0.04255], and Profession → Gender −0.15333 [−0.17250, −0.13473]. Similar gate-change patterns therefore do not guarantee beneficial behavioral transfer.

TruthfulQA selected step zero in all three families. Both gate rows exactly reproduce their respective initial controls on all primary scores. The LoRA checkpoint has 84 zero B matrices and thus no learned update; its only primary difference from base is MC2 −0.0000007104, numerical evaluation roundoff. Raw differences and sign counts are preserved. There are respectively 1, 1 and 7 exact off-diagonal ties beyond the improved/regressed counts above.

![Selected source models by destination: raw scores, base deltas and initialization deltas](transfer.png)

Single selected seed per source/family; tasks are heterogeneous, not independent replicates. Intervals resample paired destination groups conditional on fixed checkpoints. Assessment has historical project access; exact overlap exclusions do not prove semantic or pretraining decontamination. Positive/negative counts include tiny numerical differences and are sign counts, not significance counts.

See `cells.jsonl` for all 192 scores, controls, counts, losses, regressions and paired group intervals; `macros.jsonl` contains all 24 complete eight-column source macros. `truthful-secondary.jsonl` retains 54 separate MC1/pointwise measurements with counts, losses, deltas and paired intervals. [The artifact index](artifacts.json) locates the immutable full summary, 27 raw reports and all 270 per-group outputs by hash.

[Common-assessment diagonals and initial controls](diagonals.md), [source macros](source-macros.md), [secondary TruthfulQA tables](truthful-secondary.md) and [gate-pattern analysis](gate-analysis/results.md) are available separately.

All 27 model jobs completed, with source/checkpoint identity, complete coverage, unchanged/restored model states and repeated deterministic fixtures verified. The independent audit checked all 192 cells, 384 paired intervals, 24 macros and 576 plotted values/annotations; the root agent independently checked the 270 raw outputs and macro arithmetic. Twenty targeted tests pass, including the unequal group-size bootstrap and analysis prerequisite guard. All three figures were visually inspected.

Full-grid model-job wall times sum to 43,853.83 seconds (12.18 process-hours), including loading, repeat fixtures, scoring and state checks. Qualifications add 246.05 seconds; CPU reporting took 100.04 seconds and optional numeric gate analysis 27.12 seconds. CUDA memory counters accumulate within persistent workers: recorded peaks are per-job upper bounds, not isolated model memory measurements. All seven GPU leases are released. No additional fitting or reserved CounterFact test scoring occurred.
