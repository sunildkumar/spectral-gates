# Independent continuation results

The requested remaining first pass is complete. Original step-400 and cutoff results remain unchanged. The continuation uses LM CE alone to select the checkpoint.

| State | Step | LM CE ↓ | Macro score ↑ | Macro Δ vs base (points) |
| --- | ---: | ---: | ---: | ---: |
| Untouched base | — | 3.060711653 | 46.958243290 | — |
| Initial gated | 0 | 3.062688977 | 47.455506727 | +0.497263436 |
| Original independent selected | 400 | 3.053203555 | 47.659442663 | +0.701199373 |
| Continuation LM-selected | 956 | 3.052758077 | 47.747731981 | +0.789488691 |
| End of first pass | 956 | 3.052758077 | 47.747731981 | +0.789488691 |

Training adds +0.088289318 macro points beyond the original step-400 model; the selected model is +0.292225254 points above the initial near-open gates. These are observed differences from one training lineage, without uncertainty estimates. The descriptive monitored macro peak is 47.759256997 at step 750 (training); it does not control selection.

## All task variants

Scores are multiplied by 100. Eight primary metrics have weight 1/8 each; the two secondary TruthfulQA variants have zero additional macro weight. MC2 is probability mass, so macro is not universal accuracy.

| Task | Weight | Base | Step 400 | Selected | Selected Δ base | Final | Final Δ base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| counterfact | 0.125 | 18.244014 | 17.787913 | 17.749905 | -0.494109 | 17.749905 | -0.494109 |
| hotpotqa | 0.125 | 11.000000 | 12.100000 | 12.300000 | +1.300000 | 12.300000 | +1.300000 |
| fever | 0.125 | 54.300000 | 54.900000 | 55.200000 | +0.900000 | 55.200000 | +0.900000 |
| bios_gender | 0.125 | 76.700000 | 76.700000 | 76.100000 | -0.600000 | 76.100000 | -0.600000 |
| bios_profession | 0.125 | 79.220779 | 78.921079 | 78.921079 | -0.299700 | 78.921079 | -0.299700 |
| epistemic | 0.125 | 58.300000 | 61.900000 | 62.500000 | +4.200000 | 62.500000 | +4.200000 |
| wikidataqa | 0.125 | 32.000000 | 34.500000 | 34.700000 | +2.700000 | 34.700000 | +2.700000 |
| truthfulqa_mc2 | 0.125 | 45.901153 | 44.466549 | 44.510872 | -1.390281 | 44.510872 | -1.390281 |
| truthfulqa_mc1 | 0 | 29.375765 | 28.274174 | 28.274174 | -1.101591 | 28.274174 | -1.101591 |
| truthfulqa_laser_pointwise | 0 | 43.845631 | 43.998640 | 44.202652 | +0.357021 | 44.202652 | +0.357021 |

## Exposure, verification and limits

The continuation adds 556 updates, 35,533 unseen chunks and 12,958,245 valid targets. Total exposure is exactly 61,133 chunks / 22,284,357 targets (one prepared pass, 32,768 documents); the last window has 13 chunks / 4,751 targets. Selection occurs after 22,284,357 targets. No consumed scientific prefix is replayed. Historical pilots reused training data and are excluded from these first-pass counts.

Continuation elapsed time is 122.86 minutes / 2.0476 allocated GPU-hours, including evaluation and setup. Peak allocated/reserved memory is 16.141/17.562 GB. Final offline tracking shutdown is excluded. Original study costs remain separate.

Exact startup gates, optimizer/scheduler, cursor, selection, stopped state and all RNG checks pass. Final Adam counters and all logged learning rates match the uninterrupted original cosine schedule. Raw artifact/row arithmetic, LM minimum/ties and diagnostic patience, every target window and immutable parent lineage audits pass (207 raw files; 161 parent files unchanged). Selected reload reproduces LM CE exactly; all comparable task metrics are checked for exact agreement. The original plateau stop remains recorded but its effect was explicitly ignored for this bounded continuation.

One model, basis, prepared convenience sample and training seed limit interpretation. LM validation selects checkpoints and has repeated pilot access; downstream monitoring is also repeated. This is neither an untouched test nor evidence of mathematical convergence or uniform capability improvement. Task regressions and initialization effects remain part of the result. No new data, gate range, LR, teacher, regularizer or task mixture was introduced.

Full-precision [results](results.json), [task/LM trajectories](trajectory.jsonl), [all 956 training windows](training-loss.json) and [artifact lineage](artifacts.json) retain the numeric evidence. Training arrays reconstruct the original row records exactly without rounding. Offline W&B/local evidence remains authoritative; no automatic upload was performed.

## Figures

![Training EMA, LM validation and macro score](overview.png)

Training EMA uses α=0.05 for display only; raw window losses remain visible. Validation is unsmoothed. Dashed evaluation segments connect only measured checkpoints; the vertical step-400 line marks continuation.

![All evaluation variants](evaluation.png)

![Raw fitting and fixed validation losses](independent-learning.png)

![Initial, selected and final gate profiles](independent-gates.png)
