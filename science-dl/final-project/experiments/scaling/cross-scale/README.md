# Cross-scale adaptation and interference

**DO NOT MERGE — required verification failed.** Strict shared-baseline identity remains failed; own-scope/native paired comparisons preserve that failure. This aggregate proposal awaits independent arithmetic, identity and visual review, ROOT publication review (the actual 4B consumer output is independently accepted).

| Size | Method | Own selected (%) | Own Δ base (pp) | Off-task Δ base (pp) | Worst off-task (pp) | Negative / 56 | Below −10 pp / 56 |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.6B | independent | 70.727 | +24.876 | -0.389 | -66.550 | 30 | 6 |
| 0.6B | cutoff | 56.563 | +10.712 | +1.025 | -12.347 | 31 | 3 |
| 0.6B | lora | 71.159 | +25.308 | +1.445 | -57.935 | 21 | 4 |
| 1.7B | independent | 72.865 | +18.937 | -1.864 | -29.229 | 33 | 5 |
| 1.7B | cutoff | 61.119 | +7.190 | -3.112 | -19.504 | 39 | 4 |
| 1.7B | lora | 74.212 | +20.284 | -0.098 | -41.786 | 23 | 3 |
| 4B | independent | 76.272 | +17.721 | -2.099 | -19.079 | 34 | 8 |
| 4B | cutoff | 63.161 | +4.611 | -4.092 | -22.352 | 43 | 11 |
| 4B | lora | 77.631 | +19.081 | -0.643 | -28.462 | 28 | 5 |

![Own-task change, mean off-task change and worst regression](scaling-overview.png)

Selected absolute own-task scores rise across these three sizes, but own-base improvements shrink for all three methods as baseline scores rise. Mean off-task changes become more negative across sizes for independent and cutoff gates; LoRA is closest to zero at 1.7B. Worst regressions remain method- and size-dependent, so averaging can hide severe individual damage. The −10 pp count is a descriptive display threshold, not a selection or significance criterion. Connections between the three sizes guide reading and fit no scaling law.

Native own-task reference assessment and common-transfer diagonals have distinct semantic membership and are never substituted. Identity checks verify the common membership/protocol within each role across sizes; model-specific token counts remain separate. Each primary eight-task macro includes TruthfulQA MC2 once. MC1/pointwise are secondary. The 56-cell off-task average and each seven-destination per-source average use fixed full coverage.

![Native scores and controls](own-task-scores.png)

![Selected minus own-scope base; identical color limits for all sizes/methods](transfer-delta-base.png)

![Selected minus initialization; missing LoRA controls remain unmeasured](transfer-delta-initial.png)

LoRA transfer initialization is unmeasured at 1.7B and 4B. Historical 0.6B values retain their recorded controls. Native own-task LoRA initial values do not fill missing transfer controls. Step-zero fits remain untrained initialization controls; per-fit selection steps and exposures are retained in own-task.jsonl.

The larger campaigns used one CounterFact-validation-selected LR per method after unequal partial pilot exposure. Historical 0.6B gates used fixed LR 0.3 and LoRA used task-specific three-rate pilot grids. This is unequal tuning access, not a controlled size-only comparison. Full fitting diagnostics at 0.6B and fixed128-row diagnostics for larger models differ; full fitting training and full selection roles remain separate from this CE diagnostic. Architecture, pretraining, exact parameter budgets, hardware, tokenizer, runtime and precision also confound causal size claims.

Paired intervals in the cell and own-task archives are preserved without recomputation. They condition on fixed selected checkpoints and destination groups; heterogeneous tasks are not independent replicates. No macro confidence interval, seed-level significance or universal superiority claim is supplied. Historical assessment access and identity exclusions do not establish semantic/pretraining decontamination.

## Source summaries and regressions

[Per-source tables](per-source.md) and per-source.jsonl contain all72 source/method/size summaries. [Worst-regression tables](worst-regressions.md) retain the original conditional intervals. [Per-task controls and exposures](own-task.md) show baseline headroom without unstable ratios. worst-regressions.jsonl retains the five worst off-diagonal cells per method/size with original paired intervals. cells.jsonl retains every576 cell with its original immutable evidence references; own-task.jsonl retains all72 native comparisons, exact exposure, selected step, configuration and raw verification flags.

## Parameter, exposure and compute scope

[Compute tables](compute.md) and parameter-exposure-cost.jsonl record exact total/trainable counts, per-method selected and final example exposure, token exposure, LR, hardware and recorded training-peak bounds. Costs remain process durations including evaluation/checks, not GPU-kernel time. LoRA is placement-matched, not parameter-matched; equal exposure is not equal FLOPs. Factor storage uses recorded historical bytes or current stat sizes for the larger models, never a new content hash. FP64 preparation invocation times exclude unknown earlier attempts and download time. Historical 0.6B factor storage and partial82-new-decomposition time are now reported from the cited records; the two reused factors inherited cost and unreported/no-report stage costs remain null rather than zero. Known larger pilot/fitting-qualification intervals are consolidated separately in [tuning-costs.md](tuning-costs.md) with failure and coverage scopes. cost-scope.json preserves the original collector cost records, including failed/corrective attempts and unknown proof timing; no complete campaign GPU-hour total is inferred. Transfer running peaks are not independent per-job memory measurements.

The original 4B FEVER resume_extended_state failures remain false with their linked scoped acceptances. Omitted replay remains omitted. Strict baseline failures are not waived by successful own-scope transfer arithmetic. New directions/consistency exploration, fits, evaluations, seeds, ranks and models are outside this report.
