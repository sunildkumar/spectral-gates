# Matched reference-assessment comparisons

**DO NOT MERGE — campaign verification is incomplete.**

Scores are percentages; parentheses show selected-minus-base percentage points. Pending means no completed, verified result yet.

| Dataset | Base model | Independent gates | Cutoff gates |
| --- | ---: | ---: | ---: |
| CounterFact | 18.24 | 53.06 (+34.82) | 26.42 (+8.17) |
| HotpotQA | 10.71 | 14.93 (+4.22) | Pending |
| FEVER | 52.29 | 79.99 (+27.70) | 69.04 (+16.75) |
| Bios Gender | Pending | Pending | Pending |
| Bios Profession | Pending | Pending | Pending |
| Epistemic | 52.67 | 99.33 (+46.67) | 60.33 (+7.67) |
| WikidataQA | Pending | Pending | Pending |
| TruthfulQA | Pending | Pending | Pending |

Scores are percentages; deltas are percentage points. Each row uses identical base/initial/selected membership.

| Task | Gates | Base | Initial | Selected | Δ base | Δ initial | Selected CE | Selected/stop/ceiling | Seen rows | Driver min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| counterfact | independent | 18.24 | 18.24 | 53.06 | +34.82 | +34.82 | 2.4301 | 90/144/280 | 18398 | 49.8 |
| counterfact | cutoff | 18.24 | 18.05 | 26.42 | +8.17 | +8.36 | 5.0058 | 234/234/280 | 29901 | 75.1 |
| hotpotqa | independent | 10.71 | 10.62 | 14.93 | +4.22 | +4.31 | 2.5709 | 84/147/324 | 18726 | 82.4 |
| fever | independent | 52.29 | 53.36 | 79.99 | +27.70 | +26.63 | 0.4589 | 162/198/288 | 25232 | 35.0 |
| fever | cutoff | 52.29 | 52.29 | 69.04 | +16.75 | +16.75 | 0.6293 | 54/126/288 | 16072 | 27.5 |
| epistemic | independent | 52.67 | 56.00 | 99.33 | +46.67 | +43.33 | 0.0045 | 33/42/44 | 5352 | 10.2 |
| epistemic | cutoff | 52.67 | 55.00 | 60.33 | +7.67 | +5.33 | 0.3609 | 9/18/44 | 2296 | 6.3 |

TruthfulQA contributes MC2 once to the macro; its CE is pointwise true/false CE.
Paired group intervals describe adaptation-disjoint assessment sampling, not seed/pretraining uncertainty.
CounterFact and TruthfulQA assessment groups were historically monitored. One seed per task/formulation.
Driver time includes setup, diagnostics, controls, assessment and recovery; it excludes process import/launch.
