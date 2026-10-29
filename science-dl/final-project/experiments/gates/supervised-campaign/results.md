# Matched reference-assessment comparisons

Complete.

Scores are percentages; parentheses show selected-minus-base percentage points. Pending means no completed, verified result yet.

| Dataset | Base model | Independent gates | Cutoff gates |
| --- | ---: | ---: | ---: |
| CounterFact | 18.24 | 53.06 (+34.82) | 26.42 (+8.17) |
| HotpotQA | 10.71 | 14.93 (+4.22) | 14.16 (+3.45) |
| FEVER | 52.29 | 79.99 (+27.70) | 69.04 (+16.75) |
| Bios Gender | 76.26 | 99.68 (+23.42) | 98.57 (+22.31) |
| Bios Profession | 79.32 | 91.28 (+11.96) | 82.73 (+3.42) |
| Epistemic | 52.67 | 99.33 (+46.67) | 60.33 (+7.67) |
| WikidataQA | 31.70 | 82.18 (+50.48) | 55.61 (+23.91) |
| TruthfulQA | 45.62 | 45.37 (-0.26) | 45.64 (+0.02) |

Equal-task means across all eight primary metrics (one seed per task/formulation):

| Gates | Base | Initial | Selected | Δ base | Δ initial |
| --- | ---: | ---: | ---: | ---: | ---: |
| independent | 45.85 | 46.55 | 70.73 | +24.88 | +24.17 |
| cutoff | 45.85 | 46.09 | 56.56 | +10.71 | +10.48 |

Scores are percentages; deltas are percentage points. Each row uses identical base/initial/selected membership.

| Task | Gates | Base | Initial | Selected | Δ base | Δ initial | Selected CE | Selected/stop/ceiling | Seen rows | Driver min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| counterfact | independent | 18.24 | 18.24 | 53.06 | +34.82 | +34.82 | 2.4301 | 90/144/280 | 18398 | 49.8 |
| counterfact | cutoff | 18.24 | 18.05 | 26.42 | +8.17 | +8.36 | 5.0058 | 234/234/280 | 29901 | 75.1 |
| hotpotqa | independent | 10.71 | 10.62 | 14.93 | +4.22 | +4.31 | 2.5709 | 84/147/324 | 18726 | 82.4 |
| hotpotqa | cutoff | 10.71 | 10.66 | 14.16 | +3.45 | +3.49 | 2.8715 | 42/105/324 | 13350 | 84.8 |
| fever | independent | 52.29 | 53.36 | 79.99 | +27.70 | +26.63 | 0.4589 | 162/198/288 | 25232 | 35.0 |
| fever | cutoff | 52.29 | 52.29 | 69.04 | +16.75 | +16.75 | 0.6293 | 54/126/288 | 16072 | 27.5 |
| bios_gender | independent | 76.26 | 77.67 | 99.68 | +23.42 | +22.01 | 0.0101 | 55/220/868 | 28133 | 87.8 |
| bios_gender | cutoff | 76.26 | 76.03 | 98.57 | +22.31 | +22.55 | 0.0497 | 385/385/868 | 49253 | 124.3 |
| bios_profession | independent | 79.32 | 78.48 | 91.28 | +11.96 | +12.80 | 0.2830 | 189/216/424 | 27416 | 113.1 |
| bios_profession | cutoff | 79.32 | 79.39 | 82.73 | +3.42 | +3.35 | 2.3480 | 27/108/424 | 13708 | 90.0 |
| epistemic | independent | 52.67 | 56.00 | 99.33 | +46.67 | +43.33 | 0.0045 | 33/42/44 | 5352 | 10.2 |
| epistemic | cutoff | 52.67 | 55.00 | 60.33 | +7.67 | +5.33 | 0.3609 | 9/18/44 | 2296 | 6.3 |
| wikidataqa | independent | 31.70 | 32.70 | 82.18 | +50.48 | +49.49 | 0.7991 | 130/208/412 | 26592 | 73.8 |
| wikidataqa | cutoff | 31.70 | 31.63 | 55.61 | +23.91 | +23.98 | 2.7479 | 52/130/412 | 16624 | 77.8 |
| truthfulqa | independent | 45.62 | 45.37 | 45.37 | -0.26 | +0.00 | 1.4690 | 0/27/132 | 3456 | 10.6 |
| truthfulqa | cutoff | 45.62 | 45.64 | 45.64 | +0.02 | +0.00 | 1.5001 | 0/27/132 | 3456 | 11.7 |

TruthfulQA contributes MC2 once to the macro; its CE is pointwise true/false CE.
Paired group intervals describe adaptation-disjoint assessment sampling, not seed/pretraining uncertainty.
CounterFact and TruthfulQA assessment groups were historically monitored. One seed per task/formulation.
Driver time includes setup, diagnostics, controls, assessment and recovery; it excludes process import/launch.
Cumulative measured GPU driver time from finished reports: 16.05 hours (16.01 completed-fit hours, 2.77 qualification minutes, 0.00 failed-fit minutes). Ongoing fits, CPU preparation/tests and pre-fit PATH failures are excluded.
truthfulqa-independent retained step 0, the untrained near-open initialization; no later checkpoint improved the declared selection rule.
truthfulqa-cutoff retained step 0, the untrained near-open initialization; no later checkpoint improved the declared selection rule.
