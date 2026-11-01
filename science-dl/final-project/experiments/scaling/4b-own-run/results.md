# Qualified own-run reference-assessment comparisons

Qualified own-run comparisons: 24 verified cases of 24 declared; full24 coverage True. Native-fit coverage complete. Strict shared-baseline diagnostic: FAIL. Publication authorization: not granted.

Scores are percentages; parentheses show selected-minus-base percentage points. Pending means no completed, verified result yet.

| Task | Formulation | Own dense | Own initial | Selected | Delta own dense | Delta initial | Own-delta 95% paired CI | Initial-delta 95% paired CI | Selected/final state |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| counterfact | independent | 28.58 | 28.35 | 63.47 | +34.891676 | +35.119726 | [+32.192132, +37.477195] | [+32.383124, +37.818320] | selected step 36; final 90/280 |
| counterfact | cutoff | 28.58 | 28.51 | 41.96 | +13.378943 | +13.454960 | [+11.364500, +15.317370] | [+11.477575, +15.469403] | selected step 144; final 162/280 |
| counterfact | lora | 28.58 | 28.58 | 66.86 | +38.274420 | +38.274420 | [+35.575827, +40.973964] | [+35.575827, +40.973964] | selected step 54; final 108/280 |
| hotpotqa | independent | 21.82 | 21.78 | 24.59 | +2.767695 | +2.813067 | [+1.406534, +4.039247] | [+1.451906, +4.083485] | selected step 42; final 105/324 |
| hotpotqa | cutoff | 21.82 | 21.78 | 21.78 | -0.045372 | +0.000000 | [-0.226860, +0.136116] | [+0.000000, +0.000000] | step 0: untrained near-open initialization; final 63/324 |
| hotpotqa | lora | 21.82 | 21.82 | 25.91 | +4.083485 | +4.083485 | [+2.722323, +5.400408] | [+2.722323, +5.400408] | selected step 63; final 105/324 |
| fever | independent | 75.71 | 76.02 | 84.62 | +8.910387 | +8.604888 | [+6.873727, +10.997963] | [+6.568228, +10.641548] | selected step 54; final 126/288 |
| fever | cutoff | 75.71 | 75.56 | 79.12 | +3.411405 | +3.564155 | [+1.731161, +5.142566] | [+1.832994, +5.346232] | selected step 54; final 126/288 |
| fever | lora | 75.71 | 75.71 | 86.05 | +10.336049 | +10.336049 | [+8.452138, +12.270876] | [+8.452138, +12.270876] | selected step 144; final 198/288 |
| bios_gender | independent | 99.41 | 99.41 | 99.76 | +0.353060 | +0.353060 | [+0.185029, +0.504626] | [+0.185029, +0.504626] | selected step 275; final 275/868 |
| bios_gender | cutoff | 99.41 | 99.41 | 99.41 | +0.000000 | +0.000000 | [+0.000000, +0.000000] | [+0.000000, +0.000000] | step 0: untrained near-open initialization; final 165/868 |
| bios_gender | lora | 99.41 | 99.41 | 99.71 | +0.302623 | +0.302623 | [+0.151388, +0.453705] | [+0.151388, +0.453705] | selected step 165; final 330/868 |
| bios_profession | independent | 79.53 | 80.01 | 92.71 | +13.184513 | +12.696198 | [+11.811847, +14.668990] | [+11.347765, +14.091385] | selected step 162; final 243/424 |
| bios_profession | cutoff | 79.53 | 79.53 | 85.35 | +5.824904 | +5.824904 | [+4.324965, +7.394683] | [+4.324965, +7.394683] | selected step 27; final 108/424 |
| bios_profession | lora | 79.53 | 79.53 | 93.20 | +13.672829 | +13.672829 | [+12.277321, +15.084276] | [+12.277321, +15.084276] | selected step 162; final 243/424 |
| epistemic | independent | 59.00 | 60.00 | 100.00 | +41.000000 | +40.000000 | [+35.658333, +46.666667] | [+34.666667, +45.666667] | selected step 39; final 39/44 |
| epistemic | cutoff | 59.00 | 59.33 | 68.33 | +9.333333 | +9.000000 | [+2.333333, +16.666667] | [+2.000000, +16.000000] | selected step 6; final 15/44 |
| epistemic | lora | 59.00 | 59.00 | 100.00 | +41.000000 | +41.000000 | [+35.658333, +46.666667] | [+35.658333, +46.666667] | selected step 44; final 44/44 |
| wikidataqa | independent | 52.32 | 52.67 | 88.31 | +35.990081 | +35.635848 | [+34.041800, +37.938363] | [+33.686681, +37.477860] | selected step 286; final 364/412 |
| wikidataqa | cutoff | 52.32 | 52.21 | 57.28 | +4.959263 | +5.065533 | [+3.046405, +6.802161] | [+3.152674, +6.942968] | selected step 104; final 104/412 |
| wikidataqa | lora | 52.32 | 52.32 | 90.15 | +37.832094 | +37.832094 | [+35.882926, +39.638682] | [+35.882926, +39.638682] | selected step 260; final 338/412 |
| truthfulqa | independent | 52.03 | 51.69 | 56.70 | +4.672212 | +5.009081 | [+1.532790, +8.020409] | [+1.919724, +8.274767] | selected step 27; final 54/132 |
| truthfulqa | cutoff | 52.03 | 52.05 | 52.05 | +0.025694 | +0.000000 | [-0.012511, +0.063605] | [+0.000000, +0.000000] | step 0: untrained near-open initialization; final 27/132 |
| truthfulqa | lora | 52.03 | 52.03 | 59.17 | +7.143514 | +7.143514 | [+3.715812, +10.724252] | [+3.715812, +10.724252] | selected step 99; final 108/132 |

Equal-task means across all eight primary metrics (one seed per task/formulation):

| Intervention | Base | Initial | Selected | Δ base | Δ initial |
| --- | ---: | ---: | ---: | ---: | ---: |
| independent | 58.55 | 58.74 | 76.27 | +17.72 | +17.53 |
| cutoff | 58.55 | 58.55 | 63.16 | +4.61 | +4.61 |
| lora | 58.55 | 58.55 | 77.63 | +19.08 | +19.08 |

Scores are percentages; deltas are percentage points. Each row uses identical base/initial/selected membership.

| Task | Intervention | Base | Initial | Selected | Δ base | Δ initial | Selected CE | Selected/stop/ceiling | Seen rows | Driver min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fever | independent | 75.71 | 76.02 | 84.62 | +8.91 | +8.60 | 0.3410 | 54/126/288 | 16072 | 141.1 |
| counterfact | independent | 28.58 | 28.35 | 63.47 | +34.89 | +35.12 | 1.8512 | 36/90/280 | 11503 | 214.1 |
| hotpotqa | independent | 21.82 | 21.78 | 24.59 | +2.77 | +2.81 | 1.8378 | 42/105/324 | 13350 | 291.6 |
| bios_gender | independent | 99.41 | 99.41 | 99.76 | +0.35 | +0.35 | 0.0047 | 275/275/868 | 35173 | 351.5 |
| bios_profession | independent | 79.53 | 80.01 | 92.71 | +13.18 | +12.70 | 0.2396 | 162/243/424 | 30872 | 624.8 |
| epistemic | independent | 59.00 | 60.00 | 100.00 | +41.00 | +40.00 | 0.0004 | 39/39/44 | 4968 | 65.0 |
| wikidataqa | independent | 52.32 | 52.67 | 88.31 | +35.99 | +35.64 | 0.5313 | 286/364/412 | 46544 | 636.7 |
| truthfulqa | independent | 52.03 | 51.69 | 56.70 | +4.67 | +5.01 | 0.2806 | 27/54/132 | 6838 | 95.3 |
| fever | cutoff | 75.71 | 75.56 | 79.12 | +3.41 | +3.56 | 0.5180 | 54/126/288 | 16072 | 152.2 |
| counterfact | cutoff | 28.58 | 28.51 | 41.96 | +13.38 | +13.45 | 4.2131 | 144/162/280 | 20702 | 350.1 |
| hotpotqa | cutoff | 21.82 | 21.78 | 21.78 | -0.05 | +0.00 | 2.3271 | 0/63/324 | 8064 | 189.5 |
| bios_gender | cutoff | 99.41 | 99.41 | 99.41 | +0.00 | +0.00 | 1.4350 | 0/165/868 | 21120 | 260.3 |
| bios_profession | cutoff | 79.53 | 79.53 | 85.35 | +5.82 | +5.82 | 1.6720 | 27/108/424 | 13708 | 255.6 |
| epistemic | cutoff | 59.00 | 59.33 | 68.33 | +9.33 | +9.00 | 0.1869 | 6/15/44 | 1912 | 44.4 |
| wikidataqa | cutoff | 52.32 | 52.21 | 57.28 | +4.96 | +5.07 | 2.3264 | 104/104/412 | 13296 | 319.7 |
| truthfulqa | cutoff | 52.03 | 52.05 | 52.05 | +0.03 | +0.00 | 1.1908 | 0/27/132 | 3456 | 58.5 |
| fever | lora | 75.71 | 75.71 | 86.05 | +10.34 | +10.34 | 0.3242 | 144/198/288 | 25232 | 176.2 |
| counterfact | lora | 28.58 | 28.58 | 66.86 | +38.27 | +38.27 | 1.6305 | 54/108/280 | 13807 | 228.6 |
| hotpotqa | lora | 21.82 | 21.82 | 25.91 | +4.08 | +4.08 | 1.7597 | 63/105/324 | 13350 | 278.9 |
| bios_gender | lora | 99.41 | 99.41 | 99.71 | +0.30 | +0.30 | 0.0072 | 165/330/868 | 42213 | 294.4 |
| bios_profession | lora | 79.53 | 79.53 | 93.20 | +13.67 | +13.67 | 0.2221 | 162/243/424 | 30872 | 578.3 |
| epistemic | lora | 59.00 | 59.00 | 100.00 | +41.00 | +41.00 | 0.0015 | 44/44/44 | 5600 | 51.9 |
| wikidataqa | lora | 52.32 | 52.32 | 90.15 | +37.83 | +37.83 | 0.4677 | 260/338/412 | 43216 | 616.4 |
| truthfulqa | lora | 52.03 | 52.03 | 59.17 | +7.14 | +7.14 | 0.3025 | 99/108/132 | 13602 | 104.4 |

TruthfulQA contributes MC2 once to the macro; its CE is pointwise true/false CE.
Paired group intervals describe adaptation-disjoint assessment sampling, not seed/pretraining uncertainty.
CounterFact and TruthfulQA assessment groups were historically monitored. One seed per task/formulation.
Driver time includes setup, diagnostics, controls, assessment and recovery; it excludes process import/launch.
Included finished full-fit/local-smoke/linked-corrective driver time: 106.78 hours (106.33 completed-fit hours, 0.00 local-smoke minutes, 0.00 failed-fit minutes, 27.08 corrective-driver minutes). These are bounded included-attempt totals, not complete campaign cost or allocated-device wall hours.
Local smoke time covers only execution-plan artifact_root/smoke/*/report.json. External LR-selection pilots and fit-qualification/hardware-qualification attempts are not collected, even when measured elsewhere; their omitted costs are not zero. Ongoing fits and unknown proof timing are also excluded.
hotpotqa-cutoff-fit-lr1 retained step 0, the untrained near-open initialization; no later checkpoint improved the declared selection rule.
bios_gender-cutoff-fit-lr1 retained step 0, the untrained near-open initialization; no later checkpoint improved the declared selection rule.
truthfulqa-cutoff-fit-lr1 retained step 0, the untrained near-open initialization; no later checkpoint improved the declared selection rule.
fever-independent-fit-lr0.3: scientific outcome accepted through explicit linked evidence; original report remains incomplete with failed checks ['resume_extended_state']. Its original driver time is counted once in accepted-fit time.
fever-cutoff-fit-lr1: scientific outcome accepted through explicit linked evidence; original report remains incomplete with failed checks ['resume_extended_state']. Its original driver time is counted once in accepted-fit time.
fever-lora-fit-lr0.001: scientific outcome accepted through explicit linked evidence; original report remains incomplete with failed checks ['resume_extended_state']. Its original driver time is counted once in accepted-fit time.
Separate corrective measured driver time: 27.08 minutes. Separate corrective measured execution time: 19.21 minutes. Proof updates/exposure remain separate; unmeasured proof time is excluded.
Every dense/initial/selected value and delta belongs to that task/formulation's own archived run; there is no representative baseline substitution.
Strict shared-baseline disagreement remains a separate diagnostic FAIL when observed. Display rounding cannot change it; full-precision values and archive hashes remain in JSON.
Paired intervals are conditional on fixed selected checkpoints and destination-group sampling, not seed/pretraining or hardware equivalence. Incomplete equal-task macros remain unset; tasks are not replicate seeds.
TruthfulQA MC2 contributes once to each primary macro; MC1 and pointwise true/false CE remain secondary. QA gold-answer scorer loss is distinct from pointwise supervised CE.
Step 0 gate/cutoff selections are the untrained near-open initialization; a step 0 LoRA selection retains its untrained zero-update adapter. Replay omissions remain omitted. Own-run verification is not a global scientific/publication PASS.
