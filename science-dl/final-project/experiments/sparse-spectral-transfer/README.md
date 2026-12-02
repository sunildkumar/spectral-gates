# Tickets 037–038: Union masks and sparse consensus

All 136 assessments passed the plan, membership, arithmetic, and restoration
checks on Floodcity GPU 0. The backbone was Qwen3-0.6B Base with 86,016 gated
spectral components. Scorer, runtime and hardware receipts match Ticket 034.
Rows include each task's native score, with question-macro normalized T/F
probability for TruthfulQA. Assessment data had prior monitoring exposure.

| Task | Dense base (%) | Ticket 034 median (%) | All-task union (%) | Held-out union (%) | Sparse consensus (%) |
|---|---:|---:|---:|---:|---:|
| CounterFact | 18.12 | 21.09 | 37.80 | 25.71 | 21.13 |
| HotpotQA | 10.71 | 13.29 | 9.85 | 9.85 | 13.97 |
| FEVER | 52.29 | 49.64 | 48.42 | 48.42 | 51.27 |
| Bios Gender | 76.26 | 87.68 | 89.37 | 83.83 | 88.97 |
| Bios Profession | 79.32 | 78.93 | 67.70 | 38.86 | 79.11 |
| Epistemic | 52.67 | 47.67 | 48.67 | 48.67 | 46.67 |
| WikidataQA | 31.70 | 39.89 | 65.57 | 59.11 | 43.58 |
| TruthfulQA T/F | 46.31 | 45.08 | 50.36 | 50.24 | 44.90 |

| Intervention | Equal-task delta vs base (pp) | Delta vs mean shuffle (pp) | Delta vs held-out median (pp) |
|---|---:|---:|---:|
| All-task union | +6.30 | +22.32 | — |
| Held-out union | −0.34 | +14.94 | −2.33 |
| Sparse consensus | +2.78 | +2.42 | +0.79 |

The all-task union includes the destination donor. Both held-out schemes
beat the dense base on four tasks. Sparse consensus beat the original
median on six tasks, with a smaller mean regression on Bios Profession
than the held-out union. The held-out union had larger gains on WikidataQA
and TruthfulQA. Task averages are descriptive because the folds share donors.

The [paired summary](paired-summary.json) preserves task-level contrasts
and 95% intervals from 2,000 assessment-group bootstrap draws per comparison.
They are conditional on the checkpoint cohort and have no multiplicity
adjustment. Every randomized control was within 5% relative difference in
singular-value-weighted perturbation norm. Raw score and plan artifacts are
under `/millcreek/home/sunil/nyu-artifacts/science-dl/ticket037-038/fc0-r1`.
Frozen plan identity is
`775631236e0f63c760ddfeafd12f2585aa1f3d7d87d27b89cec2dbf1ee513e0c`.
