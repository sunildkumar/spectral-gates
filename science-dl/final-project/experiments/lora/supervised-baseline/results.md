# Rank-one LoRA and supervised gates

All eight fresh LoRA fits pass their 15 required checks and independent assessment, checkpoint-selection, stopping and exposure audits. All 16 gate results are re-audited against the same frozen reference-assessment plan. Scores are percentages; parentheses show selected-minus-base percentage points.

| Dataset | Base model | Independent gates | Cutoff gates | LoRA |
| --- | ---: | ---: | ---: | ---: |
| CounterFact | 18.24 | 53.06 (+34.82) | 26.42 (+8.17) | 56.33 (+38.08) |
| HotpotQA | 10.71 | 14.93 (+4.22) | 14.16 (+3.45) | 15.93 (+5.22) |
| FEVER | 52.29 | 79.99 (+27.70) | 69.04 (+16.75) | 81.11 (+28.82) |
| Bios Gender | 76.26 | 99.68 (+23.42) | 98.57 (+22.31) | 99.73 (+23.47) |
| Bios Profession | 79.32 | 91.28 (+11.96) | 82.73 (+3.42) | 91.70 (+12.38) |
| Epistemic | 52.67 | 99.33 (+46.67) | 60.33 (+7.67) | 92.00 (+39.33) |
| WikidataQA | 31.70 | 82.18 (+50.48) | 55.61 (+23.91) | 86.86 (+55.15) |
| TruthfulQA | 45.62 | 45.37 (-0.26) | 45.64 (+0.02) | 45.62 (+0.00) |

Equal-weight means across the same eight primary metrics:

| Intervention | Base | Initial | Selected | Δ base |
| --- | ---: | ---: | ---: | ---: |
| independent | 45.85 | 46.55 | 70.73 | +24.88 |
| cutoff | 45.85 | 46.09 | 56.56 | +10.71 |
| lora | 45.85 | 45.85 | 71.16 | +25.31 |

![Matched assessment scores](assessment.png)

TruthfulQA uses MC2 probability mass; all three interventions select update zero. The gate scores reflect their untrained near-open controls. LoRA's approximately 0.00000071 absolute assessment-score difference from the cached base is numerical, not a learning gain. MC1 and pointwise CE remain separate secondary measurements in the compact evidence. CounterFact and TruthfulQA assessment groups were historically monitored. There is one training seed per task/intervention; group bootstrap intervals do not estimate seed or pretraining uncertainty.

LoRA has 344,064 trainable parameters, versus 86,016 independent gate logits and 84 cutoff logits. Data roles, answer-only objective, all-MLP placement, effective batch 128, seed roles 11/13/17, checkpoint ordering and exposure/stopping policy match. Unequal parameter and tuning budgets preclude a parameter- or compute-matched claim.

## Selection and generalization

![Logged selection curves; dashed lines mark selected checkpoints](selection.png)

No assessment entered selection or tuning. The exact pilot rule chooses LR 0.001 for every task, at the upper tested boundary; this does not establish a global LR optimum. All three TruthfulQA pilots selected update zero, so their tiny initial-score ranking does not establish an LR benefit. Full fits restart from the same zero-update initial adapter parameters and retain the original four-epoch ceiling and score patience.

### Bios gender

![Minibatch training and full-selection CE, on a log scale](bios-gender-loss.png)

The selected checkpoint is update 275: full fitting CE 0.005596, selection CE 0.006247, and assessment CE 0.005554 at 99.731% assessment accuracy. The selection-minus-fitting CE gap is 0.000651; assessment CE is slightly lower than fitting CE. These full-role losses are closely matched. Selection CE temporarily rose at update 165 before recovering to a lower value at 275; it did not show sustained deterioration. Optimizer-window losses and full-role CE are different measurements.

A simple unambiguous-pronoun rule covers 94.67% of selection biographies with 100% accuracy on covered examples. Fast convergence and near-ceiling scores are therefore plausible within this dataset; they do not establish out-of-domain robustness or the absence of overfitting. Pilot diagnostic details remain in [the implementation report](README.md#bios-gender-fast-convergence-and-generalization).

## Measured costs

| Stage | Jobs | Main updates | Recovery replay updates | Driver job hours | Main optimizer-window hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA qualification | 2 | 6 | 2 | 0.081 | 0.005 |
| LoRA LR pilots | 24 | 1023 | 24 | 8.997 | 0.989 |
| LoRA full fits | 8 | 1560 | 8 | 9.362 | 1.432 |
| Independent gate full fits | 8 | 1202 | 8 | 7.712 | 1.036 |
| Cutoff gate full fits | 8 | 1133 | 8 | 8.293 | 1.093 |
| Gate qualification | 1 | 3 | 0 | 0.046 | 0.004 |

The two preceding gate procedure-development jobs total 0.854 driver job hours, with 313 fitting updates, 32 profiling updates and their recovery checks. They used historical CounterFact roles. Gate campaign fits use fixed LR 0.3; LoRA instead has 24 bounded LR candidates. Thus tuning access is documented but not equal in amount.

Driver job hours sum overlapping jobs and include setup, diagnostics, selection, assessment, recovery, I/O and tracking. They exclude process import/launcher overhead, final tracking flush and idle reservations. Main optimizer windows exclude recovery replay; replay cost remains in driver time. Qualification also includes backward-only memory probes. RTX 3090/4090 assignments and timing boundaries differ; these totals are not a controlled speed comparison. Earlier exploratory research and baseline/factor preparation are outside these fitting totals.

[Full-precision costs and hardware breakdowns](costs.json), [all 24 intervention comparisons](all-interventions.jsonl), [eight LoRA comparisons](comparisons.jsonl), and [selected-checkpoint registry](checkpoint-registry.jsonl) preserve counts, initial controls, losses, raw references and paired group uncertainty. [Artifact identities](artifacts.json) bind executed source, runtime, final audit, plots and persistent paired outputs. For transfer, load these LoRA snapshots through `LoRACheckpoints` on the pinned base; common-transfer assessment membership must be checked separately before reusing any reference diagonal.
