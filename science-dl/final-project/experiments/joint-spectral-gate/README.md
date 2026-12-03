# Ticket 036: One spectral gate trained jointly on eight tasks

## Qwen3-0.6B Base

The joint fit trained 86,016 gate values and used 2,760 updates, with 44,160
example presentations per task. Every frozen fitting example was visited.
The validation-selected checkpoint was update 2,464. Its saved gate state
reloaded exactly, and the unchanged dense source was restored after scoring.

| Common assessment | Dense base (%) | Initial gate (%) | Held-out median (%) | Joint gate (%) | Same-task gate (%) |
|---|---:|---:|---:|---:|---:|
| CounterFact | 18.12 | 18.12 | 21.09 | 52.86 | 52.90 |
| HotpotQA | 10.71 | 10.62 | 13.29 | 13.88 | 14.93 |
| FEVER | 52.29 | 53.36 | 49.64 | 78.46 | 79.99 |
| Bios Gender | 76.26 | 77.67 | 87.68 | 99.65 | 99.68 |
| Bios Profession | 79.32 | 78.48 | 78.93 | 89.68 | 91.28 |
| Epistemic | 52.67 | 56.00 | 47.67 | 99.00 | 99.33 |
| WikidataQA | 31.70 | 32.70 | 39.89 | 79.79 | 82.16 |
| TruthfulQA T/F | 46.31 | 46.08 | 45.08 | 74.76 | 74.83 |
| Equal-task mean | 45.92 | 46.63 | 47.91 | 73.51 | 74.39 |

The joint gate was 0.88 percentage points below the specialist mean while
using one gate vector for all tasks. It gained 27.59 points over dense base
and 25.60 over the held-out median. The mean treats each native task metric
equally. TruthfulQA uses question-macro normalized T/F probability. The
joint and specialist gates saw target-task training data. The held-out
median excluded the target donor. Exposure and compute differ between the
joint and specialist training runs.

The [0.6B paired summary](0.6b-paired-summary.json) includes exact evidence
hashes and task-level 95% paired assessment-group bootstrap intervals
without multiplicity adjustment. The specialist scores use historical
execution hardware and matching ordered assessment memberships, not a
new hardware-matched training run. Assessments have prior monitoring exposure.

## Qwen3-1.7B Base

The joint fit trained 172,032 gate values and stopped at update 2,464 under
the frozen selection policy. Each task received 39,424 example presentations,
covering every frozen fitting example. Validation selected update 2,464.
The selected gate reloaded exactly, and the dense source was restored after
all eight assessments.

| Common assessment | Dense base (%) | Initial gate (%) | Joint gate (%) | Same-task gate (%) |
|---|---:|---:|---:|---:|
| CounterFact | 23.04 | 23.23 | 56.48 | 56.06 |
| HotpotQA | 16.42 | 16.65 | 16.11 | 20.05 |
| FEVER | 55.40 | 55.60 | 81.67 | 82.13 |
| Bios Gender | 98.44 | 98.66 | 99.76 | 99.75 |
| Bios Profession | 79.98 | 80.01 | 90.37 | 92.43 |
| Epistemic | 56.67 | 56.33 | 99.67 | 99.67 |
| WikidataQA | 53.69 | 54.86 | 81.52 | 85.25 |
| TruthfulQA T/F | 50.62 | 50.29 | 79.07 | 79.87 |
| Equal-task mean | 54.28 | 54.45 | 75.58 | 76.90 |

The joint gate gained 21.30 percentage points over the dense base and finished
1.32 points below the specialist mean. On HotpotQA it scored 16.11%, versus
16.42% for the dense base and 20.05% for the specialist. On Bios Profession
and WikidataQA, the paired intervals for the joint gate versus the specialist
were also entirely below zero. The [1.7B paired summary](1.7b-paired-summary.json)
keeps the exact comparisons and assessment evidence. The 1.7B TruthfulQA
specialist archive uses the native assessment role, whose ordered example and
group IDs match this common assessment. The normalized T/F metric and its
underlying scoring protocol match.

## Cross-size comparison

| Model | Dense base (%) | Joint gate (%) | Same-task gates (%) | Joint minus base (pp) | Joint minus same-task (pp) |
|---|---:|---:|---:|---:|---:|
| 0.6B | 45.92 | 73.51 | 74.39 | +27.59 | -0.88 |
| 1.7B | 54.28 | 75.58 | 76.90 | +21.30 | -1.32 |

One joint gate approached the mean of the eight task-specific gates at both
sizes. The 1.7B joint score was 2.07 percentage points higher, alongside a
larger dense-base score and a smaller gain over that base. These are descriptive
comparisons across two single-seed fits with different training exposure.
Ticket 034 supplies a 0.6B held-out median comparator.
