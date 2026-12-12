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

## Qwen3-4B Base

The joint fit trained 276,480 gate values across 108 MLP
projections. The validation score plateau stopped training at update
2,288, which also supplied the selected checkpoint. All eight tasks
received 36,608 example presentations each and
every frozen fitting example was visited. The selected gate reloaded exactly,
and all four ranks verified restoration of the original dense backbone.

| Common assessment | Dense base (%) | Initial gate (%) | Joint gate (%) | Same-task gate (%) |
|---|---:|---:|---:|---:|
| CounterFact | 28.45 | 28.22 | 58.35 | 63.35 |
| HotpotQA | 21.82 | 21.78 | 18.51 | 24.59 |
| FEVER | 75.71 | 76.02 | 82.89 | 84.62 |
| Bios Gender | 99.41 | 99.41 | 99.65 | 99.76 |
| Bios Profession | 79.53 | 80.01 | 91.91 | 92.71 |
| Epistemic | 59.00 | 60.00 | 99.33 | 100.00 |
| WikidataQA | 52.27 | 52.62 | 84.26 | 88.30 |
| TruthfulQA T/F | 55.48 | 55.41 | 85.28 | 86.42 |
| Equal-task mean | 58.96 | 59.18 | 77.52 | 79.97 |

The joint gate gained 18.56 percentage points over the dense
base and finished 2.45 points below the specialist
mean. HotpotQA was the only task where the joint gate scored below the dense
base. The largest gaps to the same-task gates were on HotpotQA, CounterFact,
and WikidataQA. The [4B paired summary](4b-paired-summary.json) records evidence
hashes and paired assessment-group bootstrap intervals. The specialists are
historical fits with identical ordered assessment membership. TruthfulQA uses
question-macro normalized true/false probability.

Four A100 80 GB replicas trained one shared gate using the original global
batch of 128. The successful attempt took 15.03 hours wall time and 60.12
allocated GPU-hours. This includes 5.75 wall hours on optimizer updates,
7.49 on validation, and 1.60 on final assessments. The earlier attempt used
1.64 additional GPU-hours and stopped at a collective timeout during initial
validation before any optimizer update. Both attempts and the recovery are
preserved in the execution record. The four leases were released after final
assessment. Execution artifacts honor the shared storage prefix
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket036` under
`4.0b-four-a100-r1` and `4.0b-four-a100-r2`. The accepted run binds source
`14cdc076a28cd7e16a9f58a243ad7796f93e4638` and plan identity
`f4046477fca7eb7125a5d643ea12f846552ddca39e015fe68fd81a013dbe468c`.

## Cross-size comparison

| Model | Dense base (%) | Joint gate (%) | Same-task gates (%) | Joint minus base (pp) | Joint minus same-task (pp) |
|---|---:|---:|---:|---:|---:|
| 0.6B | 45.92 | 73.51 | 74.39 | +27.59 | -0.88 |
| 1.7B | 54.28 | 75.58 | 76.90 | +21.30 | -1.32 |
| 4B | 58.96 | 77.52 | 79.97 | +18.56 | -2.45 |

One joint gate approached the mean of the eight task-specific gates across
all three sizes. The joint score rose from 73.51% at 0.6B to 77.52% at 4B
as the dense-base score also rose. The gain over the dense base narrowed,
and the gap to same-task gates increased with size in these runs. These
are descriptive comparisons across single-seed fits with different training
exposure. Ticket 034 supplies a 0.6B held-out median comparator.
