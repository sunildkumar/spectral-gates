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

Full fit in progress.
