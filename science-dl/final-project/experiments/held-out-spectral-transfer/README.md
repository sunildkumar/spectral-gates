# Held-out transfer with median spectral attenuation

[Ticket 034](../../tickets/034-held-out-shared-spectral-transfer.md) tests
whether a shared attenuation pattern helps a task that did not contribute
to the pattern. See the
[gate-weight distribution figure and its reproduction notes](https://github.com/sunildkumar/nyu/blob/461a9e0/science-dl/final-project/experiments/shared-spectral-components/results.md#distribution-of-final-gate-weights)
from Ticket 033. Its eight dataset panels and the pooled histogram use the
same bin widths and axes.

Each fold subtracts the median of the seven donor decreases from the
all-open gate, with increases and unchanged gates counted as zero
attenuation. Every fold uses the original common-transfer membership.
TruthfulQA uses the archived question-macro T/F scoring implementation
from PR #114. The frozen plan compares the median with dense base, all-open
factors, all seven full donor interventions, and four rank-quartile shuffles.
The Bios folds also have a median that excludes the other Bios task.

The shuffles preserve the exact distribution of gate values in each
matrix and rank quartile. Their singular-value-weighted perturbation norms
differ from the median by at most 4.9% in the frozen plan, below the
predeclared 5% flag. The exact norms are retained. Assessment groups are
adaptation-disjoint and have prior monitoring exposure.

The run uses immutable worker source `5ff230c` and lease-controlled
Floodcity physical GPU 0. It has 114 planned scores. No model is retrained.
The plan and raw scores are on shared storage at
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket034/median-fc0-r1/`.
Plan digest is
`344a62143cde5a1b202660fc489d11e570f2f9685beca4ee3b1a4678ecfe3164`.

[Worker](../../held_out_spectral_transfer.py) and
[summary script](../../summarize_held_out_spectral_transfer.py) use the
existing supervised scorer. Once `scores/COMPLETE.json` exists, summarize
the run on CPU from the project directory with
`uv run --locked --no-sync python summarize_held_out_spectral_transfer.py <run-directory> <new-summary.json>`.
Intervals use 2,000 paired destination-group bootstrap draws with seed 34025.
TruthfulQA groups receive equal weight. The other tasks retain their original
score weighting. The equal-task average is descriptive.

## Completed transfer results

All 114 scores passed identity, membership, and arithmetic checks. The worker
restored the dense model. The [paired summary](paired-summary.json) contains
the task scores, bootstrap intervals, and measured perturbation norms.

The median improved over the dense base on four of eight tasks. The
equal-task mean was +1.99 percentage points versus base and +1.43 versus the
mean shuffled control. The paired 95% bootstrap intervals for all four
improvements excluded zero. FEVER and TruthfulQA also had intervals entirely
below zero versus base. Bios Profession and Epistemic had intervals spanning
zero versus base. Per-task intervals describe assessment-group variability
for these fixed checkpoints. The folds share donors and the reported
intervals do not adjust for multiple comparisons.

All four shuffles in each fold were within the plan's 5% relative tolerance
for singular-value-weighted perturbation norm.
