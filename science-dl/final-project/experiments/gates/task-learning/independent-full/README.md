# Independent spectral gates on all fitting data

The question is whether 1,024 independently learned gates in layer-26
`down_proj` can optimize answer-only task loss on all 10,518 CounterFact
fitting prompts from 3,506 facts. The owner authorized at most ten sequential
training experiments, with each next hypothesis based on the preceding result.
The backbone and original FP32 SVD factors stay frozen; the scale remains 1.
Gate values remain bounded in (0, 1) through sigmoid logits.

Four completed training runs demonstrate fitting-loss learning, with the best
measured CE **5.332180722** and validation accuracy **681/2631 (25.88%)**.
LR 0.1/0.3 improve on LR 0.01, and changing uniform initialization from 0.9 to
0.5 gives nearly identical final loss and gates. A component-assignment control
shows that shuffled, sorted or uniform gates lose most of the improvement.
The selected checkpoint gets 2855/10518 fitting prompts correct (27.14%):
substantial loss fitting, short of answer memorization. The study stops after
six GPU experiments: four training runs and two post-training diagnostics.

**Selected winner: Run 3 (`run03-lr03`), checkpoint at step 1,000.**
It uses Adam initial LR 0.3 and uniform initial gates 0.9. Selection uses the
lowest full-fitting CE, 5.332180722. Run 4 ties its validation accuracy
(681/2631, 25.88%), but has slightly higher fitting CE (5.332248738);
validation accuracy does not select the winner. The selected checkpoint is
`.build/task-learning/independent-full-run03-lr03/best-fitting-gates.pt`,
with SHA-256 `e69e2c9851106bb15afcde675353a22f1dc19f27ab023f30e793ae69da35c1ed`.

The owner accepted this as ticket 011's proof-of-learning outcome. On the same
validation prompts, the original LASER accuracy-search winner gets 571/2631
correct (21.70%), versus the learned gates' 681/2631 (25.88%).
See the [matched comparison and its limits](../README.md#comparison-with-the-laser-search-winner);
final test evaluation remains deferred.

![Training and validation comparison](comparison.png)
![All learned gate values in singular-component order](gate-maps.png)

## Protocol and interpretation

All runs use the same saved fitting split and model/tokenizer revision as the
completed cutoff run. Full-fitting CE evaluates all 10,662 answer tokens at
step zero and every 100 updates. Adam uses effective batch up to 128
(microbatch 8, accumulation 16), betas 0.9/0.999, epsilon 1e-8, no weight
decay/clipping/warmup, and seeds 11/13/17. A run has at most 1,000 updates and
a two-hour cap. Cosine scheduling spans that run's declared update budget.
Except for explicitly recorded ablations, only the learning rate changes.

The best fitting checkpoint is retained. Stop early after at least 300 updates
if the best full-fitting CE improves by less than 0.0001 over three successive
100-update intervals. Validation accuracy and CE are measured once after
training, on the fitting-selected checkpoint. Neither validation metric
determines stopping, checkpoint selection or the next hyperparameter choice.
Final test data remain unscored. Validation contains 2,631 prompts from 877
facts excluded from gate fitting, but included in the historical
matrix-selection calibration pool.

Demonstrated task learning requires fitting CE reduction of at least 0.001,
verified gate updates, finite training diagnostics and unchanged frozen state.
This threshold is above the documented FP32 reconstruction effect. Matching or
beating the learned cutoff's CE of 6.069934794 is a separate comparison.
Neither establishes global optimality, unconstrained memorization or improved
generation accuracy.

Each completed run retains its hypothesis, interpretation and proposed next
step here, plus plots, compact reports, full gate trajectories and scalar logs.
Large resumable checkpoints and raw predictions remain under ignored `.build/`.
Source identity, frozen hashes, full partition coverage and checkpoint agreement
are checked for every run.

## Run 1: uniform 0.9 initialization, Adam LR 0.01

**Hypothesis before execution:** the original independent-gate LR of 0.001 was
conservative. A tenfold increase may produce substantial loss reduction on all
fitting data while allowing components to specialize independently.

Configuration: cosine schedule over 1,000 updates; all gates start at 0.9.
Output: `.build/task-learning/independent-full-run01-lr001/`.
The first full-fitting measurement is CE 6.310850920. This differs from the
initial cutoff's CE because the initial gate shapes differ.

**Result:** Completed 1,000 updates, 126,728 example presentations (12.049
passes), in 1,228.58 seconds including validation. Best full-fitting CE is
5.449674716 at step 1,000, a reduction of 0.861176204 from initialization and
0.620260078 below the learned cutoff. All 1,000 gradient/update norms are finite
and nonzero; exact frozen-state/source checks pass. 1,004 gates move by more
than 0.01, with gate-change L2 norm 14.5701.

The fitting-selected checkpoint gets 649/2631 validation prompts correct
(24.67%), with validation CE 5.684264746. The base gets 480/2631 (18.24%).
This validation improvement is descriptive; the next configuration is chosen
from fitting progress, not validation accuracy.

**Interpretation and next hypothesis:** independent gates clearly learn useful
component-specific attenuation and beat the cutoff's fitting loss. The late
fitting improvement is small under the decayed LR, but this does not establish
an optimization limit. Increase initial LR tenfold, holding the rest fixed,
to test whether it reaches lower loss or reaches the same region faster.

[Measurements and checks](run01-lr001/assessment.json) ·
[Learning curves](run01-lr001/learning.png) ·
[Gate profiles](run01-lr001/gate-profiles.png)

## Run 2: learning-rate ablation, Adam LR 0.1

**Hypothesis before execution:** LR 0.01 still limits the speed or extent of
optimization from uniform 0.9 gates. LR 0.1 may reach lower fitting CE with
the same update budget. Change only the LR; use the same uniform initialization,
data ordering, seeds, batches and 1,000-update cosine schedule.

Output: `.build/task-learning/independent-full-run02-lr01/`.

**Result:** Completed 1,000 updates in 1,209.46 seconds. Fitting CE reaches
5.364309 at step 100, already beating Run 1's final loss, and finishes at
5.334163735. This is a 0.976687185 reduction from initialization and 0.115510982
below Run 1. All 1,000 gradients and updates are finite and nonzero, with
unchanged frozen/source state and matching checkpoints. 1,020 gates move by
more than 0.01. Gate correlation with Run 1 is 0.9243, with 90.92% agreement on
which gates exceed 0.5.

The fitting-selected checkpoint gets 676/2631 validation prompts correct
(25.69%), with validation CE 5.573440663.

**Interpretation and next hypothesis:** LR 0.01 was limiting both progress
within the budget and speed. LR 0.1 reaches a stable lower-loss region;
its last 100 updates improve CE by only 0.00000964. Test LR 0.3 to determine
whether a stronger schedule improves on that remaining loss level.

[Measurements and checks](run02-lr01/assessment.json) ·
[Learning curves](run02-lr01/learning.png) ·
[Gate profiles](run02-lr01/gate-profiles.png)

## Run 3: learning-rate ablation, Adam LR 0.3

**Hypothesis before execution:** a threefold larger initial LR may close the
remaining optimization gap or reach the same fitting loss faster. Keep all
other settings identical, including uniform 0.9 gates and the 1,000-update
cosine schedule. Compare fitting trajectories and selected loss, not validation
accuracy, when deciding what to run next.

Output: `.build/task-learning/independent-full-run03-lr03/`.

**Result:** Completed 1,000 updates in 1,203.07 seconds. Fitting CE reaches
5.336905 at step 100 and finishes at 5.332180722, 0.001983012 below Run 2.
The last 100 updates improve CE by only 0.00000687. All 1,000 gradients and
updates are finite and nonzero; source/frozen/checkpoint checks pass. All
1,024 gates move by more than 0.01. The gate vector correlates 0.99738 with
Run 2, with 99.80% agreement on which gates exceed 0.5.

The fitting-selected checkpoint gets 681/2631 validation prompts correct
(25.88%), with validation CE 5.571027424. The five-answer difference from
Run 2 is descriptive, not evidence of statistically superior accuracy.

**Interpretation and next hypothesis:** LR 0.3 reaches essentially the same
component-selection pattern as LR 0.1, faster and with a small final-loss
improvement. Further blind LR escalation has limited motivation. Change only
uniform initialization from 0.9 to 0.5 to test whether retention-biased
initialization determines the learned pattern or limits the attainable loss.

[Measurements and checks](run03-lr03/assessment.json) ·
[Learning curves](run03-lr03/learning.png) ·
[Gate profiles](run03-lr03/gate-profiles.png)

## Run 4: initialization ablation, uniform 0.5 gates

**Hypothesis before execution:** if the fitting objective selects the gate
pattern consistently, starting at sigmoid logit zero (gate 0.5) should reach
a similar loss and component assignment. Alternatively, a different initial
state may reveal a lower-loss basin. Retain Run 3's LR 0.3, seeds, data order,
batching and 1,000-update cosine schedule.

Output: `.build/task-learning/independent-full-run04-init05-lr03/`.

**Result:** Completed 1,000 updates in 1,258.99 seconds. Initial fitting CE is
6.231445247, falling to 5.332248738. This is only 0.000068016 above Run 3.
All 1,000 gradients and updates are finite and nonzero; frozen/source/checkpoint
checks pass. All 1,024 gates move by more than 0.01. Correlation with Run 3's
gate vector is 0.99961, with 99.90% agreement above 0.5.

The fitting-selected checkpoint gets the same 681/2631 validation prompts
correct (25.88%), with validation CE 5.571050261.

**Interpretation and next hypothesis:** the final loss and gate pattern are
robust to these two uniform initializations. There is little motivation for
more similar optimizer probes to demonstrate learning. Run 3 remains selected
by fitting CE. Test whether its component assignment is important by preserving
its gate distribution while shuffling/sorting the values across components,
and by replacing them with a uniform vector of the same mean.

[Measurements and checks](run04-init05-lr03/assessment.json) ·
[Learning curves](run04-init05-lr03/learning.png) ·
[Gate profiles](run04-init05-lr03/gate-profiles.png)

## Experiment 5: component-assignment controls

**Hypothesis before execution:** if optimization has learned which components
to attenuate, its fitting CE should be lower than seeded gate permutations,
even though those controls have identical gate distributions and mean strength.
A descending-sorted control tests a rank-prefix arrangement with the same gate
distribution; a uniform-mean control tests generic scaling. These controls do
not preserve the singular-value-weighted matrix norm.

Use Run 3's fitting-selected checkpoint. Evaluate the learned assignment, three
permutations (seeds 11/17/23), descending-sorted gates and uniform-mean gates on
all 10,518 fitting prompts. Perform no training or held-out scoring.
Output: `.build/task-learning/independent-assignment-controls-v1/`.

**Result:** Completed all six measurements in 205.95 seconds, with no updates.
The loaded checkpoint reproduces its fitting CE exactly.
All source, frozen-state, gate-restoration, distribution/mean-preservation and
full-token-coverage checks pass.

| Component assignment | Full-fitting CE |
| --- | ---: |
| Learned | 5.332180722 |
| Permutation seed 11 | 6.345193672 |
| Permutation seed 17 | 6.394477507 |
| Permutation seed 23 | 6.128314842 |
| Descending sorted | 6.068780520 |
| Uniform, same mean | 6.232549438 |

![Component-assignment controls](assignment-controls/assignment-controls.png)

**Interpretation and next hypothesis:** the particular component assignment
matters: permutations lose 0.796–1.062 nats/token while preserving the gate
distribution. A rank-prefix arrangement and generic scaling also lose most of
the learned improvement. This supports component-specific learning, rather
than a claim about the semantics of individual directions. No further similar
optimizer probes are needed for that question. Measure generation accuracy
on the fitting partition to characterize how far loss fitting is from complete
answer memorization.

[Control measurements and checks](assignment-controls/assessment.json)

## Experiment 6: generation accuracy on the fitting partition

**Question before execution:** how much of the fitting data does the selected
checkpoint answer correctly under the same up-to-ten-token generation rule as
validation? Score all 10,518 fitting prompts using Run 3's selected checkpoint,
and verify that the evaluator reproduces its recorded fitting CE and gate-state
digest. This is a post-training diagnostic, not a new selection criterion.
Output: `.build/task-learning/independent-best-fitting-generation-v1/`.

**Result:** Completed all 10,518 fitting prompts. The selected checkpoint gets
**2855/10518 correct (27.14%)**, with answer CE **5.332180631**. Its validation
score is **681/2631 (25.88%)**, CE **5.571027424**. The fitting CE differs from
the training driver's full-fitting measurement by only **9.1085e-8 nats/token**.
Ordered fitting IDs, dataset/manifest, gate-state digest, model, scorer,
tokenization, software and numerical settings all match the recorded run.

This demonstrates substantial loss fitting rather than complete memorization.
The training/validation accuracy gap is about 1.26 percentage points.
[Aggregate fitting generation score and checks](fitting-generation.json)
retain metadata and a hash of the ignored raw predictions.

## Stopping decision and limits

Stop after **six GPU experiments**, using six of the maximum ten allowed:
four training runs, one assignment-control job with six measurements, and one
fitting-generation job. No training run failed or was automatically retried.
The learning question is resolved: independent gates reduce fitting loss well
below the cutoff reference, the improvement also appears on validation, two
uniform initializations reach similar masks, and matched-distribution controls
demonstrate that the component assignments matter. Further similar optimizer
probes have little motivation for this proof of learning.

Run 3 remains selected exclusively by fitting CE. This is one backbone,
one selected matrix, one data split and one set of training/shuffle seeds.
The initialization comparison is not a replication across training seeds.
No exact global optimum, universal LR ranking or complete memorization is
established. The existing historical matrix-selection access caveat applies
to validation; final test data remain unscored.

The [study assessment](study-assessment.json) records the six-job count,
selected checkpoint digest, aggregate checks and stopping decision. All 4,000
training updates have finite nonzero gradients/updates, archived metrics and
gate trajectories match their raw reports, and recorded source hashes match.
The configured Ruff checks and formatting pass across 62 files. All scientific
figures were visually inspected. Both GPUs are released.

## Reproducing and assessing a run

Use the cached model/dataset environment in the parent report's reproduction
section, including offline model access and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
Run from `science-dl/final-project` with the locked CUDA environment; use a new
output directory for each training attempt and each archived result:

```sh
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 7230 uv run --no-sync --locked python \
  experiments/gates/task-learning/fit_full_independent.py \
  --dataset "$COUNTERFACT_PATH" \
  --factor-checkpoint .build/task-learning/layer26-fidelity-v1/independent-initial-gates.pt \
  --output .build/task-learning/independent-full-run01-lr001 --learning-rate 0.01

uv run --no-sync --locked python experiments/gates/task-learning/plot_full_independent.py \
  --run-dir .build/task-learning/independent-full-run01-lr001 \
  --output experiments/gates/task-learning/independent-full/run01-lr001

uv run --no-sync --locked python experiments/gates/task-learning/assess_full_independent.py \
  --run-dir .build/task-learning/independent-full-run01-lr001 \
  --archive experiments/gates/task-learning/independent-full/run01-lr001

uv run --no-sync --locked python experiments/gates/task-learning/compare_full_independent.py \
  --directory experiments/gates/task-learning/independent-full

CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 1830 uv run --no-sync --locked python \
  experiments/gates/task-learning/control_independent_assignment.py \
  --dataset "$COUNTERFACT_PATH" \
  --checkpoint .build/task-learning/independent-full-run03-lr03/best-fitting-gates.pt \
  --training-report .build/task-learning/independent-full-run03-lr03/report.json \
  --output .build/task-learning/independent-assignment-controls-v1

uv run --no-sync --locked python experiments/gates/task-learning/plot_independent_assignment.py \
  --report .build/task-learning/independent-assignment-controls-v1/report.json \
  --output experiments/gates/task-learning/independent-full/assignment-controls

CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 930 uv run --no-sync --locked python \
  gate_evaluation.py evaluate \
  --manifest experiments/gates/data/counterfact-split-v1.json \
  --dataset "$COUNTERFACT_PATH" --partition fitting --method learned \
  --checkpoint .build/task-learning/independent-full-run03-lr03/best-fitting-gates.pt \
  --output .build/task-learning/independent-best-fitting-generation-v1 --batch-size 16
```

CLI options expose LR, update budget, scheduler and uniform gate initialization.
An optional `--initialization-checkpoint` copies only the saved gate values into
independent logits, verifies identical SVD factors, and starts a fresh optimizer;
this is a warm-start experiment rather than an exact optimizer resume. The
training driver records all settings and executed source hashes. The raw log's
`validation/fitting_cross_entropy` prefix is the runner hook's name: those
periodic evaluations use fitting data, not held-out validation. Plots and reports
label the actual partition.
