# Independent spectral gates on all fitting data

The question is whether 1,024 independently learned gates in layer-26
`down_proj` can optimize answer-only task loss on all 10,518 CounterFact
fitting prompts from 3,506 facts. The owner authorized at most ten sequential
training experiments, with each next hypothesis based on the preceding result.
The backbone and original FP32 SVD factors stay frozen; the scale remains 1.
Gate values remain bounded in (0, 1) through sigmoid logits.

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

**Status:** Running.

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
```

CLI options expose LR, update budget, scheduler and uniform gate initialization.
An optional `--initialization-checkpoint` copies only the saved gate values into
independent logits, verifies identical SVD factors, and starts a fresh optimizer;
this is a warm-start experiment rather than an exact optimizer resume. The
training driver records all settings and executed source hashes. The raw log's
`validation/fitting_cross_entropy` prefix is the runner hook's name: those
periodic evaluations use fitting data, not held-out validation. Plots and reports
label the actual partition.
