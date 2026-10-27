# One-batch task-fitting verification

**Complete: owner accepted the proof-of-learning result.** Full-data cutoff and
independent-gate learning are demonstrated; independent gates outperform the
original LASER search winner on the matched validation subset. Final-test
comparison remains deferred.

The original strict all-open layer-26 elementwise checks fail on all 24 fitting
examples for both formulations. Their flags and measurements are preserved.
Source-repeat, dense/factorized and precision controls explain the discrepancy
as ordinary FP32 factor-construction error, with maximum answer CE effect
`2.09808350e-5` nats/token. Under the owner's clarified
[numerical fidelity policy](../../../AGENTS.md#numerical-fidelity-allows-documented-roundoff),
this is an accepted limitation for the fitting diagnostic, rather than an
execution block. [numerical-acceptance.json](numerical-acceptance.json) records
the separate acceptance decision. Original FP32 factors and thresholds remain
unchanged; the FP64 alternative remains diagnostic only. The two original 200-step runs completed with finite nonzero gradients/updates
and unchanged frozen state. Their loss reductions are modest and neither
improves generation accuracy from initialization.

## Independent gates on all fitting data

The [sequential independent-gate study](independent-full/README.md) extends
learning to all 1,024 component gates on the same 10,518 fitting examples.
Four 1,000-update runs compare learning rates and uniform initialization.
**The selected winner is Run 3 (`run03-lr03`), step 1,000.**
Its best fitting checkpoint (Adam LR 0.3, initial gates 0.9) reduces fitting CE
from 6.310850920 to **5.332180722**, below the learned cutoff's 6.069934794.
It gets **681/2631 validation prompts correct (25.88%)**, compared with
**480/2631 (18.24%)** for the untouched base and 501/2631 (19.04%) for the
learned cutoff. Validation CE is **5.571027424**.

| Run | Adam initial LR | Initial gates | Best full-fitting CE | Validation CE | Validation correct / 2,631 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (`run01-lr001`) | 0.01 | 0.9 | 5.449675 | 5.684265 | 649 |
| 2 (`run02-lr01`) | 0.1 | 0.9 | 5.334164 | 5.573441 | 676 |
| **3 (`run03-lr03`), selected** | 0.3 | 0.9 | **5.332181** | 5.571027 | 681 |
| 4 (`run04-init05-lr03`) | 0.3 | 0.5 | 5.332249 | 5.571050 | 681 |

Run 4 ties Run 3's validation accuracy; Run 3 is selected by its slightly
lower fitting loss. Validation accuracy does not determine selection.

LR 0.01 limits progress within the budget. LR 0.1 and 0.3 reach similar final
gate patterns, and LR 0.3 reaches the low-loss region faster. Changing uniform
initialization to 0.5 gives nearly identical final loss and gates: correlation
0.99961 and 99.90% agreement above gate 0.5. These are fixed-seed comparisons,
not a proof of a global optimum or a statistical ranking of the close results.

All 4,000 updates have finite nonzero gradients and gate changes; exact frozen
and restored-source checks, recorded source hashes, partition coverage and
checkpoint agreement pass for every run. The learned mask retains/suppresses
components throughout the spectrum, rather than forming a single rank prefix.
The study records each hypothesis before execution and caps GPU experiments
at ten. All hyperparameter/checkpoint decisions use fitting evidence;
validation is diagnostic and final test data remain unscored.

![Sequential independent-gate comparison](independent-full/comparison.png)
![Learned gate maps](independent-full/gate-maps.png)

A same-mean assignment control reproduces learned CE 5.332180722, while
three permutations score 6.128315–6.394478, descending-sorted gates score
6.068781 and uniform-mean gates score 6.232549. The permutations/sort preserve
the complete gate distribution; all controls preserve mean gate strength.
This confirms that component assignment matters beyond generic scaling or
forming a rank prefix. Exact frozen/source/restoration checks pass.
See the [control report](independent-full/assignment-controls/assessment.json)
and [plot](independent-full/assignment-controls/assignment-controls.png).

The selected checkpoint also scores **2855/10518 fitting prompts correct
(27.14%)**, with generation-evaluator answer CE 5.332180631, reproducing its
training-driver loss within 9.1085e-8 nats/token. Its validation accuracy is
25.88%. This is substantial task-loss learning, short of complete answer
memorization. The study stops after six GPU experiments (four training runs
and two diagnostics); all checks pass. No training or final-test evaluation
continues in the background. The report records the fixed-seed and historical
matrix-selection limitations.

## Comparison with the LASER search winner

All rows below use the same 2,631 validation prompts from 877 facts.
LASER rows are obtained by filtering the original sweep's saved predictions,
with source SHA-256 and exact example coverage checked; learned rows use the
shared gate evaluator. The original LASER environment differs from the gate
environment, so this is an archived-prediction comparison, not a fresh rescore.
Base accuracy agrees exactly across the two environments; base CE differs by
2.13e-7 nats/token.

| Model/intervention | Target matrix | Correct / 2,631 | Accuracy | Answer CE |
| --- | --- | ---: | ---: | ---: |
| Untouched base (archived LASER evaluation) | — | 480 | 18.24% | 6.573466328 |
| LASER CE-selected reference, retained fraction 0.6 | Layer 26 down_proj | 496 | 18.85% | 6.290262495 |
| LASER accuracy-search winner, retained fraction 0.8 | Layer 27 up_proj | 571 | 21.70% | 6.543386889 |
| Learned cutoff 513.72 | Layer 26 down_proj | 501 | 19.04% | 6.275024494 |
| Learned independent gates | Layer 26 down_proj | 681 | 25.88% | 5.571027424 |

Independent gates gain 110 correct answers (+4.18 percentage points) over the
original LASER accuracy winner. Their improvement over base is 201 answers,
versus LASER's 91: about 2.2 times the gain. The learned cutoff improves CE
but does not beat that LASER winner's accuracy. Matrix targets differ, so this
does not isolate the effect of gate parameterization at a fixed matrix.

The winner was selected on the full historical calibration pool, which
includes these validation examples. This supports the accepted proof that a
learned intervention can be more fruitful than LASER on this subset; it does
not establish untouched-test superiority. The reserved final test is unscored.
See [comparison aggregates and provenance](independent-full/laser-validation-comparison.json).

## Learning the cutoff on all fitting data

The owner expanded the experiment from the tiny-batch diagnostic to all
**10,518 fitting examples from 3,506 facts** and authorized a longer run.
Only the single layer-26 cutoff logit is trained. The backbone, original FP32
SVD factors, singular-value scale 1 and temperature 32 remain fixed.
The directly measured ten-point landscape supplies a loss reference, rather
than a cutoff target in the gradient objective.

| Optimizer updates | Learned cutoff | Full-fitting answer CE |
| ---: | ---: | ---: |
| 0 | 922.5000 | 6.139726599 |
| 100 | 506.5508 | 6.070151072 |
| 200 | 513.7203 | 6.069934794 |
| Prior best sampled reference | 512.0000 | 6.069977492 |

Adam uses initial LR 0.3, cosine decay scheduled over 1,000 updates, betas
0.9/0.999, epsilon 1e-8 and no weight decay, clipping or warmup. Microbatch 8
with accumulation 16 gives up to 128 examples per update; epoch tails are
smaller. Initialization/training/shuffle seeds are 11/13/17. The declared cap
is 1,000 updates or two hours. Full-fitting CE is measured every 100 updates,
always on all 10,518 examples and 10,662 answer tokens.

The declared stopping rule requires two consecutive full-fitting evaluations
within +0.001 nats/token of the best sampled CE, after at least one pass over
the fitting data. Both evaluations meet that rule, so training stops at 200
updates after 25,388 example presentations (2.414 passes). The final checkpoint
also has the best measured fitting CE. The complete run, including held-out
scoring, takes 343.22 seconds.

This demonstrates that gradient learning can reach the low-loss region found
by the direct scan. It does not establish an exact global optimum, a stable
limiting parameter, unconstrained memorization, or improved generation accuracy.
The cutoff moves within the broad basin between evaluations; the plot records
every update, while full-fitting losses exist only at steps 0, 100 and 200.
Connecting those three loss points does not measure intermediate losses.

![Full-data cutoff learning](full-cutoff-fit/learning.png)
![Initial and learned cutoff gates](full-cutoff-fit/gate-profiles.png)
![Training-window loss and full-fitting evaluations](full-cutoff-fit/training-window-loss.png)

The final learned cutoff gets **501/2,631 validation examples correct (19.04%)**
from 877 facts, with validation answer CE **6.275024494**. Validation is evaluated
after training and never controls stopping. The existing split's historical
matrix-selection caveat below still applies; final test data remain unscored.

The untouched base model is evaluated separately on the exact same ordered
validation examples, with matching model/tokenizer revisions, scoring,
tokenization, batch size, software and numerical settings:

| Model/intervention | Correct / 2,631 | Validation accuracy | Validation answer CE |
| --- | ---: | ---: | ---: |
| Untouched base | 480 | 18.24% | 6.573466115 |
| Initial cutoff 922.5 (prior scan) | 510 | 19.38% | 6.354203488 |
| Learned cutoff 513.72 | 501 | 19.04% | 6.275024494 |

The learned intervention gets 21 more correct answers than the base (+0.798
percentage points), but nine fewer than its initial cutoff (-0.342 percentage
points). The intervention improves on the base; further minimizing CE does
not improve accuracy over the initial intervention. This single validation
comparison does not establish statistical superiority.
[Base evaluation metadata and metrics](full-cutoff-fit/base-validation.json)
retain the ordered-ID digest, raw-row hash and matching configuration checks.

Source hashes match the executed driver and shared implementations. All 200
gradient and update norms are finite and nonzero. Frozen backbone/factor hashes
and restored-source hashes match exactly. Initial full-fitting CE reproduces
the earlier scan exactly. Checkpoints at steps 100 and 200 retain gate state,
optimizer, scheduler, RNG and runner metadata; large checkpoints and raw
predictions stay in ignored `.build/task-learning/full-cutoff-fit-v1/`.
The [archived report](full-cutoff-fit/report.json) and
[scalar log](full-cutoff-fit/metrics.jsonl) retain the measurements.

With the cached environment from the reproduction section, use fresh output
directories:

```sh
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 7230 uv run --no-sync --locked python \
  experiments/gates/task-learning/fit_full_cutoff.py \
  --dataset "$COUNTERFACT_PATH" \
  --factor-checkpoint .build/task-learning/layer26-fidelity-v1/independent-initial-gates.pt \
  --output .build/task-learning/full-cutoff-fit-v1

uv run --no-sync --locked python experiments/gates/task-learning/plot_full_cutoff_fit.py \
  --run-dir .build/task-learning/full-cutoff-fit-v1 \
  --output experiments/gates/task-learning/full-cutoff-fit

CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 600 uv run --no-sync --locked python \
  gate_evaluation.py evaluate \
  --manifest experiments/gates/data/counterfact-split-v1.json \
  --dataset "$COUNTERFACT_PATH" --partition validation --method base \
  --output .build/task-learning/full-cutoff-fit-v1/base-validation --batch-size 16
```

## Validation accuracy at each cutoff

The same ten fixed cutoffs are evaluated on **all 2,631 validation examples from
877 facts**, disjoint from gate-fitting facts. These are validation results,
not final-test scores. The historical LASER matrix-selection search used the
broader calibration pool containing these validation facts; this is therefore
held out from gate fitting, not from every selection decision in the project.

| Cutoff | Correct / 2,631 | Validation accuracy | Validation answer CE |
| ---: | ---: | ---: | ---: |
| 0.001 | 459 | 17.45% | 6.503648 |
| 128 | 508 | 19.31% | 6.348842 |
| 256 | 504 | 19.16% | 6.288210 |
| 384 | 502 | 19.08% | 6.277806 |
| 512 | 500 | 19.00% | 6.275033 |
| 640 | 501 | 19.04% | 6.284534 |
| 768 | 508 | 19.31% | 6.295261 |
| 820 | 508 | 19.31% | 6.305735 |
| 922.5 | 510 | 19.38% | 6.354203 |
| 1024.999 | 500 | 19.00% | 6.455875 |

The lowest sampled validation CE is at cutoff 512 (6.275033), matching the
full-fitting CE minimum. The highest sampled completion accuracy is at cutoff
922.5: 510/2631 (19.38%). Cutoff 512 gets 500/2631 (19.00%), ten fewer correct
completions, a difference of about 0.38 percentage points. Loss and generation
accuracy favor different interventions here. These empirical differences are
not a statistical superiority claim or a final-test confirmation.

![Training/validation loss and validation completion accuracy](cutoff-validation/validation-versus-cutoff.png)

Generation and CE use the maintained shared evaluator: greedy completion,
max_new_tokens=10, min_new_tokens=1, completion-only original matching, and
teacher-forced answer-only loss. The whole named validation partition is checked
against the saved ordered IDs for every point. Both GPU processes use batch 16,
five disjoint cutoffs each, with original FP32 factors and temperature 32; there
are no optimizer updates, further cutoff refinements, or final-test scoring.
Frozen backbone/factor hashes and restored-source checks pass. Process times
are 304.09 and 302.99 seconds; peak allocation is 2.72 GiB per GPU. Both GPUs
are released. Lint/format and source identity checks pass.

[Aggregate validation results](cutoff-validation/report.json) retain exact correct
counts, loss/accuracy metrics, scorer/software settings, example-ID digests,
raw prediction-row hashes and frozen-state checks. Raw prompts/completions stay
under ignored `.build/task-learning/cutoff-validation-v1/gpu-{0,1}/`.

With the cached model/dataset environment from the reproduction section, run
once per explicit GPU using new output directories, then archive and plot:

```sh
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 1830 uv run --no-sync --locked python \
  experiments/gates/task-learning/validate_cutoffs.py --physical-gpu 0 \
  --dataset "$COUNTERFACT_PATH" \
  --factor-checkpoint .build/task-learning/layer26-fidelity-v1/independent-initial-gates.pt \
  --output .build/task-learning/cutoff-validation-v1/gpu-0

CUDA_VISIBLE_DEVICES=1 timeout --signal=TERM 1830 uv run --no-sync --locked python \
  experiments/gates/task-learning/validate_cutoffs.py --physical-gpu 1 \
  --dataset "$COUNTERFACT_PATH" \
  --factor-checkpoint .build/task-learning/layer26-fidelity-v1/independent-initial-gates.pt \
  --output .build/task-learning/cutoff-validation-v1/gpu-1

uv run --no-sync --locked python experiments/gates/task-learning/plot_cutoff_validation.py \
  --gpu-0-report .build/task-learning/cutoff-validation-v1/gpu-0/report.json \
  --gpu-1-report .build/task-learning/cutoff-validation-v1/gpu-1/report.json \
  --output experiments/gates/task-learning/cutoff-validation
```

## Loss versus cutoff: scaling to all fitting data

Ten direct teacher-forced evaluations use the complete fitting partition:
10,518 examples from 3,506 facts, with 10,662 scored answer tokens per point.
This compares objective shape before choosing further learning experiments;
there are no optimizer updates, generation/accuracy measurements, or validation
and test scoring. All original FP32 layer-26 factors and temperature 32 are fixed.
The two processes evaluate five disjoint cutoffs each, with no refinements.

| Smooth cutoff | Full-fitting answer CE |
| ---: | ---: |
| 0.001 | 6.281516 |
| 128 | 6.131504 |
| 256 | 6.076524 |
| 384 | 6.074101 |
| **512** | **6.069977** |
| 640 | 6.076673 |
| 768 | 6.084500 |
| 820 | 6.093855 |
| 922.5 | 6.139727 |
| 1024.999 | 6.235086 |

The best sampled cutoff is 512, with CE 0.069749 lower than the common starting
cutoff 922.5. The low-loss region is broad across roughly 256–640. At these
sampled points, the full-data curve declines from 922.5 through 820 and 768
toward the middle ranks, whereas the tiny subset showed a shallow basin around
820 and favored a lower cutoff near 220–256. Ten samples do not locate every
extremum or prove an exact optimum. This scan preceded the full-data learning
run reported above.

![Full fitting loss and the change from the same starting cutoff](cutoff-landscape-full/loss-versus-cutoff.png)

The right panel subtracts each population's own CE at c=922.5, avoiding a direct
comparison of absolute losses across different example populations. The fixed
LASER/base metrics measured on 24 examples are not full-data reference scores.
The endpoint cutoffs are finite values just inside (0,1025); a smooth cutoff at
the upper endpoint is not the all-open control.

All 10,518 example IDs are validated against the saved fitting manifest at every
point; no rows are dropped or truncated. Batches preserve order and contain at
most 16 examples and 2,048 padded tokens. The original 24 examples are included
in each full-data pass: their resulting CE differs from the earlier unbatched
scan by at most 4.7634e-6 nats/token, below the declared 1e-4 batching-control
bound, without extra model evaluations. Both processes retain identical frozen
factor/backbone hashes before and after the scan, and restore unchanged source
models. Peak allocation is 5.21 GiB per GPU; elapsed times are 190.51 and 154.85
seconds for physical GPUs 0 and 1. Both processes have exited.

[Aggregate full-data measurements](cutoff-landscape-full/report.json) retain
source/data/factor identities, per-example NLL hashes and protocol controls.
The original per-example NLL records remain under ignored
`.build/task-learning/cutoff-landscape-full-v1/gpu-{0,1}/report.json`.
The [ten-point tiny-subset scan](cutoff-landscape-ten/report.json) and
[its plot](cutoff-landscape-ten/loss-versus-cutoff.png) remain unchanged.
Both scans are bounded to ten measurements; no subsequent cutoff refinement
or training is implied by this comparison.

With the cache/data environment in the reproduction section, run the two
processes on their explicit GPUs and combine them (use new output directories):

```sh
# Run once for each physical GPU index, 0 and 1; each receives five cutoffs.
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 3630 uv run --no-sync --locked python \
  experiments/gates/task-learning/scan_cutoff_full.py --physical-gpu 0 \
  --dataset "$COUNTERFACT_PATH" \
  --factor-checkpoint .build/task-learning/layer26-fidelity-v1/independent-initial-gates.pt \
  --output .build/task-learning/cutoff-landscape-full-v1/gpu-0

CUDA_VISIBLE_DEVICES=1 timeout --signal=TERM 3630 uv run --no-sync --locked python \
  experiments/gates/task-learning/scan_cutoff_full.py --physical-gpu 1 \
  --dataset "$COUNTERFACT_PATH" \
  --factor-checkpoint .build/task-learning/layer26-fidelity-v1/independent-initial-gates.pt \
  --output .build/task-learning/cutoff-landscape-full-v1/gpu-1

uv run --no-sync --locked python experiments/gates/task-learning/plot_cutoff_full.py \
  --gpu-0-report .build/task-learning/cutoff-landscape-full-v1/gpu-0/report.json \
  --gpu-1-report .build/task-learning/cutoff-landscape-full-v1/gpu-1/report.json \
  --output experiments/gates/task-learning/cutoff-landscape-full
```

To reproduce the ten-point tiny scan, run `scan_cutoff.py` with the same dataset
and factor-checkpoint arguments and a new output directory. `plot_cutoff_scan.py`
reads its `--report` and creates a new `--output` directory, reusing archived
training endpoints without additional model evaluations.

## Cutoff learning-rate diagnostic

The cutoff uses one trainable logit, with `c = (rank+1)*sigmoid(logit)` and
fixed temperature 32. Compare original Adam lr 0.01 with sequential fresh trials
at 0.03, 0.1 and 0.3, each capped at 200 updates. All share the same saved FP32
factors, initial cutoff 922.5, 24 examples, seeds, order, accumulation, scoring
and optimizer settings. Step-zero loss matches the original run exactly. No
independent-gate or test evaluation is included in this diagnostic.

| Adam LR | Final fitting CE | CE decrease from initialization | Accuracy | Final cutoff |
| --- | ---: | ---: | ---: | ---: |
| 0.01 (original) | 5.514421 | 0.014349 | 10/24 | 854.283 |
| 0.03 | 5.512320 | 0.016450 | 10/24 | 820.276 |
| 0.1 | 5.512372 | 0.016397 | 10/24 | 825.948 |
| 0.3 | **5.372484** | **0.156285** | 9/24 | 220.811 |

LR 0.03 and 0.1 reach a similar loss plateau more quickly. LR 0.3 moves beyond
that region, reaching a different cutoff and reducing CE by 10.89 times the
original reduction. It also beats fixed LASER's CE of 5.489838 on these examples,
but loses one correct generation relative to its own initialization and LASER
(9/24 versus 10/24). The original lr is conservative for this update budget;
this does not establish that increasing lr alone produces strong overfitting or
that 0.3 is globally optimal. The initial/final CE decrease is about 2.83%.

The declared search rule was at least twice the original CE reduction with a
stable final curve. Its automated implementation used an exact endpoint
nonincrease check: final CE must not exceed step 150. That strict heuristic
returns false for LR 0.3 because CE rises from 5.372102 at step 150 to 5.372484
at step 200. The raw `selected_rate: null` and strict flag remain preserved.
The separate [assessment](cutoff-lr/assessment.json) treats the 0.000382 variation
on the final plateau as a small fluctuation relative to the 0.156285 reduction,
accepts 0.3 as clear progress on fitting loss, and stops the search. No higher
rates or extra updates were run. Accuracy improvement is not claimed.

All 600 new updates have finite nonzero gradients and updates; all three frozen
state comparisons and restored-source hashes pass. Saved final checkpoint
logits exactly match the archived trajectories. The three trials, loading,
evaluations and checkpointing took 687.26 seconds under the 1,200-second cap.
Both GPUs are released. Original fitting and fidelity evidence is retained.

![Cutoff learning-rate loss, accuracy, cutoff and gradient comparison](cutoff-lr/learning-rates.png)

![Learned cutoff profiles across learning rates](cutoff-lr/gate-profiles.png)

The [raw trial report](cutoff-lr/report.json) and per-update logs in `cutoff-lr/`
retain configurations, evaluations, full gate vectors and source/frozen hashes.
Large initial/final and resumable checkpoints remain locally under
`.build/task-learning/cutoff-lr-v1/lr-{0.03,0.1,0.3}/`.

With the cache/data environment from the reproduction section, use new output
directories to reproduce:

```sh
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 1230 uv run --no-sync --locked python \
  experiments/gates/task-learning/ablate_cutoff_lr.py --dataset "$COUNTERFACT_PATH" \
  --factor-checkpoint .build/task-learning/layer26-fidelity-v1/independent-initial-gates.pt \
  --output .build/task-learning/cutoff-lr-v1

uv run --no-sync --locked python experiments/gates/task-learning/plot_cutoff_lr.py \
  --run-dir .build/task-learning/cutoff-lr-v1 \
  --output experiments/gates/task-learning/cutoff-lr
```

## Original fixed-budget task-fitting results

All numbers below use the same 24 fitting examples. Both gate families ran
200 updates, presenting 800 examples each. The backbone and original SVD factors
remained unchanged. Every update had finite nonzero gradients and gate-logit
updates. Total fitting runtime was 430.97 seconds; no retry was performed.

| Intervention | Initial CE | Final CE | Initial accuracy | Final accuracy |
| --- | ---: | ---: | ---: | ---: |
| Untouched base | — | 5.816841 | — | 8/24 |
| Fixed LASER, rank 614 | — | 5.489838 | — | 10/24 |
| Independent, lr 0.001 | 5.750246 | 5.698010 | 8/24 | 8/24 |
| Smooth cutoff, lr 0.01 | 5.528770 | 5.514421 | 10/24 | 10/24 |

Loss decreases by 0.052236 (0.91%) for independent gates and 0.014349 (0.26%)
for the cutoff. These exceed the observed all-open answer CE discrepancy by
approximately 2,490 and 684 times; that discrepancy is a measured control, not a
universal error bound at arbitrary learned gate values. Neither learned state
beats fixed LASER's CE. The cutoff already had its 10/24 accuracy before training;
its advantage over the untouched base is not a learned accuracy improvement.

Both loss curves continue declining at the budget endpoint. Independent gates
move from 0.9 to a range of 0.880570–0.915486 (mean 0.898866). The cutoff moves
from 922.5 to 854.283. This establishes optimization progress within the fixed
basis, but modest loss changes and unchanged accuracy do not demonstrate strong
overfitting. These fitting-only results do not establish generalization.

[Full report and gate trajectories](fitting/report.json),
[comparison summary](fitting/summary.json), and per-update logs in `fitting/`
preserve the measurements. Raw prompts, completions and large checkpoints stay
under ignored `.build/`.

![Training-window loss, full-training-set loss and accuracy](figures/fitting-loss-and-accuracy.png)

Training-window loss averages four examples used for one update. The full-training
curve is a separate fixed-parameter evaluation on all 24 examples every 25 updates.
Both use training data; there is no validation curve.

![Initial and learned gate profiles](figures/gate-profiles.png)

![Gradient, update and gate trajectories](figures/optimization-diagnostics.png)

## Question and method

A full-rank spectral layer with every gate open should reproduce the original
linear map. Establish that property before interpreting a change in task loss as
learning. Compare the untouched source, an exact repeat of the source, dense
`(U*s)@Vh`, and the open factorized layer on identical answer-only inputs.
Check the selected projection and valid-token logits, not just the matrix norm
or aggregate answer loss. Each example is evaluated separately without padding.
The helper restores source modules, gate values and modes after measuring.

Use `Qwen/Qwen3-0.6B-Base` and tokenizer at immutable revision
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, zero-based layer 26 `down_proj`,
rank 1024, original unscaled singular values and CUDA `gesvd`. The two
formulations reuse exactly the same saved factors. Bounds are unchanged:
weight relative error at most `1e-5`, and elementwise output agreement with
`atol=1e-4, rtol=1e-4` against the reference. A small global relative error does
not imply that every output element satisfies this bound.

Only the saved diagnostic partition is loaded: 24 examples from eight fitting
facts, split seed 7, exact ordered IDs from the shared manifest whose SHA-256 is
`07ea67ce53c56acd76101494c389b622a55bc0742b28a459e13f9e33cf5cdb65`.
The loader validates dataset bytes/content. The answer-only collator uses a
2048-token context limit and rejects overlong inputs. No test examples or full
fitting/validation partition evaluation are included.

The target was selected using the historical calibration search for its lowest
answer CE: 6.124202 versus base 6.394129, accuracy 20.4851% versus 19.8844%.
It was not the accuracy-selected winner. The
[search report](../../laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md)
records that calibration access. Neither this target selection nor the results
below establish generalization.

## Historical strict fidelity flags

Both formulations give identical open-gate measurements:

| Comparison | Projection failures / 24 | Logit failures / 24 | Maximum absolute projection difference | Maximum absolute logit difference |
| --- | ---: | ---: | ---: | ---: |
| Repeated source versus source | 0 | 0 | 0 | 0 |
| Dense reconstruction versus source | 24 | 23 | 0.00135803 | 0.000456810 |
| Open factorized versus source | 24 | 22 | 0.00144958 | 0.000446320 |
| Open factorized versus dense | 0 | 0 | 0.000488281 | 0.000139236 |

The reconstructed weight's relative error is `6.15089175e-6`, which passes the
weight bound. Maximum absolute error alone does not determine the output verdict:
the elementwise allowance also depends on the reference magnitude. All 24
examples fail the complete check because their selected projection fails.

The frozen source is unchanged and its repeated forward pass is bitwise exact.
The factorized layer agrees with its dense reconstruction under the output
bounds. Together these controls localize the discrepancy to reconstructing the
source matrix from the FP32 factors, rather than stochastic model execution,
optimizer behavior or gate learning.
Maximum per-example answer CE differences are `2.47955322e-5` nats/token for
dense versus source and `2.09808350e-5` for factorized versus source. The owner
accepts this explained numerical effect for task fitting; the original strict
projection/logit flags remain false and are not rewritten as passes.

### Precision investigation

`diagnose_precision.py` reuses the failed check's saved factors and exact inputs,
then decomposes the same source weight using FP64 `gesvd`. It changes neither
the production implementation nor the output thresholds. The fresh factors are
cast to FP32 before installation; all model forward computations remain FP32.

| Reconstruction | Relative weight error |
| --- | ---: |
| Original FP32 factors, FP32 product | `6.15089175e-6` |
| Original FP32 factors, FP64 product cast to FP32 | `6.11411178e-6` |
| FP64 SVD and product, cast to FP32 | `0` |
| FP64 SVD factors cast to FP32, FP32 product | `6.78279662e-7` |

With the fresh factors, all 24 examples pass every original comparison, and the
source remains unchanged. This supports factor-construction precision as the
cause on this matrix and runtime: increasing only recomposition precision barely
helps, whereas increasing SVD precision resolves the observed failures. It does
not establish fidelity for other layers, runtimes or trained gates. The FP64 SVD
took 0.307 seconds; the complete diagnostic took 22.35 seconds. Alternate factors
are diagnostic only and are not adopted for task training.

## Reference scoring

On physical GPU 1, the shared evaluator reproduces the original evaluator's rows
and aggregate metrics exactly, excluding elapsed time, for both the base and
fixed same-matrix LASER intervention. LASER retains `int(1024*0.6) = 614`
components using the original truncation implementation.

| Reference | Answer CE, nats/token | Generation accuracy |
| --- | ---: | ---: |
| Base | 5.8168413043 | 8/24 (33.33%) |
| Fixed LASER | 5.4898383468 | 10/24 (41.67%) |

All answers have one scored token here. Generation uses the shared evaluator's
original greedy settings. The source weights are unchanged after intervention.
These fitting-subset reference gains are not learned gains or held-out results.

## Evidence and runtime

[gpu-verification.json](gpu-verification.json) preserves original verdicts,
tolerances, per-example comparisons, immutable model/data identities, software
versions, source hashes, frozen-state checks and the precision investigation.
Exact token arrays are replaced by content hashes for the committed archive;
raw reports and local initial factor checkpoints remain under ignored `.build/`.
No model weights, raw dataset, prompts or token arrays are committed.

Measurements use the code based on merged tickets through 010 at
`35205b6712937a261476dab8246f059f407f848f`. The published branch is rebased onto
`origin/main` at `ee9f9dc559f235f0251abd2ed3604c0f28a1f979`, including the merged
numerical-fidelity guidance. The measured source files remain byte-identical.
The checks used two RTX 4090 GPUs, driver 560.35.05, PyTorch 2.14.1+cu126,
CUDA 12.6, Transformers 5.20.2 and Accelerate 1.11.0. Each process exposed one
GPU: fidelity on physical 0, references on physical 1, then precision on physical
0. FP32/eager model execution, TF32 disabled, deterministic algorithms, seed 11,
no KV cache, no optimizer updates. Original fidelity and reference checks took
59.81 and 49.06 seconds wall time, respectively. Each had a 600-second internal
budget and 630-second outer timeout. All processes have exited.

The full CPU suite passes after the rebase: 269 tests and 11 subtests, both in
the locked CPU runtime and in the locked CUDA runtime with CUDA hidden. The
integration fixtures cover actual shared loader, trainer and evaluator behavior,
including exact resume and replay after a validation-before-checkpoint crash.
These checks establish infrastructure behavior, not pretrained task learning.

## Reproduction

Run from `science-dl/final-project`. Keep the default `.venv` in its locked CUDA
and dev configuration; never synchronize environment groups while jobs use it.
Set `HF_HOME` to a populated immutable model cache and `COUNTERFACT_PATH` to the
original CounterFact JSON. The scripts use cached model files only. Choose new
output directories; existing outputs are intentionally not overwritten.

```sh
uv sync --locked --no-default-groups --group cuda --group dev
export HF_HOME=/path/to/huggingface-cache
export COUNTERFACT_PATH=/path/to/counterfact.json
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 630 uv run --no-sync --locked python \
  experiments/gates/task-learning/verify.py --mode fidelity --physical-gpu 0 \
  --dataset "$COUNTERFACT_PATH" --output .build/task-learning/layer26-fidelity-v1
# Expected exit 1 under the recorded FP32 SVD protocol; retain its report.

CUDA_VISIBLE_DEVICES=1 timeout --signal=TERM 630 uv run --no-sync --locked python \
  experiments/gates/task-learning/verify.py --mode references --physical-gpu 1 \
  --dataset "$COUNTERFACT_PATH" --output .build/task-learning/layer26-references-v1

CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 630 uv run --no-sync --locked python \
  experiments/gates/task-learning/diagnose_precision.py \
  --dataset "$COUNTERFACT_PATH" \
  --original-report .build/task-learning/layer26-fidelity-v1/verification.json \
  --factor-checkpoint .build/task-learning/layer26-fidelity-v1/independent-initial-gates.pt \
  --output .build/task-learning/layer26-precision-v1

uv run --no-sync --locked python experiments/gates/task-learning/summarize_verification.py \
  --fidelity .build/task-learning/layer26-fidelity-v1/verification.json \
  --references .build/task-learning/layer26-references-v1/verification.json \
  --precision .build/task-learning/layer26-precision-v1/precision-diagnostic.json \
  --output .build/task-learning/gpu-verification.json
```

## Learning plots and archived fitting evidence

`plot_results.py` follows the recovery ticket's visual conventions while plotting
learned gates rather than recovery targets. It reads saved measurements without
loading a model or starting training. It exports PNG and PDF versions of:

- Training-window loss, full-fitting loss and generation accuracy, with base and
  fixed LASER references. Separate loss panels keep noisy four-example windows
  from obscuring changes in the 24-example fitting objective.
- Initial/final effective gates in singular-value order, independent-gate changes,
  and a magnified smooth-cutoff transition. LASER is a reference, not a known
  target gate vector.
- Gradient/update norms and gate/cutoff trajectories.

`archive_fitting.py` copies the completed report and scalar logs, then computes
initial/final/base/LASER comparisons without copying raw evaluation rows or
large checkpoints. The report retains all measured gate values and trajectories.

```sh
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 3430 uv run --no-sync --locked python \
  experiments/gates/task-learning/fit.py --dataset "$COUNTERFACT_PATH" \
  --factor-checkpoint .build/task-learning/layer26-fidelity-v1/independent-initial-gates.pt \
  --output .build/task-learning/fitting-v1

uv run --no-sync --locked python experiments/gates/task-learning/archive_fitting.py \
  --run-dir .build/task-learning/fitting-v1 \
  --output experiments/gates/task-learning/fitting

uv run --no-sync --locked python experiments/gates/task-learning/plot_results.py \
  --run-dir experiments/gates/task-learning/fitting \
  --output experiments/gates/task-learning/figures
```

The fitting process has a combined 3,400-second cap and 400-update cap, with no
retries. Including its 3,430-second outer timeout and the original 131.22 seconds
of GPU checks stays below the original 3,600-second overall allowance. Checkpoints
are local under `.build/task-learning/fitting-v1/{independent,cutoff}/`: initial
and final gate artifacts plus full resumable checkpoints every 25 steps. Each
contains saved SVD factors, so it stays outside ordinary Git. Reproduction uses
the pinned base model, original factor artifact, archived configuration and seeds.
Training is uncached; greedy fitting evaluation follows the shared original
scorer's generation protocol, including its temporary KV cache.

## Fixed fitting configuration

`task_learning.py --output NEW_DIRECTORY` emits provisional run JSONs and gate
targets. It has no training operation. Its historical execution-blocker metadata
is not a current dependency status. `fit.py` executes the fixed configuration
using the documented numerical acceptance; the proposal's numerical settings
remain unmodified.

| Setting | Proposed value |
| --- | --- |
| Independent initialization | Every gate 0.9 |
| Cutoff initialization / temperature | `0.9*(1024+1) = 922.5` / 32 component positions |
| Initialization / training / shuffle seeds | 11 / 13 / 17 |
| Optimizer | Adam; independent lr 0.001, cutoff lr 0.01; betas 0.9/0.999, epsilon 1e-8 |
| Scheduler / warmup / clipping | Constant / 0 / disabled |
| Weight decay / gate regularization | 0 / none |
| Optimizer steps | 200 per formulation, 400 total |
| Microbatch / accumulation | 1 / 4; answer-token normalization over each update window |
| Repetition | Same 24 examples with deterministic seeded permutations |
| Generation evaluation / checkpoints | Step 0 and every 25 steps through 200 |
| Proposed overall wall cap | 3600 seconds including preflight and comparisons |

The cutoff starts away from the known LASER fraction; this is a proposed discovery
check, not recovery of an imposed cutoff. Different gate shapes are not a matched
perturbation comparison. Compare base, fixed LASER,
initial gates and final gates separately. Measure fitting loss beyond the observed
numerical floor, finite gradients/updates, gate trajectories and frozen-state
integrity. The same single declared initialization and learning rate per family are used;
no automatic retries or budget expansion are allowed.
