# Spectral gates across the complete MLP stack

Joint interventions across all 84 MLP matrices test whether coordinated attenuation throughout the stack improves on the fixed single-matrix, composed and jointly fitted two-matrix references. Only spectral gate logits are trained.

Fitting-selected **independent** gates give **1268/2631 (48.19%)**, answer CE **3.794476**. Against the jointly fitted pair, accuracy changes by +16.15 percentage points and CE by -0.647420.
Fitting-selected **cutoff** gates give **682/2631 (25.92%)**, answer CE **4.831710**. Against the jointly fitted pair, accuracy changes by +4.41 percentage points and CE by -1.269687.

Independent fitting ends at **1500 updates by owner request**, while fitting CE is still improving; it has not met the plateau criterion. The next 2,000-update horizon had already failed its environment startup check before executing any updates. The exact completed 1,500-step report was restored from its immutable archive; attempted configuration, decision and failure log remain preserved. A subsequent driver correction uses a fresh process and the original launch environment for each horizon. It was not used to extend these results. [Stop, failure and restoration evidence](closure.json).

Validation is monitoring on a repeatedly observed partition that also belonged to historical LASER calibration selection. It is not an untouched test. The final test remains unscored.

Independent gates fit the training prompts closely, but continued fitting does not produce sustained validation gains: validation CE rises after its early low while accuracy changes comparatively little. This is consistent with overfitting in reference-answer probabilities and hidden turnover in correct answers. These runs do not establish that more data would resolve it. The cutoff formulation instead reaches its fitting plateau with substantially higher training loss.

## Fixed validation comparison

All references are rescored with the current evaluator entry-point metadata and the same original greedy scorer, numerical settings, 2,631 prompts and 2,640 answer tokens. The original LASER accuracy winner is **zero-based layer 27 `up_proj`, retaining 80% of singular components (hard rank 819 of 1024)**.

| Intervention | Independent CE | Independent correct (accuracy) | Cutoff CE | Cutoff correct (accuracy) |
|---|---:|---:|---:|---:|
| Base | 6.573466 | 480 (18.24%) | 6.573466 | 480 (18.24%) |
| Original LASER winner | 6.543387 | 571 (21.70%) | 6.543387 | 571 (21.70%) |
| Separately fitted layer 26 down | 5.571027 | 681 (25.88%) | 6.275024 | 501 (19.04%) |
| Separately fitted layer 27 up | 5.184619 | 729 (27.71%) | 6.529860 | 523 (19.88%) |
| Unchanged composition | 4.690580 | 819 (31.13%) | 6.118779 | 553 (21.02%) |
| Jointly fitted pair | 4.441896 | 843 (32.04%) | 6.101397 | 566 (21.51%) |
| All 84 MLP matrices | 3.794476 | 1268 (48.19%) | 4.831710 | 682 (25.92%) |

![Matched validation comparison](comparison.png)

[Exact scores and metadata compatibility checks](comparison.json)

## Initial, selected and final behavior

| Formulation / state | Step | Fitting CE | Fitting correct / 10518 | Validation CE | Validation correct / 2631 |
|---|---:|---:|---:|---:|---:|
| independent / initial | 0 | 6.390702 | 2125 (20.20%) | 6.613922 | 480 (18.24%) |
| independent / selected | 1500 | 0.156652 | 10341 (98.32%) | 3.794476 | 1268 (48.19%) |
| independent / final | 1500 | 0.156652 | 10341 (98.32%) | 3.794476 | 1268 (48.19%) |
| cutoff / initial | 0 | 6.360935 | 2120 (20.16%) | 6.585392 | 475 (18.05%) |
| cutoff / selected | 1000 | 4.720863 | 2963 (28.17%) | 4.831710 | 682 (25.92%) |
| cutoff / final | 1000 | 4.720863 | 2963 (28.17%) | 4.831710 | 682 (25.92%) |

Minimum measured full-fitting CE selects the checkpoint, with the earliest exact tie. Starting at step 300, the practical stop rule is less than 0.1% improvement in the best full-fitting CE across 200 updates. Validation controls no optimizer, checkpoint, learning-rate or extension decision.

Independent uses 1 fitting-only horizon extension(s), from 1,000 to 1500 updates. Each extends the cosine period by 500 while restoring Adam moments, RNG and data position. The first resumed update keeps the saved rate; subsequent rates use the new period. This explicit schedule change was recorded after the initial fits launched. Archived completed reports, scorer outputs, exact driver sources and boundary decisions remain available in [continuation evidence](continuations.json).
Independent completes its last segment at step 1500 (`update_budget`), with a final 200-update relative gain of 0.05333188. Its fitting-selected step is 1500; maximum observed validation accuracy is 51.50% at step 100, reported only as monitoring.
Its lowest monitored validation CE is 2.446401 at step 100, below the fitting-selected 3.794476. Accuracy and CE therefore remain distinct outcomes; this monitored minimum does not select a checkpoint.
Cutoff completes its last segment at step 1000 (`fitting_loss_plateau`), with a final 200-update relative gain of 0.00062374. Its fitting-selected step is 1000; maximum observed validation accuracy is 26.72% at step 400, reported only as monitoring.

![Fitting and validation histories](learning.png)

![Relative fitting improvement and stopping threshold](stopping.png)

[Exact initial/selected/final states](summary.json) · [Independent fitting](independent-fitting.json) · [Cutoff fitting](cutoff-fitting.json) · [Independent validation](independent-validation.json) · [Cutoff validation](cutoff-validation.json)

Nearly flat aggregate accuracy can hide correctness turnover and worsening reference-answer probabilities. The [prediction turnover diagnostic](prediction-turnover.json) compares step 100 with the fitting-selected state and, when available, step 600. This is exploratory analysis of saved predictions, performed after observing the flat curve; it makes no fitting or selection decision.

## Coverage, initialization and gates

All 28 blocks contain `gate_proj`, `up_proj` and `down_proj` interventions: 84 targets, each with 1,024 reduced-SVD components. Independent runs train 86,016 logits; cutoff runs train 84. Backbone weights, original biases, singular values and singular vectors remain frozen. No attention, embedding, normalization or output-head intervention occurs. [Resolved targets, shapes, counts and exact factor identities](targets.jsonl).

Independent gates start at 0.99, chosen by the fitting-only 0.99/0.999 diagnostic. The diagnostic source CE is 5.816841; 0.99 gives 5.858714 and 0.999 gives 5.820674. Both starts give 8/24 correct; their gradient norms are 0.046302 and 0.004506. The pre-recorded rule prefers 0.99 unless its CE exceeds source by more than 0.1 nat and 0.999 is better.

Cutoffs use `T=32`, initial `c=r+32*log(99)` and fixed bound `C=r+64*log(99)`, with `c=C*sigmoid(b)`. The last initial gate is 0.99. The new bound is explicitly serialized/versioned; legacy checkpoints retain `C=r+1`. Earlier single/two-matrix fits used independent initialization 0.9 and the old cutoff range. Coverage, initialization, cutoff range, schedule, stopping and compute differ, so this comparison does not isolate placement.

![Selected gates for every component and target](gate-maps.png)

![Per-target mean gates and continuous cutoffs through fitting](target-trajectories.png)

The trajectory figure averages all 1,024 independent gate values per matrix; the selected gate maps above retain each component separately. Cutoff trajectories show continuous positions, including the allowed region beyond component 1,024.

Complete ordered vectors and logits are retained in [independent trajectories](independent-trajectories.json), [cutoff trajectories](cutoff-trajectories.json), [independent initial/selected/final profiles](independent-profiles.jsonl) and [cutoff profiles](cutoff-profiles.jsonl). Component order and full numeric precision are preserved and checked after parsing. Soft gate mass is not hard rank; these patterns do not identify semantic knowledge stores.

Trajectory manifests list ordered JSONL chunks of at most 500 complete records, keeping individual files small as the run grows. Concatenation reproduces every original record in order; separate byte, stream and canonical parsed-data digests identify the archives without relabeling historical report hashes.

## Numerical fidelity and verification

All 84 weight reconstructions pass and source repeats are exact. Two inherited two-matrix thresholds fail narrowly: maximum 24-prompt answer-CE effect 0.000110149 versus 0.0001, and maximum factorized/dense relative error 0.000011154 versus 0.00001. Their original flags are retained.

The expanded fitting-only controls score all 10,518 prompts. Source, dense SVD and all-open factorization each give 2,135 correct; mean CE changes by at most 0.000014462 nats. Dense reconstruction changes two incorrect completions and factorization changes one. Original-batch token probes identify near-tie margins of 0.000009537 and 0.000030518, smaller than the observed FP32 score perturbations. The basis and precision are unchanged. This supports acceptance under the repository's documented roundoff policy, separately from raw strict flags. The first decision covered only the factorized changed case; a retained second decision covers the union of dense/factorized cases and is the one used for fitting.

[Numerical decision and original flags](numerical-acceptance.json) · [Initialization evidence](initialization.json) · [Independent checks](independent-assessment.json) · [Cutoff checks](cutoff-assessment.json) · [Overall verification](verification.json)

CPU checks cover answer masking, extended/legacy cutoff reload, monitor cadence, partial attempts, unchanged RNG/modes/state, all-projection frozen-state training and interrupted resume. Fresh pretrained-process replays verify selected validation and one real resumed update for each formulation.

## Exposure, storage and reproduction

| Formulation | Updates | Training examples | Input / answer tokens | Peak allocated GiB | Driver seconds |
|---|---:|---:|---:|---:|---:|
| independent | 1500 | 190092 | 3216940 / 192695 | 10.25 | 6909.57 |
| cutoff | 1000 | 126728 | 2144749 / 128463 | 8.94 | 5340.79 |

Adam LR 0.3, cosine over an initial 1,000 updates, seed roles 11/13/17, microbatch 8 and accumulation 16 follow the [protocol](PROTOCOL.md). There is one run per formulation, not three seed replications. Epoch-final partial accumulation windows explain why examples are fewer than updates times 128. Full-fitting measurement, validation/generation, numerical controls, reload/resume and fixed-reference replays add exposure and compute outside optimizer updates. Driver times include their recorded setup/evaluation and overlap across GPUs; they are not CUDA kernel time or concurrent elapsed wall time.

Two known original factor artifacts are reused and 82 missing FP32 CUDA `gesvd` decompositions are computed once and shared. Only the newest two resumable checkpoints plus initial, selected and final states are retained per formulation. Validation does not independently save checkpoints. No prior experiment is deleted.

Large inputs, checkpoints, complete per-example outputs, partial attempts and exact executed-source snapshots remain under `/millcreek/home/sunil/nyu-artifacts/science-dl/ticket016`. Historical source identities retain their original meaning. [Artifact paths, hashes and archive digests](artifacts.json) · [Exposure and compute accounting](costs.json) · [Reproduction commands](REPRODUCE.md)

[Independent W&B run](https://forge.coreweave.com/wandb/sunildkumar-nyu/qwen-spectral-gates/runs/wcaeh77e)
[Cutoff W&B run](https://forge.coreweave.com/wandb/sunildkumar-nyu/qwen-spectral-gates/runs/gqwfr1tk)
