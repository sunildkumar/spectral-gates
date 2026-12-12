# 039 · FEVER accuracy versus fitting or search FLOPs

How much compute do independent spectral gates, rank-1 LoRA, rank-8 LoRA,
and composed LASER spend to reach the same FEVER accuracy? Compare these
methods as used in practice, including LASER's search for where to intervene.
This is a one-model, one-task study. Inference efficiency is outside scope.

## Data and common evaluation

- Pin Qwen3-0.6B Base to revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`
  and use the existing FEVER formatting, label scoring, and accuracy metric.
  Resolve and hash all 84 MLP projections before running.
- Freeze a group-disjoint fitting, validation, and test manifest before
  comparing methods. Give validation 20% of the processed FEVER examples
  (up to whole-group rounding) to match the published LASER calibration budget.
  Record the actual counts, grouping rule, seed, label coverage, and exact IDs.
  Use the same validation examples, scorer, and accuracy definition throughout.
- Verify what assessment data has already been used. Prefer an existing
  eligible assessment set if that avoids creating a new evaluation protocol
  and still permits a disjoint 20% validation split. Disclose prior exposure
  and describe any reused test as held out from this run's fitting and
  selection. Freeze test membership before fitting or search. Score only the
  final validation winners and shared dense baseline there.

## Methods

- Train independent [0, 1] gates, rank-1 LoRA, and rank-8 LoRA jointly across
  all 84 matrices. Keep the current gate mechanism, initialization, precision,
  and factorized training path. Use the existing PEFT adapter path with the
  declared rank and explicit alpha, scaling, and dropout. Preserve the same
  fitting data, batch construction, effective batch 128, sample order, seed,
  answer-only objective, and fixed optimizer-step ceiling across learned methods.
  Use 200 updates initially. Pin learning rates and the scheduler before
  fitting. Start from the established FEVER settings, declare rank-8 settings
  in advance, and record the provenance of any past tuning. Exclude new LR or
  seed sweeps from this ticket.
- Evaluate the dense base and each initialized method, at every 10 optimizer
  steps through step 100 and every 25 thereafter, including the ceiling.
  Use these measurements to track the incumbent and select the final model.
  Keep the declared training ceiling independent of intermediate scores. Record
  validation accuracy, answer CE, committed data exposure, and optimizer step.
- Run a single greedy LASER pass over every MLP matrix, starting at the last
  transformer block and moving backward, as in the paper's composition example.
  Freeze projection order within each block before scoring. Test retained
  fractions 0.01, 0.05, 0.1, 0.2, 0.6, 0.8, and 0.9 in ascending order. For
  each candidate, retain all earlier accepted edits, replace the current
  matrix with its rank approximation, and score on the full validation split.
  Commit the best rank if its accuracy strictly improves on the current
  model, using earliest evaluated rank to break candidate ties. Otherwise
  restore the current matrix and proceed. This is a Qwen/FEVER adaptation of
  the published greedy composition, with 588 trial evaluations in one pass.
- Parallelize independent rank trials for the current matrix if useful.
  Preserve logical candidate order for the primary compute curve. Finish
  selection and broadcast the accepted intervention before starting the next
  matrix. Prior trials depend on the preceding accept/reject decisions, so
  shuffled saved scores cannot simulate a different matrix traversal.
- Report resolved trainable parameter counts and initial accuracy for all
  methods. Verify frozen state, identical exposure for learned fits, finite
  updates, correct LASER rollback and recomposition, and final checkpoint
  reload and score reproduction.

## FLOP accounting and reporting

- Use **Cumulative fitting or search FLOPs** as the horizontal axis.
  Sum training forward, backward, and optimizer arithmetic for learned
  methods, including executed frozen operations. Use actual step workloads
  and model shapes, document how padding and token counts are handled, and
  use the same FLOP convention for all methods. Report mean FLOPs per
  optimizer step. Count LASER candidate construction and calibration
  scoring, and report mean FLOPs per candidate. Preserve incremental cost
  records for each update and candidate. State approximations and validate
  representative counts against hand calculations or a bounded profiler check.
- Exclude learned-method checkpoint evaluations and all final test scoring
  from the axis. Report one-time SVD setup, historical tuning, and observed wall
  time separately. Keep historical runs and their costs distinct from 039.
- Plot validation accuracy against cumulative compute with observed points
  and best-so-far staircases. Show the shared dense baseline, initialization
  scores, method labels with parameter counts, and LASER accepted edits.
  Compare on overlapping budgets without interpolating unseen wins, and
  report when a score threshold is unreached. Include matched final test
  accuracies and disclose single-fit and chosen-LASER-order limitations.
  Preserve machine-readable traces and a reproducible plotting command.
- Primary claim concerns complete fitting/search procedures on this task.
  LASER can accumulate hard removals while learned methods adapt soft
  parameters jointly. Avoid inferring an effect of optimizer choice alone.

## Execution and completion

Use the shared runners and locked environments. Start with CPU checks and a
bounded end-to-end smoke before full runs. Use only verified available GPUs
on BS1 and BS2, up to seven total. Verify host, device UUID, current occupancy,
and lease before each launch. Keep one worker per GPU, respect existing jobs,
and preserve immutable run pins, unique outputs, and failed attempts.
Finish with versioned data/plan manifests, code and checks, results, the figure,
a reproducible FLOP audit, and an unmerged feature PR. No new datasets, models,
inference studies, or broad tuning.

- [LASER paper, composition and Appendix E](https://proceedings.iclr.cc/paper_files/paper/2024/file/4c2092ec0b1370cce3fb5965ab255fae-Paper-Conference.pdf)
- [Upstream composition script](https://github.com/pratyushasharma/laser/blob/main/scripts/laser_compose.py)
- [Existing supervised gates](023-supervised-eight-task-gates.md) and [rank-1 LoRA](024-supervised-lora-baseline.md)

## Completion

All three learned fits and the full 588-candidate composed LASER run are
verified. See the [results, shared-budget figures, and reproduction audit](../experiments/fever-compute/README.md).

A follow-up on the same FEVER split completed one 200-update full fine-tuning
fit after three validation-only LR pilots. It reached 79.48% validation and
80.40% historical assessment at 3.194 fitting PFLOPs, with 0.966 PFLOPs of
separate tuning. See the [updated comparison](../experiments/fever-compute/README.md)
and [follow-up audit](../experiments/fever-compute/full-finetune-verification.json).
