# 012: Bounded single-matrix gate-training pilot

**Status:** Superseded by ticket 011's owner-authorized full-fitting experiments;
no duplicate layer-26 pilot is planned. The original plan below is retained for
context. See [011's accepted results](011-one-batch-task-learning.md) and the
[experiment report](../experiments/gates/task-learning/README.md).
The next experiments are [013](013-second-matrix-gate-learning.md),
[014](014-combine-independent-interventions.md) and
[015](015-joint-two-matrix-gate-learning.md).
**Original dependencies:** 011 reviewed; 006–009 implemented.

## Goal

Measure whether learned gates generalize beyond the tiny fitting batch and
whether a larger experiment is justified. Compare both formulations with the
base model and the recorded single-matrix LASER reference.
The first research experiment asks whether gradient-based learning can discover
useful interventions in a matrix where discrete rank search already found one.

## Scope

- Use the shared CounterFact fitting/validation manifest and selected matrix
  from the preceding checks. Preserve the base checkpoint, frozen original
  spectrum, prompt format, and scoring protocol across methods.
- Initially use zero-based layer 26 `down_proj`, following ticket 011, and its
  fixed 60%-retained-rank LASER reference. Compare base, this same-matrix LASER
  intervention, learned cutoff, and independent gates on identical examples.
  Record the reference candidate ID and source run; do not confuse this
  loss-motivated reference with the sweep's accuracy-selected winner.
- Before execution, record fitting size, context limit, microbatch/accumulation,
  explicit initialization/temperature, seeds, optimizer/scheduler, evaluation
  frequency, checkpoint selection, and a finite step/GPU-hour budget.
  Start from 011's workable settings rather than a broad tuning sweep.
- Train independent and cutoff gates separately with answer-only cross-entropy
  and no regularization. Match data exposure and explain any budget differences.
- Use 009 for base/LASER comparisons and periodic learned-gate validation.
  Keep the historical LASER calibration-access caveat visible. Never call
  resubsetted validation scores an independently selected LASER baseline.
- Report fitting/validation losses and accuracy, gate trajectories, best versus
  final checkpoint behavior, throughput, peak allocated/reserved VRAM, and
  adaptation/evaluation costs. Include factorization/setup costs separately.
- Retain manifests, configurations, checkpoint references, and reproducible
  commands. Keep weights, datasets, and large artifacts outside ordinary Git.

## Completion criteria

- Produce a concise report for both gate formulations, including null or
  negative findings, possible overfitting, and any failed configurations.
- Report whether the learned cutoff finds a useful intervention and whether
  independent gates match or outperform the same-matrix LASER reference.
  Assess usefulness through validation loss and accuracy, not equality with
  the LASER gate pattern. Exact cutoff recovery is not required, and merely
  loading the known LASER intervention is not evidence of learning.
- Interpret loss and accuracy separately: the search contains interventions
  that improve one while worsening the other. Keep answer CE as the training
  objective and accuracy-first validation checkpoint selection from 009.
- Explain whether evidence supports a longer run, an initialization/objective
  change, or another selected matrix. Do not interpret gate patterns as
  established semantic roles.
- Test evaluation remains a separate owner-directed decision after configurations
  are fixed; do not repeatedly evaluate test data while refining the pilot.
- Review results before adding larger-model, multi-matrix, regularized, or broad
  hyperparameter-search tickets. Do not launch these automatically.

## Subsequent candidate, not an additional required run

Layer 27 `up_proj` retaining 80% rank (`layer27-up_proj-rho0.8`) is the completed
sweep's accuracy-selected winner: 23.5039% versus 19.8844% baseline calibration
accuracy, with CE 6.352504 versus 6.394129. It is a possible follow-up after
reviewing the first pilot, not a second mandatory matrix in this ticket.
Both candidates were identified on calibration data; neither establishes a
held-out benefit. See the [search report](../experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md)
and [loss/accuracy figures](../experiments/laser/figures/README.md).

## Out of scope

An exhaustive search, later model scales, distributed training, new tasks, and
claims of general superiority from a single selected matrix or pilot seed.
