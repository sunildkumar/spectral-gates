# 011: Demonstrate one-batch CounterFact learning

**Status:** Complete — owner accepted the proof-of-learning outcome. Independent
gates reach 681/2631 validation answers correct (25.88%), versus 571/2631
(21.70%) for the original LASER accuracy-search winner on the same prompts.
This supports learning a more useful intervention on this validation subset;
the final test remains unscored. PR merge approval is separate.
See the [matched comparison](../experiments/gates/task-learning/README.md#comparison-with-the-laser-search-winner).

The selected independent-gate winner is **Run 3 (`run03-lr03`), step 1,000**:
Adam initial LR 0.3, initial gates 0.9, fitting CE 5.332180722. Run 4 ties its
validation accuracy but has slightly higher fitting loss; selection uses fitting
loss only. The full-data learned cutoff reaches 513.72 and CE 6.069934794 in
200 updates, matching the scanned loss basin.

The owner extended the initial 24-example diagnostic to all 10,518 fitting
prompts. The [experiment report](../experiments/gates/task-learning/README.md)
retains the original small-loss results, learning-rate and landscape diagnostics,
full-data extensions, commands and verification evidence. Strict FP32 flags
remain preserved with their documented acceptance under the
[numerical fidelity policy](../AGENTS.md#numerical-fidelity-allows-documented-roundoff).
Validation is disjoint from gate fitting but belongs to the historical LASER
matrix-selection calibration pool; final-test performance is unverified.

## Goal

Exercise the intended answer-only task objective on a fixed tiny batch after
known-target recovery works. Diagnose whether gates in one selected matrix can
reduce task loss; do not demand unconstrained model memorization.
Start where the completed LASER calibration search has already demonstrated
a useful rank reduction, so the learning check has a concrete reference.

## Scope

- Use 007's saved 16–32-example fitting subset. Repeat this same batch rather
  than sampling new examples at every step; use accumulation if memory requires.
- Use zero-based layer 26 `down_proj` as the initial task-learning target.
  Its LASER reference retains 60% rank (`layer26-down_proj-rho0.6`): calibration
  answer CE falls from 6.394129 to 6.124202 and accuracy rises from 19.8844%
  to 20.4851%. See the [completed search report](../experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md).
  This target aligns with the training loss; it is not the sweep's
  accuracy-selected winner. Record selection provenance and calibration access.
- Evaluate the base model and that fixed LASER intervention on the diagnostic
  subset alongside learned gates. The aggregate calibration gain need not
  recur on 24 examples; this is a fitting diagnostic, not a generalization test.
- Train each formulation separately with a frozen backbone, original (not
  doubled) singular values, and explicit nonsaturated initialization and
  temperature. Record all seeds and initialization settings.
- Use answer-only cross-entropy without regularization. Set a bounded step
  budget and a small declared learning-rate diagnostic plan before execution.
- Track fitting loss, fitting generation accuracy, gate/cutoff trajectories,
  gradient norms, parameter updates, and frozen-state integrity. Use 009's
  scoring and checkpoint format; no test evaluation is needed.

## Completion criteria

- Check all-open source, dense-SVD, and factorized behavior on the actual fitting
  inputs before training. Apply the [numerical fidelity policy](../AGENTS.md#numerical-fidelity-allows-documented-roundoff):
  explained harmless FP32 reconstruction differences are acceptable even when a
  strict elementwise check fails. Preserve the raw verdict and measured effects
  on task metrics; do not require exact equality or change precision solely to
  clear that flag. Unexplained or consequential errors still block training.
- Provide reproducible commands, initial/final metrics, curves, configurations,
  and checkpoints for both formulations.
- Ask whether the learned cutoff discovers useful attenuation and whether
  independent gates can match or improve on the fixed rank-cutoff reference.
  Report gate patterns alongside behavior, but do not require recovering the
  exact LASER cutoff or gate vector. A different pattern may be equally useful.
- Show whether fitting loss decreases beyond numerical noise, with finite
  gradients and gate updates and unchanged frozen parameters.
- Zero cross-entropy or perfect accuracy is not required: bounded gates in a
  fixed basis may not permit memorization. Fitting success is not generalization.
- If loss does not improve, investigate masking, gradient flow, initialization,
  saturation, and learning rate using the known-target checks. Report a bounded
  negative result rather than silently expanding the run.
- Review the evidence before proceeding to the larger pilot. A negative result
  may motivate a different matrix or initialization, not an automatic long run.

## Out of scope

The original scope excluded dataset-wide training; the owner subsequently
authorized the full-fitting extensions reported above. Large hyperparameter
sweeps, test-set selection, regularization, and multi-matrix optimization
experiments remain out of scope.
This target choice does not change ticket 010's known-target recovery fixtures
or ticket 008's integration smoke target.
