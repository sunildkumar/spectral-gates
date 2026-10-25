# 011: Demonstrate one-batch CounterFact learning

**Status:** Planned. **Dependencies:** 007–009 implemented and 010 reviewed.

## Goal

Exercise the intended answer-only task objective on a fixed tiny batch after
known-target recovery works. Diagnose whether gates in one selected matrix can
reduce task loss; do not demand unconstrained model memorization.

## Scope

- Use 007's saved 16–32-example fitting subset. Repeat this same batch rather
  than sampling new examples at every step; use accumulation if memory requires.
- Select a single matrix using calibration evidence, never test performance.
  Record how it was selected and whether its selection used the later
  validation examples. Prefer a promising matrix from the current LASER search.
- Train each formulation separately with a frozen backbone, original (not
  doubled) singular values, and explicit nonsaturated initialization and
  temperature. Record all seeds and initialization settings.
- Use answer-only cross-entropy without regularization. Set a bounded step
  budget and a small declared learning-rate diagnostic plan before execution.
- Track fitting loss, fitting generation accuracy, gate/cutoff trajectories,
  gradient norms, parameter updates, and frozen-state integrity. Use 009's
  scoring and checkpoint format; no test evaluation is needed.

## Completion criteria

- Provide reproducible commands, initial/final metrics, curves, configurations,
  and checkpoints for both formulations.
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

Dataset-wide training, large hyperparameter sweeps, test-set selection,
regularization, and multi-matrix optimization experiments.
