# 015: Jointly learn gates in two matrices

**Status:** Complete; awaiting PR review. **Dependencies:** 011,
013 and 014; reuse 006–009.

Joint independent gates reach **843/2631 (32.04%)** validation answers correct;
joint cutoffs reach **566 (21.51%)**. Both improve CE and accuracy over their
unchanged separately learned pairs. All required scientific and tracking
verification passes; the test remains unscored.
See the [results, figures and gate RMSE](../experiments/gates/task-learning/joint/README.md),
[verification](../experiments/gates/task-learning/joint/verification.json) and
[artifact/source index](../experiments/gates/task-learning/joint/artifacts.json).

## Question

Can simultaneous optimization of gates in layer 26 `down_proj` and layer 27
`up_proj` improve performance beyond either single-matrix intervention and
beyond combining their separately learned gate values?

## Experiment

- Run both formulations separately: independent gates in both matrices, and
  learned cutoffs in both matrices. Keep all other parameters and the original
  singular values/vectors frozen. Do not introduce mixed formulations yet.
- Reuse the pinned Qwen model, shared CounterFact split, all 10,518 fitting
  prompts, answer-only cross-entropy, no regularization and the established
  scorer. Validation comprises the same 2,631 prompts.
- Start both matrices from the same standard initialization used for their
  single-matrix experiments, not the separately trained checkpoint pair:
  independent gates 0.9, or cutoff `0.9*(r+1)` with temperature 32 per matrix.
  Preserve each matrix's saved factor basis. Updating both parameter sets in
  each optimizer step is joint training, not alternating greedy search.
- Start with the established Adam LR 0.3, cosine schedule, effective batch 128,
  seeds 11/13/17 and an initial 1,000 updates per formulation. Finalize
  fitting-only stopping and checkpoint-selection rules before execution,
  informed by 013/014. No default GPU wall-clock cap is required. If fitting
  continues to improve, document a justified step-budget extension and its
  hypothesis. Explain changed settings or extra runs and coordinate GPU use.
- Select by fitting loss, then score validation. Compare, within each
  formulation: layer 26 alone, layer 27 alone, the unchanged pair from 014, and
  the jointly trained pair. Include base and the LASER accuracy winner.
- Report training cost and examples/tokens processed alongside metrics. Joint
  training has more trainable parameters and the separately trained pair costs
  two fits; equal update counts alone do not imply equal total compute.

## Required verification and deliverables

- Verify exactly the declared two gate parameter sets are optimized and receive
  finite gradients/updates during learning, while all factors, biases and
  backbone weights remain unchanged. Apply the numerical fidelity policy to
  all-open and source/dense/factorized checks; accepted roundoff is not a blocker.
- Verify checkpoint/reload preserves both targets and reproduces the selected
  metrics. Retain initial, selected and final gate profiles for each matrix,
  fitting curves, validation loss/accuracy, compute/VRAM, source provenance and
  reproducible commands.
- Evaluate each jointly learned intervention alone by opening the other gate
  set, without retraining. This distinguishes standalone usefulness from
  usefulness conditional on the other intervention; it does not establish a
  semantic role for any component.
- Report whether joint learning beats each single model and the independently
  fitted combination, separately for loss and accuracy. Improvement is the
  hypothesis, not a guaranteed completion criterion. Correctly executed null
  or negative findings are valid outcomes; failed implementation verifications
  remain merge blockers.

Keep the historical matrix-selection caveat visible. The reused validation
split is held out from fitting but is not a new untouched confirmation after
these follow-ups. Final-test scoring remains a separate owner-directed decision
with configurations fixed beforehand.

## Out of scope

Additional matrices, exhaustive placement/composition search, mixed gate types,
larger models, new tasks, regularization and unreported budget escalation.
Creating this ticket does not launch training.
