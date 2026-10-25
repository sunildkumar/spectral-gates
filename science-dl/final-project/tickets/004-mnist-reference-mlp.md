# 004: Train a small MNIST reference MLP

**Status:** Complete; implementation and reference training run merged. See
[run report and agreed settings](../MNIST_REFERENCE.md). **Dependencies:** None.

## Goal

Create a small, reproducible trained reference network for controlled gate
recovery. Call its weights the trained reference, not a globally optimal solution.

## Scope

- Train a small MLP using MNIST and standard classification cross-entropy.
  Keep the architecture simple, with at least one explicitly named rectangular
  linear layer that 005 can replace. Avoid dropout and other stochastic layers
  that complicate reference-output comparisons.
- Define train/validation partitions from the training data and reserve the
  official test set for final evaluation. Record preprocessing and random seeds.
- Save the model configuration, checkpoint, training settings, learning curves,
  and held-out loss/accuracy. Agree on checkpoint loading and the target-layer
  name with the module/recovery work before implementation.
- Keep the runner small and dataset files outside ordinary Git. Document retrieval
  and storage, and manage dependencies with uv.

## Completion criteria

- One documented command trains and saves the reference; another reloads and
  evaluates it without retraining.
- Validation performance demonstrates a learned classifier rather than chance
  behavior. Fix the training budget and adequacy criterion before the run; there
  is no requirement to reach state-of-the-art accuracy.
- Repeated inference on the frozen checkpoint is deterministic under the recorded
  settings, and 005 can obtain inputs and outputs for the selected linear layer.

## Out of scope

Gates, spectral pruning, architecture search, extensive hyperparameter tuning,
and attempting to prove that LASER improves MNIST accuracy.
