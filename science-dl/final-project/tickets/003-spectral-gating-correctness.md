# 003: Verify spectral gates in isolation

**Status:** Complete; independent correctness checks merged.
**Dependencies:** Interface and implementation from 002.

See [the module validation documentation](../SPECTRAL_GATING.md#validation-and-ci)
and `tests/test_spectral_gating_correctness.py` for the implemented audit.

## Goal

Establish mathematical and implementation correctness on small synthetic matrices
before interpreting any learning experiment. These are necessary numerical tests,
not evidence that spectral suppression improves task performance.

## Required checks

- Full reconstruction: explicitly using an all-one gate vector reconstructs the
  original linear outputs within documented numerical tolerance. This is a
  reference calculation; finite sigmoid parameters cannot produce exact ones.
- Independent-gate fixture: if `W_ref = U diag(s) V.T`, use fixed factors with
  doubled singular values. At `a_i = 0`, gates are exactly 0.5 and
  `U diag(2 * s * g) V.T` reconstructs `W_ref`. Leave bias unchanged.
- Cutoff fixture: choose a known interior cutoff and fixed temperature, generate
  reference outputs using that gate, and verify matching parameters reproduce
  them. Do not expect a cutoff gate to represent a constant 0.5 vector.
- Compare forward outputs and gate gradients with an explicit reconstructed-weight
  reference; use a finite-difference or PyTorch gradient check on tiny float64 inputs.
- Verify gate bounds and cutoff monotonicity with component index. Verify an
  optimizer step changes gate parameters but not frozen factors or bias.
- Exercise rectangular matrices, bias/no bias, batched inputs, and checkpoint
  round trips. Use deterministic seeds and explicit tolerances.

## Completion criteria

A fast, CPU-runnable test command passes without MNIST, model downloads, or a GPU.
Failures identify the broken property. Tests should detect orientation errors,
incorrect indexing, detached gate gradients, and accidental backbone updates.

## Interpretation limits

Zero singular values make their gates unidentifiable. Use a well-conditioned,
full-rank synthetic fixture for tests that require identifying every gate. Exact
forward reconstruction does not establish that an optimizer can recover gates;
that learning check belongs to 005.
