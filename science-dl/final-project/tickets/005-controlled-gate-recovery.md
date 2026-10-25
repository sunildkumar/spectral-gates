# 005: Recover known spectral gate targets

**Status:** Complete; implementation and controlled recovery results merged. See
[the run report and protocol](../GATE_RECOVERY.md).
**Dependencies:** 002, passing 003, and the reference from 004.

## Goal

Show that optimizing only gate parameters can recover a known spectral
intervention and useful model behavior. Use targets inside the gate family's
representable range, rather than requiring sigmoid gates to reach exactly one.

## Independent-gate recovery

For one reference MLP weight matrix `W_ref = U diag(s) V.T`, build a replacement
with doubled frozen singular values:

```text
W_tilde(g) = U diag(2 * s * g) V.T
```

The known target is `g_i = 0.5` for every component, equivalently `a_i = 0`.
Keep the reference bias and every other model parameter frozen.

- Initialize gates away from 0.5 and record the resulting output error and
  classification performance. Check that the chosen layer/initialization creates
  a measurable perturbation before treating recovery as informative.
- First optimize a layer-output reconstruction loss against frozen reference
  outputs. On a well-conditioned full-rank fixture and inputs spanning its input
  space, verify recovery toward 0.5 for nonzero singular components.
- Then run the same controlled construction inside the MNIST MLP and measure
  recovery of layer outputs and held-out classification behavior. Parameter
  recovery on MNIST inputs may be nonunique; report rather than conceal that.
- Separately use MNIST classification cross-entropy to check behavior recovery
  under the intended task objective. It need not recover the exact gate vector.

## Cutoff-gate recovery

Use a different, representable target: a known interior cutoff and fixed positive
temperature. Generate frozen reference outputs with that cutoff, initialize a
different cutoff, and optimize only its parameter using output reconstruction.
Verify recovery toward the target cutoff and its gate/output pattern, first on
synthetic inputs and then using the MNIST reference network.

The cutoff reference can change the trained MLP's predictions; the target here is
the known cutoff-modified network, not a claim of recovering original accuracy.
Do not apply the constant-0.5 target to this formulation.

## Completion criteria

- Report initialization, target, final gates/cutoff, reconstruction loss, and
  classification loss/accuracy where applicable, with recovery curves.
- Fix numerical tolerances, convergence criteria, and a bounded training budget
  before the runs; include more than one deterministic initialization.
- Verify that backbone weights, SVD factors, and biases remain unchanged.
- Clearly distinguish exact parameter recovery, output recovery, and task
  performance recovery. Explain saturation or identifiability issues if recovery
  fails; do not silently change the target until a run succeeds.
- Save configurations, gate checkpoints, and a short result report with
  reproducible commands. Share the minimal evaluation machinery from 004.

## Out of scope

Regularization-driven attenuation, beating the original MNIST model, proving
spectral components have semantic roles, language-model integration, and later
research experiments. Successful recovery validates the machinery, not the
hypothesis that learned suppression beats LASER.
