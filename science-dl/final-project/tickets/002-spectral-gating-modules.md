# 002: Implement reusable spectral-gating modules

**Status:** Complete; implementation and smoke checks merged. **Dependencies:** None.

The owner approved the interface and explicit initialization in chat on October
23, 2026. See [the module documentation](../SPECTRAL_GATING.md) for constructors,
checkpoint convention, and smoke-test command. Ticket 003's independent numerical
audit and ticket 005's recovery experiments are also complete; see
[the recovery report](../GATE_RECOVERY.md).

## Goal

Implement a small PyTorch replacement for a linear layer, with no dependency on
Qwen or MNIST. Support both proposed gate formulations while keeping the original
singular values, singular vectors, and bias frozen.

## Scope

- For a linear weight matrix, compute its reduced SVD once and implement
  `W_tilde = U diag(s * g) V.T`, respecting PyTorch's linear-weight orientation.
- Independent gates: one unrestricted parameter per component, with
  `g_i = sigmoid(a_i)`.
- Cutoff gates: one unrestricted parameter per matrix, with
  `c = (r + 1) * sigmoid(b)` and `g_i = sigmoid((c - i) / T)` for indices
  `i = 1, ..., r` and a fixed positive temperature `T`.
- Preserve the original bias unchanged. Register frozen factors as buffers;
  expose only the gate parameters for optimization. Do not differentiate through SVD.
- Support rectangular layers, optional bias, explicit gate initialization, and
  inspecting the gate vector. Keep device/dtype movement and checkpoint saving
  compatible with normal PyTorch usage.
- Make it possible to construct the controlled doubled-spectrum fixture used in
  003/005, without adding a general intervention configuration framework.

## Completion criteria

- A documented minimal interface accepts an existing linear layer and a gate
  formulation; 003 can test it without loading any dataset or language model.
- Gate parameters, frozen factors, bias, and temperature are clearly separated.
- A saved/restored module reproduces its outputs and gate configuration.
- Code is readable and focused. Use project-local dependencies managed with uv.

## Out of scope

Transformer patching, model downloads, distributed training, custom kernels,
regularization, and dataset or experiment management. No performance claim is
required here; correctness is assessed in 003.
