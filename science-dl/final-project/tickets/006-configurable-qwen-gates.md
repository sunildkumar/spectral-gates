# 006: Configurable spectral-gate integration in Qwen

**Status:** Implementation prepared for review; owner-authorized pretrained GPU-0
verification passed valid-token checks but failed the strict all-position logit
tolerance at right-padding positions. Numerical review remains open; tolerances
are unchanged. See [interface and validation](../QWEN_GATES.md).
**Dependencies:** 002 and passing 003.

## Goal

Replace explicitly selected Qwen3-0.6B Base projections with the existing
`SpectralLinear`, supporting both gate formulations. Establish a reusable target
configuration now, while keeping the first learning experiment to one matrix.

## Scope

- Define a declarative configuration containing transformer layer indices,
  projection names, formulation, and explicit initialization/temperature.
  Support several targets and per-target settings without editing model code.
- Initially support `gate_proj`, `up_proj`, and `down_proj`. Separate target
  resolution, validation, and replacement so later attention support does not
  require redesigning the configuration or training runner. Do not implement
  arbitrary architecture plugins or attention support in this ticket.
- Resolve configuration to an ordered list of exact module paths. Reject invalid,
  duplicate, overlapping, or empty selections before replacement; record paths,
  shapes, formulation, and trainable parameter counts in a serializable manifest.
- Freeze the backbone, factors, and biases; only declared gate parameters are
  trainable. Reuse the existing module and checkpoint conventions.
- Use the immutable model/tokenizer revision and numerical settings of the
  selected LASER run for the initial comparison. Reuse its validated full reduced
  FP32 SVD procedure (`gesvd` on CUDA), checking reconstruction before replacement.
  Supplied factors must be reusable for recovery fixtures without another SVD.
- Document the interface that 008/009 use to construct and restore a gated model.
  Record enough factor provenance to avoid silently changing spectral coordinates
  between training, checkpoint restoration, and LASER comparisons.

## Completion criteria

- Single- and multiple-matrix configurations resolve and replace exactly the
  requested modules; invalid configurations fail with useful errors.
- A diagnostic all-one gate override reconstructs selected weights, layer
  outputs, and full-model logits within predefined, reported tolerances.
  This is a fixed diagnostic, not an initialization requiring infinite logits.
- Compare the unmodified and reconstructed model on the same fixed token inputs.
  Check attention masks and padding as well as ordinary inputs.
- With each learned formulation, backward reaches only declared gate parameters;
  an optimizer step preserves every frozen parameter and factor.
- Provide small automated configuration/integration checks and a bounded
  pretrained-model verification command/report. Record precision and SVD errors.

## Out of scope

Training experiments, dataset splitting, attention interventions, distributed
training, mixed-precision optimization, and broad infrastructure abstractions.
