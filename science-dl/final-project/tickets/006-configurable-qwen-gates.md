# 006: Configurable spectral-gate integration in Qwen

**Status:** Merged. Pretrained valid-token checks passed on the recorded targets;
the padding-only logit discrepancy is accepted for the masked objectives described
below. See the [usage guide](../QWEN_GATES.md) and
[reconstruction results](../experiments/qwen-gates/README.md).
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
  outputs, and full-model logits at valid token positions within predefined,
  reported tolerances, or document an accepted roundoff discrepancy under the
  [numerical fidelity policy](../AGENTS.md#numerical-fidelity-allows-documented-roundoff).
  Also report all-position errors, including padding; apply the masking-based
  acceptance decision below to padding-only discrepancies.
  This is a fixed diagnostic, not an initialization requiring infinite logits.
- Compare the unmodified and reconstructed model on the same fixed token inputs.
  Check attention masks and padding as well as ordinary inputs.
- With each learned formulation, backward reaches only declared gate parameters;
  an optimizer step preserves every frozen parameter and factor.
- Provide small automated configuration/integration checks and a bounded
  pretrained-model verification command/report. Record precision and SVD errors.

## Accepted numerical limitation: masked right-padding logits

The padding-only discrepancy is nonblocking for the current training and
evaluation paths. The pretrained check found 881 logit
elements outside the original all-position threshold, with maximum absolute
difference `2.89e-4`. Every violation occurred at a right-padding position;
all valid-token logits, selected weights, and projection outputs passed.

The justification is that these padded outputs do not contribute to the intended
objectives:

- [The answer-only collator](../gate_data.py) sets padding labels to `-100` and
  supplies an attention mask. Its answer-loss helper evaluates only the actual
  answer tokens, excluding padded positions.
- [The shared LASER evaluator](../vendor/laser/src/intervention_qwen3_counterfact.py)
  crops answer-loss inputs/logits to each example's real sequence length and uses
  left padding with attention masks for generation. The left-padding numerical
  check passed.
- Ticket 010's output-matching objective must likewise reduce over valid token
  positions only. Attention masking does not force padding-query logits to zero;
  the loss mask/reduction must explicitly exclude them.

Dense reconstruction from the same SVD factors also exhibits the padding-only
discrepancy, while dense and factorized execution agree within the original
tolerance. This supports a finite-precision reconstruction effect rather than
a defect unique to the factorized gate path.

Acceptance therefore uses the existing logit threshold at valid token positions,
while retaining all-position errors as diagnostics. The raw report's strict
`passed: false` and the CLI's strict failure remain unchanged as the record of
that check. This is an explicit acceptance-rule refinement, not a larger
numerical tolerance. This historical decision is not a blanket rule that every
valid-token tolerance violation blocks progress: subsequent discrepancies must
be assessed under the project's numerical fidelity policy. Any future objective
or generation path that consumes right-padding logits requires fresh review.

See the [GPU report and masking decision](../QWEN_GATES.md#acceptance-decision-masked-padding)
for the measured results and their limits.

## Out of scope

Training experiments, dataset splitting, attention interventions, distributed
training, mixed-precision optimization, and broad infrastructure abstractions.
