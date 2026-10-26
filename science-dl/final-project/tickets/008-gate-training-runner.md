# 008: Build the gate-training runner

**Status:** Runner checks pass; awaiting review. The layer-27 reconstruction
discrepancy is diagnosed as finite-precision error with measured loss/prediction
effects; original threshold failures remain recorded.
See the
[runner interface](../GATE_TRAINING.md) and
[downstream verification report](../experiments/gates/verification-ticket008/README.md).
**Dependencies:** Merged 006 and 007. The runner is rebased on their merged
interfaces. The runner's bounded verification is complete; this PR is not merged.

## Goal

Use Hugging Face `transformers.Trainer` with minimal project-specific hooks to
train only spectral gates. Keep model patching, data preparation, objectives,
and evaluation independently reusable.

## Scope

- Accept the resolved target configuration from 006 and data manifests from 007.
  Use existing project-local uv dependencies and compatible pinned versions;
  add required training dependencies through uv rather than upgrading wholesale.
- Configure optimizer, learning rate, scheduler, microbatch size, gradient
  accumulation, training/shuffle seeds, and bounded step budget explicitly.
  Optimize only gate parameters. Use no weight decay on logits and no gate
  regularization in this initial implementation.
- For CounterFact, use ordinary causal cross-entropy on the unmasked answer
  tokens. Support the layer-output and full-model output-matching objectives
  needed by 010 through a small explicit objective interface.
- Verify loss normalization across unequal answer lengths and accumulated
  microbatches. Custom recovery losses must define their own reduction clearly.
- Start with single-GPU FP32 parity with the LASER reference. Preserve gradient
  flow through frozen layers; evaluation-only inference contexts must not wrap
  training. Record gradient-checkpointing and cache settings explicitly.
- Log losses, learning rate, gradient norms, gate/cutoff summaries, throughput,
  and peak memory using existing project conventions. Save exact run settings,
  software versions, dataset/target manifests, and immutable model revision.
- Save and restore gates plus the factors or validated factor artifacts required
  to reconstruct them. Include optimizer, scheduler, RNG, step, and data-order
  state for resuming. Avoid saving another full frozen backbone at every step.
- Expose a hook for 009's validation metrics and explicit checkpoint-selection
  rule; keep generation scoring out of the optimization loop implementation.

## Completion criteria

- A bounded smoke run gives finite gradients and gate updates for both
  formulations, with frozen parameters/factors unchanged.
- Save/reload reproduces outputs. A deterministic interrupted/resumed fixture
  matches uninterrupted training within a documented tolerance, including
  accumulated-step and data-position handling.
- Accumulated and equivalent unsplit-batch losses/gradients agree on a small
  deterministic fixture. Do not retain full-vocabulary evaluation logits
  unnecessarily.
- Document runnable commands and the interface needed by 010/011; measure the
  actual short-run memory/throughput before recommending larger budgets.

## Out of scope

Regularization, custom kernels, distributed training, automatic hyperparameter
search, and longer research runs. Completing the runner does not establish
task improvement.
