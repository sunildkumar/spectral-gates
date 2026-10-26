# 009: Shared evaluation for base, LASER, and learned gates

**Status:** Implemented; awaiting PR review. **Dependencies:** 006, 007, and the existing LASER evaluator.

The [evaluation guide](../GATE_EVALUATION.md) documents the common API, output
schema, standalone commands, and ticket-008 callable. The
[verification record](../experiments/gate-evaluation/README.md) reports CPU
fixtures, exact original-evaluator and saved-gate parity on 24 diagnostic plus
24 validation examples, preserved padding-only numerical failures, and GPU release.

## Goal

Provide one independently runnable evaluation entry point: given an explicit
dataset partition and a base model, LASER intervention, or learned-gate
checkpoint, produce comparable loss and generation-accuracy results.

## Scope

- Reuse ticket 001's CounterFact evaluator and scoring semantics rather than
  creating another interpretation of correctness. Preserve raw prompts, greedy
  completion, the agreed 10-new-token limit and minimum, normalization,
  completion-only primary accuracy, and diagnostic prompt-plus-completion score.
- Report token-weighted and example-weighted answer cross-entropy, example/token
  counts, and per-example completions/losses with stable example IDs.
- Accept 007's manifest and named partition explicitly. Evaluate all methods on
  exactly those IDs, with matching checkpoint/tokenizer revisions and numerical
  settings. Support the selected single-matrix LASER intervention and base model.
- Save common result metadata identifying the intervention, gate checkpoint,
  dataset/split digest, scoring configuration, precision, and software version.
  Include gate/cutoff summaries where relevant.
- Allow 008 to invoke validation periodically. Select checkpoints by validation
  primary accuracy, then token-weighted answer loss, with a documented stable
  final tie-breaker. Restore the previous training mode after evaluation.
- Make final test evaluation a separate explicit command, never an automatic
  side effect of training or checkpoint selection. Do not rerun the LASER sweep.
- If saved LASER calibration predictions are reused, subset them by exact IDs
  and validate matching settings. Preserve 007's caveat about prior calibration
  access; resubsetting does not undo the original selection.

## Completion criteria

- Base-model evaluation agrees with the existing evaluator on a fixed small
  subset within documented numerical tolerance; a fixed LASER intervention also
  agrees. Gate checkpoint loading reproduces the corresponding in-memory model.
- All three methods emit the same result schema on identical examples.
- Trainer validation returns the metrics needed for checkpoint selection without
  retaining unnecessary full-vocabulary logits or changing trainable parameters.
- Tests exercise dispatch, partition enforcement, scoring reuse, and checkpoint
  selection using small fixtures. A bounded real-model comparison is documented.

## Out of scope

New benchmarks, metric redesign, another rank search, test-driven tuning, and
claims that historical LASER and gate-fitting budgets are identical.
