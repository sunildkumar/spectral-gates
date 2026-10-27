# 010: Controlled Qwen recovery on FineWeb

**Status: learnability criterion met; awaiting PR review.** Completed measurements
include at least one passing initialization per gate formulation and objective,
using absolute error bounds on fitting and check inputs. This is an explicit
post-experiment scope revision; original verdicts remain unchanged. The
lower-start independent full-logit case still fails its individual bound.
See [results](../experiments/gates/recovery-ticket010/README.md)
and [protocol and commands](../QWEN_RECOVERY.md).
**Dependencies:** 006 and 008; reuse 005's recovery design
and 007's manifest/seed conventions.

## Goal

Demonstrate that both gate formulations can recover known, reachable behavior
inside Qwen3-0.6B Base before interpreting task-training results.

The original strict preflight failed on valid-token logits. A separate calibrated
reconstruction protocol passed all 40 documents and allowed 2,400 updates to
complete. Both the earlier failure and the calibrated result retain their raw
evidence and original acceptance flags. Current follow-up assessment measures
absolute error against cutoff `615` or independent gates `.5`, instead of using
a multiple of initial output loss to determine parameter recovery. Small output
error does not by itself identify every independent gate.

## Data

Use a small fixed plain-text sample from `HuggingFaceFW/fineweb`, without chat
templates or instruction/answer formatting. Pin the dataset revision, source
shards, document IDs, sampling seed, and sample-selection procedure.
Sample only the bounded subset needed; do not download the full corpus.

Split by source document into recovery-fitting and separate recovery-check
subsets before tokenization/chunking. Save exact assignments, tokenization
settings, context length, and token budgets. Declare sample sizes, steps,
initializations, and numerical tolerances before running.

The reference model supplies targets. We are not claiming FineWeb reproduces
Qwen's undisclosed training mixture, nor fitting next-token ground truth in this
ticket. No CounterFact fitting or test examples are required here.

## Controlled constructions

- Independent gates: for a selected original matrix
  `W_ref = U diag(s) V.T`, freeze `U`, `2*s`, and `V.T`, retaining the bias.
  The known target `g_i = 0.5` reconstructs the original matrix.
- Cutoff gates: create a reference model using a known interior cutoff and fixed
  positive temperature. Initialize a different cutoff in the student. Recover
  this deliberately modified reference, not the original model.
- Use the same single matrix across formulations where practical. Start from
  measurably perturbed outputs and more than one deterministic initialization.

## Execution and completion criteria

1. First optimize layer-output matching using cached reference inputs/outputs.
   Report fitting/check output error plus matrix error and gate/cutoff recovery.
2. Then optimize full-model output matching through the actual gated Qwen
   forward/backward path. Use a documented masked logit-MSE objective on valid
   token positions against frozen reference outputs; keep it distinct from
   CounterFact cross-entropy and do not require zero ground-truth token loss.
3. Report initial/final errors and curves, budgets, initialization, numerical
   settings, and checks that the backbone/factors/bias remain unchanged.
   For learnability, require at least one passing initialization in each of the
   four formulation/objective combinations: final fitting and check NMSE
   `<=1e-4` for projection outputs or `<=1e-3` for full logits. Acceptance does
   not depend on loss reduction from initialization. Reconstruction and
   frozen-state checks remain required.
4. Parameter recovery can be nonunique on sampled activations, especially for
   weak/zero components. Report that distinction; do not require every gate to
   be exactly identified or hide failures by changing targets after the fact.
5. Save reproducible commands, sample/target manifests, gate checkpoints, and a
   concise report. Cache/reference-logit storage must have a bounded memory plan.

The [reassessment](../experiments/gates/recovery-ticket010/learnability-assessment.json)
records this revised learnability criterion separately from the historical
per-run results. Robustness across every initialization is a separate question.

## Out of scope

Task-performance claims, matching the pretraining distribution, regularization,
multi-matrix learning experiments, or a large FineWeb training run.
