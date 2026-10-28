# 021: Make supervised all-MLP training practical before scaling

**Status:** Implemented; verification complete, awaiting PR review.
**Dependencies:** Uses merged 016–019 at main `5754afd`; 020 remains separate.
The published 022 interface was inspected without importing its implementation.
[Exact dependency identities](../experiments/gates/supervised-audit/dependencies.json).

[Audit and evidence](../experiments/gates/supervised-audit/README.md) record both
bounded CounterFact pilots, approximately 1.8× optimizer throughput from
microbatch 16, validation-score selection/patience and cheaper checkpoint
cadence. Both selected reload and resumed-update checks pass. The cutoff pilot
stops on score plateau at step 147; independent reaches its two-epoch ceiling.
The [shared adapter contract](../SUPERVISED_TRAINING.md) includes a separate
supervised CE tie-break, with resolved exposure policies for all eight tasks.
Physical GPU 1 is released; the eight-task campaign was not launched.

## Goal and evidence

Review and make the smallest useful improvements to single-dataset supervised
training before running the same experiment across eight tasks. Target research
throughput and sensible stopping, not production-level optimization.

The initial audit found that 016 deliberately selected and stopped on full-fitting
CE. Independent validation accuracy peaked at 51.50% at step 100, while the
fitting-selected step 1500 scored 48.19%; validation CE rose from its early
2.4464 minimum to 3.7945. Continued optimization followed that declared policy,
but the policy is unsuitable for avoiding long overfitting tails in the next
campaign. Preserve the original results and selection labels.

## Review and minimal implementation

- Inspect the shared Trainer, all-MLP runner, collator, evaluator, checkpoints
  and callback ordering. Keep a single training stack. The current driver is
  CounterFact-specific; define a small task interface for data, supervised
  targets, primary validation score and loss, rather than copying eight runners.
- Keep Qwen3-0.6B Base, all 84 MLP projections, both attenuation formulations,
  frozen original factors/backbone, current near-open starts and no regularizer.
  Do not add amplification or change the numerical precision silently.
- Profile the existing microbatch and one feasible larger microbatch with the
  same effective batch and valid-target normalization. Measure steady-state
  optimizer throughput, memory and GPU utilization, separating training from
  tokenization, validation generation/loss, checkpoint I/O and integrity hashes.
  Memory headroom alone does not establish poor utilization. Reuse prepared
  inputs and remove demonstrated waste; do not require AMP, compilation or
  distributed infrastructure without an observed need.
- Use **task validation**, rather than fitting loss, to select and stop new
  supervised runs. Declare the primary-score ordering, CE tie-break and earliest
  exact tie. TruthfulQA MC2 is a score, not classification accuracy. The FineWeb
  experiment retains its separate LM-only policy.
- Define evaluation cadence, initial budget, grace period, meaningful improvement
  thresholds and patience in fitting-data exposure/epochs, resolving them into
  steps for each dataset. Do not inherit a universal 100-step cadence or minimum
  300 updates for tiny datasets. Measure early enough to detect an early peak.
  Persist best/patience state through resume. Specify whether CE or score drives
  patience and how conflicting score/loss trends are handled before execution.
- Permit practical bounded LR pilots using fitting/selection-validation data,
  separately for the two formulations if needed. Stability alone is not evidence
  of a good LR. No assessment-based tuning, automatic horizon extensions, or
  long tails justified only by falling training loss.
- Separate frequent selection measurements from expensive full fitting/generation
  diagnostics. Do not evaluate the whole transfer suite at every training event.
  Retain initial/final/selected-reload checks and report evaluation overhead.

## Verification and deliverables

After resource allocation, use a bounded CounterFact pilot for each formulation
with the existing fitting/validation groups; label this as procedure development,
not a fresh held-out result. Show correct selection and stopping, data/optimizer
continuity, partial-window normalization, frozen state and checkpoint reload.
Use small controlled callback fixtures to verify a plateau stops promptly and
real improvement resets patience; do not waste GPU updates manufacturing a tail.

Deliver a concise audit, measured throughput/cadence comparison, minimal shared
runner changes, reproducible configuration and a recommended supervised policy
for 023. State remaining uncertainties. A positive task gain is not an acceptance
criterion; unresolved required machinery checks are merge blockers. Profiled
improvements must preserve the objective and accepted numerical-fidelity policy.

Planning and the initial audit allocate no GPUs. Do not alter an environment
used by another job, impose arbitrary GPU-hour caps, rewrite historical executed
sources, or launch the eight-task campaign from this ticket.
