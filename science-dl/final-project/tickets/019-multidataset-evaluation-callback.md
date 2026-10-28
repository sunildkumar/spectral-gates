# 019: Track per-task and aggregate evaluation during gate training

**Status:** Implemented and verified; awaiting PR review (unmerged).
**Dependencies:** 018 merged into `main` through
`ce0b55da1a2c452986a2e23614eb3eab8d4ff66b`, including 016's callback and
017's scorers/data contracts. Original verification retains reviewed 018 head
`e69a25a744bd9b39227a7aba1362582f67672205` as execution provenance.
**Evidence:** [API/config/output guide](../MULTIDATASET_EVALUATION.md) and
[CPU/GPU verification, cost profile and figures](../experiments/multidataset-evaluation/README.md).
All 378 CPU tests and 11 subtests pass; pretrained subset callback/standalone
metrics match exactly. No scientific gate training was run. GPU 0 is released;
GPU 1 was unused. Downstream results remain diagnostic for 020.

## Goal

Extend 016's reusable callback so a training run reports its LM validation loss,
all downstream task scores and a fixed aggregate relative to the base model.
Do not create one training stack or callback implementation per dataset.

## Callback contract

- Accept the frozen suite/protocol manifest, evaluator registry, baseline artifact
  identity, output locations and configurable evaluation cadence. Work with
  single-target, two-target and all-MLP models and their resumed active handles.
- Support LM validation and the downstream suite on separately configurable
  intervals. Default to step 0, every 100 optimizer updates and the final state,
  avoiding duplicate final events; also evaluate the reloaded selected model.
  Profile evaluation cost and declare any slower suite cadence before training.
- Report each task's primary and secondary metrics, count/coverage, absolute
  score and baseline delta; compute 018's macro task score and macro delta with
  exactly its frozen task membership/weights. Emit LM token-mean CE/perplexity
  separately. Never pool raw losses across tasks or call MC2 accuracy.
- Baseline reuse requires matching dataset/prompt/scoring and model/runtime
  identities. Score/label protocol variants separately; do not double-count
  TruthfulQA. If a task fails, mark the event incomplete and leave the full-suite
  aggregate unavailable rather than logging a misleading partial average.
- Log to W&B and durable local records with optimizer step, protocol/baseline
  hashes, evaluated checkpoint/gate identity, duration and coverage. Retain
  compact per-example evidence or hashed external artifact references. Produce
  per-task and aggregate curves, including regressions rather than only wins.
- Preserve training modes, RNG and data position; make no optimizer updates or
  persistent weight changes. Preserve prior events across resume and handle
  interrupted evaluations without overwriting evidence or silently skipping
  unfinished work. Reuse 016's implementation and 009's scoring semantics.

## Verification and deliverables

Use meaningful small CPU integration fixtures for multiple scorers, masking,
aggregation, baseline mismatch rejection, incomplete suites, resume, and
unchanged training state. Exercise a small pretrained smoke evaluation after
an explicit GPU handoff, comparing callback metrics with standalone scoring.
This is machinery verification, not a new scientific training run.

Document configuration and output schema with a runnable example. Selection and
stopping in the generic-text experiment use **LM validation loss only**;
downstream scores are diagnostic. Do not tune sampling, prompts, mixture weights,
learning rates or checkpoints using this callback's downstream results.

Out of scope: a new benchmark framework, dataset changes after baseline freezing,
full gate training, test-driven selection and hiding failed required checks.
