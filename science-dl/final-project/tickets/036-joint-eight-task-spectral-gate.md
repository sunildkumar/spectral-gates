# 036: Train one shared spectral gate on all eight tasks

**Status:** Planned. **Models:** Qwen3-0.6B and Qwen3-1.7B Base.
**Dependencies:** Frozen task contracts (022/025), accepted model and factor
artifacts (023/028/030), and matched comparator reports.

## Question

How much specialist performance can one gate retain when trained on all eight
tasks? Run one full joint fit per model size. Freeze the backbone and its
ordered SVD factors. Use the size's existing independent-gate targets and
near-open initialization, with one trainable value in [0, 1] per component and
one gate vector shared by every task. Report the exact parameter count per size.

## Fitting and selection

- Use only the frozen fitting split of each task. Balance task exposure with a
  seeded schedule that assigns equal numbers of optimizer updates per task over
  each eight-update block. Sample without replacement within each task until
  its pool is exhausted, then reshuffle training examples. Record examples,
  repeats, and answer tokens per task.
- Preserve each task's prompts and answer-only loss, effective batch 128,
  and the model-specific qualified runtime and microbatch/accumulation. Freeze
  one learning rate per size using existing training and validation evidence.
  Before launch, pin the seed, update ceiling, validation cadence, patience,
  and training budget in optimizer updates and examples.
- Evaluate all eight frozen validation splits at each selection point. Select
  one checkpoint per size by the equal-task mean of the eight native primary
  validation scores on a 0–1 scale. Break ties by lower equal-task mean answer
  cross-entropy, then earlier step. Use question-macro normalized T/F
  probability for TruthfulQA. Assessment scores never enter selection.

## Verification and reporting

Compare the selected joint checkpoint on every common-transfer assessment
with the dense base, near-open initialization, and same-size same-task
independent gates. Include the held-out median from [034](034-held-out-shared-spectral-transfer.md)
at 0.6B. Include a 1.7B median only if independently available on the same
assessment contract. Report exposure differences between joint and specialist
fits and disclose prior assessment monitoring. Keep historical TruthfulQA MC2
separate from the T/F comparisons.

Verify role isolation, balanced schedule replay, frozen factors and backbone,
and exact reload of the selected gate. Archive the frozen plan and raw scores.
Report per-task scores and paired deltas with group-level uncertainty,
equal-task means, regressions, and compute. Reuse comparator scores only when
the model, assessment identity, and scoring profile match.
