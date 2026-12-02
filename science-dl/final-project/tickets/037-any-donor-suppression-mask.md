# 037: Evaluate a shared mask from any donor's near-zero gates

**Status:** Planned. **Model:** Qwen3-0.6B Base.
**Dependencies:** Accepted [033](033-shared-spectral-components.md) gate archive
and [034](034-held-out-shared-spectral-transfer.md) assessment contract.

## Question and fixed mask

Can we remove a spectral component across tasks if at least one trained gate
strongly suppresses it? In the shared ordered SVD basis, set a component's
gate to 0 if any eligible donor's final gate is strictly below 0.1, and to 1
otherwise. Apply the mask to the frozen base. Freeze the threshold and donors
before scoring. The eight-task archive gives a union of 10,069 out of 86,016
components (11.71%). Verify that count against the pinned archive.

- **All-task mask:** Form the union from all eight checkpoints and score it on
  all eight assessment splits. The donor set includes each destination.
- **Held-out masks:** Form a fresh union from the other seven checkpoints for
  each target task. Verify destination exclusion when constructing each mask.

## Controls and evidence

Compare with the dense base and factorized all-open control for both settings.
For each evaluated mask, use four predeclared random masks with the same
number of zeros per matrix and rank band. Record singular-value-weighted
perturbation norms and disclose any material differences. Include the
held-out median for the held-out setting and the same-task gate as a
task-trained reference wherever assessment and scoring identities match.

Verify binary values, mask reproducibility, exact donor and factor identities,
matched control counts, restored source weights, and complete assessment
coverage. Publish per-task scores and paired differences against base and
the random-control mean, with group-level uncertainty. Report the all-task
and held-out results separately. Reuse frozen task metrics, including
TruthfulQA's question-macro T/F probability. No training is needed.
