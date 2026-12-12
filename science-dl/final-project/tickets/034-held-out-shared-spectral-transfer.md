# 034: Test whether shared spectral components help held-out tasks

**Status:** Median fold run started on Floodcity GPU 0. See the
[execution record](../experiments/held-out-spectral-transfer/README.md). **Dependencies:** Reviewed [033](033-shared-spectral-components.md)
artifacts and the frozen common-transfer evaluation from [025](025-cross-task-transfer.md).

## Question and intervention

Does agreement among task-trained independent gates help predict which
components can be attenuated on a held-out task?

Use the same frozen Qwen3-0.6B backbone and run one fold for each of the eight
tasks. In each fold, form an intervention using only the other seven tasks.
A proposed rule is to use the median of the seven positive decreases from
initialization, treating an unchanged gate or an increase as zero, then
subtract that median from the all-open gate. A coordinate with zero median
stays open. Freeze the rule, rank bands, evaluation configuration, and
control seeds and count before scoring. Exclude the destination checkpoint
and its scores from all choices. Include a predeclared sensitivity check
that excludes a donor sharing destination inputs, such as the other Bios task.

## Comparisons and readout

- Compare with the untouched dense base, a factorized all-open control, the
  full donor-task interventions, and a random-placement control that shuffles
  the same attenuation values within each matrix and rank band. Report the
  resulting singular-value-weighted perturbation norms. If those norms differ
  materially, interpret the random comparison with that limitation or add a
  predeclared norm-matched control.
- Score all interventions on the same frozen destination groups with the same
  prompts, scorer, and evaluation settings. Use the revised question-macro T/F
  metric for TruthfulQA and preserve legacy MC2 results separately. Reuse a
  baseline or donor score only when its checkpoint, assessment, and execution
  profile match. Disclose prior assessment monitoring and any task overlap.
- Report each destination's consensus score, paired delta versus base, and
  paired delta versus the average matched random control. Show the spread
  across random placements and the donor comparators alongside the equal-task
  average. Use paired assessment-group uncertainty within tasks and report
  any regressions. The eight folds share donors and do not establish
  independent replication across tasks or seeds.

## Completion evidence

Archive the frozen fold manifests, intervention and control hashes, validation
of donor exclusion and matched controls, raw group scores, paired summaries,
and a short report including null or negative outcomes. Verify frozen backbone
integrity, all-open reconstruction, complete coverage, and assessment
arithmetic. Scope is evaluation of fixed interventions at 0.6B. Retraining,
larger models, sign reversal, and amplification are out of scope.
