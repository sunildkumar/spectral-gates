# 014: Combine separately learned interventions without retraining

**Status:** Complete; awaiting PR review. **Dependencies:** Reviewed results and selected checkpoints
from 011 and 013; reuse 006/009.

## Outcome

Both unchanged pairs improve validation CE and accuracy over either single:
31.13% for independent gates and 21.02% for cutoffs. All required checks pass.
See the [results and scope caveat](../experiments/gates/task-learning/composition/README.md),
[verification and commands](../experiments/gates/task-learning/composition/DETAILS.md),
and [saved artifacts for 015](../experiments/gates/task-learning/composition/artifacts.json).

## Question

Do useful interventions learned separately in layer 26 `down_proj` and layer 27
`up_proj` remain useful when installed together? This measures composition
without adaptation and supplies the reference for joint optimization in 015.

## Experiment

- Use the fitting-selected single-matrix checkpoints fixed by 011 and 013.
  Record the exact checkpoint hashes, target paths, model revision, factors,
  formulation, cutoff temperature and gate values before evaluation.
- Evaluate **two** combinations: independent gates at both targets, and learned
  cutoffs at both targets. Do not mix formulations, search checkpoint pairs,
  threshold gates or alter the learned values.
- Install both interventions in one model using the existing multi-target
  interface. Each checkpoint's parameters were fitted with the other matrix
  unmodified; combining them here makes no optimizer updates. This is not a
  sequential application that overwrites the first intervention when loading
  the second.
- On the same fitting and validation partitions as 011/013, compare base, each
  single intervention alone, and the combined pair for each formulation.
  Include the original LASER accuracy winner as a common reference. Reuse
  existing reference measurements only when dataset, scorer, revision and
  numerical settings match; otherwise rescore them consistently.
- Keep answer-only loss and generation accuracy separate. Report deltas from
  each single intervention and from the better single result for each metric;
  do not assume accuracy gains add arithmetically.

## Required verification and deliverables

- Verify the combined model contains exactly the two intended targets and
  preserves both checkpoints' factors and learned gate values. Check the base
  remains frozen and is restored after evaluation. Save/reload the combined
  checkpoint and reproduce its results.
- Check that opening/removing one intervention recovers the corresponding
  single-intervention behavior, within the accepted numerical policy. This
  guards against accidental replacement or loss of one target during assembly.
- No training, calibration, validation-driven selection or parameter adjustment
  is permitted in this ticket. Declare the checkpoint/partition evaluation list
  before running; no default GPU wall-clock cap is required. Coordinate GPU use.
- Provide the comparison table, a compact accuracy/loss figure, exact example
  coverage, configurations, source identities, checkpoint lineage and commands.
  Describe whether composition improves, preserves or harms performance.
- A verified negative interaction is a completed scientific result, not a reason
  to tune the pair until it wins. Loading, masking, freezing or scoring defects
  remain verification failures and merge blockers.

Retain the historical matrix-selection caveat. The validation partition remains
held out from gate fitting; the reserved test is not scored in this ticket.
Review the result before proceeding to 015; negative interaction may be useful
motivation for joint training, but does not automatically authorize it.

## Out of scope

Optimizer updates, new single-matrix fits, mixed-formulation pairs, greedy
composition searches and test-driven decisions. Creating this ticket does not
launch an evaluation or allocate a GPU.
