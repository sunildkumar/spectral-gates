# 038: Evaluate a sparse majority-consensus gate on held-out tasks

**Status:** Planned. **Model:** Qwen3-0.6B Base.
**Dependencies:** Accepted [033](033-shared-spectral-components.md) archive and
the frozen [034](034-held-out-shared-spectral-transfer.md) fold/evaluation setup.

## Question and fixed rule

Does retaining only widely shared, measurable decreases preserve transfer
gains and reduce regressions relative to the full held-out median?

For each target task, use its seven eligible donor checkpoints in the same
ordered SVD basis. Compute each donor's decrease as its saved initial gate
minus its selected gate. A donor votes for a coordinate when the decrease
is at least 0.05. Keep a coordinate only when at least four donors vote for
it. Set its gate to one minus the median decrease among those voting donors.
Set all other gates to one. Freeze the 0.05 threshold and voting rule before
scoring. Report the rule's observed sparsity and keep empty masks as results.

With seven donors, requiring four merely positive decreases while retaining
the median across all seven zero-clipped decreases reproduces Ticket 034's
ordinary median. The minimum decrease and voting-donor median define the
distinct intervention here.

## Controls and evidence

Compare with the dense base, all-open control, and the Ticket 034 median on
the same frozen assessment. Use four predeclared shuffles of each sparse gate's
attenuation values within matrices and rank bands, preserving zeros in the
attenuation distribution. Record and compare singular-value-weighted
perturbation norms. Include the matched held-out union mask from
[037](037-any-donor-suppression-mask.md) when available.

Verify target exclusion, factor identity, deterministic mask and shuffle
reconstruction, frozen backbone restoration, and complete assessment
coverage, including the revised TruthfulQA T/F metric. Report kept-coordinate
counts and paired differences against base, full median, and shuffle mean
with group-level uncertainty. Show individual task regressions and
equal-task means. This is an evaluation of fixed gates with no training.
