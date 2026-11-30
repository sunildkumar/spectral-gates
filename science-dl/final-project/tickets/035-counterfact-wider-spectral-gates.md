# 035: Test amplification and sign reversal on CounterFact

**Status:** Planned, specification only. **Execution:** On hold until the
owner resumes GPU work. **Dependencies:** Accepted Qwen3-0.6B CounterFact
independent-gate setup from [023](023-supervised-eight-task-gates.md) and
the existing CounterFact split and scorer.

## Question and scope

Does letting independent spectral gates amplify or reverse singular
components improve task-specific adaptation on Qwen3-0.6B Base? Start with
one backbone, one dataset, and the existing all-MLP placement. The historical
CounterFact assessment scored 18.24% dense base, 26.42% smooth cutoff, 53.06%
independent gates, and 56.33% rank-1 LoRA. The existing independent result
shows that attenuation alone can improve this task and gives historical context.

## Staged experiment

Train a fresh matched control and two single-change arms:

| Range | Capability |
| --- | --- |
| `[0,1]` | Attenuation control |
| `[0,2]` | Adds amplification of the original contribution |
| `[-1,1]` | Adds sign reversal up to the original magnitude |

Use one effective scalar per singular component with the exact same saved
basis and matrix paths. A proposed common parameterization directly optimizes
the effective gate values and projects them into the declared interval after
each optimizer update. Initialize all arms to the same effective values
from the historical control, strictly inside `[0,1]`. Pin and verify the
initial values before fitting. Refit the control with the same optimizer and
projection procedure. This avoids changing the initial gradient by stretching
a sigmoid across different intervals. Boundary projection can still affect
the optimization trajectory. Log the fraction of values at each bound.

Hold data and order, answer loss, optimizer and schedule, batch sizes,
maximum exposure, validation cadence, checkpoint selection and stopping rules
fixed across arms. Freeze the exact settings before scoring assessment.
Prevent assessment-based changes to the bounds, runs or checkpoint selection.
Use the existing fitting, selection and assessment roles and keep any
reserved CounterFact final-test partition untouched.

Keep a joint `[-1,2]` arm for a later decision after diagnosing the two
separate extensions. It tests the combination without adding amplification
of reversed components. A symmetric `[-2,2]` range would add that further
capability. Other datasets, off-task scoring, model sizes and additional
seeds are outside this initial pilot.

## Readout and verification

- Compare each selected checkpoint with the matched `[0,1]` control and the
  dense base on identical assessment examples. Report validation trajectories,
  assessment accuracy and answer loss, paired changes, selected steps, exposure,
  and the number and weighted magnitude of gates outside `[0,1]`.
- Predeclare an assessment ablation at each fixed wider-range checkpoint.
  Cap values above 1 for the amplification arm or set negative values to 0
  for the reversal arm, leaving all other gates fixed. Compare the checkpoint
  with its own ablated version using paired assessment groups. This measures
  reliance on those values in the fitted intervention. If no gates cross the
  relevant boundary, record that the ablation is identical.
- Before fitting, verify signed coefficients on a small fixture, agreement
  with the ordinary spectral reconstruction for in-range gates, identical
  starting outputs across arms, bound enforcement, and frozen backbone
  integrity. Check finite loss, gradients, gates and reload agreement during
  the pilot. Archive configuration and checkpoint hashes, raw scores and
  failures, and report nulls or regressions. This single-seed pilot does not
  establish robustness across tasks or seeds.
