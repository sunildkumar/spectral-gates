# 023: Train both all-MLP gate formulations on each task

**Status:** In progress; CPU implementation and bounded 3090 qualification verified,
three fits completed and independently audited; thirteen remaining — **DO NOT MERGE**.
[Declared campaign and evidence](../experiments/gates/supervised-campaign/README.md).
**Dependencies:** Reviewed 021 runner/stopping policy and
022 adapters, partitions and baseline membership/reuse plan; reuse 016–019 components.

## Question and coverage

Does task-supervised spectral adaptation improve held-out performance across
the eight task settings, rather than only CounterFact? Train a separate model
for every task and formulation: **eight tasks × independent/cutoff = 16 runs**.
Success means a valid comparable experiment, not a requirement that every task
improves. Report negative results and task-size/ceiling limitations.

Use the same pinned Qwen3-0.6B Base and saved original SVD factors. Cover all 84
MLP projections; keep attention, backbone, biases, singular values and bases
frozen. Retain current attenuation-only gates and reviewed near-open starts.
Save exact parameter counts and coverage. Do not initialize from CounterFact or
FineWeb learned gates. Amplification, regularization and new model sizes remain
out of scope.

## Implementation and execution

- Reuse one shared task-configured runner, collator, optimizer/checkpoint and
  evaluator path. Implement only the remaining glue after 021/022; no eight
  copies of the CounterFact script. A changed task is more than a CLI name.
- Run a short end-to-end adapter smoke on each task before its fit. Use the
  frozen 022 response semantics, data roles and per-task primary metrics.
- Declare initial LR/scheduler, effective batch, microbatch/accumulation, seeds,
  exposure/step horizon, measurement cadence and validation-selection/patience
  rules for each run. Use 021's measured defaults; permit bounded task/formulation
  adjustments based only on fitting and selection-validation evidence. Record
  pilots and cumulative cost. No broad automatic sweep or assessment tuning.
- Measure initial, selected and final fitting/validation behavior. After fitting,
  assess the fixed base, initialization and selected checkpoints; final-checkpoint
  assessment may be reported descriptively if distinct. Never use assessment
  during fitting or for selection. Keep per-step selection curves; do not infer a plateau from a few
  widely spaced measurements or continue because fitting CE alone improves.
- Include the untouched base and untrained near-open intervention on identical
  assessment rows, separating initialization gain from fitting gain. Reuse
  compatible predictions under 022's reuse plan; obtain any missing matched base
  measurements in this ticket before reporting comparisons. Reuse
  compatible CounterFact/LASER scores as historical context only when membership
  and protocol match; this ticket does not require eight fresh LASER sweeps.
- Keep each run independently resumable, with task/group identities, source and
  factor hashes, gate-only trainability, exact exposure and stopping reason.
  Save selected checkpoints and factor references for 024/025; avoid duplicated
  large factor files. Use existing W&B tracking and durable local evidence.

## Organization and acceptance

Establish the common runner/config contract first. After that, dataset runs can
be assigned independently to agents. Use one process per currently allocated GPU
and share the immutable inputs; historical GPU reservations are not allocations.
No arbitrary GPU-hour cap, but no unmotivated repeat fits or long inactive tails.
Initial scope is one declared seed per task/formulation. Additional seeds are a
separate replication decision; do not claim reproducibility from distinct seed
roles within a single run.

Verify finite learning, exact data/target coverage, frozen state, correct best
checkpoint/patience behavior, save/reload and resume. Apply accepted roundoff
policy rather than requiring bitwise equality across changed batch shapes.
Unresolved required verification remains **DO NOT MERGE**. Record implementation
failures separately from valid null/negative research findings.

Deliver a compact eight-task table with base, initialization, selected scores,
deltas, losses, counts, exposure and cost for both formulations; retain individual
curves, regressions, failed pilots and provenance. Include uncertainty from task
size and single-seed scope, and provide a checkpoint registry consumable by 024
and 025. Comparing distinct tasks does not establish that singular coordinates
encode distinct abstract capabilities. No cross-task fitting or transfer sweep
is launched by completing this ticket.
