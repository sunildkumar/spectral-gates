# 025: Measure transfer and interference between supervised task interventions

**Status:** Complete. All four qualifications, 192 selected cells, three shared
controls and 54 secondary measurements pass verification. The bounded optional
gate analysis is complete; all seven GPU leases are released.
[Verified results](../experiments/transfer/results.md) and
[gate analysis](../experiments/transfer/gate-analysis/results.md).
[Protocol and analysis specification](../experiments/transfer/README.md).
[Frozen source/plan identities and CPU validation](../experiments/transfer/artifacts.json).
PR #97 awaits owner review and remains unmerged. Twenty targeted tests pass;
the root agent independently verified all 270 raw destination outputs, 192
selected cells and 24 complete source macros.
**Dependencies:** Reviewed 022/023 artifacts and reviewed 024 comparison at
`db5719d45d410e3ba0a13ca403ac3f50ba377933`. The implementation branches from that
published commit; no PR is merged by this work.

## Question

Do task-trained interventions improve other tasks, specialize, or interfere?
Evaluate each selected source-task model on every destination task, with no
additional optimization. This reuses trained models rather than launching a
new mixed-task campaign.

## Frozen evaluation contract

- Load the checkpoint registry from 023. Evaluate all eight source tasks against
  all eight destinations for **each** gate formulation. Rows are fitting tasks;
  columns are evaluation tasks. Reuse verified diagonal results when identities
  match. Do not choose checkpoints or source tasks from transfer performance.
- Use each destination's 022 assessment groups, prompt, scorer and baseline.
  Validate group/source overlap exclusions, including shared Bios biographies
  and all TruthfulQA variants. Where source fitting overlaps destination
  assessment, exclude using a predeclared common subset and recompute compatible
  baselines, or explicitly label that cell as overlap-confounded. Never report
  trained-on sibling examples as clean transfer. Resolve known exclusions in
  022 before fitting rather than repairing them opportunistically after scores.
- Retain primary task scores, per-group outputs, counts/coverage, loss and
  baseline deltas. MC2 remains probability mass. MC1 and pointwise TruthfulQA
  are secondary, not extra macro weights. Use the frozen equal eight-task macro
  only when all columns have compatible complete coverage; never average a
  changing subset silently.
- Show initial near-open controls alongside selected results, separating
  learned transfer from the initialization effect. Preserve historical access
  caveats and the repeatedly observed status of monitoring/assessment sets.
  No CounterFact reserved-test scoring is authorized.
- Use 024's saved LoRA checkpoints for the same matrix after gate results are
  complete, using identical destination contracts and no refitting. Separate
  adaptation family and parameter budget in the comparison rather than pooling
  all sources into one headline.

## Analysis and delivery

Provide raw-score and baseline-delta heatmaps, per-source macro summaries,
diagonal/off-diagonal summaries and regressions. Interpret mean differences
with group counts and paired uncertainty where practical; eight tasks are not
independent replicates, and small single-seed deltas are not robust conclusions.

For gate comparisons, reuse the exact common original bases and normalized gate
outputs. A compact pairwise gate RMSE matrix may accompany behavioral transfer;
compare it with observed effects without inferring that distance identifies a
component's semantic function. Avoid an unrequested clustering/embedding study.

Verify loaded checkpoint/target identity, complete task coverage, unchanged
parameters during scoring, compatible reused results, deterministic repeat
fixtures and the full macro arithmetic. Keep compact numeric archives, figures,
source/config hashes, costs and persistent evidence references. A valid matrix
of null or negative transfer is a complete result; failed scorer checks are
blocking. Frozen evaluation can be split across allocated GPUs, one job each.

Out of scope: task mixtures, joint multi-task retraining, RL, gate amplification,
new models/tasks, semantic localization claims or selecting a new best model
from this evaluation. Those require a later research decision.
