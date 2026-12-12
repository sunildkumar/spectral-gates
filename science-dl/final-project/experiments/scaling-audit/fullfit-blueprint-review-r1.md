# Unbound full-fit blueprint: protocol review passes

CPU review passes the 24-job unbound 1.7B blueprint, identity `d1c998a7394e42b9c93bd9f262c0fe915f68b1625262e7c071cd1bf6c33d9a15`, file SHA256 `2c4598da7406bb83e4282bb74251a8b8c16c76180a08677c411f054d20017d3b`. No LR, selected pilot report/review, device or output is bound, and no executable plan or queue exists. The generator uses protocol/spec metadata and designates FEVER for the first audit of all three methods before LR binding or full-fit execution; candidate scores are not generator inputs.

All 24 task/method roles, initialization, parameter counts, seeds, microbatch 2 / accumulation 64 / effective batch 128, full selection identities and policy fields independently verify. The four-epoch ceiling, quarter-epoch validation, half-epoch grace, three-quarter-epoch patience and meaningful primary-gain threshold remain consistent with the existing source. CE tie-breaking must not reset the independent primary-score patience anchor. Null/negative gains remain valid when correctness passes.

| Scope | Main update ceiling | Replay updates | Optimizer operations |
| --- | ---: | ---: | ---: |
| First FEVER fit per method | 864 | 3 | 867 |
| All 24 eventual fits | 8,316 | 24 | 8,340 |

Full fitting diagnostics are restored: three complete fitting-role scans per fit, totaling 794,700 forward-example evaluations across 24 fits. Selection and post-training selected/initial/base assessment costs are separate. Four-epoch committed exposure is 1,059,600 examples if no early stop occurs; early stopping reduces the trajectory.

The blueprint is consistent, but the final executable freeze must enforce these existing gates:

- Verify all 72 actual pilot reports/raw verdicts and deterministic within-task/method rankings. The blueprint's `LR_binding_gate` booleans describe prerequisites, not current completion attestations.
- Start from a fresh `make_plan()` base, or explicitly remove `fitting_diagnostic_limit=32` and `pilot_diagnostic_membership` before hashing. `configure_model_plan` deep-copies its templates, so a pilot-derived base can otherwise carry the sampling override. Actual full-fit diagnostic membership must contain the whole fitting role.
- Include only the three FEVER jobs in the first executable plan and queue. The existing worker drains every assigned declared job; a deferred label on the other 21 is insufficient. Their expansion requires the actual first-fit PASS for the corresponding method and a new exact subset/root approval.
- Preserve fresh initialization and seeds after binding one original-grid LR plus hashed pilot/qualification reviews. Never warm-start from pilot weights. Root still reviews the final canonical first-three plan and grants fresh leases/launch approval.
- Audit short epoch-final windows and valid patience stopping. For each FEVER first fit, the 288-update ceiling corresponds to 36,640 examples across four 9,160-row epochs; each final window has 72 examples. `updates × 128` would overcount. The current half-epoch pilot reader cannot be reused unchanged for full fits.

This is protocol/cost consistency approval only. No LR winner, executable full-fit plan, queue, lease, assessment run, GPU launch or 4B campaign is authorized. No source/runtime change or execution framework is introduced.

[Machine proof](fullfit-blueprint-review-r1.json), CPU reader and log: shared `scaling/audit/review-v44/`.
