# Implementation tickets

These tickets organize the implementation work following submission of the proposal.
Keep the initial scope small; add later experiments after reviewing the first results.

| Ticket | Status | Purpose |
| --- | --- | --- |
| [001: LASER on Qwen3-0.6B Base](001-laser-qwen-counterfact.md) | Validated; search pending | Port LASER and evaluate single-matrix rank reductions on CounterFact. |
| [002: Spectral-gating modules](002-spectral-gating-modules.md) | Implemented | Implement both gate formulations as reusable PyTorch linear modules. |
| [003: Isolated correctness checks](003-spectral-gating-correctness.md) | Implemented | Verify reconstruction, gradients, constraints, and parameter freezing. |
| [004: MNIST reference MLP](004-mnist-reference-mlp.md) | Implemented | Train and save a small reproducible reference network. |
| [005: Controlled gate recovery](005-controlled-gate-recovery.md) | Implemented | Recover known, representable gate targets with a frozen backbone. |

## Dependencies and parallel work

- 001 (LASER), 002 (modules), and 004 (MNIST reference) can proceed independently.
- 003 requires the module interface from 002; its test cases can be designed in
  parallel, then run against the implementation.
- 005 requires 002, passing checks from 003, and the checkpoint from 004.

Agree on the small module interface and reference-checkpoint format before
parallel implementation. Keep dependencies explicit instead of building a
general experiment framework. These tickets validate the first experiment's
machinery; they do not plan later research experiments.

Implementation status does not imply completed research experiments. Ticket 002
adds module smoke checks; no model training or evaluation was run for that ticket.
Ticket 004 has a completed reference training run; see its linked report for
settings, validation results, and the W&B runs.
Ticket 001 has [validated calibration and memory checks](../experiments/laser/review-fixes/REPORT.md);
its full rank search and held-out evaluation remain unrun.
