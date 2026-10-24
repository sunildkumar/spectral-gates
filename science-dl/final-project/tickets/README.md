# Implementation tickets

These tickets organize the implementation work following submission of the proposal.
Keep the initial scope small; add later experiments after reviewing the first results.

| Ticket | Status | Purpose |
| --- | --- | --- |
| [001: LASER on Qwen3-0.6B Base](001-laser-qwen-counterfact.md) | Smoke passed; paused for review | Port LASER and evaluate single-matrix rank reductions on CounterFact. |
| [002: Spectral-gating modules](002-spectral-gating-modules.md) | Draft | Implement both gate formulations as reusable PyTorch linear modules. |
| [003: Isolated correctness checks](003-spectral-gating-correctness.md) | Draft | Verify reconstruction, gradients, constraints, and parameter freezing. |
| [004: MNIST reference MLP](004-mnist-reference-mlp.md) | Draft | Train and save a small reproducible reference network. |
| [005: Controlled gate recovery](005-controlled-gate-recovery.md) | Draft | Recover known, representable gate targets with a frozen backbone. |

## Dependencies and parallel work

- 001 (LASER), 002 (modules), and 004 (MNIST reference) can proceed independently.
- 003 requires the module interface from 002; its test cases can be designed in
  parallel, then run against the implementation.
- 005 requires 002, passing checks from 003, and the checkpoint from 004.

Agree on the small module interface and reference-checkpoint format before
parallel implementation. Keep dependencies explicit instead of building a
general experiment framework. These tickets validate the first experiment's
machinery; they do not plan later research experiments.

Tickets describe planned work, not necessarily completed experiments. Ticket 001
has a [bounded calibration smoke-test report](../experiments/laser/REPORT.md);
its full sweep and test evaluation remain unrun. No learned-gate training or
MNIST experiments have been run as part of these tickets.
