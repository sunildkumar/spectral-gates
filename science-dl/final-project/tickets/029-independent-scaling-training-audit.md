# 029: Independently audit scaling training and research efficiency

**Status:** Planned; specification only. **Dependencies:** Starts with 027/028;
continues through 030/031, with final findings consumed by 032.

## Role

Assign **one independent audit agent** alongside the campaign lead. Review actual
code and durable evidence, rather than treating the lead's summary or falling
training loss as proof. The lead owns implementation, frozen launches and queue;
the auditor owns a separate review report and concrete findings. Avoid concurrent
edits to executed sources and avoid a monitoring agent per GPU.

## Required evidence

- Correct targets, frozen backbone/factors, optimizer membership, actual adapter
  updates, finite loss/gradients, answer masking, effective batch and target-token
  normalization. Inspect representative raw batches/aggregates without exporting
  prompts or secrets to external tracking.
- All-open/near-open/LoRA identity controls, qualified precision and model/factor
  identities. Verify selected checkpoint reload and resumed optimizer/exposure
  state against uninterrupted fixtures.
- Fitting and selection-validation histories with initialization, selected/final
  steps and stopping reasons. Verify quarter-epoch cadence, half-epoch grace,
  significant-gain threshold and patience arithmetic; CE tiebreaks do not reset
  primary-score patience. Check that successful fits are not stopped prematurely
  and that fitting CE alone does not sustain an unproductive tail.
- For flat or failed learning, distinguish a valid no-gain result from a detached
  graph, zero/vanishing updates, saturation, bad LR, bad labels/scoring or another
  implementation failure. Diagnose using fitting/selection evidence only.
- GPU occupancy/utilization, peak memory, useful target-token throughput, padding,
  accumulation, checkpoint/evaluation overhead and idle queue time. Compare
  microbatch choices on the same model/method/hardware and fixed shapes; 3090/4090
  speed differences alone are not inefficiency.

## Review gates and actions

1. Review shared code, 0.6B regression and each model's 028 qualification.
2. Review bounded LR pilots and the exact frozen campaign plan before broad
   launch at that size. Require justified microbatches and a reproducible plan.
3. Review the first completed full fit per method at each size before expanding
   that method's queue; qualification and other independent ready work may proceed.
4. Check new results or anomalies periodically and issue a final per-run coverage
   verdict covering all 48 new full fits. Do not repeatedly poll unchanged logs.

Use a compact verdict: accepted, accepted with stated limitation, or blocking,
with expected/observed behavior, evidence and next action. Routine bounded bug
fixes and meaningful reruns may be coordinated with the lead/orchestrator;
preserve failed outputs and snapshot new source before reruns. No assessment-based
retuning, unbounded sweeps or material scientific changes without owner decision.

“Efficient enough” means a measured sensible batch choice, explainable overhead
and justified exposure. It does not demand maximum utilization, a new kernel,
production monitoring, or better-than-base performance. A verified null result
can pass. Single-seed validation stopping is not proof of global convergence.

Deliver independent review evidence at each gate, specific unresolved issues,
and final correctness/convergence/efficiency limitations. Unexplained required
failures block dependent execution/readiness; diagnose harmless roundoff using
controls, preserving raw flags. Keep PRs unmerged pending owner approval.
