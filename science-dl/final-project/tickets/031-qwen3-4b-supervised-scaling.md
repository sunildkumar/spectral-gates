# 031: Run the Qwen3-4B Base adaptation and transfer campaign

**DO NOT MERGE — required verification failed.** Strict shared-baseline identity
remains failed; own-run and own-scope acceptance do not waive it.

**Status:** All 24 native fits and three complete 64-cell transfer families are
independently accepted. The once-executed 192-cell own-scope consumer output is
accepted; its [behavioral report](../experiments/scaling/4b-transfer/README.md)
contains 29 original model reports, six qualifications, 24 complete macros and
58 secondary records. [Artifact identities and output audit](../experiments/scaling/4b-transfer/artifacts.json)
retain the exact source/input/execution evidence and raw failed flags. Three
FEVER fits use scoped linked acceptance; their original failed resume checks
remain false, and omitted replay is not a resume PASS. Private publication and
owner merge review remain separate. Geometry/observability stays paused.
**Dependencies:** Reviewed 027/028 numerical and execution qualification, 029
family/input/output audits and 030's maintained campaign procedure.


## Question and inherited protocol

Extend the same scaling comparison to pinned `Qwen/Qwen3-4B-Base`. This ticket
instantiates [030's complete campaign protocol](030-qwen3-1.7b-supervised-scaling.md)
at 4B; do not copy its runner or independently redefine data, selection or scoring.
Record the exact reviewed 030 specification/configuration dependency.

Required coverage is again **24 fresh full fits** (eight tasks × independent
gates/cutoff gates/rank-1 all-MLP PEFT LoRA), followed by **three complete 8×8
transfer matrices, 192 selected cells**, plus matched model-specific controls.
All eight tasks, common-transfer groups/prompts/scorers, primary/secondary metric
roles and overlap exclusions remain identical. No new tasks or training mixtures.

## Size-specific qualification and fitting

- Use 4B's own complete discovered target manifest, full original SVDs and
  resolved parameter counts. Never reuse 1.7B factors or assume aligned singular
  coordinates. Keep placement and the attenuation-only method definition fixed.
- Use 4B's qualified execution configuration and explicitly preserve effective
  batch 128, token normalization, the four-epoch ceiling and 021 selection/patience
  policy specified in 030. No data shortening, factor truncation, placement
  reduction or silent quantization to fit memory.
- Predeclare bounded 4B-specific pilots under the same maximum three candidates
  and 0.5 epoch per task/method/candidate. Select using fitting/selection validation
  only, restart full fits fresh and report all tuning cost. Neither 1.7B's selected
  LR nor its assessment results justify choosing a 4B rate opportunistically.
- Have 029 independently review qualification, the frozen pilot/full-fit plan
  and the first completed full fit per method before broad queue expansion.
  Diagnose failed or flat learning without requiring a positive scientific result.

## Execution, evidence and completion

Use the same lead/shared queue and explicit current GPU leases as 030. Jobs across
sizes may overlap once their review gates pass and memory requirements fit, but
never share a physical GPU or modify executed sources/shared environments.
Report throughput and memory separately by GPU/model/method; do not assume 4B
will fit based on backbone weight size alone. A genuine memory limitation after
bounded execution fixes requires a concrete owner decision, not an unauthorized
change in method or a distributed-training detour.

Deliver the same checkpoint, per-run verification, selection curves, own-task
comparisons, transfer heatmaps, per-group paired evidence, failures and cost
archives required by 030, using unique 4B identities/outputs. Reuse compatible
predictions only after exact identity checks. No additional fitting during transfer,
no assessment retuning and no reserved final-test scoring.

Root review and 029's final coverage verdict precede readiness. Keep the PR
unmerged. 032 consumes verified 4B and 1.7B results; geometry/observability stays
paused and neither 8B nor additional seeds/ranks are launched by completion.
