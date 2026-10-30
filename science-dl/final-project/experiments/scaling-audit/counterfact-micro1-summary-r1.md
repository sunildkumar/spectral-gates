# CounterFact microbatch-1 qualification coverage

All six CounterFact cases pass independent raw review: independent, cutoff and
LoRA on RTX3090 and RTX4090, microbatch1/accumulation128, source `c075ee9`,
new basis `6ef72ee…`. They comprise18 fresh training updates plus6 exact replay
updates. This is six of24 declared qualification cases, not completion of either
six-job queue: each queue still needs its three FEVER jobs.

| Method | RTX3090 update examples/s | RTX4090 update examples/s | Maximum phase allocation on either card |
| --- | ---: | ---: | ---: |
| Independent | 8.571 | 7.677 | 11.703 GB |
| Cutoff | 7.665 | 7.973 | 11.702 GB |
| LoRA | 7.929 | 6.139 | 10.478 GB |

Microbatch1 is measured feasible for these cases at actual297/masked512 shape
and the frozen task/exposure. Microbatch2 has not been measured, so no
comparative microbatch recommendation is justified yet. Use maximum recorded
shape/training/recovery memory, not only the final resettable CUDA peak counter.
Preserve the unsupported2048 result and bounded325 campaign scope.

The separate reports retain exact raw correctness, optimizer/frozen/reload/replay
checks and total versus update-only costs:
[independent](first-qualification-pair-r1.md),
[cutoff](cutoff-qualification-pair-r1.md),
[LoRA](lora-qualification-review-r1.md).

Continue the already root-approved queues without treating fixed setup cost as a
stall. Root's per-queue condition for microbatch2 still requires all six local
jobs/checks to pass. FEVER and both microbatch2 plans require actual review before
aggregate qualification or a final configuration choice. CPU preparation of
new-basis/current-source pilot inputs is separate from pilot execution; the old
pilot proposal is not an executable approval. No pilots, full fits or broader
campaign launch are authorized by this coverage summary.
