# Bounded campaign-shape recovery review

**DO NOT MERGE — original masked-2048 qualification failures are preserved.**
Independent review passes for committed source `c075ee9` and all four fresh
bounded325/stress512 plans. Root owns failed-lease disposition, live occupancy
checks and launch approval; the auditor launched no job.

The length audit covers all eight tasks and three roles, all 30 evaluation-variant
roles, 126,478 supervised rows and 331,645 scorer candidate/gold sequences.
It includes generation budgets and MC2, MC1 and pointwise TruthfulQA variants.
Fitting maxes at 297 tokens; the all-role maximum is 325 in assessment.
The auditor verified complete contract/identity/count coverage, reviewed the
length-only source and independently re-encoded that extremal case. No assessment
prediction or score was computed or used for selection.

The exact committed implementation matches the frozen copy whose 11 focused
tests passed in 14.87 seconds. Guards bind the audit to the model/contract,
require support for all observed lengths, retain the tokenizer's 2048
reject-truncation limit, and check valid-token/answer-count/CE invariance for
every padded probe. Production worker changes only generalize that padding
check. No kernel, precision, training objective or optimizer changed.

All 203 source hashes, final plan/reference hashes, five script hashes and shell
syntax verify. Fitting fixtures, exact training order/exposure, all three
methods, matched microbatch1/2 effective128, seeds, three updates plus one
portable replay and all frozen/reload/recovery checks are unchanged. New output
paths are fresh and all jobs are queued. The old failures are not retried in place.

| Fresh plan | Canonical identity |
| --- | --- |
| RTX3090 micro1 | `edc25527657d195076878ea090ef8fe54088547ef59e148618edad37812e85a4` |
| RTX3090 micro2 | `783097d866424723737943fed9864a0add93f4e869bdf0630df6a850f4da3512` |
| RTX4090 micro1 | `16c087453f393e601b57b324af1ef5854a671b7a6cbb51e1c7e33d40771de0bb` |
| RTX4090 micro2 | `2fbd2c8b782c11b5c827d314e29671ecb11ab105a885205e492848984f705c6e` |

All plans live under `scaling/fit-qualification/1.7B-bounded325-stress512-r1/`.
[Machine evidence](bounded-shape-plan-review-r1.json) binds their byte hashes,
source, settings, recipe, length audit and reader. The reader archive is
`scaling/audit/review-v18/review-campaign-length-audit.py`, SHA-256
`c83905c87d8d9a78faba732ecf775b814db9c6721b7d7007647ad43974ab725c`.
The reviewed length audit SHA-256 is
`e1ba5212af70cc5025ec95073ae075e23eead43850d16bfdc6977c15aaf1eeb7`.

This is bounded campaign qualification, not general 2048-token support.
Actual update/replay/memory/throughput results remain pending. Root must retain
the failed runs and archive/dispose of their leases before reviewed launches.
No pilot, full fit, broader queue or 4B GPU work is authorized by this review.
