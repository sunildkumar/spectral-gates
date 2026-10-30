# First completed micro2 case: RTX4090 CounterFact independent

The completed case passes independent raw review. All 21 report checks pass. Raw initial state, referenced factor identities, frozen source and placement, all 172,032 finite changed gate logits, 84 optimizer states, selected reload and exact extended replay verify. The actual [2,297] and masked [2,512] input prefixes, labels, target counts and CE invariance also pass.

The comparison retains the same source, basis, initialization, seeds, optimizer policy, fitting order, selection protocol and effective batch128. Micro2 uses accumulation64 versus micro1 accumulation128. Both consume 384 examples, 6,545 input tokens and 390 answer tokens across three fresh updates; one extra optimizer update verifies replay separately.

| Observation | Micro1 | Micro2 |
| --- | ---: | ---: |
| Update-only examples/s | 7.677 | 18.366 |
| Maximum phase allocated bytes | 11,703,006,720 | 15,683,921,920 |
| Total job seconds | 1004.25 | 926.44 |
| Selected step | 3 | 3 |
| Selected primary score | 0.333333 | 0.333333 |

Observed update throughput is 2.392 times micro1. Selected CE differs by 3.209e-6; maximum final gate-logit difference is 0.0129271. Cross-microbatch GPU arithmetic is not required to match exactly; within-plan replay matches every raw field exactly. These three-step jobs are not controlled repeated timing trials, and possible host/device contention limits attribution. Total wall time remains dominated by setup rather than update throughput.

Thirteen of24 qualification cases are independently reviewed (39 fresh+13 replay updates). This is a scoped passing result, not an all-method microbatch recommendation. Other micro2 cases, final placement and exact pilot plan remain pending. Root approved the proposed pilot-only first32 fitting diagnostics separately; that approval does not release GPU pilots.

[Machine evidence](micro2-first-case-review-r1.json), reader and log: shared `scaling/audit/review-v31/`.
