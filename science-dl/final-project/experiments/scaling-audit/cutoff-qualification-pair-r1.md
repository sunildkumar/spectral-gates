# Completed CounterFact cutoff qualification

Both bounded325/stress512 CounterFact-cutoff microbatch-1 cases pass independent
raw review. Each completes three updates and one exact portable replay with
384 examples, 6,545 input tokens and 390 answer tokens in the declared order.
All21 reported checks pass, including frozen state, optimizer membership,
selected reload, placement, restored source and extended recovery.

All84 scalar cutoff parameters change finitely, with maximum logit movement
0.59800816. Saved temperature and cutoff-bound buffers remain unchanged;
initial last-component gate is0.99 and temperature/rank is32/1024.
Raw next-update adapters, complete optimizer, scheduler, cursor, exposure,
selection, patience, RNG, selected snapshot and tokenization replay exactly.
The297-token valid prefix, masks, answer counts and512-padded CE invariance verify.

| Card | Update-only examples/s | Total job seconds | Maximum recorded allocated bytes |
| --- | ---: | ---: | ---: |
| RTX3090 | 7.665 | 983.92 | 11,702,490,624 |
| RTX4090 | 7.973 | 1055.31 | 11,702,490,624 |

Use the maximum across recorded phases: final report counters show only
8,526,055,936 allocated bytes, while shape results and training history preserve
the higher11.70GB peak. `GateTrainer` initialization resets the CUDA peak counter
for recovery. This is a reporting-scope distinction, not a failed memory check;
the auditor changed no raw report.

[Machine evidence](cutoff-qualification-pair-r1.json) binds reports and raw replay
archives. Shared evidence: `scaling/audit/review-v21/`. These two cases establish
no FEVER, microbatch-2, pilot or full-fit acceptance.
