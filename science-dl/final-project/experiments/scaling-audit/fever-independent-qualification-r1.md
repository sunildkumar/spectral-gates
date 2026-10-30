# Completed FEVER-independent micro1 qualification

Both bounded325/stress512 FEVER-independent cases pass independent raw review.
Each completes three fresh updates and one exact portable replay, with the
declared384 examples /10,622 input tokens /384 answer tokens and exact ordered
membership. All21 required report checks pass.

The auditor directly inspected initial/final/selected snapshots, complete raw
next-update and replay state, optimizer moments, checkpoint exposure, history,
factor references and shape tensors. All172,032 gates change finitely.
Adapters, optimizer, scheduler, cursor, exposure, selection, patience, RNG,
selected snapshot and tokenization replay exactly. Frozen state, optimizer-only
gates, selected reload and CPU-original/GPU-execution placement verify.
Actual297/masked512 prefix, labels, masks, counts and CE invariance pass.

| Card | Update-only examples/s | Total job seconds | Maximum recorded phase allocation |
| --- | ---: | ---: | ---: |
| RTX3090 |8.529|950.28|11,703,006,720 bytes|
| RTX4090 |8.746|942.84|11,703,006,720 bytes|

These are bounded correctness and initial cost measurements, not convergence,
general2048 support or a final hardware benchmark.
[Machine evidence](fever-independent-qualification-r1.json) binds exact reports
and replay archives. Shared evidence: `scaling/audit/review-v24/`.

Together with the six CounterFact cases, eight of24 declared qualification cases
are independently reviewed:24 fresh and8 replay updates. Each micro1 queue is
four of six reviewed. FEVER cutoff/LoRA and both micro2 plans remain pending;
no comparative microbatch recommendation, pilot or full-fit execution is issued.
