# Completed FEVER-cutoff micro1 qualification

Both bounded325/stress512 cases pass independent raw review. Each completed
three fresh updates and one exact portable replay with 384 examples, 10,622
input tokens and 384 answer tokens in the declared order. All 21 required
report checks pass, including optimizer membership, frozen state, selected
reload, CPU-original placement and restored source.

All 84 scalar cutoff parameters changed finitely. Initial gate profiles,
temperature/rank and unchanged temperature/bound buffers verify directly.
Raw gates, complete optimizer and scheduler, cursor/exposure, selection,
patience, RNG, selected snapshot and tokenization replay exactly. The actual
297-token prefix and masked-512 labels/counts/CE invariance also pass.

| Card | Update-only examples/s | Total job seconds | Maximum recorded phase allocation |
| --- | ---: | ---: | ---: |
| RTX3090 | 7.776 | 952.09 | 11,702,490,624 bytes |
| RTX4090 | 8.474 | 929.69 | 11,702,490,624 bytes |

[Machine evidence](fever-cutoff-qualification-r1.json) binds exact reports and
replay archives. Shared evidence: `scaling/audit/review-v27/`.

Ten of 24 declared qualification cases are now independently reviewed, comprising
30 fresh and 10 replay updates. Each micro1 queue is five of six reviewed.
FEVER LoRA and both micro2 plans remain pending; no queue-wide acceptance,
comparative microbatch selection, pilot or full-fit release is issued.
