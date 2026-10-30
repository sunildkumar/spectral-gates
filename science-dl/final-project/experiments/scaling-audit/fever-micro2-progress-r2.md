# Three additional FEVER micro2 cases pass

Both cutoff cases and RTX4090 LoRA pass independent raw review. All21 cutoff checks and23 LoRA checks pass. Raw full optimizer and extended replay are exact; finite learning, frozen/source state, selected reload, placement and saved2x297/512 mask/count/CE invariance verify. All84 cutoff logits learn with unchanged temperature/bound buffers. LoRA all84 A/B pairs learn; initial B is zero, first-step A update is zero, and A learns subsequently.

Each consumes384 examples,10622 input tokens and384 answer tokens, with three fresh updates and one replay. Comparisons retain initial state, source/basis, seeds, optimizer policy, fitting/selection protocol, ordered exposure, full-window token normalization and effective128.

| Case | Micro1 examples/s | Micro2 examples/s | Observed ratio | Micro2 phase allocated bytes |
| --- | ---: | ---: | ---: | ---: |
| RTX3090 cutoff | 7.776 | 13.966 | 1.796 | 15,683,405,824 |
| RTX4090 cutoff | 8.474 | 16.482 | 1.945 | 15,683,405,824 |
| RTX4090 LoRA | 8.022 | 16.480 | 2.054 | 14,576,724,480 |

Selected step3 and primary score0.75 match micro1 for all three; selection CE differences are1.416e-6,3.129e-6 and1.710e-6. Cross-microbatch arithmetic differences are retained; within-plan replay is exact. These three-step timing observations are not controlled repeated benchmarking. Phase maxima include stress probes, avoiding recovery counter resets.

Coverage is23/24 cases:69 fresh plus23 replay updates. RTX3090 FEVER LoRA remains before the aggregate recommendation. No pilot/full-fit GPU release is issued.

[Machine evidence](fever-micro2-progress-r2.json), readers and logs: shared `scaling/audit/review-v36/`.
