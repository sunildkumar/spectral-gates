# Two additional completed micro2 cases

Both RTX3090 CounterFact-independent and RTX4090 CounterFact-cutoff pass independent raw review. Each passes all 21 checks, exact gate/optimizer/scheduler/cursor/extended-state replay, finite learning, selected reload and frozen/source placement. Raw actual[2,297] and masked[2,512] prefixes, labels, counts and CE invariance verify. Independent changes all172,032 gate logits; cutoff changes all84 scalar logits and preserves temperature/bound buffers and initial profile.

Each comparison retains the source, factor basis, initial state, seeds, optimizer policy, fitting order and selection protocol. Both plans use effective128; micro2 accumulation64 replaces micro1 accumulation128. Each case consumes384 examples,6545 input tokens and390 answer tokens in three fresh updates, plus one separate replay update. The sealed trainer sums answer NLL and divides by the answer-token count over the entire update window; changing microbatch size preserves token weighting, without a second accumulation division.

| Case | Micro1 examples/s | Micro2 examples/s | Observed ratio | Micro1 phase allocated GB | Micro2 phase allocated GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX3090 independent | 8.571 | 15.420 | 1.799 | 11.703 | 15.684 |
| RTX4090 cutoff | 7.973 | 15.615 | 1.958 | 11.702 | 15.683 |

Selected step3 and primary score1/3 match in each comparison. Selection CE differences are1.118e-6 and4.192e-6; maximum final gate-logit differences are0.0154014 and0.000211477. Within-plan replay is exact; cross-microbatch arithmetic is not asserted exact. Timing uses only three updates under potentially different contention, not controlled repeated benchmarking. Phase maxima include shape probes; final recovery counters alone understate memory.

Fifteen of24 cases are now independently reviewed:45 fresh and15 replay updates. Nine remaining micro2 cases and the final all-method resource recommendation remain pending. Root approved the pilot-only32-row fitting diagnostic scope, conditional CPU final freeze after all24 checks plus recommendation, and separate final root plan review before GPU. Proposed device pools grant no leases or launch permission. Partial4B control progress remains unaccepted until all seven forms finish and raw results are reviewed.

[Machine evidence](micro2-progress-review-r2.json), reader and logs: shared `scaling/audit/review-v32/`. The earlier [first micro2 comparison](micro2-first-case-review-r1.md) remains intact.
