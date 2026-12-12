# First two completed FEVER pilots pass raw review

Independent CPU review passes FEVER independent LR0.1 and FEVER LoRA LR0.0001 under the exact corrected r2 plan. Each completed its35-update half-epoch cap, consuming4,480 ordered examples,124,695 input tokens and4,480 answer tokens. Both include one additional exact portable replay update. All19 required pilot report checks pass. The qualification-only A/B flags are absent from the pilot schema; learning was checked directly in raw states and logs.

| Candidate | Selected step | Full-selection accuracy | Full-selection CE | Useful update examples/s |
| --- | ---: | ---: | ---: | ---: |
| Independent LR0.1 | 35 | 0.785423 | 0.452768 | 17.510 |
| LoRA LR0.0001 | 35 | 0.730887 | 0.718420 | 16.550 |

Full selection cadence0/18/35, all1,962 row/group identities and order, metric arithmetic, lexicographic checkpoint selection and selected reload independently verify. The selected checkpoint matches the best full-selection observation and saved selection metadata. No assessment role was read or scored.

Every logged loss/gradient/parameter/update scalar is finite. All172,032 independent gate components change across84 projections. LoRA all84 A and84 B matrices change; all B matrices begin zero, all first-step A updates are zero, and all84 A/B matrices subsequently have positive logged updates. Raw initial/final/selected FP32 adapters retain the pinned basis/manifest, and complete optimizer plus scheduler/cursor/exposure/selection/patience/RNG/tokenization/selected-snapshot replay is exact. Optimizer state coverage is84 gate states or168 LoRA states. Frozen source, optimizer membership, device placement, restored source and reload checks pass.

The fitting sampler's exact order and input/answer counts were independently reconstructed with the pinned local tokenizer and no model forward. For the approved first32 fitting diagnostics, exact content/order hashes, answer labels and masks were reconstructed:32 answer labels in a32x36 padded batch. All three diagnostic losses use32 answer tokens, with correct NLL/token arithmetic. These are sampled diagnostics; full selection CE remains a separate metric. All203 source files were rehashed after completion, and recorded hardware HOST+UUID matches each frozen job.

Useful update throughput excludes setup, full-selection scoring and replay. Job walls are1,740.68 and1,173.26 seconds; final recovery-reset memory counters are not complete training peaks. No general hardware ranking is inferred.

Two of72 candidates are independently accepted:70 fresh plus2 replay updates. LR choice remains pending all72 reviews and root plus029 ranking within each task/method. Fresh full fits require separate approval; first full fit per method still gates expansion and4B campaign work.

[Machine evidence](pilot-first-fever-pair-r1.json), raw-case proofs, CPU reader and logs: shared `scaling/audit/review-v41/`. No GPU work, source/runtime change or merge was performed by the auditor.
