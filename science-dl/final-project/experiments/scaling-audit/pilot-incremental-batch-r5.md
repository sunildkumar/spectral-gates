# Three new pilots pass; coverage reaches 13/72

FEVER independent LR 1, CounterFact independent LR 0.3 and CounterFact LoRA LR 0.0003 pass incremental CPU raw review. Prior ten accepted cases remain bound by the immutable proof chain without repeating their audits. Coverage is **13/72 accepted**, with **528 fresh optimizer updates and 13 exact replay updates**. No LR winner or execution release is issued.

| New candidate | Fresh updates | Examples / input / answer tokens | Full-selection cadence | Selected step | Primary score | Selection CE |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| fever-independent-pilot-lr1 | 35 | 4480 / 124695 / 4480 | 0/18/35 | 35 | 0.768603 | 0.456710 |
| counterfact-independent-pilot-lr0.3 | 34 | 4352 / 73104 / 4426 | 0/18/34 | 34 | 0.602540 | 1.998652 |
| counterfact-lora-pilot-lr0.0003 | 34 | 4352 / 73104 / 4426 | 0/18/34 | 34 | 0.385397 | 4.043978 |

All 19 required pilot checks pass per candidate. Exact half-epoch caps, full selection row/group identity and order, tokenizer metadata, metric arithmetic, cadence, lexicographic checkpoint selection and selected reload verify. FEVER retains all 1,962 selection rows; CounterFact retains all 1,575. Full sampler prefixes and input/answer counts were independently reconstructed with the pinned local tokenizer and no backbone forward.

Both independent candidates change all 172,032 components across all 84 projections. LoRA all 84 A/B pairs change and show positive subsequent logged updates; all B matrices are initially zero and first-step A updates are zero. Logged losses, gradients, parameters and update scalars are finite. Raw initial/final/selected states remain FP32. Optimizer membership and moments, frozen source, placement, reload/restoration and every portable replay field verify, including scheduler, cursor, exposure, selection, patience, RNG, selected snapshot and tokenization.

First-32 diagnostic content/order hashes, labels and masks were independently reconstructed. Each has 32 answer targets, in reconstructed 32×36 FEVER or 32×32 CounterFact padded batches. All three fitting diagnostics use the correct NLL/token denominator; full selection CE remains separate. All 203 source files, actual HOST+UUID and qualified LoRA base identities match.

| Candidate | Useful update examples/s | Job wall seconds |
| --- | ---: | ---: |
| fever-independent-pilot-lr1 | 15.847 | 1779.61 |
| counterfact-independent-pilot-lr0.3 | 16.853 | 3503.00 |
| counterfact-lora-pilot-lr0.0003 | 15.860 | 3225.02 |

Useful throughput excludes setup, full-selection scoring and replay. Final recovery-reset memory counters do not establish full training peaks. No general hardware ranking is inferred.

All remaining 59 candidates and root plus 029 within-task/method LR ranking are required before separately approved fresh full fits. First full-fit audits per method still gate expansion and a 4B campaign. The accepted unbound first-three-FEVER blueprint conditions remain preparation only. The auditor performed no GPU action, assessment scoring/tuning, worker intervention, source/runtime edit, new agent/framework or merge.

[Machine proof](pilot-incremental-batch-r5.json), raw-case proofs, unchanged reused CPU reader, provenance finalizer and logs: shared `scaling/audit/review-v46/`.
