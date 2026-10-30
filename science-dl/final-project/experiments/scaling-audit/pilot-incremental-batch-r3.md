# Three additional pilots pass; coverage reaches 8/72

This incremental CPU audit accepts CounterFact independent LR 0.1, CounterFact cutoff LR 0.1 and HotpotQA LoRA LR 0.0001. Prior five verdicts remain bound by immutable v41/v42 references, without repeating their checkpoints or tokenization audits. Coverage is **8/72 accepted**, comprising **282 fresh optimizer updates and 8 exact replay updates**. No LR winner or full-fit release is issued.

| New candidate | Updates | Examples / input / answer tokens | Selection cadence | Selected step | Primary score | Selection CE |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| counterfact-independent-pilot-lr0.1 | 34 | 4352 / 73104 / 4426 | 0/18/34 | 34 | 0.455238 | 3.311409 |
| counterfact-cutoff-pilot-lr0.1 | 34 | 4352 / 73104 / 4426 | 0/18/34 | 34 | 0.341587 | 4.745477 |
| hotpotqa-lora-pilot-lr0.0001 | 40 | 5120 / 150387 / 19553 | 0/21/40 | 40 | 0.160309 | 2.401674 |

All 19 required pilot checks pass for each candidate. Full selection preserves 1,575 CounterFact or 2,202 HotpotQA rows, exact row/group order, pinned tokenizer and scorer arithmetic. Main cadence and the lexicographic selected checkpoint match the journals, saved best metadata and selected reload. Exposure order and all input/answer counts were independently reconstructed with the pinned local tokenizer, without a backbone forward. Every job reaches its exact half-epoch cap.

Finite gradients, losses and raw FP32 states verify. All 84 independent projection states change, with 172,031 of 172,032 scalar components having nonzero final net change; this observed count is preserved. Cutoff all 84 scalar logits change, initial last-gate 0.99 profiles verify, and temperature/bound buffers remain unchanged. HotpotQA LoRA all 84 A/B pairs change and subsequently show positive logged updates, with all B initially zero and first-step A updates zero. Optimizer membership, frozen source, placement, reload/restoration and every raw optimizer/extended replay field verify. LoRA is matched to the qualified base/adapter identity; its HotpotQA task data/scorer are checked against their own contract.

The 32-row fitting diagnostic scope is reconstructed rather than assumed to contain 32 tokens: both CounterFact candidates have 32 targets in 32×32 batches, while HotpotQA has **99 target tokens in a 32×65 batch**. Initial/final/selected NLL/token denominators and masks match these labels. Full selection CE remains separate. All 203 source files and actual HOST+UUID bindings match.

| Candidate | Useful update examples/s | Job wall seconds |
| --- | ---: | ---: |
| counterfact-independent-pilot-lr0.1 | 16.568 | 3537.98 |
| counterfact-cutoff-pilot-lr0.1 | 16.080 | 3871.23 |
| hotpotqa-lora-pilot-lr0.0001 | 16.088 | 4371.93 |

Useful update rates exclude setup, full-selection scoring and replay. Final recovery-reset counters are not complete training peaks; no hardware ranking is inferred.

The remaining 64 candidates and root plus 029 within-task/method LR review are required before separately approved fresh full fits. First full-fit audit per method still gates expansion and 4B campaign work. No assessment scoring/tuning, worker intervention, source/runtime change, new agent/framework, GPU execution or merge was performed by the auditor.

[Machine proof](pilot-incremental-batch-r3.json), individual raw-case proofs, reused reader, provenance finalizer and logs: shared `scaling/audit/review-v43/`.
