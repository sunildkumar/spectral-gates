# Three additional completed pilots pass raw review

This incremental batch passes independent CPU raw review. The first two accepted FEVER candidates remain bound by their immutable v41 proof; their checkpoints and token exposures were not re-audited. Coverage is now **5/72 accepted pilots**, comprising **174 fresh optimizer updates and 5 exact replay updates**. No LR winner or full-fit release is issued.

| Newly reviewed candidate | Fresh updates | Examples / input tokens / answer tokens | Selection cadence | Selected step | Selection primary score | Selection CE |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| counterfact-lora-pilot-lr0.0001 | 34 | 4352 / 73104 / 4426 | 0/18/34 | 34 | 0.274921 | 5.412311 |
| fever-independent-pilot-lr0.3 | 35 | 4480 / 124695 / 4480 | 0/18/35 | 35 | 0.809378 | 0.403938 |
| fever-lora-pilot-lr0.0003 | 35 | 4480 / 124695 / 4480 | 0/18/35 | 18 | 0.765036 | 0.525687 |

Every candidate reaches its exact floor-based half-epoch cap and passes all 19 required pilot checks. All full-selection row/group identities, order, pinned tokenizer metadata, scorer arithmetic and cadence verify. CounterFact uses all 1,575 selection rows; FEVER uses all 1,962. The selected checkpoint and reload match the lexicographic full-selection choice. FEVER LoRA LR 0.0003 correctly selects step 18 after completing 35 updates; the last training checkpoint is not assumed selected.

All logged losses, gradients and parameter/update scalars are finite. Independent changes all 172,032 components across 84 projections. Both LoRA candidates change all 84 A and84 B matrices, start with exact-zero B and zero first-step A updates, then show positive A/B updates in all 84 matrices. Raw initial/final/selected adapters are FP32 and preserve the pinned manifests. All84 independent or 168 LoRA optimizer states and every portable replay field match exactly, including scheduler, cursor, exposure, selection, patience, RNG, selected snapshot and tokenization. Frozen source, optimizer membership, placement, reload and restoration checks pass.

The sampler prefixes and token counts were independently reconstructed with the pinned local tokenizer, without loading or forwarding a backbone. First 32 diagnostic content/order hashes, labels and masks verify. Each diagnostic has 32 answer targets; CounterFact reconstructs a 32×32 padded batch and FEVER a 32×36 batch. Initial/final/selected diagnostic NLL/token arithmetic matches, while full selection CE remains separate. All 203 sealed source files were rehashed; actual HOST+UUID and LoRA identity match the frozen plan and qualified base.

| Candidate | Useful update examples/s | Job wall seconds |
| --- | ---: | ---: |
| counterfact-lora-pilot-lr0.0001 | 14.805 | 3169.08 |
| fever-independent-pilot-lr0.3 | 17.267 | 1699.98 |
| fever-lora-pilot-lr0.0003 | 16.771 | 1148.43 |

Useful throughput excludes setup, full-selection scoring and replay. Final recovery-reset counters are not complete training peaks. These observations do not establish a hardware ranking.

The remaining 67 candidates and root plus 029 within-task/method LR ranking are still required before separately approved fresh full fits. First full fit per method must pass audit before expansion or 4B campaign work. No assessment data was read/scored, grid changed, worker touched, GPU executed, agent/framework created or source/runtime modified by this audit.

[Machine evidence](pilot-incremental-batch-r2.json), individual case proofs, reused CPU reader, provenance finalizer and logs: shared `scaling/audit/review-v42/`. Earlier two-case acceptance remains at `review-v41/`.
