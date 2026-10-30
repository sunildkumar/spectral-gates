# Two further pilots pass; coverage reaches 10/72

This incremental audit accepts FEVER LoRA LR 0.001 and BiosGender cutoff LR 0.1. Prior eight accepted candidates remain bound by their immutable proof chain, without repeating their raw audits. Cumulative coverage is **10/72**, with **425 fresh optimizer updates and 10 exact replay updates**. No LR winner or full-fit release is issued.

| New candidate | Updates | Examples / input / answer tokens | Full-selection cadence | Selection rows | Selected step | Primary score | Selection CE |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| fever-lora-pilot-lr0.001 | 35 | 4480 / 124695 / 4480 | 0/18/35 | 1962 | 35 | 0.801223 | 0.418213 |
| bios_gender-cutoff-pilot-lr0.1 | 108 | 13824 / 1444041 / 13824 | 0/55/108 | 5945 | 108 | 0.987216 | 0.100217 |

Both candidates reach their exact half-epoch floor caps and pass all 19 required pilot checks. Full selection identities, row/group order, pinned tokenizer metadata, metric arithmetic, cadence, best-checkpoint selection and reload verify. The sampler order and complete input/answer exposure were independently reconstructed with the pinned local tokenizer. BiosGender is the first reviewed 108-update pilot, extending the actual raw review beyond the earlier 34–40-update candidates.

All 84 cutoff scalar states change finitely; their initial last-gate 0.99 profiles and unchanged temperature/bound buffers verify. LoRA all 84 A/B matrices change and show later positive updates, with exact-zero initial B and first-step A updates. All logged loss/gradient/update scalars and raw initial/final/selected FP32 states are finite. Optimizer membership, frozen/source state, device placement, selected reload and restoration pass. Every raw optimizer, scheduler, cursor, exposure, selection, patience, RNG, selected-snapshot and tokenizer field matches exactly on portable replay.

The 32-row diagnostics are independently reconstructed from exact content/order hashes and pinned tokenization. Both use 32 answer targets; padded batches are 32×36 for FEVER and 32×211 for BiosGender, with correct masks and NLL/token denominators across all three fitting scans. These sampled fitting diagnostics remain distinct from full selection metrics. All 203 sealed source files and actual HOST+UUID/base identities verify.

| Candidate | Useful update examples/s | Job wall seconds |
| --- | ---: | ---: |
| fever-lora-pilot-lr0.001 | 16.566 | 1145.47 |
| bios_gender-cutoff-pilot-lr0.1 | 16.314 | 3724.02 |

Useful update rates exclude setup, full-selection scoring and replay; final recovery-reset counters are not complete training peaks. No hardware ranking is inferred.

The remaining 62 candidates and root plus 029 review of all 72 within-task/method LR rankings remain required before separately approved fresh full fits. Root accepted the CPU-blueprint conditions for only the first three FEVER fits, full fitting diagnostics and the 867-operation ceiling; that is not an execution or LR-binding approval. Actual first full-fit PASS per method still gates expansion and 4B campaign work. No running worker, source/runtime or grid was changed, and the auditor performed no GPU action, assessment scoring or merge.

[Machine proof](pilot-incremental-batch-r4.json), raw-case proofs, reused CPU reader, finalizer and logs: shared `scaling/audit/review-v45/`.
