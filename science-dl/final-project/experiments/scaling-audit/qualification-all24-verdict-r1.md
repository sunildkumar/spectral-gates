# All 24 bounded 1.7B qualification cases pass

All 24 actual cases pass independent raw review: two cards, two microbatches, CounterFact/FEVER and independent/cutoff/LoRA. This covers 72 fresh optimizer updates plus 24 exact replay updates (96 operations). Every case passes finite learning, frozen/source state, placement, selected reload, optimizer membership, ordered exposure, saved actual 297/masked 512 invariance and raw complete optimizer/extended-state replay. Independent gates, cutoff profiles/buffers and all LoRA A/B learning/zero-initialization checks pass.

**Recommendation for final CPU pilot-plan freezing:** use microbatch 2, accumulation 64, effective batch 128 for each of the three methods on both RTX3090 and RTX4090 classes. Both qualified tasks support each choice: micro2 preserves correctness and has higher observed useful update throughput, while recorded phase allocation/reservation fits the tested 24 GiB hardware.

| Card class | Method | CF micro1 → micro2 examples/s | FEVER micro1 → micro2 examples/s | Observed gain range | Micro2 maximum allocated / reserved GB |
| --- | --- | ---: | ---: | ---: | ---: |
| rtx3090 | independent | 8.571 → 15.420 | 8.529 → 16.389 | 1.799–1.922× | 15.684 / 17.262 |
| rtx3090 | cutoff | 7.665 → 14.416 | 7.776 → 13.966 | 1.796–1.881× | 15.683 / 17.270 |
| rtx3090 | lora | 7.929 → 12.898 | 6.949 → 13.804 | 1.627–1.987× | 14.577 / 16.635 |
| rtx4090 | independent | 7.677 → 18.366 | 8.746 → 15.636 | 1.788–2.392× | 15.684 / 17.262 |
| rtx4090 | cutoff | 7.973 → 15.615 | 8.474 → 16.482 | 1.945–1.958× | 15.683 / 17.270 |
| rtx4090 | lora | 6.139 → 15.757 | 8.022 → 16.480 | 2.054–2.567× | 14.577 / 16.635 |

The accepted basis remains `6ef72eeac4a9076632b5514259a5232d683325c292790950a2a4d2cee05bfd92`, sealed source `c075ee9f2342d4e88f69a0a851ac6cca97adab6c`, FP32/eager execution, campaign length 325, masked stress 512 and tokenizer maximum 2048 with truncation rejection. Full-window answer-token normalization and effective 128 remain unchanged between microbatches. Original masked 2048 failures remain preserved; no 2048 training feasibility is claimed.

The recommendation is a practical choice from three fresh updates per case on one physical GPU of each class, not a controlled repeated benchmark or hardware ranking. Setup and verification occupy much of these short job walls; timings do not isolate their components. Useful update times, validation/checkpoint costs, recovery costs and total wall are reported separately. Memory uses maxima over saved shape and final-report phases because recovery resets counters; allocated/reserved bytes exclude non-PyTorch device occupancy. These measurements do not guarantee long-run throughput, all-task convergence or longer-context memory.

Root’s conditional gate for lead CPU final freezing—all 24 actual checks plus an explicit per-class/per-method recommendation—is now satisfied. Freeze exactly 72 authoritative r3 pilot candidates with original rate grids, warmup 0/cosine/seeds, main 3069 plus 72 replay optimizer-operation ceilings and approved first 32 fitting diagnostics (6912 forward-example evaluations). Preserve full fitting sampler, full selection validation/ranking and later full-fit reporting. Bind all job overrides/memberships, source/runtime/model/acceptance references and chosen resource UUIDs before canonical identity. Four preview alternatives are not four campaigns.

The final executable pilot plan still requires separate root review and GPU launch approval, live shared-lease/physical occupancy/free-memory checks, and exact hardware/runtime admission. Class recommendations do not allocate the proposed seven-device pool or independently qualify every UUID. No GPU pilot, full-fit or 4B campaign approval is issued by this audit. Root separately accepted the fresh 4B short zero-update basis artifact; that scope remains separate.

[Machine verdict](qualification-all24-verdict-r1.json) binds each of 24 report hashes to its independently reviewed raw evidence, all four frozen plans, phase memory, throughput and six explicit recommendations. Final-case proof, aggregate reader and logs: shared `scaling/audit/review-v37/`. Earlier incremental reports remain historical evidence.
