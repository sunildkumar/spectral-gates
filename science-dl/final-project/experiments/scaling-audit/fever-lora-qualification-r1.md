# Completed FEVER-LoRA micro1 qualification

Both cards pass independent raw review. Each job completed three fresh updates and one exact portable replay, with 384 training examples, 10,622 input tokens and 384 answer tokens. All 23 report checks pass, including initial zero-update identity, optimizer membership, frozen source, selected reload, placement and restoration.

All 84 B matrices are initially zero; every A matrix has zero first-step update and learns subsequently. Every A and B matrix changes finitely. Raw adapter vectors, all 168 optimizer states (688,128 parameters), scheduler, cursor, exposure, selection, patience, RNG, selected snapshot hash and tokenization match exactly on replay. Saved actual297 and masked512 inputs, labels, counts and CE invariance verify.

| Card | Update-only examples/s | Total job seconds | Maximum recorded phase allocation |
| --- | ---: | ---: | ---: |
| RTX3090 | 6.949 | 398.00 | 10,478,196,736 bytes |
| RTX4090 | 8.022 | 387.94 | 10,478,196,736 bytes |

The final report alone records only 7,212,792,320 bytes after recovery resets the counters; phase maxima are required for memory comparisons. These three-step timings are qualification observations, not a general hardware benchmark.

All twelve micro1 cases (six per card) now pass independent review: 36 fresh and 12 replay updates. Both micro2 plans remain pending. This finding completes the local micro1 evidence gate; it does not select a comparative microbatch or release pilots/full fits.

[Machine evidence](fever-lora-qualification-r1.json), reader and log: shared `scaling/audit/review-v29/`.
