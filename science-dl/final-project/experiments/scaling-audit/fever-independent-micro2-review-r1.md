# Completed FEVER independent micro2 pair

Both cards pass independent raw review. Each completed three fresh updates and one exact portable replay, consuming 384 examples, 10,622 input tokens and 384 answer tokens. All 21 report checks pass. Every one of the 172,032 gate logits changes finitely, and all 84 optimizer states and complete extended replay state match exactly. Frozen/source state, selected reload, CPU originals, saved actual2x297 and masked2x512 inputs/labels/counts/CE invariance verify.

The micro1 comparisons retain source, accepted basis, initial state, seeds, optimizer policy, full-window token normalization, fitting order, selection protocol and effective128. Micro2 uses accumulation64 instead of128. Raw initial adapters match exactly; within-plan replay matches exactly. Cross-microbatch arithmetic differences are recorded rather than asserted zero.

| Card | Micro1 examples/s | Micro2 examples/s | Observed ratio | Micro2 phase allocation |
| --- | ---: | ---: | ---: | ---: |
| RTX3090 | 8.529 | 16.389 | 1.922 | 15,683,921,920 bytes |
| RTX4090 | 8.746 | 15.636 | 1.788 | 15,683,921,920 bytes |

Micro1 maximum phase allocation is11,703,006,720 bytes on both cards. Selected step3 and primary score1.0 match; selection CE differences are1.833e-6 and1.170e-6. Maximum final gate-logit differences are0.00717211 and0.00898695. Timing covers three fresh updates with potentially different contention; it is not a controlled repeated benchmark. Phase maxima include stress probes and avoid recovery-counter resets.

Twenty of24 qualification cases are independently reviewed:60 fresh and20 replay updates. Both FEVER cutoff and LoRA micro2 pairs remain before the final per-method/card microbatch recommendation. Root's conditional CPU final-freeze gate still requires all24 actual checks and the recommendation, followed by separate final root plan review before GPU. No pilot/full-fit release is issued.

Root separately reported verification and acceptance of the fresh4B artifact within the short zero-update basis-only scope. That grants no4B fitting or campaign approval.

[Machine evidence](fever-independent-micro2-review-r1.json), reader and logs: shared `scaling/audit/review-v35/`.
