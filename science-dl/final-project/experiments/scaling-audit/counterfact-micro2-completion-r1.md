# CounterFact micro2 completes on both cards

The three newly completed cases pass independent raw review: RTX3090 cutoff and LoRA on both cards. Cutoff passes all21 checks, all84 scalar parameters change finitely, and initial profile/temperature/bound remain valid. Each LoRA case passes all23 checks; all84 A/B pairs learn, initial B is zero, first-step A update is zero, and subsequent A/B learning verifies. Raw optimizer states and every extended replay field match exactly. Saved2x297/2x512 inputs, masks, counts and CE invariance pass.

Each case consumes384 examples,6545 input tokens and390 answer tokens in three fresh updates, plus one replay update. Compared with micro1, source/basis/initial state/seeds/configuration/order/selection and effective128 remain fixed. Only microbatch2/accumulation64 replace1/128. Full-window answer-token normalization remains unchanged.

| Newly reviewed case | Micro1 examples/s | Micro2 examples/s | Observed ratio | Micro2 maximum phase allocation |
| --- | ---: | ---: | ---: | ---: |
| RTX3090 cutoff | 7.665 | 14.416 | 1.881 | 15,683,405,824 bytes |
| RTX3090 LoRA | 7.929 | 12.898 | 1.627 | 14,576,724,480 bytes |
| RTX4090 LoRA | 6.139 | 15.757 | 2.567 | 14,576,724,480 bytes |

Selection step3 and primary score1/3 match the micro1 cases; CE differences are1.262e-6,1.003e-6 and2.344e-6. Within-plan replay is exact; recorded cross-microbatch parameter differences are not required to be zero. Three-step throughput observations under potentially different contention do not constitute controlled repeated benchmarks. Phase maxima include stress probes and avoid final-counter resets.

All twelve CounterFact cases across methods, cards and microbatches now pass. Combined with FEVER micro1, coverage is18/24 cases:54 fresh plus18 replay updates. Six FEVER micro2 cases remain before the final recommendation, conditional CPU pilot freeze and separate root exact-plan GPU approval. No pilot/full-fit or4B campaign release is issued.

[Machine evidence](counterfact-micro2-completion-r1.json), readers and logs: shared `scaling/audit/review-v33/`.
