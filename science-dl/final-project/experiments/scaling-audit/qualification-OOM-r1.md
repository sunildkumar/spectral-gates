# Actual 1.7B qualification memory failure

**DO NOT MERGE — required GPU shape qualification failed.** The first
CounterFact-independent microbatch-1 job failed on both RTX 3090 and RTX 4090
at the masked-2048 stress forward. No optimizer training or portable replay
update occurred. Microbatch-2, cutoff and LoRA remain unverified, not measured
failures.

| Shape, microbatch 1 | Valid / padded / answer tokens | Result on both cards | Peak allocated bytes |
| --- | --- | --- | ---: |
| Representative real fitting row | 10 / 10 / 1 | Finite forward/backward | 8,355,981,312 |
| Longest actual fitting row | 297 / 297 / 1 | Finite forward/backward | 10,265,490,432 |
| Same row right-padded to 2048 | 297 / 2048 / 1 | OOM in LM-head forward | 24,267,068,416 |

The auditor directly loaded all six saved shape tensors, verified identical
inputs across cards, checked every valid-prefix token/label/mask, and confirmed
1751 padding tokens have zero attention and ignored labels. The failed probe
does not replace or truncate the original 297-token row. Initial training
microbatch identity/hash and the successful shape-input hashes also verify.

Both tracebacks stop at `shape_probe`'s model forward, inside the LM-head linear
projection, before loss computation/backward for the padded case and before
`trainer.train`. The requested allocation is 1,245,708,288 bytes: the FP32
full-vocabulary output for 2048 positions. The OOM message reports about
22.51 GiB then allocated, only 483.13 MiB reserved-but-unallocated, and insufficient
free device memory for the additional 1.16 GiB. Recorded overall peak reserved
memory is 24,767,365,120 bytes. Peak and instantaneous OOM memory describe
different moments; neither is an optimizer-training peak.

Representative/real-longest forward-backward times were 0.1615 / 0.1764 seconds
on the 3090 and 0.1427 / 0.1176 seconds on the 4090. These single probes are
partial shape measurements, not completed training throughput comparisons.
Job elapsed times to failure were 327.49 and 308.43 seconds respectively.

Initial device coherence passed, initial fitting loss and adapter smoke were
recorded, and the successful shape probes report finite gradients. Later
optimizer/frozen-training/selection/reload/recovery checks were not reached.
No training history, next-update or replay archive exists. Each serial queue
stopped after its first failed job, leaving five queued jobs; both microbatch-2
queues remain unlaunched. Failed leases remain subject to root disposition.

The new basis's numerical acceptance remains valid within its zero-update scope.
This OOM does not establish infeasibility of actual 297-token training, nor
feasibility of three updates/recovery. Keep both distinctions explicit.

Root authorized a revised-plan proposal that bounds campaign support by audited
actual fitting, selection and assessment lengths, optionally adding a 512-token
masked stress case. Preserve the tokenizer's 2048 reject-truncation limit,
exact data, FP32 execution, effective batch 128 and answer-token objective.
Record 2048 stress as unsupported on both cards. The revised source, complete
length audit and exact fresh plans need root review before any GPU retry; no
kernel, precision, checkpointing or allocator change is required solely to
remove padding outside that bounded campaign scope.

[Machine evidence](qualification-OOM-r1.json) binds both reports, partial shape
results, raw tensors, plan identities and tracebacks. Shared independent evidence
is under `scaling/audit/review-v16/`. No failed output, lease or running source
was modified by the auditor.
