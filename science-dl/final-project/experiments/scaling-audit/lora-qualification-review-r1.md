# Completed CounterFact LoRA qualification

Both bounded325/stress512 CounterFact-LoRA microbatch-1 cases pass independent
raw review. Each completes three updates plus one exact portable replay,
with the declared384 examples /6545 input /390 answer tokens. All23 reported
checks pass, including zero-update source identity, frozen state, optimizer-only
adapters, selected reload, placement, source restoration and extended recovery.

The168 saved A/B matrices contain688,128 trainable parameters across all84 MLP
targets, rank1/alpha1/scaling1/dropout0. Every B matrix begins exactly zero.
All84 A updates are zero at step1; subsequent A learning and B learning verify
directly in raw history. All84 A and84 B matrices change finitely by the end.
Raw complete adapter/optimizer/scheduler state, cursor/exposure, selection,
patience, RNG, selected snapshot and tokenization replay exactly.

The actual297-token prefix, raw masks/labels/counts and512-padded CE invariance
also verify. No assessment is accessed.

| Card | Update-only examples/s | Total job seconds | Maximum recorded allocated bytes |
| --- | ---: | ---: | ---: |
| RTX3090 | 7.929 | 415.39 | 10,478,196,736 |
| RTX4090 | 6.139 | 455.53 | 10,478,196,736 |

These few updates are qualification measurements, not a definitive hardware
benchmark or a method-quality comparison. [Machine evidence](lora-qualification-review-r1.json)
binds exact reports and replay archives. Shared evidence:
`scaling/audit/review-v22/`. FEVER, microbatch-2, pilots and full fits remain
unverified or separately gated.
