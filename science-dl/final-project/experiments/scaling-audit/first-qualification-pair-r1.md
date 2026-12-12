# First completed bounded qualification pair

Both fresh CounterFact-independent microbatch-1 jobs pass independent raw
qualification review: RTX3090 and RTX4090, source `c075ee9`, bounded325/stress512
plans. This accepts these two cases only. Remaining tasks, methods and microbatch
candidates, pilots and full fits receive no acceptance from this result.

Each case completed three fresh updates plus one portable replay update,
consuming the declared 384 examples, 6,545 valid input tokens and 390 answer
tokens in the exact frozen order. All 172,032 gate components changed finitely;
maximum gate-logit movement was 0.60054994. Optimizer membership, frozen training,
selected reload, CPU retained originals, resumed placement and restored source
checks pass.

The auditor directly loaded initial/final/selected adapters, both raw next-update
archives, optimizer moments and shape tensors. Gates, complete optimizer state,
scheduler, cursor, exposure, selection, patience, RNG hash, selected snapshot hash
and tokenization replay exactly on each card. Selected step3 reload matches the
stored score/CE. All factor references remain bound to the accepted new basis.
No assessment was accessed by these jobs.

The representative10, actual297 and masked512 forward/backward probes are finite.
The masked case preserves the entire 297-token prefix and one answer token;
padding masks and ignored labels verify, and CE difference stays within `1e-4`.
This does not revise the preserved masked2048 failure or claim general2048
support.

| Measured interval | RTX3090 | RTX4090 |
| --- | ---: | ---: |
| Three training updates | 44.80 s | 50.02 s |
| One recovery update | 15.25 s | 14.97 s |
| Reported validation/checkpoint intervals | 15.27 s | 18.61 s |
| Total job | 970.03 s | 1004.25 s |
| Unattributed remaining wall time | 894.71 s | 920.65 s |
| Training examples / update-second | 8.57 | 7.68 |
| Training examples / total job-second | 0.396 | 0.382 |

The jobs made durable progress and completed; a single idle-GPU snapshot was not
a stall diagnosis. `ReferencedFactors.load` rehashes and loads about5.64GB of
factors, then `qwen_gates.load_gates` validates all84 factors by full dense source
reconstruction on CPU. That reconstruction entails about4.329e12 multiply-add
FLOPs per reload under the declared one-thread settings, and the selected,
initial and portable-resume loads repeat the path. Source inspection and saved
artifact intervals make this a plausible major overhead source. No stack profile
or isolated phase timing establishes how much of the remainder belongs to
hashing, matrix validation, other diagnostics or cleanup.

There is concrete repetition in the startup call graph: the child hashes all
model files through two `load_spec` calls and twice inside pretrained identity
resolution. Initial spectral installation also validates each single-target
checkpoint, restores it, then validates all84 extracted artifacts again during
combined installation. These are static source observations, not attributed
runtime measurements. Consolidating redundant work is a possible later
optimization, with provenance/tamper guarantees retained; it is not a prerequisite
for healthy queues or CPU pilot-input preparation. Longer runs can amortize fixed
qualification costs, without this report predicting full-fit wall time.

Logged GateTrainer cumulative rates also include its pretraining diagnostics and
subsequent validation/checkpoint work; they are not pure update throughput.
The table uses the separate completed RecoveryProbe timings. Three-update
qualification is not a definitive GPU hardware benchmark. Preserve provenance
checks and running queues; any optimization needs a separately reviewed change.

[Machine evidence](first-qualification-pair-r1.json) binds exact reports and raw
replay hashes. Shared evidence: `scaling/audit/review-v20/`. No profiler,
interruption, retry, running-source edit or GPU launch was performed by the
auditor.
