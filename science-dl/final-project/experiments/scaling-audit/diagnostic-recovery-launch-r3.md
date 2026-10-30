# Exact r3 diagnostic-collection launch review

**DO NOT MERGE — required verification failed.** The original Bios CE failure
remains unresolved. **The exact r3 diagnostic-only launch is accepted with stated
limitations** to collect remaining evidence; this is not numerical acceptance,
fitting qualification, 4B permission or a criterion waiver.
Root subsequently launched the reviewed job as PID `3597421`; the auditor
performed CPU-only review and launched no duplicate.

Independently verified all 210 sealed files. Exactly the CLI, control helper and
focused test file differ from r2, and all three match the committed `da5378e`
bytes covered by the auditor's three changed-path CPU tests. No broad tests were
rerun. Model/factor inputs and the auditor-identical fixture bundle are unchanged.

| Reviewed artifact | SHA256 |
| --- | --- |
| Recovery plan | `73ae5938233aeb5046a556d70ad1ea8b11f97adce41157842564f33d5c7d9daf` |
| Source manifest | `c41180407dbb47eb111905d7d2eeec8dfc88293910462b2768855635cc808946` |
| Launch script | `4ebdc8841043e6d7a9a499c33b9dd8d2a17777818bc5c4b01a5a171a47b71411` |

Verified declared input/evidence hashes, including the preserved r1 failure,
final focused-test log and CPU numerical diagnosis. Parsed argv, environment and
console redirection match the plan. The only new execution option is explicit
`--collect-ce-violations`: both original CE bounds stay at `1e-4`, failed
comparison/candidate flags remain false, and aggregate candidate acceptance
cannot become true while any original check fails. Scientific acceptance remains
false unconditionally. Nonfinite, state/identity/count, prediction,
relative-output, primary-score and exact-identity failures still stop.

Also inspected the hashed CPU diagnosis and its source. The selected matrix's
identity matches original factor metadata. Promoting the same saved factors for
FP64 multiplication leaves relative reconstruction residual `2.77244e-6`
versus `2.79681e-6` for FP32 multiplication; saved GPU CE and CPU FP64 CE differ
by at most `4.64725e-7` on the retained QA/FEVER logits. No new SVD or factor/model
write occurred. This supports investigating stored-factor residuals on that
representative matrix, but does not causally isolate the Bios failure or waive
its bound. The failed Bios logits were not archived.

The seven-form replay is justified as a bounded paired diagnostic for the
remaining factorized, near-open and LoRA evidence. Its declared fresh prefix
avoids a new resume framework; it preserves the prior successful and failed
records and does not rerun the standalone floor or historical 0.6B regression.
There are zero optimizer steps, no assessment and no automatic retries.

Exact root command after archiving the failed-lease disposition and verifying
the device is idle:

```sh
bash /millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/control-recovery-r3/run-1.7B-diagnostic.sh
```

Device: `bumbershoot2`, `GPU-78f61f97-3526-216d-f682-95adf299afe8`.
Unique output:
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/1.7B/prediction-controls-4090-r2-diagnostic`.
The existing lease/hardware checks remain authoritative; this review neither
clears the failed lease nor launches a job.

Exit zero means collection completed, not that required criteria passed.
Next review must inspect every original false CE flag, the complete control
coverage and actual prediction/state evidence before any scientific disposition.
All 48 full-fit reviews remain pending.

Machine-readable verification:
[diagnostic-recovery-launch-r3.json](diagnostic-recovery-launch-r3.json).
Shared evidence:
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/review-v8/`.
