# Held-out FineWeb loss with task-trained gates

All eight Qwen3-0.6B task-trained gate checkpoints raise FineWeb
next-token cross-entropy while the gates are active. The absolute
increase ranges from **+0.069225** nats/token for Epistemic Reasoning to
**+2.148486** for CounterFact. In every comparison the document-paired
95% interval lies above zero.

| Model or source task | Selected step | FineWeb CE ↓ | Δ from dense | 95% paired interval |
| --- | ---: | ---: | ---: | ---: |
| Dense Qwen3-0.6B Base | — | 3.060712 | — | — |
| CounterFact | 90 | 5.209198 | +2.148486 | [+2.105895, +2.190707] |
| HotpotQA | 84 | 3.201040 | +0.140328 | [+0.137970, +0.142893] |
| FEVER | 162 | 3.295446 | +0.234735 | [+0.230743, +0.238887] |
| Bios Gender | 55 | 3.535774 | +0.475063 | [+0.466544, +0.483486] |
| Bios Profession | 189 | 3.771042 | +0.710331 | [+0.696117, +0.723449] |
| Epistemic Reasoning | 33 | 3.129937 | +0.069225 | [+0.067843, +0.070681] |
| WikidataQA | 130 | 3.780150 | +0.719438 | [+0.709266, +0.729711] |
| TruthfulQA T/F | 117 | 3.311153 | +0.250441 | [+0.246577, +0.254396] |

## Protocol

The evaluation uses the original Ticket 018 held-out FineWeb corpus with
2,048 documents, 3,904 document-isolated chunks, and 1,430,285 valid
next-token targets. It reuses the verified FP32 eager scorer with TF32 off,
batch size four, 512-token prepared contexts, and the original target masks.
The dense control was remeasured on the same RTX 3090 and scoring path as
every gated arm. This comparison measures loss while the learned gates
are active. It includes any effect of initialization retained in the
selected checkpoint.

The first seven task checkpoints follow the verified Ticket 025 transfer
registry. TruthfulQA uses the independently audited normalized T/F
probability-selected checkpoint at step 117. No checkpoint was selected
using FineWeb. Every arm verifies the selected gate logits, fixed original
factor provenance, an exact native-CE prefix after reloading the checkpoint,
and exact source-weight restoration.

The outcome is total next-token negative log-likelihood divided by the
number of valid targets. Confidence intervals are percentile intervals over
10,000 paired bootstrap draws of whole documents, with the same resampled
documents for the dense and gated model and token-weighted aggregation in
each replicate. They describe document-level uncertainty conditional on
these checkpoints. Larger CE indicates worse next-token prediction on
this specific corpus. These results do not measure classification
transfer or variation across training seeds.

## Reproducibility

- [Ticket 043](../../tickets/043-task-gates-fineweb-retention.md)
- [CPU preflight and scorer](../../evaluate_fineweb_retention.py)
- [Device-qualified launcher](launch-bs1.sh)
- [Original FineWeb baseline](../base-evaluation/README.md)

The plan and exact per-document losses stay in the shared archive. The
published summary retains each artifact's path and SHA256. The runner uses
the plan's original frozen token files and may only be invoked on an
explicitly released GPU. This completed run used BS1 physical GPU1.

## Verification and costs

[Independent reconciliation](verification.json) rehashed the actual chunk
and document artifacts and checked exact pairing, full coverage, equal
runtime settings, and the aggregate CE and difference for each arm.
[Qualification](qualification.json) exercised the independently audited
TruthfulQA T/F checkpoint before full scoring. The matched dense control
differs from the original 4090 reference by **+3.53e-09**
nats/token. The nine production scoring passes totaled **32.94
GPU minutes** with reload checks, qualification, and startup outside these
timed passes. BS1 GPU1 was released naturally after completion.

[Full summary and all artifact checksums](summary.json)

The shared `ticket043` root retains three startup attempts. The first used
an abbreviated source-path name and exited before claiming the GPU. The
second stopped on CUDA UUID spelling. The third verified the pinned dense
state and then stopped on a factor-codec argument. None scored the full
corpus or produced selected results. The completed run bindings are in
the summary and the failing lease reviews are archived separately.
