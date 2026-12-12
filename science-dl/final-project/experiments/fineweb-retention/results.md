# Held-out FineWeb loss with task-trained gates

The same comparison also covers Qwen3 Base at 1.7B and 4B. [Cross-scale FineWeb results](scaling.md)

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

## Comparison with rank-1 LoRA

Rank-1 LoRA raised FineWeb loss relative to the dense base on **8 of eight tasks**
with paired intervals above zero. The paired gate-minus-LoRA interval was
above zero on **8 of eight** and below zero on **0 of eight**.
The largest gate-minus-LoRA difference was +0.724 nats/token on CounterFact.

Dense reference loss was **3.060712 nats/token**.

| Source task | Gate Δ vs dense | LoRA Δ vs dense | Gate − LoRA (95% paired CI) | Native score, gate / LoRA |
| --- | ---: | ---: | ---: | ---: |
| CounterFact | +2.148 | +1.425 | +0.724 [+0.706, +0.742] | 53.06 / 56.33 |
| HotpotQA | +0.140 | +0.029 | +0.111 [+0.109, +0.114] | 14.93 / 15.93 |
| FEVER | +0.235 | +0.015 | +0.219 [+0.215, +0.223] | 79.99 / 81.11 |
| Bios Gender | +0.475 | +0.022 | +0.453 [+0.445, +0.462] | 99.68 / 99.73 |
| Bios Profession | +0.710 | +0.074 | +0.636 [+0.623, +0.648] | 91.28 / 91.70 |
| Epistemic Reasoning | +0.069 | +0.003 | +0.066 [+0.065, +0.067] | 99.33 / 92.00 |
| WikidataQA | +0.719 | +0.364 | +0.355 [+0.347, +0.363] | 82.18 / 86.86 |
| TruthfulQA T/F | +0.250 | +0.007 | +0.243 [+0.239, +0.247] | 74.83 / 72.11 |

Loss differences are in nats per valid token. Native scores use the original
task metrics on a 0–100 scale. TruthfulQA uses the normalized T/F correct-label
probability-selected checkpoints and reports that same metric on assessment.

The LoRA comparison reuses eight selected checkpoints on the same frozen
FineWeb documents, token masks, batch size, and FP32 eager scorer. The four
RTX 3090 workers reproduced the archived dense control’s loss exactly on the
fixed three-chunk check before scoring. Each arm verified the adapter tensors,
reloaded the checkpoint and reproduced its loss on those chunks, and restored
the dense state hash. Paired intervals use 10,000 resamples of whole documents
and measure uncertainty conditional on these trained checkpoints.

The independent gates used 86,016 trainable parameters and rank-1 LoRA used
344,064 across the same 84 MLP projections. This compares the actual
task-selected configurations and includes one checkpoint per method and task.
It measures the effect of keeping each intervention active during ordinary
web-text prediction. The frozen backbone is recoverable by removing the
intervention.

The eight LoRA scoring passes used 0.47 GPU-hours in total.
The [verified comparison](lora-comparison.json) records the losses, paired
intervals, native task scores, artifact hashes, and device identities.
See the [scorer](../../evaluate_fineweb_lora.py) and
[leased launcher](launch-lora-bs1.sh) for reproduction.

## Matching the parameter budget on FEVER

The three rank-1 LoRA placements and their independent-gate reference
from the [parameter-matched FEVER experiment](https://github.com/sunildkumar/nyu/pull/147)
each used 86,016 trainable parameters. The gates covered all 84 MLP
matrices. LoRA adapted 21 randomly drawn matrices per placement.

| FEVER checkpoint | Selected step | FEVER accuracy | FineWeb CE | Δ vs dense, nats/token (95% paired CI) | Gate − LoRA (95% paired CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent gates | 200 | 80.24% | 3.2536 | +0.1929 [+0.1896, +0.1963] | — |
| Rank-1 LoRA, placement 4101 | 175 | 78.82% | 3.0653 | +0.0046 [+0.0043, +0.0049] | +0.1883 [+0.1849, +0.1917] |
| Rank-1 LoRA, placement 4102 | 175 | 78.87% | 3.0650 | +0.0043 [+0.0041, +0.0046] | +0.1885 [+0.1852, +0.1920] |
| Rank-1 LoRA, placement 4103 | 200 | 79.38% | 3.0719 | +0.0112 [+0.0108, +0.0116] | +0.1817 [+0.1784, +0.1850] |

LoRA’s loss increase averaged +0.0067 nats/token
across the three placements. The gate raised loss more than every placement,
with all three 95% paired gate-minus-LoRA intervals above zero.
The archived FEVER accuracy intervals for each placement versus the gates
included zero. All runs used the same training seed. FineWeb intervals
describe uncertainty over documents conditional on the selected checkpoints.

The FineWeb dense control was 3.060712 nats/token. The workers
used the same scorer, corpus, original token masks and batch size as the
eight-task comparison. They reproduced the archived dense loss on the fixed
three-chunk check before scoring. The four checkpoints were reloaded and
checked for exact state or loss fidelity and restoration of the dense weights.

See the [verified measurements](matched-fever-comparison.json),
[scorer](../../evaluate_fineweb_matched.py), and
[device-checked launcher](launch-matched-bs1.sh).
