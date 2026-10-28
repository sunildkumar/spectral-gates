# Multidataset callback verification

The shared validation callback now measures document-isolated LM CE and the
frozen downstream suite during gate training, with independent cadences,
baseline deltas, complete-suite aggregation and recoverable local evidence.
It leaves checkpoint selection to the training objective. The
[API/configuration guide](../../MULTIDATASET_EVALUATION.md) includes integration,
selected reload, output schema and runnable smoke/plot commands.

Original verification used reviewed 018 commit
`e69a25a744bd9b39227a7aba1362582f67672205`. Ticket 018 is now merged into
`main` through `ce0b55da1a2c452986a2e23614eb3eab8d4ff66b`, and this change
targets `main`. Historical execution/source hashes remain unchanged. The
[artifact index](artifacts.json) binds the unchanged full baseline:
`base-evaluation-fef7718b26613a260267c7cb8d0bafabc668f609012a7046dd941a9301b7d057`.
Its suite SHA256 is
`e395ce03030303f40bc1fa1e847866989031e520aad279ef3e557188cb42bb1e`;
baseline-index SHA256 is
`bbe9fc893dd013923a2547e4477b08b22b8a9c8f8d2c72465e502b0677ee5640`.
The full baseline remains macro task score **46.95824329** and LM CE
**3.060711653** over **1,430,285** targets.

## Results

| Check | Measured result |
| --- | --- |
| CPU suite | 378 tests and 11 subtests pass; 18 new integration cases |
| Pretrained task smoke | Exact callback/standalone equality for all metrics in all ten task variants |
| Pretrained LM smoke | Exact equality on 2 documents, 2 chunks and 496 valid targets; CE 3.3484244405573858, perplexity 28.45786125147777 |
| Training-state integrity | Parameters/buffers, data position, mixed modes and Python/NumPy/CPU/CUDA RNG unchanged |
| Numerical policy | Baseline deterministic-algorithm flag applied; trainer flag restored |
| Duplicate handling | Completed events and sink receipts reused |
| Optimization | Zero pretrained optimizer updates; no scientific gate training |

CPU checks use the real shared generation, candidate, MC1/MC2 and LM scorers on
synthetic data and a tiny random Qwen. They compare uninterrupted and resumed
training for single, two and all-MLP target lists, including selected reload and
an unrelated callback. They check uneven LM target counts/positional padding,
baseline mismatch rejection, changed source weights/data bytes, primary and
secondary failures, invalid coverage, interrupted LM evaluation, gradients and
optimizer preservation, torn history, missing terminal records, damaged evidence,
sink delivery recovery and duplicate final events. Existing tests cover both
gate formulations. Lint and formatting checks pass.

The GPU smoke loads the pinned Qwen3-0.6B Base in FP32/eager/TF32-off mode and
installs one layer-0 `down_proj` independent gate target at 0.99, without updates.
It first verifies compatibility with the **full** production baseline binding.
Its numerical comparison uses separately identified subsets: first two complete
monitoring groups per task (6 CounterFact prompts and 12 TruthfulQA pointwise
rows; 2 rows for each other variant), plus two complete original LM validation
documents. One additional validation-source document is assigned to an unused
training partition by the unchanged seeded split procedure.

Subset CounterFact uses the shared generation/answer scorer, rather than its
historical entire-partition wrapper. The smoke keeps original source/protocol
hashes and measures a separate subset baseline. Its scores do not estimate the
full benchmark or establish transfer. Full per-task metrics, raw comparisons
and hashes are in [verification.json](verification.json) and the referenced
external evidence. No reserved CounterFact test was read or scored.

## Cost and limits for training

| Measurement | Seconds |
| --- | ---: |
| Small-subset LM channel attempt, including post-state check | 8.99 |
| Small-subset downstream channel attempt, including post-state check | 12.60 |
| Entire callback call, including shared preflight | 40.10 |
| Duplicate reuse call, including input/source integrity checks | 18.27 |
| Complete smoke process: preparation, load, subset baseline and comparisons | 115.90 |
| 018 full downstream evaluation, untouched-model reference | 836.57 |
| 018 full LM evaluation, untouched-model reference | 96.48 |

Full source/data hashing dominates the small-subset preflight. The channel times
exclude that shared work; do not sum a repeated preflight field twice. 018's
reference task time sums its individual tasks, not parallel-worker elapsed
time. Neither the small smoke nor this untouched-model reference establishes
all-MLP callback cost. 020 must profile its actual active model and declare a
slower downstream cadence if needed before training. Defaults remain step 0,
every 100 updates and final, separately configurable by channel.

The callback's downstream results are diagnostic. 020 must select and stop
using **LM validation CE only**. This ticket adds no training objective, new
scientific dataset, benchmark protocol selection or downstream-based tuning.
The journal supports one writer. A lost past gate state must be restored from
its checkpoint before that exact interrupted event can be reproduced.

The W&B sink was exercised offline through existing tracking code, retaining
local sync files and independent step axes. No online run was published.
Three GPU smoke versions are retained: the initial passing comparison, the
cost/RNG telemetry comparison, and the final comparison with explicit baseline
algorithm-policy binding. Their original results remain in the artifact index;
the final run archives exact executed sources matching this implementation.
Both GPUs were verified idle after completion; GPU 1 was never used.

## Figures and reproducibility

![Synthetic callback/resume curves](cpu-integration-curves.png)

These curves use the tiny random-model CPU integration fixture. They demonstrate
step alignment and separate selected reload markers; they are not pretrained
learning results. Secondary variants are dashed and each task retains its delta.

![Partial pretrained smoke diagnostics](pretrained-smoke.png)

This single-step plot shows all smoke task scores and deltas without implying a
training trajectory. Rebuild both figures using `plot_multidataset_evaluation.py`
with the histories referenced in [artifacts.json](artifacts.json).

Persistent evidence is under
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket019`.
`execution-record-v2.json` records runtime/cache paths, commands, dependency,
earlier runs and GPU release; `smoke-v3/executed-sources` contains executed code.
Both compatible shared runtimes were reused with `uv run --no-sync` throughout.
