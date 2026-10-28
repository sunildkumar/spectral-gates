# Training-time LM and downstream diagnostics

`ValidationMonitor` now accepts a `SuiteEvaluator` as well as the existing
CounterFact `ValidationEvaluator`. Both use the same callback and Trainer.
The suite adapter calls `suite_scoring.evaluate_manifest` and
`evaluate_lm.evaluate_lm` with `method="learned", handle=trainer.handle`.
It resolves the active handle on each measurement, including after resume or
selected-checkpoint reload. Single, two and all-MLP target lists use this API.

Ticket 018 is merged into `main` through
`ce0b55da1a2c452986a2e23614eb3eab8d4ff66b`; this change now targets `main`.
The original verification used reviewed 018 commit
`e69a25a744bd9b39227a7aba1362582f67672205`, retained as execution provenance.
The [baseline index reference](experiments/base-evaluation/artifacts.json) supplies
the paths, expected byte hashes and content-addressed baseline identity. Keep
the frozen suite, protocols, monitoring membership and numerical settings.
This adapter does not prepare new scientific datasets or select checkpoints.

## Integration

Run in the compatible general runtime documented in [BASE_EVALUATION.md](BASE_EVALUATION.md).
The following can be placed after constructing an existing `GateTrainer` named
`trainer` and its pinned tokenizer:

```python
import json
from pathlib import Path

from multidataset_evaluation import SuiteEvaluator
from validation_monitor import ValidationMonitor

artifacts = json.loads(Path("experiments/base-evaluation/artifacts.json").read_text())
evaluator = SuiteEvaluator(
    tokenizer,
    suite_path=artifacts["suite"]["path"],
    baseline_path=artifacts["baseline_index"]["path"],
    baseline_sha256=artifacts["baseline_index"]["sha256"],
    artifact_id=artifacts["artifact_id"],
    output_dir=Path(trainer.args.output_dir) / "evaluation",
    batch_size=4,
    lm_batch_size=4,
)
monitor = ValidationMonitor(
    evaluator,
    history_path=Path(trainer.args.output_dir) / "evaluation.jsonl",
    lm_interval=100,
    downstream_interval=100,
).bind(trainer)
trainer.add_callback(monitor)
```

`trainer.train(...)` evaluates both channels on train begin (also at the resumed
state), their separate optimizer-update intervals, and train end. Defaults are
step 0, every 100 updates and final. An identical final state reuses the completed
event and its delivery receipt, avoiding duplicate evaluator work and ordinary
duplicate W&B samples. A non-cadence final state is measured. Resume does not
reset any other callback, its stopping state, optimizer, or data iterator.
Use the same journal and evaluation directory across resumes.

`interval=100` sets both channels; `lm_interval` and `downstream_interval`
override them individually with positive integers. Declare any slower downstream
cadence before a training run. The [cost profile](experiments/multidataset-evaluation/README.md)
distinguishes the small smoke from 018's complete baseline costs; it does not
establish all-MLP throughput. Profile the actual active target list for 020.

For an explicit measurement:

```python
events = monitor.measure(channels=("lm",))
lm_ce = events["lm"]["result"]["metrics"]["token_mean_ce"]
```

For selected reload, restore/install gates using the existing checkpoint API,
update `trainer.handle` to the active handle, then call:

```python
events = monitor.measure(
    phase="selected_reload",
    checkpoint="/absolute/path/to/selected/gates.pt",
)
```

`checkpoint` is optional metadata binding to an existing file. The active
model/gate hashes always identify what was actually evaluated. Supplying the
checkpoint adds its absolute path and byte hash; it does not load the file.
Selected reload is a distinct phase even if its gates equal a training event.

The returned CE can support 020's **LM-only** selection and stopping hook.
This callback never writes `trainer.selection`, chooses a checkpoint or changes
stopping controls. 016's existing fitting-based selection remains a separate
mechanism; 020 must explicitly implement its LM selection rule rather than
inherit that rule. Downstream scores and their peaks remain diagnostics.

## Identity, arithmetic and failure behavior

Construction checks the expected baseline byte hash and content-addressed ID,
the suite's canonical identity and byte hash, baseline completion, all eight
primary tasks, both secondary variants and their `1/8` or zero weights. Baseline
metrics must have complete ordered coverage, matching prompts/protocols,
model/tokenizer revisions, runtime versions, FP32/eager/TF32-off settings,
batch sizes and scoring implementations. Changing batch size requires compatible
new baseline measurements; it is not silently treated as equivalent.

Each measurement validates the actual original backbone through the handle's
saved original modules, all task pools, and the prepared LM inputs. It checks
the full active model state and optimizer state before/after evaluation and
checks the training data position, including on scorer failure. Evaluation
preserves mixed module modes and Python, NumPy, CPU and initialized CUDA RNG.
It never reads a training iterator or performs an optimizer update.

Task outputs retain primary scores, all secondary metrics and losses, counts,
coverage and baseline deltas. TruthfulQA MC2 contributes one primary task weight;
MC1 and LASER pointwise are separately labeled and contribute zero weight.
The aggregate is the **macro task score**, `100 * sum(primary_score / 8)`.
Score deltas in the journal are fractions at task level; the macro and plotted
task deltas are in percentage points. Task gold losses remain task-specific.

LM metrics retain exact `nll_sum`, `valid_targets`, `token_mean_ce` and perplexity.
They reuse FP32 token NLL with FP64 chunk sums and
`math.fsum(chunk_nll) / sum(valid_targets)`. Labels shift once; chunks are
independent documents with positional masks, and real EOS targets remain scored.
There is no pooling of task losses, task perplexities or per-batch LM means.

A task failure is retained with its exception and partial directory. Other task
scorers still run to expose coverage. The suite event is `incomplete`, the full
macro and delta are `null`, and `EvaluationIncomplete` propagates to the caller.
Even failure of a required secondary variant makes the suite event incomplete.
LM runs first by default, so its completed evidence survives a downstream
failure. A scorer interrupt such as `KeyboardInterrupt` propagates immediately
and records a failed attempt. Required failures must be fixed before research
execution proceeds; do not catch an error and report a partial macro.

## Durable records and tracking

The journal is append-only JSONL. Each channel has a key binding phase, optimizer
step, full active model and gate hashes, optional checkpoint reference, suite,
baseline, runtime, registry and implementation hashes. Records contain:

| Status | Content |
| --- | --- |
| `started` | Key, attempt number, unique output directory |
| `completed` / `incomplete` | Metrics, task successes/errors, elapsed time, hashed references to every retained file |
| `failed` | Exception, elapsed time and directory retaining partial output |
| `interrupted` | Earlier `started` record lacking a terminal record |
| `emitted` | Receipt for delivery through `trainer.emit` |
| `history_damage` | Exact hex bytes of an interrupted final append |

`duration_seconds` measures the channel attempt, including its post-evaluation
state check. `preflight_seconds` measures the shared input/identity/full-source
checks before the channel loop; it is repeated in channel records for context,
so count it once per `measure` call. Scorer-specific LM time and CUDA memory are
retained under `result.cost`. The smoke separately times the entire callback
call and the duplicate-reuse call, including preflight.

The baseline's `deterministic_algorithms` flag is part of event identity and
checked task metadata. Evaluation temporarily applies it and restores the
caller's deterministic/warn-only settings, including on failure. Thus Trainer's
deterministic training policy can coexist with 018's recorded evaluation policy.

Use one active writer per journal. Every attempt gets a fresh directory, even if an earlier worker was killed after
writing files. Completed events are reused only if all artifact bytes still
match their hashes. Missing or damaged artifacts trigger a fresh attempt and
preserve previous evidence. A torn final journal line is retained verbatim and
delimited before recording damage; other malformed history fails closed.

On resume, orphan `started` attempts are explicitly marked interrupted. The
current gate/step identity is evaluated independently; the adapter cannot
reconstruct a lost past gate state. Restore that checkpoint to retry that exact
event. Earlier completed and failed events are never deleted.

Delivery uses existing `trainer.emit`, hence the existing durable `metrics.jsonl`
and configured W&B `metric_sink`. `experiment_tracking.start_tracking` defines
independent optimizer-step axes for `evaluation/{phase}/{lm,downstream}/*`.
No prompts or checkpoints are uploaded by this adapter. Delivery is at least
once if a process dies between sink delivery and its journal receipt; ordinary
final and resume reuse does not emit another sample. Keep the journal as the
authoritative event identity.

The registry defaults to the shared scorer for every task and the LM scorer for
`lm`. Overrides must accept the same signature and return the same checked
schema. Registry source files and callable identities are bound to event keys;
changing a registered callable after construction is rejected. Runtime and
identity validation also apply to overrides.

## Runnable verification and curves

With an existing compatible runtime/cache and an owner-assigned physical GPU,
the following performs **no gate training**:

```sh
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python verify_multidataset_callback.py \
  --output /path/to/new/persistent/callback-smoke
CUDA_VISIBLE_DEVICES='' uv run --no-sync python plot_multidataset_evaluation.py \
  --history /path/to/new/persistent/callback-smoke/history.jsonl \
  --output /path/to/new/persistent/callback-smoke/diagnostics.png \
  --title "Partial pretrained machinery smoke; no training"
```

The smoke retains the first two complete groups from each original monitoring
pool and uses the original protocol. CounterFact's tiny subset uses its shared
generation/answer scorer; it is not the historical full-partition route.
The LM fixture uses three original validation documents, assigned with the
unchanged seeded split rule into one unused training document and two validation
documents. Its tokens and chunk rules are unchanged, but membership is smaller
and its baseline has a separate identity. Original source hashes are retained.
This smoke cannot replace the full 018 baseline.

The script checks compatibility with the full production baseline, then compares
callback and standalone learned-handle metrics on every subset task and LM
chunk, checks unchanged state and duplicate reuse, and writes offline W&B files.
The plotter also accepts a real training journal, preserving per-task regressions,
secondary variants, selected reload markers and gaps for incomplete macros.
