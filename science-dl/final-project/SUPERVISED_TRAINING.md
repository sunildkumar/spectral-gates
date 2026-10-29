# Shared supervised fitting

Task adapters use `SupervisedTask` in `supervised_training.py` with the existing
`GateTrainer`. They do not need a separate trainer or a copy of CounterFact's
historical `full_fitting.py`. That executed driver retains its fitting-CE policy.
FineWeb keeps its independent language-model policy.

## Adapter contract

| Field | Contract |
| --- | --- |
| `name` | Stable task/protocol name |
| `fitting` | Nonempty list with unique `example_id`; standard answer rows also have `question` and `answer` |
| `collator` | Returns the shared answer-only tensors, lengths, masks and `example_ids` |
| `validation(model, step)` | Scores only selection-validation membership; returns finite scalar metrics |
| `primary_score_name` | Returned metric to maximize; default `primary_score` |
| `selection_loss_name` | CE tie-break on supervised validation targets; default `selection_ce` |
| `identity` | JSON dictionary binding source revision/content, split membership, tokenizer, response semantics and scorer settings |

Validation must return the named primary metric and `selection_ce` (or the
explicitly configured `selection_loss_name`).
Other finite scalar metrics are logged. TruthfulQA MC2 is probability mass:
name its metric accordingly instead of calling it accuracy. The evaluator
closure must obtain its active gate handle from `trainer.handle` after resume.
The trainer preserves model modes and Python/NumPy/Torch RNG while validating.

TruthfulQA's `selection_ce` is measured on the pointwise true/false supervised
validation targets. MC2's existing QA-answer `answer_nll`, `answer_tokens` and
answer-loss summaries retain their original meaning and can be returned
alongside it. They are not aliases for pointwise CE. For CounterFact, the
existing `token_mean_answer_loss` can be configured explicitly as the tie-break.
The legacy `GateTrainer` default still uses that field.

Ticket 022's `evaluate_task` returns an envelope containing `rows`, `identity`
and `metrics`; the latter also contains the string `primary_metric`.
`validation_metrics(result)` copies its numeric metric payload, omitting only
that name. Keep the original envelope in the run's evaluation journal.

```python
from supervised_tasks import load_contract, task_data, evaluate_task
from supervised_training import validation_metrics

manifest, pools = load_contract(contract_path)
fitting = task_data(manifest, pools, task_name, "fitting")
selection = task_data(manifest, pools, task_name, "selection_validation")

def validation_hook(model, step):
    result = evaluate_task(model, tokenizer, selection, batch_size=validation_batch)
    # Archive the full result under this step before returning its scalar payload.
    return validation_metrics(result)
```

Supply `fitting.supervised` to `SupervisedTask`, bind both `fitting.identity` and
`selection.identity` in its identity dictionary, and use the default metric names
`primary_score` / `selection_ce`. Adapter loading and assessment remain outside
the optimizer. The evaluated 022 interface is recorded in the audit's dependency
identities; its files are integrated separately by 023.

The standard objective is causal CE on response tokens only, shifted once and
normalized over **all valid response tokens in the current accumulation window**.
Prompts and padding contribute nothing; short epoch-final windows use their
actual counts. Tokenization and real-EOS policy belong to the adapter contract.
`PreparedAnswerCollator(AnswerOnlyCollator(tokenizer), fitting)` caches exact
encodings once and pads per batch. It rejects changed row contents and duplicate
IDs. It does not cache a different task's interpretation of a gold response.

## Exposure policy and construction

`ExposurePolicy` defaults to evaluation every 0.25 fitting epochs, grace of
0.5 epochs, patience of 0.75 epochs and an initial ceiling of four epochs.
The score threshold is an absolute **0.001** on a score in [0, 1] (0.1 percentage
point for accuracy). Declare a suitable threshold if the score uses another scale.
Ticket 021's procedure pilots deliberately use a two-epoch ceiling.

```python
from dataclasses import replace
from gate_training import GateTrainer
from supervised_training import ExposurePolicy, SupervisedTask

task = SupervisedTask(
    name=task_name, fitting=fitting_rows, collator=collator,
    validation=validation_hook, identity=protocol_identity,
    primary_score_name="primary_score",
)
policy = ExposurePolicy()
resolved = policy.resolve(len(task.fitting), microbatch, accumulation)
config = replace(
    declared_run_config,
    max_steps=resolved["max_steps"],
    validation_steps=resolved["validation_steps"],
    save_steps=resolved["updates_per_epoch"],
)
trainer = GateTrainer(
    handle=handle, run_config=config, output_dir=output_dir,
    **task.trainer_kwargs(), selection_policy=policy,
)
trainer.train(resume_from_checkpoint=checkpoint_or_none)
```

The caller declares optimizer, LR, schedule, effective batch and seed roles in
`RunConfig`. The policy resolves updates per epoch as
`ceil(ceil(N / microbatch) / accumulation)`, cadence as
`max(1, ceil(0.25 * updates_per_epoch))` and the budget analogously.
For 10,518 CounterFact rows and effective batch 128, there are 83 updates per
epoch, cadence 21 and a four-epoch ceiling of 332. A 17-row dataset has one
update per epoch and is measured every update. Resolution cannot create a
fraction of an optimizer update; log actual committed exposure.
An epoch refers to the expanded fitting rows: for example, TruthfulQA's
pointwise statements, after whole-question partitioning by its data adapter.
A flat score may stop before one complete epoch. Report exact consumed coverage;
seeing every fitting row is not a prerequisite for a valid early stop.

Checkpoint selection maximizes the exact primary score, then minimizes exact
validation CE, then keeps the earliest exact tie. Independently, patience tracks
a meaningful-score anchor: reset only when score is **strictly greater than
anchor + min_delta**. Several small gains can eventually exceed the anchor.
After grace, stop when committed examples since that anchor reach patience.
An improving CE at tied/worsening score can select a better checkpoint but
**cannot reset patience**. Falling fitting loss never extends the horizon.

Measure initial validation before updates, at cadence and on the final optimizer
boundary; a cadence/final coincidence is measured once. Final validation occurs
before checkpoint persistence. The trainer saves its meaningful-score anchor,
anchor exposure, last observed step and stop reason in each `runner.json`;
selected gates travel with the checkpoint. Relocated resume restores both
selection and patience. A checkpoint already stopped on score is rejected
rather than silently granting more patience. Identity checks bind policy and
metric name. Interrupted partial windows replay from the preceding complete
optimizer checkpoint.

Each resumable checkpoint also carries `metrics-history.jsonl`, with its SHA256
bound in `runner.json`. Resume restores the committed history and appends the new
session without overwriting the interrupted run's raw metrics. Older checkpoints
can recover the committed prefix from their original adjacent `metrics.jsonl`;
supervised resume rejects missing history when neither source is available.
The campaign writes the combined `fit/training-history.jsonl` and binds it in the
report, so selection/patience audits retain measurements from before relocation.
Run identity and stopping-state checks still apply to all resumed checkpoints.

Save resumable checkpoints once per epoch by default; selected gates are saved
at each improvement independently. A supervised stop forces a final resumable
checkpoint, including when it falls between regular saves. Initial and
selected-reload integrity checks need not hash the entire frozen model at every
selection event.

## Diagnostics and scope

The campaign stops at each failed integrity, coverage or selected-reload check
before entering assessment. A failed recovery check similarly blocks subsequent
baseline assessment. Failed checks and their names remain in the incomplete run's
report; no completed registry is published.

`summarize_supervised_campaign.py` audits completed registries for the families
declared in a plan: independent gates, cutoff gates, or rank-one PEFT LoRA.
Each declared family must contain all eight primary tasks exactly once. A
LoRA-only campaign therefore completes at eight verified fits; the two gate
families complete at sixteen. Pending or failed runs leave the corresponding
eight-task macro unset. LoRA registries additionally bind the adapter identity,
declared PEFT version, zero-update identity, 344,064 trainable parameters and
84 distinct MLP targets. All families use the same selection-history replay,
matched assessment membership, paired group bootstrap and TruthfulQA secondary
metrics. Published reports preserve a copy of the reporter source.

Use frequent task selection measurements only. Full-fitting CE, full fitting
generation, integrity hashes, selected reload and any assessment/transfer scoring
are distinct diagnostics with explicit timing. Initial/final/selected fitting CE
is sufficient for the procedure audit; full fitting generation is not required
at every selection event. Assessment never enters the hook.

Microbatch changes must preserve effective batch, example order, target masks
and window denominators. Profile the actual task's length distribution before
using the CounterFact recommendation for longer tasks. Keep immutable factor
references and the frozen model identity. Do not synchronize a shared environment
while another job uses it.

The [ticket 021 audit](experiments/gates/supervised-audit/README.md) records measured
defaults and limits. The [training guide](GATE_TRAINING.md) covers checkpoint
contents, objectives and existing CLI behavior.
