# Parameter-matched LoRA on FEVER

[Ticket 041](../../tickets/041-fever-parameter-matched-lora.md) compares all-MLP
independent gates with rank-one LoRA using the same 86,016 trainable
parameters. Each LoRA run adapts 21 uniformly chosen matrices from the
full list of 84 Qwen3-0.6B Base MLP projections. The three placement draws
vary while the training settings and random seed remain fixed. See the
[results and paired comparisons](results.md).

## Protocol

[The ordered placement lists](placements.json) were committed before any
training score. The sampler sorts all full module paths lexicographically,
then runs Python `random.Random(seed).sample(paths, 21)` for seeds 4101,
4102, and 4103. Each draw has 21 distinct targets without stratification.
Rank-one LoRA uses alpha 1 and zero dropout, with its existing exact-dense
initialization. The loader checks the exact target list and its recorded
order during checkpoint loading.

The versioned Ticket 039 workflow supplies the group-disjoint FEVER split,
model revision, loss, scorer, batches, optimizer settings, and stopping
schedule. We keep 200 updates, microbatch 8, accumulation 16, learning
rate 0.001, and initialization/training/shuffle seeds 11/13/17. Validation
uses the 039 cadence and its accuracy/CE/earliest-step selection rule.
The shared historical assessment is excluded from this run's training and
selection. Its inclusion in previous reports is documented by Ticket 039.

Each full run records the training exposure, frozen-state check, exact
adapter-only optimizer membership, adapter changes, selected reload, FLOPs,
and validation curve. Digest-bound assessment rows store only example IDs,
group IDs, and primary scores. Finalized 039 gate and rank-one LoRA results
and selected checkpoints are pinned before replay. Their original aggregate
scores are reproduced on the same assessment membership to obtain matching
per-example records. Paired changes and intervals are conditional on each
fixed placement and vary by FEVER assessment group, while the range of
the three results describes placement variation at one training seed.

## Run and reproduce

Use one verified released BS2 device per placement and the pinned project
runtime. [The launcher](launch.sh) checks the device UUID and prior release
under the host/device coordination locks. From the immutable project
checkout, run a smoke on the assigned device and verify its result first:

```bash
experiments/fever-matched-lora/launch.sh 0 smoke-v1 4101
experiments/fever-matched-lora/launch.sh 0 full-v1 4101
```

The other placement seeds use the same command with their verified device
index. The launcher uses the shared artifacts at
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket041`. Once the selected
039 outputs are pinned and an assigned device has been released, run
`experiments/fever-matched-lora/launch.sh <released-index> references-v1`
to reproduce the reference scores. Then summarize the saved outputs:

```bash
uv run --no-sync --locked --with pyarrow==19.0.1 python fever_matched_lora.py summarize \
  --fits <artifact-root>/full-v1 \
  --references <artifact-root>/references-v1 \
  --output <artifact-root>/results-v1.json
```

## Exposure-based early stopping

The `early-stop-v1` runs compare the same three frozen target draws against
independent gates and rank-one LoRA across all 84 projections. These runs use
the same data, seeds, batch sizes, optimizer, and learning rates as the
200-update comparison. The cosine schedule is set to the newly resolved
four-epoch budget. The [main supervised policy](../../SUPERVISED_TRAINING.md)
measures validation at initialization, every quarter epoch, and at the terminal
update. After a half-epoch grace period, a gap of 0.75 fitting epochs without an
accuracy improvement strictly greater than 0.001 over the patience anchor
stops training. Validation accuracy selects a checkpoint, with CE and earliest
step breaking ties. Assessment is performed after reloading that checkpoint.

On a released BS2 device, run
`experiments/fever-matched-lora/launch.sh <index> early-stop-v1 <arm>`
from the immutable checkout. Arms are `independent`, `lora-r1`,
`4101`, `4102`, and `4103`. Each arm writes to its own path under
`ticket041/early-stop-v1`. The historical fixed-budget runs remain in
`ticket041/full-v1`.

Once all five reports are complete, pair their selected-checkpoint assessments
on CPU:

```bash
uv run --no-sync --locked --with pyarrow==19.0.1 python fever_matched_lora.py \
  summarize-early-stop --fits <artifact-root>/early-stop-v1 --output <new-summary.json>
```

See the [four-epoch comparison](results.md#four-epoch-cap-and-validation-based-early-stopping)
and [full-precision result evidence](early-stop-results.json).
