# Eight-task supervised spectral gates

**Complete; awaiting owner review.** All sixteen fits passed required coverage,
exposure, frozen/source, finite-learning, selection/stopping, selected-reload
and relocated-resume checks. Independent score/membership/provenance audits
passed, with zero failed fits. All ticket-023 device leases are released.
[Full results](results.md) and [final evidence/registry](final-results.json)
include valid null outcomes as well as improvements.

The shared [campaign driver](../../../supervised_campaign.py) connects
[022's gold-response data](../../../SUPERVISED_TASKS.md) to
[021's validation-selected Trainer](../../../SUPERVISED_TRAINING.md).
It fits eight independent task models for each attenuation formulation, using
all 84 MLP projections of pinned Qwen3-0.6B Base. Original factors, backbone and
biases stay frozen. Independent initialization is 0.99; cutoff initialization
uses temperature 32 and the versioned last-gate-0.99 mapping. Trainable counts
are 86,016 and 84.

## Declared fitting configuration

Both formulations start with Adam LR **0.3**, cosine decay, no warmup or clipping,
effective batch **128**, and initialization/training/shuffle seeds **11/13/17**.
This is a starting candidate inherited from the CounterFact procedure audit,
not evidence of optimal LR across tasks. No assessment-driven adjustment,
broad sweep, automatic extension or universal minimum step count is used.

| Task | Expanded fitting rows | Microbatch × accumulation | Updates/epoch | Selection cadence | Four-epoch ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| CounterFact | 8,943 | 8 × 16 | 70 | 18 | 280 |
| HotpotQA | 10,278 | 8 × 16 | 81 | 21 | 324 |
| FEVER | 9,160 | 8 × 16 | 72 | 18 | 288 |
| Bios Gender | 27,749 | 4 × 32 | 217 | 55 | 868 |
| Bios Profession | 13,452 | 4 × 32 | 106 | 27 | 424 |
| Epistemic | 1,400 | 8 × 16 | 11 | 3 | 44 |
| WikidataQA | 13,168 | 8 × 16 | 103 | 26 | 412 |
| TruthfulQA | 4,150 statements / 571 questions | 8 × 16 | 33 | 9 | 132 |

Microbatches passed the bounded 3090 shape qualification described below.
Batch 4 is used for selection and new assessment measurements. Reused baseline
predictions retain their complete original software/numerics/scorer/batch
configuration. Updates preserve actual valid-target normalization, including
short epoch-final windows.

Selection maximizes the task primary score, breaks ties by supervised selection
CE, then keeps the earliest exact tie. Patience has a separate meaningful-score
anchor: reset only above anchor + 0.001, grace 0.5 epochs, patience 0.75 epochs.
Initial, quarter-epoch and final-boundary measurements use only selection rows.
TruthfulQA primary is MC2 probability mass; pointwise true/false CE stays distinct
from QA-answer NLL. MC1 and pointwise scoring are secondary, with one task weight.

## Execution and evidence

The canonical data root is
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket022/campaign-v3`.
Outputs live in `/millcreek/home/sunil/nyu-artifacts/science-dl/ticket023`.
The [artifact index](artifacts.json) binds campaign source commit
`56076109a41c1531be4175fe395301f88a4d6619`, source/config byte hashes and the
qualified smoke's original `e1aac1200eace14203fdf76f0d167ef893da8582` identity.
[Declared jobs](declared-jobs.jsonl) retain every exact
run config and UUID assignment in one record per job.
`plan-v2.json` binds the full source commit/snapshot, data bytes/canonical identity,
factor configuration, sixteen configs and host/GPU UUID assignments.
The authoritative `queue.json` and `leases.json` serialize independent jobs.
Five Bumbershoot1 3090s and Bumbershoot2 GPU 1 are assigned; Bumbershoot2 GPU 0
was initially excluded and was later released for the supplemental assignment.
One local dispatcher starts one serial worker per allocated device.
No SSH framework, DDP or model parallelism is used. A failure holds that queue
and device lease for review instead of retrying or claiming another GPU.

Use the existing general `.venv` read-only with `uv run --no-sync`; never sync
either shared environment during jobs. Source snapshots are exported from a
committed head, hashed and made read-only; each run checks the snapshot and saves
its exact plan/config input. New code edits cannot change a running snapshot.
Full fits require the orchestrator-reviewed exact plan digest.
The general runtime lacks PyArrow. Both worker launchers and job subprocesses
therefore use the smoke-qualified locked `--with pyarrow==19.0.1` overlay.
This adds the optional dependency without synchronizing the shared `.venv`.
[Runtime verification](runtime-overlay.json) records imports and 14 focused tests.
The corrected snapshot differs only in worker launch arguments and plan runtime
metadata; file hashes and function AST comparisons verify that scientific
execution, scoring, policy, checkpoint code and all sixteen job configs match
the qualified smoke source.

The [dispatch record](dispatch.json) binds approved plan-v2 digest
`55e514c6650d12bbe3c4424e82563fae1d4626ae806f0d2e387a890a868e98c2`,
the five fixed Bumbershoot1 host/UUID workers, Bumbershoot2 GPU 1, launcher hashes
and unique worker/job logs. Both hosts launched successfully; Bumbershoot2 has
finished its two assigned fits. All Bumbershoot1 original and supplemental fits have also finished.
The old plan and queued manifest are preserved separately. Both launchers use
the same qualified overlay, load existing ignored credentials without printing
them and keep controller CUDA visibility empty; each job exposes only its
allocated UUID.

Bumbershoot1's first five worker processes failed before spawning any fit:
the nested worker resolved `uv` through PATH, while the launcher only named its
absolute executable. Their tracebacks and empty pre-launch job logs are preserved.
After checking absent run directories/fit leases and free worker locks, exactly
those five stale queue entries were reset to queued. The v3 launcher exports
`~/.local/bin` on PATH and uses new worker logs. Empty pre-launch job logs are
archived under `console/prelaunch-v2`; actual child logs are created exclusively
at the canonical per-job paths. Bumbershoot2's already active fit and lease were
left unchanged. This is an operational retry under the approved scientific
plan, not a model rerun or protocol adjustment.

After the orchestrator released both Bumbershoot2 GPUs and Bumbershoot1 GPU 4,
four never-started tail jobs were reserved under the original `queue.lock`.
The [supplemental manifest and launch evidence](supplemental-dispatch.json)
bind every original job hash and map WikidataQA independent/cutoff to B2 GPUs
0/1, and TruthfulQA independent then cutoff to B1 GPU 4. The original plan and
running source snapshots remain intact. The small
[transfer controller](../../../supplemental_supervised_dispatch.py) calls that
same frozen executor with its existing explicit device override. Actual hardware
and per-run transfer sidecars record execution provenance.

Reserved jobs have status `reassigned` until their supplemental worker claims
them; the original fixed workers cannot start nonqueued jobs or overwrite an
existing output. Each supplemental worker holds the existing host/UUID worker
lock, checks occupancy before claiming, and exclusively creates the canonical
job log. Original workers finish their current fits and Bios successors, then
exit when they reach the reserved tail. Those expected worker exits are
operational events, not failed fits. Four CPU tests verify exclusive claims,
owner checks and refusal of existing evidence. The results auditor additionally
checks the transfer manifest, original scientific job hash, sidecar and actual
GPU allocation.

The bounded smoke uses Bios Gender independent gates, longest-row forward/backward
checks for Bios microbatch 4 and CounterFact microbatch 8, three effective-batch
updates and an actual grouped adapter scoring fixture. It measures compatibility,
memory and update time without assessment. It is not an LR-selection result.

## Measured 3090 qualification

The [bounded smoke](smoke-3090.json) passes on Bumbershoot1 GPU 0 with driver
580.178.04, PyTorch 2.14.1+cu126 and CUDA runtime 12.6. All 84 original-factor
targets are present; 86,016 independent logits are the only trainable parameters.
Exact exposure is 384 examples / 384 valid targets / 40,147 input tokens.
Frozen state, source restoration, finite gradients and gate-only optimization
pass; the device lease is released. Independent CPU archive checks confirm
three steps, 384 unique rows, unchanged factor references, changed finite gate
logits and compact checkpoints without embedded factors.

| Qualification shape | Microbatch | Tokens/sequence | Peak PyTorch allocated |
| --- | ---: | ---: | ---: |
| Longest CounterFact fitting row | 8 | 171 | 9.68 GiB |
| Longest Bios Gender fitting row | 4 | 297 | 9.23 GiB |

Three Bios Gender updates take **5.608 / 5.416 / 5.050 seconds**, median 5.416
seconds per effective batch of 128 (23.64 examples/second). Driver elapsed time
is 166.31 seconds, including setup/checks; the three-update Trainer reports
18.01 seconds. Training-window CE is 3.73623 → 0.76485 → 0.25218. These are fitting
windows, not held-out improvements. The smoke cosine horizon is three updates,
distinct from the campaign horizon.

At that short-profile median, the 868-update Bios Gender ceiling would require
about **78.35 optimizer minutes per model**, before selection, full fitting loss,
controls, assessment, checkpoint/recovery and setup costs. This is a rough
optimizer-only projection from three updates, not a complete runtime forecast
or cap. Other tasks/formulations and full evaluation costs remain unmeasured.
Peak counters reset at Trainer construction; the original smaller training
peak and 11.06 GiB reserved peak are retained separately in the evidence.

The measured shapes support the declared microbatches. LR 0.3 remains the
starting candidate; the compatibility smoke neither tunes it nor establishes
the quality of a full fit. Every task still receives its grouped adapter smoke
and each actual fit must pass selected reload and relocated resume checks.

Each fit saves validation envelopes/rows, step scalar curves, initial/final/
selected gates, full fitting CE at those states, selected reload, one relocated
optimizer-update replay, exact ID/target/input exposure and frozen/source checks.
Reference assessment begins after selection finishes, comparing untouched base,
untrained near-open gates and selected gates on identical rows. Complete compatible
CounterFact/TruthfulQA predictions are reused; six other baselines are measured.
Common-transfer destination membership remains separate for 025.

The small [factor-reference codec](../../../referenced_factors.py) follows
020's interface at `6086e783bd1fd6635835c83e8bbed28662f64b7f`.
Only that codec and optional Trainer persistence hooks are adapted; no 020 LM
selection policy is imported. Compact checkpoints bind original single-target
factor files by byte hash/provenance; legacy self-contained saves stay the default.
`registry.json` per completed fit binds selected checkpoint, factors, membership,
selection and report for 024/025. It does not claim common-transfer scoring.

Existing approved W&B project `sunildkumar-nyu/qwen-spectral-gates` receives only
declared configs/scalars; no raw prompts, data or weights are uploaded. Load the
existing ignored credentials into the launch environment without printing them.
Durable local artifacts remain authoritative.

Resume uses the same frozen plan/config and a new output directory to preserve
the interrupted evidence:

```sh
uv run --no-sync python <frozen-source>/supervised_campaign.py run \
  --plan <ticket023>/plan-v2.json --job <task-formulation> --mode fit \
  --approved-plan-sha256 <reviewed-digest> \
  --resume-from-checkpoint <checkpoint> --relocated-output <new-output>
```

The maintained Trainer now saves hash-bound `metrics-history.jsonl` inside each
checkpoint. It restores that prefix on relocation and publishes the combined
`fit/training-history.jsonl` for the campaign auditor, preserving per-session
raw logs. Older compatible checkpoints can use their original adjacent metrics
log; observations after the saved validation boundary are excluded.
This shared implementation follows ticket 024 commit
`354a962653681817115a29028e468ed0f91a7b60`; no LoRA changes are imported.
The sixteen completed experiments retain their original immutable source and
evidence. Their pre-rebase commit history remains reachable on
`codex/ticket-023-executed-campaign`; the maintained branch is based on current
`main`, which includes tickets 021 and 022.

## Verification and interpretation limits

The rebased CPU suite passes **429 tests and 11 subtests**. Campaign tests
exercise the actual TruthfulQA evaluator/Trainer boundary, pointwise versus QA
loss, grouped roles/masks/counts, partial accumulation, selected reload, relocated
resume of both formulations, external-factor tampering, fixed plans and leases.
Existing policy/legacy tests cover score patience and old checkpoint behavior.
The 3090 qualification and all sixteen actual fits pass their required checks.
Every selection/patience replay and matched assessment audit passes.
Historical [pre-execution CPU validation](cpu-validation.json) records commands,
source hashes and the focused 14-test pass; its original measurements and durable
raw console logs remain bound by the index.

The standalone [results auditor](../../../summarize_supervised_campaign.py)
recomputes assessment scores and token-weighted CE from hash-bound per-example
outputs, verifies exact membership, replays checkpoint selection and
exposure-based patience, and checks each selected checkpoint registry.
Its nine CPU tests pass, including duplicate-group weighting, missing
measurements, short epoch boundaries and W&B run/config binding.
It uses paired group bootstrap intervals and withholds each equal-task macro
until all eight primary tasks in that formulation are complete. TruthfulQA
contributes MC2 once, with separate pointwise CE and MC1 secondary results.

The [dataset-by-method table](results.md) contains all eight datasets and both
formulations, with matched base and initialization controls, deltas, losses,
exposure and cost. [Final results](final-results.json) bind all sixteen checked
reports, paired group intervals and the consolidated checkpoint registry for
024/025. Earlier partial reports and their evidence remain preserved.

The equal-task primary-score mean is **45.85% base**, **70.73% independent**
(+24.88 points) and **56.56% cutoff** (+10.71 points). Independent selected gates
improve over base on seven tasks. Both TruthfulQA selections retain their
untrained initialization: 45.37%/45.64% MC2 versus 45.62% base. These valid null
adaptation outcomes did not trigger assessment-guided tuning or repeat fits.
Measured fit/qualification driver cost is **16.05 GPU hours**, excluding process
import/launch, CPU preparation/tests and pre-fit PATH failures. Individual
learning curves, fitting losses and selection/stopping states remain available.

Original workers completed their nontransferred fits and then refused the
already-transferred tail output as intended. Four hash-bound exit records and
released leases distinguish those safeguards from scientific fit failures.
All seven ticket-023 leases are released; root has reassigned the earlier four
released cards to 024. This ticket launched no 024/025 experiments.

Run the auditor with a new output directory to preserve each report:

```sh
uv run --no-sync python summarize_supervised_campaign.py \
  --plan /millcreek/home/sunil/nyu-artifacts/science-dl/ticket023/plan-v2.json \
  --task-artifact-index experiments/supervised-tasks/artifacts.json \
  --output <new-report-directory>
```

Training scalars/configs are tracked on the approved W&B backend.
The owner approved publishing FEVER cutoff and Epistemic cutoff assessment
summary scalars; both uploads passed remote readback against local audited
values. The upload audit is bound in `final-results.json`. Other local
assessment reports remain available without summary uploads.

The executed campaign used reviewed 021 `953cf916107f450eb01e42513e3b70b2311e3d64`
and 022 `edf90b6d30431af743d7ad49baa5bacf80ef2c8b`, preserved in historical
integration `a6d49858138b0d2605d1e3f86632b045f455df7b` (PR #93).
Both tickets have since reached `main`; PR #94 now targets `main` directly.
No merge was performed by this work.

The scope is one seed per task/formulation. Reference assessment is adaptation
disjoint, not research-project unseen: CounterFact and all TruthfulQA questions
were historically monitored. Comparisons across task settings do not identify
abstract capabilities in singular coordinates. Task-size, output format,
imbalance, ceilings and single-seed uncertainty accompany these results.
