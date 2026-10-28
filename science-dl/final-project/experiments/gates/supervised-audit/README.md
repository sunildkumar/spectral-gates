# Supervised all-MLP training audit

Task-validation selection and exposure-based stopping make supervised fitting
practical without changing the spectral intervention or its objective.
Microbatch 16 gives about **1.8×** the optimizer throughput of 8 at effective
batch 128. Generation and checkpoint I/O dominate total CounterFact cost, so
optimizer speed alone is an incomplete efficiency measure.

Ticket 016 correctly followed its declared **full-fitting CE** selection policy.
Its independent validation accuracy peaked at 51.50% at step 100, whereas its
fitting-selected step 1500 scored 48.19%; validation CE rose from 2.4464 to
3.7945. This was a policy limitation, not evidence of an optimizer defect.
[Historical results and selection labels remain unchanged](../task-learning/all-mlp/README.md).

## Procedure-development results

These pilots reuse 007's 10,518 fitting prompts / 3,506 facts and 2,631 validation
prompts / 877 facts. Validation was repeatedly observed, including historical
LASER calibration selection. These are **procedure-development measurements,
not new clean held-out claims**. The reserved CounterFact test is unscored.
Campaign roles belong to 022 and are separate from these pilots.

| Formulation | Seconds/update, microbatch 8 → 16 | Validation accuracy, initial → selected (step) | Stop update / reason | Driver minutes |
| --- | ---: | ---: | --- | ---: |
| Independent | 2.182 → 1.191 | 18.24% → 53.63% (147) | 166 / two-epoch ceiling | 27.1 |
| Cutoff | 1.989 → 1.112 | 18.05% → 25.62% (84) | 147 / score plateau | 24.2 |

The longer independent/cutoff jobs reported about 115/89 driver minutes and
1,500/1,000 updates. Their fitting-selected accuracies were 48.19%/25.92%;
cutoff's best monitored accuracy was 26.72% at step 400. The new independent
result exceeds its old monitored peak, while cutoff approaches its old selected
score much sooner but remains below its old peak. These differences do not
isolate early stopping: the cosine horizon and microbatch also changed, and
the timing boundaries include different diagnostics and verification work.

Selected validation CE is 2.355236 for independent and 5.017282 for cutoff.
Independent's final accuracy ties its selected score but has worse CE. Cutoff's
CE continues improving after its primary score peaks; the score plateau
correctly stops fitting instead of following that loss tail.

![Validation curves; stars identify selected checkpoints](validation.png)

Both runs use pinned Qwen3-0.6B Base, all 84 MLP matrices, original immutable
factors, the reviewed near-open starts, FP32/eager computation, Adam LR 0.3,
cosine decay over 166 updates, and seed roles 11/13/17. Trainable counts are
86,016 independent logits or 84 cutoff logits. Initial, final and selected
full-fitting CE, exact exposures, validation curves and all timing components
are in [independent evidence](independent.json), [cutoff evidence](cutoff.json)
and the accompanying validation JSONL files.

## Efficiency and recommended shared procedure

Each shape profile has eight updates; the first two are warmup. Both consume
1,024 examples and 1,046 valid targets in identical seeded order, using the same
accumulation-window denominator and schedule. Peak allocated profile memory is
5.44 → 7.26 GiB for both formulations. Full pilot peaks are recorded separately
in the evidence; short-profile memory is not a worst-length guarantee.
Sampled utilization rises from 31.3% to 59.6% for independent and 34.1% to
61.9% for cutoff. Samples bracket updates 3–8 and retain NVML's rolling-window
limitation. Full pilot peaks are 14.20 GiB for both.

FP32 batch regrouping is not bitwise identical. Independent's maximum gate-logit
difference is 0.013654, while matched window CE differs by at most 0.000001937
and final gate min/mean/max summaries by at most 0.000000179. Exact target counts,
CPU accumulated/unsplit gradient checks and these measured objective effects
support the batch change; the profile does not claim identical learned tensors.
The complete corresponding cutoff differences are retained in its evidence.
The original basis and accepted reconstruction-roundoff decision are unchanged.

Use the [shared supervised contract](../../../SUPERVISED_TRAINING.md):
primary task score, supervised `selection_ce` tie-break, then earliest exact tie;
score-only meaningful improvement above 0.001; evaluation every 0.25 fitting
epochs, grace 0.5, patience 0.75, initial ceiling four. The procedure pilots use
two epochs. CE improvements do not reset patience or extend the horizon.
Resolve the policy against each task's actual expanded fitting rows.

The [eight resolved task policies](resolved-task-policy.jsonl) derive from 022's
published counts, with [source identity and common policy](task-policy-source.json).
Their four-epoch ceilings range from 44 to 868 updates; a universal minimum 300
or cadence 100 would be inappropriate. Campaign CounterFact has 8,943 fitting
rows, hence cadence 18 and ceiling 280, rather than the pilot's 21 and 166.
These are derived configurations, not campaign executions or approval of 022.
Microbatch 16 is measured for CounterFact; other sequence lengths need their own
feasibility/throughput smoke while retaining effective batch 128.

Independent validation takes roughly 65 seconds/event: about 55–56 seconds for
generation and six for the loss forward, with CE reductions, tokenization,
decoding and evidence I/O in the remainder. Full-fitting CE costs about
25 seconds/pass, fitting tokenization 1.34 seconds, selected writes about
13 seconds and resumable writes about 26–29 seconds. Hashes are measured
separately. Cache training encodings, keep full-fitting CE at initial/final/
selected states, and save resumable state once per epoch plus final stop.
Selected gates still persist on every improvement. The independent pilot
retains its original quarter-epoch checkpoint cadence; the cutoff pilot uses
the measured improvement, plus one early checkpoint for the recovery check.
Their total times therefore do not isolate a formulation effect.

With these measurements, a full four-epoch CounterFact fit projects to about
33 minutes/model for independent and 35 for cutoff. This includes selection,
checkpoint and measured setup/verification costs; it is an approximate
same-membership projection, not a cap or an eight-task forecast. Selected-write
frequency, NFS load, longer sequences and different scorers can change it.
Pilot driver wall time includes setup, 16 profiling updates, fitting and one
resumed update, loss diagnostics, validation, checkpoint I/O and integrity
checks; it excludes process import/startup and final tracking flush. It is not
CUDA kernel time.

## Verification and evidence identities

Both GPU pilots pass gate-only optimizer membership, all-84 coverage, frozen
state through fitting/reload/resume, original-source restoration and full fitting
example coverage. Selected reload reproduces score and CE exactly. The resumed
update reproduces gates, Adam state, LR and next-window CE exactly, with matching
data position. Source-archive byte checks and independently recomputed selection/
patience histories pass. [CPU evidence](cpu-validation.json) records 385 tests
and 11 subtests, seven final stopping/checkpoint regressions and the adapter
envelope and partial-epoch null-score fixtures. The final driver checks exact
consumed exposure; full coverage is not a prerequisite for a valid early stop.
The completed runs' original full-coverage checks remain unchanged.
Initial optional-PyArrow import failures are retained and
resolved with an isolated dependency overlay; the active runtime was unchanged.

The scalar adapter boundary supports 022's separate pointwise TruthfulQA
`selection_ce`, while MC2 stays the primary score and its QA-answer NLL/token
metrics keep their original meaning. [Dependencies](dependencies.json) record
the merged 017–019 heads and the separately inspected 022 interface. FineWeb
retains its LM-only policy; no unmerged 020/022 implementation is incorporated.

Large inputs, raw reports, predictions, complete diagnostics, checkpoints and
exact executed sources live under
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket021`.
Each summary binds its immutable raw report by byte SHA256 and canonical parsed
digest (UTF-8 JSON, sorted keys, compact separators, finite numbers). The
per-formulation artifact JSONL indices bind selected/final/recovery artifacts;
[factor sources](factor-sources.jsonl) retain the original input identities.
Executed-source v1/v2 snapshots remain distinct from the final interface and
reporting code. Their bytes are checked against each run's original source
hashes, rather than relabeling current source as historical execution.

For faithful replay, overlay the corresponding snapshot's `shared/*.py` and
`driver/*.py` at their original project locations in a clean checkout of
`5754afdd257d33e811ae5b54bbae7b5e78083b1b`; retain that base's vendor and data
files. Run `audit_supervised.py --formulation independent|cutoff --inputs
<ticket016-root> --dataset <counterfact.json> --output <new-directory>
--wandb-mode online` from the project, using the unchanged general environment
with `uv run --no-sync --locked`, existing ignored W&B credentials, pinned HF
cache/offline mode, `CUDA_VISIBLE_DEVICES=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
and single-threaded OMP/MKL. Recheck current GPU allocation first.
Current code uses epoch-based resumable saves for either formulation.
`summarize_supervised_audit.py --root <ticket021-root> --output <report-directory>
--task-counts <022-counts.jsonl> --task-counts-head <source-commit>` regenerates
the compact evidence and figure on CPU.

Remaining limits: one seed, one small microbatch comparison, historically
observed CounterFact groups, and no claim of optimal LR or convergence for
independent fitting at its ceiling. No eight-task campaign was launched.
[GPU release evidence](resources.json) confirms physical GPU 1 was released
after both serial runs; GPU 0's existing job continued.
