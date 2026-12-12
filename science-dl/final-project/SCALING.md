# Model-configured supervised adaptation

The shared `supervised_campaign.py` worker runs independent gates, cutoff gates
and maintained PEFT 0.21.0 rank-one LoRA. `transfer_campaign.py` evaluates selected
checkpoints with the same frozen task/scoring contracts. Model configuration
changes placement and identities; task rows, group roles, collators, target-token
normalization and selection arithmetic remain shared.

Supported checkpoints are Qwen3 **Base** 0.6B, 1.7B and 4B. The configuration
examples in `configs/scaling/` are unqualified input examples. They reserve no GPU
and establish neither memory feasibility nor permission to launch.

## Prepared artifact contract, version 1

`model_spec.load_spec(path)` reads JSON with these fields:

| Field | Meaning |
| --- | --- |
| `schema_version` | `1` |
| `model`, `tokenizer` | Matching `{name, revision}` with an immutable 40-hex revision |
| `config` | Resolved Transformers configuration for FP32 execution with caching disabled |
| `targets` | Ordered `{module_path, shape: [out,in], rank: min(out,in), bias: bool}` records |
| `files` | `{path, sha256, role}` for actual config/tokenizer/safetensors files |
| `factors` | Map from every target path to its immutable `{path, sha256}` factor checkpoint |
| `execution` | `{"dtype": "float32", "attention": "eager"}` |
| `identity_sha256` | `gate_evaluation.content_digest` of all other fields |

File paths retain the shared Hugging Face snapshot layout, including the revision
directory and original filenames. File hashes are streamed. The loader checks
complete tokenizer and shard coverage, resolves the cache from that snapshot,
compares every actual cached file path, and checks the loaded identity,
configuration and discovered modules. Published config bytes remain hashed even
when their storage precision differs from the resolved FP32 execution config.

Each factor file uses the existing single-target `qwen_gates` checkpoint format.
Original full thin-SVD FP32 `U/s/Vh` and bias are frozen. Source-weight/bias hashes,
factor hashes, shapes, reconstruction and unscaled production provenance are
validated by the existing factor loader. Referenced checkpoints continue to store
only learned parameters and references, rather than copying factors per fit.

The factor directory also contains the existing `independent-targets.json`,
`cutoff-targets.json` and `scientific-numerical-acceptance-v2.json`.
Targets and factor path/hash mappings must agree exactly with the model manifest.
Numerical acceptance still requires measured source-repeat, reconstructed-dense
and factorized controls; a manifest is not qualification evidence.

## Spectral dimensions and initialization

Discovery requires every actual layer's `gate_proj`, `up_proj` and `down_proj`,
with compatible rectangular orientation, dense module types and bias handling.
Independent gates use one parameter per original singular component; cutoff
gates use one per matrix. Rank-one LoRA uses `out + in` parameters per matrix.
These are placement-matched methods with unequal trainable counts.

Independent initialization is 0.99. Cutoff uses one-based component positions:
`g(i) = sigmoid((c-i)/T)`. For full dimension `r`,
`T = 32*r/1024`, `c = r + T*log(99)`, and
`C = r + 2*T*log(99)`. `T/r = 1/32` preserves the continuous fractional-rank
profile and the endpoint 0.99; rank 1024 reproduces the historical settings.
`model_spec.near_open_settings` is the shared implementation.

## Prepare and freeze an execution plan

Use an immutable model manifest prepared and independently qualified for that
size, a frozen 022 task contract, and a reviewed runtime containing PEFT 0.21.0.
The example files provide all 24 task/method settings for bounded qualification.
Specify the corresponding example for each size:

```sh
uv run --no-sync python supervised_campaign.py plan \
  --contract "$CONTRACT" --factors "$FACTORS" \
  --artifact-root "$UNIQUE_OUTPUT" --runtime "$QUALIFIED_RUNTIME" \
  --model-spec "$MODEL_MANIFEST" \
  --execution-config configs/scaling/qwen3-1.7b.json \
  --output "$UNIQUE_OUTPUT/plan.json" --freeze
```

Replace the example name with `qwen3-0.6b.json` or `qwen3-4b.json` as appropriate.
These examples are declared inputs, not executable approvals. Freeze only
committed source; review the resulting exact source/plan/file identities before
running the existing worker. Bind the proper shared model cache in the runtime
environment before imports; the manifest loader also resolves its explicit cache.
Keep runtime, UV cache, temporary files and outputs on NFS.

Execution configuration declares `stage`, `devices`, `originals_on_cpu`, and
exactly 24 `jobs`. Each job declares task, formulation, microbatch, evaluation
batch, learning rates, device index and resource requirements. Effective batch
is fixed at 128. `qualify` uses three updates and four selection groups per task.
`pilot` allows at most three candidates and floors exposure to at most half a fit
epoch; each candidate starts fresh. `fit` requires one selected LR and hashed
`pilot_review` and `qualification_review` records per job. Full fits retain the
four-epoch/quarter-epoch validation/half-epoch grace/three-interval patience policy.
No assessment is read during qualification or pilots.

The CPU qualification helper defaults to a 2048-token shape probe.
An explicitly reviewed narrower campaign declaration uses `--supported-length`
and a hashed `--sequence-length-audit`, with optional `--padding-stress-length`
for a larger masked probe. The audit must bind the same model and task contract
and cover all actual supervised roles, scoring candidates and generation
allowances, including evaluation variants. Length-only assessment inspection is
separate from scoring or checkpoint selection. The support bound must cover the
audit and the stress length must cover the bound. These options never change
tokenizer limits, valid tokens, truncation policy or training settings.
Every padded probe checks valid/target counts and answer CE against the actual
longest fitting row. A failed 2048 probe remains an unsupported result even if a
separately reviewed narrower plan later passes; use fresh settings, source
snapshots, outputs and exact launch approval.

The campaign lead must release only the first fit per method for independent
review before expanding that method's queue. Exact-plan approval is required by
the existing worker and dispatcher; these configuration builders do not replace
the scientific launch gates.

The owner revised the campaign's cost policy on October 30, 2026: finish current
pilot children, retain their evidence and omit unstarted task-specific pilots.
Use the complete three-rate CounterFact grid to choose one LR per method for all
eight full fits, with the declared primary-score/CE/step/LR ordering. Other
observed pilots are descriptive crosschecks. This is shared-reference tuning
after unequal partial pilot exposure, not the original per-task tuning protocol
or an equal-budget comparison with historical 0.6B results.

Execution settings may declare a positive `fitting_diagnostic_limit`; the revised
full fits use the fixed first 128 fitting rows for initial/final/selected CE,
with membership and sampled scope recorded. Training still uses the complete
fitting role; checkpoint selection and stopping still use full selection roles.
`verify_portable_replay` defaults to `true` and cannot be disabled for
qualification. A reviewed `false` setting omits forced diagnostic checkpoint
capture and the extra replay update, recording the omission rather than a
passing resume check. First full fits per method retain replay; later fits may
omit it only under the reviewed campaign policy. Frozen-state, finite learning,
coverage and selected-reload checks remain per-fit requirements. Construct a
fresh full-fit plan; its initial executable queue contains only the three FEVER
audit fits, with the other 21 excluded until the corresponding method passes
independent review. Pilot approvals do not authorize those full-fit launches.

`originals_on_cpu=true` installs gates before moving the integrated model to GPU.
Unused original dense modules stay on CPU; the factor codec moves restored gated
modules to the declared execution device on reload/resume. This is a placement
option requiring numerical/memory qualification. It changes neither factors nor
precision. Base assessment moves the restored dense model to GPU separately.

Transfer plan construction accepts explicit gate/LoRA artifact-index paths via
`transfer_campaign.make_plan(..., gate_artifacts_path=..., lora_artifacts_path=...)`.
Both source plans and all registries must agree on model identity and manifest.
The same worker discovers the expected target coverage and reloads the
model-specific checkpoint. Manifest-bound own-task baseline controls are measured
fresh; historical 0.6B predictions are never reused for a different model.

`summarize_transfer.py` preserves native `evaluation_work` counters and control
reference lineage in its summary. Missing counters in older reports remain
unknown. Reused full columns record zero new full-column calls while retaining
the selected job's measured driver seconds. Reuse requires a declared eligible
4B cutoff step-zero job, its exact same-plan initial checkpoint, qualified
singleton device/profile, matching observed state and fresh repeat fixtures.
Linked FEVER LoRA counts use the hash-checked native report's adaptation identity
and ordered module paths against the pinned model geometry. These checks do not
change scores, paired intervals, macros or cost arithmetic.

For split full-fit campaigns, run `summarize_supervised_campaign.py` with
`--plan` and repeated `--additional-plan` arguments covering all eight tasks per
declared method. Plans must share their model, factors, protocol, source and
runtime. The CPU collector preserves each result's actual execution-plan identity,
reads trainable counts from the signed model manifest, and checks the model
identity of assessment measurements. It distinguishes explicit replay omissions
from passing recovery checks and records sampled fitting-CE membership. Partial
exports contain only completed, verified checkpoint entries; pending fits leave
equal-task macros unset. They do not constitute an executable transfer plan,
which still requires all 24 selected checkpoints.

Use repeated `--retry-review` arguments for explicit infrastructure-retry review
receipts. Each replacement must identify a preserved failed report and a unique
fresh-output plan with the same scientific job settings. Runtime paths may differ
only when Python/package versions and PEFT source hashes match. The collector
counts the replacement once, retains the failed attempt and its measured driver
cost separately, and records the replacement's actual execution identity. It does
not edit historical queues, manufacture missing checks, or count retries as new
task/seed results.

For an admitted move of an unstarted queued job, use `--resource-review`.
The receipt binds the original plan, alternative plan and root admission record
(canonical identity, UUID and PID). Only device/output may differ within the
original device pool; scientific settings and runtime versions/source hashes must
match. The original entry remains recorded as queued, separately from failed
attempts and their costs.

### Per-job contexts and qualified own-run comparisons

A mixed campaign can bind each of the 24 declared task/method cases to its real
execution plan with `--context-map` and `--context-map-sha256`. This mode cannot
be combined with whole-plan additions or replacement receipts. The map retains
original identities and native histories; it does not manufacture a combined
execution plan. Every changed execution path needs its exact reviewed admission
and queued-job retirement evidence. Outside-pool devices require their own
method/model/runtime qualification. Unknown bindings reject before collection.

Accepted first-fit supplements can link an unchanged historical failed report to
its own controlled proof and zero-update finalization. They preserve the original
failed flags, selected checkpoint, and corrective costs; they do not create an
ordinary completed registry entry. A separately sealed reporting-only authority
can exclude the exact reviewed unexecuted ancestor representations while keeping
their native status `queued`. The collector emits these logical exclusions
separately from applied retirements and rejects missing authority, changed
science, an ancestor PID, or an existing ancestor output.

The default `strict-shared-baseline` policy retains the shared-base guard. An
explicit, hash-bound policy selects qualified own-run comparisons:

```sh
uv run --no-sync python summarize_supervised_campaign.py \
  --plan path/to/first-declared-plan.json \
  --context-map path/to/context-map.json \
  --context-map-sha256 EXACT_MAP_SHA256 \
  --task-artifact-index path/to/preparation.json \
  --baseline-policy qualified-own-run-baselines \
  --reviewed-baseline-policy path/to/policy-and-review.json \
  --reviewed-baseline-policy-sha256 EXACT_POLICY_SHA256 \
  --output path/to/new-report-directory
```

Each comparison uses its own archived dense, initialized and selected assessment
states with identical membership and pinned model, tokenizer, scorer, runtime
and numerical profile. Paired group-bootstrap intervals retain their sampling
scope. TruthfulQA MC2 contributes once to primary macros; MC1 and pointwise
scorer CE remain distinct evidence. Selected step zero and omitted replay remain
explicit. Incomplete task coverage leaves the corresponding macros unset.

Native-fit coverage, own-run verification, the unchanged strict shared-baseline
diagnostic, and publication authorization are separate fields. A shared-baseline
`FAIL` remains visible; own-run verification cannot relabel it. Local output
preserves the bounded measured-attempt cost scope and unknown external costs.
Own-run W&B publication is blocked pending a separately reviewed schema.

The reporting tests use synthetic fixtures by default. Actual small-evidence
integration checks opt in through `NYU_4B_EVIDENCE_ROOT`; unrequested checks are
explicit skips and a supplied missing root fails. No model forward is required:

```sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync python -m pytest -q \
  tests/test_summarize_supervised_campaign.py tests/test_campaign_contexts.py \
  tests/test_cost_coverage.py tests/test_linked_lora_and_hardware.py \
  tests/test_own_run_policy.py tests/test_replacement_admission.py \
  tests/test_truthful_hardware.py tests/test_native_retirement.py \
  tests/test_logical_ancestor_exclusion.py tests/test_actual_evidence_integration.py
```

The audited [4B own-run report](experiments/scaling/4b-own-run/README.md) records
24 accepted native fits, their own controls and paired intervals. It retains the
strict shared-baseline FAIL and historical failures; it does not establish
common-assessment transfer completion or global publication authorization.

## Regression and qualification evidence

CPU tests cover multiple architectures, both gate families and PEFT, full
spectral dimensions, file binding, stale/cross-model rejection, gradients,
normalization, selection and portable checkpoints. Run with the existing
read-only qualified runtime:

```sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync python -m pytest -q \
  tests/test_model_spec.py tests/test_scaling_regression.py \
  tests/test_qwen_gates.py tests/test_lora.py \
  tests/test_supervised_campaign.py tests/test_transfer_campaign.py
```

`verify_scaling_regression.py sample` imports a sealed old or new source snapshot
and exercises the actual pinned 0.6B checkpoint with five fixed text fixtures.
The new side supplies `--model-spec`. Three optimizer updates use batch three,
including a partial window and epoch boundary; this small diagnostic batch is
separate from the campaign's effective batch 128. The fixed primary-score
sequence exercises selection control while selection CE comes from real model
outputs. It does not estimate task performance.

The harness saves initial/base/final/selected outputs, losses, tokenized batches,
gradients, optimizer/scheduler/RNG state, selection/patience, validation history
and exposure. A simulated interruption follows checkpoint one between validation
events; relocation removes the original output tree before resume. `compare`
checks old/new measurements and each run's uninterrupted/resumed state, including
selected reload CE, nonempty finite gradients and actual updates. Raw exact and
tolerance flags are retained. Actual-model regression and larger-model GPU
qualification remain required evidence beyond passing synthetic tests.

No alternative precision/kernel is qualified by this implementation. A precision
bridge, any necessary execution fixes, LR pilots, first full fits and broad queues
require their respective independent reviews. Missing required evidence blocks
readiness; failures and prior attempts remain archived.

## Fit/recovery and shape qualification

`prepare_scaling_qualification.py` prepares inputs for the existing worker. Its
`prepare` command loads only the verified tokenizer, audits all eight fitting
roles without truncation, verifies preparation's fixed selection groups, and
seals source plus the exact shuffled three-update exposure for CounterFact and
FEVER. It adds no trainer or execution queue.

```sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync python prepare_scaling_qualification.py prepare \
  --model-spec "$MODEL_MANIFEST" --fixtures "$TASK_FIXTURE_DECLARATION" \
  --devices "$PROPOSED_DEVICES" --runtime "$QUALIFIED_RUNTIME" \
  --lease-root "$SHARED_DEVICE_LEASES" --output "$UNIQUE_QUALIFICATION_ROOT"
```

The proposed device file contains one HOST+UUID for each of RTX 3090 and RTX
4090. These are proposed placements, not allocations. Preparation produces
`settings.json` and an immutable source snapshot. `freeze` is a separate CPU step
that requires the actual independently accepted
`scientific-numerical-acceptance-v2.json`; it never creates or edits that artifact:

```sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync python prepare_scaling_qualification.py freeze \
  --settings "$UNIQUE_QUALIFICATION_ROOT/settings.json" \
  --acceptance "$ACCEPTED_NUMERICAL_ARTIFACT"
```

It creates four existing-worker plans/queues: GPU class × microbatch 1/2. Each
contains two fitting tasks × three methods, with effective batch 128 and three
updates plus one resumed next-update check. The total ceiling is 72 fitting and
24 recovery optimizer updates per size; shape probes perform backward passes
without optimizer steps. Full fitting data remains unchanged. Diagnostic CE is
limited to the first 32 fitting rows, while fitting exposure uses the complete
frozen role and fixed shuffle.

Each job archives its first actual training microbatch and three shape batches:
representative fitting row, the longest fitting row across all eight tasks, and
that same row right-padded to 2048 with valid tokens/labels preserved. Shape
records include masks, target counts, padding, loss, peak allocated/reserved
memory and forward/backward throughput. Padded versus unpadded valid-token CE
must differ by at most `1e-4`; OOMs and partial measurements are retained for
review. Candidate microbatches use separate jobs rather than a peak-doubling
heuristic.

Registered tensors must be on the execution device; unused gate originals stay
on CPU. Inactive handles release their former factors before a new factor copy
is installed. Selected reload and resumed replay check placement again. Replay
captures optimizer/scheduler, selection/patience, cumulative input/target/example
counts, RNG and model-specific tokenization after a complete checkpoint, then
interrupts without adding an unscheduled final validation. A/B LoRA learning,
nonempty finite training history and real adapter changes are required.

The verified tokenizer name/revision propagate through shared collators,
evaluation records and manifest-bound task/checkpoint metadata. Explicit
conflicting collator identity is rejected; legacy unbound 0.6B callers keep
their historical metadata.

## Cross-scale behavioral reports

[4B common-assessment transfer](experiments/scaling/4b-transfer/README.md) preserves
all 192 selected cells, own-scope controls, strict shared-base failure and
unmeasured LoRA initialization. [Ticket032 descriptive comparisons](experiments/scaling/cross-scale/README.md)
combine the three sizes' accepted behavioral archives with exact parameter,
exposure and bounded cost disclosures. Independent synthesis/publication review
remains pending. Geometry/observability stays paused.
