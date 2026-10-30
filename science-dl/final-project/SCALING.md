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

The campaign lead must release only the first fit per method for independent
review before expanding that method's queue. Exact-plan approval is required by
the existing worker and dispatcher; these configuration builders do not replace
the scientific launch gates.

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
