# Configurable Qwen spectral gates (ticket 006)

CPU implementation and automated checks are provided. After explicit owner
permission, pretrained verification ran on **physical GPU 0 only** using the cached
checkpoint. Weight, projection-output, ordinary-input and valid-token checks
passed. **The strict all-position logit check failed at right-padding positions;
the owner accepts this discrepancy as nonblocking for masked objectives**, as
explained in the acceptance decision below. Numerical thresholds are unchanged.
No pretrained weights or new datasets were downloaded, and the LASER search was
not changed. This integration makes no claim about task improvement. Initial learning experiments
remain single-matrix runs; multiple targets here establish the interface and
numerical checks.

## Configuration and construction: tickets 008–009

`qwen_gates.py` supports `gate_proj`, `up_proj`, and `down_proj` in
`model.layers.<layer>.mlp.<projection>`, in configuration order. Each `GateTarget`
sets its own formulation and explicit initialization. Independent gates require
only `initial_gates`, strictly inside `(0, 1)` in FP32. Cutoff gates require only
`initial_cutoff`, strictly inside `(0, rank + 1)`, and positive `temperature`.
The JSON envelope contains one `targets` list; unknown fields are rejected.
See [the two-target verification config](experiments/qwen-gates/verify.json).
It is a diagnostic configuration, not an experimentally selected intervention.

```python
from qwen_gates import MODEL, REVISION, apply_gates, load_config
from transformers import AutoModelForCausalLM
import torch

model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, torch_dtype=torch.float32,
    attn_implementation="eager", local_files_only=True,
)
# Move the base model to the authorized device before constructing gates.
handle = apply_gates(model, load_config("experiments/qwen-gates/verify.json"))
optimizer = torch.optim.Adam(
    [parameter for _, parameter in handle.gate_parameters()],
    lr=0.01, weight_decay=0,
)
```

The base model must declare Qwen3 identity, the expected model name, and the
immutable `_commit_hash` in its Hugging Face config. Both parameters and floating
buffers must already be FP32. The default model/tokenizer revision is
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, recorded by the
LASER protocol. A caller may explicitly supply a different immutable revision,
but it must match the live config and subsequent checkpoint restoration.
The caller must load the tokenizer at the same revision; `apply_gates` does not
receive or inspect a tokenizer. The bounded verification command verifies both.

`resolve_targets(model, targets)` validates the complete selection and all gate
settings and returns ordered `ResolvedTarget` objects with exact `module_path`
values. Empty, duplicate, shared-weight, already-gated, invalid layer/projection,
and non-linear targets fail. An additional integration into an already gated
model fails; supply every target together. This deliberately supports MLPs only.

`apply_gates` computes exactly one full reduced FP32 SVD per selected matrix,
using `gesvd` on CUDA and the platform default on CPU. It checks finite relative
Frobenius reconstruction error at most `1e-5`, mirroring the validated LASER
adapter. It passes the resulting factors to `SpectralLinear.from_factors`.
It never decomposes again through `from_linear`. All replacements are prepared
before installation. Preparation failure leaves modules and trainability intact;
an installation failure rolls back installed modules and original trainability.

After installation, only the declared `gate_logits` parameters require gradients.
Factors, biases, and the rest of the backbone, including the retained original
selected parameters, are frozen. `gate_parameters()`
returns ordered `(full_parameter_name, parameter)` pairs for explicit optimizer
groups; it does not enumerate unrelated parameters a caller later unfreezes.
Keep normal autograd enabled during training through the frozen backbone.
`handle.gated_modules()` exposes the selected modules for summaries and objectives.

`handle.manifest` is JSON serializable: ordered paths and shapes, initialization,
formulation, per-target and total gate counts, model/tokenizer revision, FP32 dtype,
and factor provenance. Provenance records the SVD driver, device, PyTorch version,
reconstruction error, spectrum scale, source weight/bias hashes, and exact
factor hashes. Hashes include tensor dtype and shape. Spectral coordinates are
identified by the saved tensors and digests, not just by singular-value indices.
A fresh SVD may change signs or rotate a nearly degenerate subspace, even at the
same model revision. Reuse saved factors for comparisons and recovery.

## Checkpoints and restoration: tickets 008–010

```python
from qwen_gates import load_gates

handle.save("gates.pt")
# Optional sidecar; the checkpoint already includes the manifest.
import json
from pathlib import Path
Path("manifest.json").write_text(json.dumps(handle.manifest, indent=2) + "\n")

# fresh_model is an untouched FP32 base model loaded at the same revision.
checkpoint = torch.load("gates.pt", weights_only=True, map_location="cpu")
restored = load_gates(fresh_model, checkpoint)
```

The version-1 integration checkpoint stores one manifest and a mapping of exact
paths to existing version-1 `SpectralLinear` envelopes. Those envelopes contain
frozen factors, bias, temperature, and learned logits. No full backbone or second
copy of the factors is saved. Snapshots clone tensors and metadata, so later
training does not change an already captured checkpoint.

`load_gates` validates the live base identity, manifest identity and revision,
ordered paths, shapes, bias presence, original weight/bias hashes, factor hashes,
reconstruction, formulation, temperature, and parameter counts. It constructs
modules directly from the saved envelopes and moves each to the destination
linear's device. It never runs SVD or the decomposition-based `apply_gates` path.
Every restored replacement is prepared before installation. Use `map_location`
to load CUDA checkpoints on CPU; normal FP32 execution remains required.

`handle.restore()` restores the exact original linear objects and every original
parameter's `requires_grad` setting; repeated restoration is harmless. Existing
original gradients and weights are not rewritten. After restoration, checkpoint
and gated-module access fail because that handle is no longer active. External
replacement of an owned module is detected before restoring or using a handle.
Original modules remain in memory while a handle is active. Whole-model moves
made after patching do not move those detached originals; construct/load gates
on the intended device and restore before moving the original base model.

Optimizer/scheduler/RNG/dataloader state and checkpoint selection belong to 008/009.
They can embed `handle.checkpoint()` in their own training checkpoint and restore
optimizer state after `load_gates`; this ticket does not implement a training loop.

## Reusing factors for controlled recovery: ticket 010

`handle.factor_artifacts()` returns standalone cloned factor states and provenance
for every selected path. `apply_gates(..., factor_artifacts=artifacts)` accepts
an exact mapping for all requested targets and bypasses SVD. It verifies source
hashes, shapes, factor hashes and reconstruction of the source matrix.

For the independent recovery construction, use
`scale_factor_artifact(artifact, 2.0)` and initialize independent gates at `0.5`:
`U diag(2*s*0.5) Vh` then reconstructs the original matrix. Scaling is explicit,
positive, recorded in provenance, and preserved in checkpoint restoration; the
source reconstruction guard divides out that declared scale. The original
artifact remains unchanged. For cutoff recovery, reuse the unscaled artifact
for teacher and student with different explicit cutoffs and the same temperature.
This provides known reachable targets without a second SVD. It does not run
FineWeb recovery or authorize any data/model downloads.

## All-open diagnostic and bounded pretrained command

`SpectralLinear.all_open()` is a temporary fixed diagnostic override: gate values
are exactly one while its actual factorized `forward` executes. Logits and
checkpoint state are unchanged; exceptions clear the override. Nesting the
override on the same module is rejected.

`verify_all_open(handle, input_ids, attention_mask=None)` temporarily swaps in
all originals for a reference pass, then opens every selected gate simultaneously
for a factorized pass on identical inputs. It reports relative weight errors,
layer-output and full-logit maximum absolute/relative differences, and pass/fail.
It checks all positions and separately reports valid-token positions when masked.
Hooks, owned modules, gate overrides and all individual training/evaluation modes
are restored, including on a failing forward. This diagnostic is for the original
spectrum; deliberately doubled recovery spectra are expected to fail all-open
reconstruction of the original model.

Tolerances are declared in code before pretrained execution: relative weight
error `<=1e-5`; every output/logit element must satisfy
`abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)` and both tensors must be
finite. No automatic tolerance adjustment occurs. These are numerical integration
checks, not task metric tolerances or evidence of pretrained validation.

The following bounded command was executed after explicit owner permission.
Run from `science-dl/final-project` only on an authorized available device.
Set `HF_HOME` to the existing cache that contains the pinned snapshot; the actual
execution reused the previously cached LASER checkpoint without changing it.

```sh
CUDA_VISIBLE_DEVICES=GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6 \
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
UV_PROJECT_ENVIRONMENT="$PWD/.venv-qwen-verify" \
uv run --locked --no-default-groups --group laser \
  python qwen_gates.py \
  --config experiments/qwen-gates/verify.json \
  --output results/qwen-gates/verification.json \
  --device cuda:0 --allow-pretrained-cuda
```

This uses a separate environment, the pinned LASER CUDA runtime, eager FP32,
seed 0, deterministic algorithms and disabled TF32. Default model/tokenizer
loading is cache-only. Add `--allow-download` only after separate explicit
permission for pretrained downloads. `--help` and an invocation without
`--allow-pretrained-cuda` never load pretrained objects or query CUDA.

The command allows at most two targets and runs three fixed short input cases:
ordinary input, left padding, and right padding with attention masks. It saves
precision, revision, SVD errors, factor provenance, tolerances and measured output
errors as JSON, exits unsuccessfully on a tolerance failure, and restores the
base modules. It performs no generation, optimization, dataset loading or search.
The measured strict failure and masking-based acceptance decision below qualify
the numerical verification. CPU coverage includes a tiny randomly initialized
real `Qwen3ForCausalLM` to exercise attention, masks, both gate families, forward,
backward, and frozen-state integrity without pretrained artifacts.

## CPU validation report

Run from the project directory with GPUs hidden:

```sh
CUDA_VISIBLE_DEVICES='' uv run --locked pytest -q
uv run --locked ruff check spectral_gating.py qwen_gates.py mnist_reference.py gate_data.py experiments/qwen-gates tests
uv run --locked ruff format --check spectral_gating.py qwen_gates.py mnist_reference.py gate_data.py experiments/qwen-gates tests
```

Completed CPU checks: **139 tests and 5 subtests passed**; Ruff lint and formatting
checks passed for the maintained modules and all tests. The CLI help and refusal
without its explicit execution flag were checked. Its cache-only loader,
revision check, saved three-case report, restoration, and failure exit were
exercised with CPU mocks; these are not pretrained execution.

Validation used the locked CPU dependencies, PyTorch `2.14.1+cpu`, Transformers
`4.57.6`, and FP32. The network filesystem stalled copying the default environment;
an offline cached environment was used instead (`UV_LINK_MODE=symlink`, with
`UV_PROJECT_ENVIRONMENT=.venv-ticket006` or the temporary `/tmp/nyu-ticket006-cpu`
fallback). Test execution hid CUDA devices; the fast full-suite run also set
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. Neither dependency declarations nor the
lockfile changed.

For the real-architecture random fixture in
`tests/test_qwen_gates.py::test_real_random_qwen_masking_padding_and_factorized_logits`
(seed 0, two layers, hidden size 8, intermediate size 12, vocabulary 17), the
measured errors were:

| Input case | Maximum relative weight error | Maximum absolute projection-output error | Maximum absolute logit error |
| --- | --- | --- | --- |
| Ordinary | 4.23e-7 | 7.45e-8 | 7.45e-9 |
| Right padding with mask | 4.23e-7 | 7.45e-8 | 1.49e-8 |
| Left padding with mask | 4.23e-7 | 7.45e-8 | 7.45e-9 |

Every case passed the declared tolerances. This fixture uses randomly initialized
weights; its results do not verify the pretrained Qwen checkpoint. After merging
the current `origin/main` containing ticket 007 into this feature branch, the
combined CPU suite passed **164 tests and 11 subtests**, with lint and formatting
checks passing for both modules.

## Pretrained GPU-0 verification: strict failure recorded

The [primary report](experiments/qwen-gates/verification-gpu0.json) records the
actual pretrained run, including exact token IDs/masks, immutable model/tokenizer
revision, both target configurations, factor hashes, SVD errors and tolerances.
Physical GPU 0 was an RTX 4090, UUID
`GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6`. Only that UUID was exposed; it mapped to
logical `cuda:0`. Execution used PyTorch `2.8.0+cu126`, CUDA 12.6, Transformers
`4.57.6`, eager FP32, deterministic algorithms, seed 0, disabled TF32 and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`.

The isolated CUDA environment was synchronized offline from the existing cache:
`UV_CACHE_DIR=/tmp/nyu-final-project-uv-cache`,
`UV_PROJECT_ENVIRONMENT=/tmp/nyu-ticket006-cuda`, `UV_LINK_MODE=symlink`,
`uv sync --locked --offline --no-default-groups --group laser --group dev`.
Execution used that environment with `uv run --locked --offline --no-sync
--no-default-groups --group laser --group dev`, both Hugging Face offline flags,
the GPU visibility settings above, and `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
The primary command exited unsuccessfully, as required on a strict failure.

Both selected matrices passed the `1e-5` relative reconstruction guard:
layer 0 `gate_proj` error `5.05e-6`, layer 1 `down_proj` error `5.69e-6`.
Every selected projection-output comparison passed; maximum absolute difference
was `1.53e-5`.

| Input case | Maximum absolute logit difference, all positions | Maximum absolute logit difference, valid tokens | Strict all-position result |
| --- | --- | --- | --- |
| Ordinary | 4.48e-5 | 4.48e-5 | Pass |
| Left padding with mask | 9.35e-5 | 9.35e-5 | Pass |
| Right padding with mask | 2.89e-4 | 9.35e-5 | **Fail** |

For right padding, 881 of 2,430,976 logit elements violated the elementwise
`1e-4 + 1e-4*abs(reference)` threshold. Every violation was at an excluded padding
position; no valid-token element violated the threshold. Full-tensor relative
logit error was `4.24e-6`. The strict report retains `passed: false` as the record
of the original all-position check. The owner-approved acceptance decision below
treats these excluded padding positions as nonblocking.

The [bounded isolation report](experiments/qwen-gates/numerical-isolation-gpu0.json)
compares the unmodified model, ordinary dense linear layers reconstructed from
the saved SVD factors, and the all-open factorized execution on the same inputs.
The second run produced identical factor hashes; repeated unmodified passes
were bitwise identical on every input case.

Dense reconstruction also failed only at right-padding positions: maximum
absolute logit difference `3.35e-4`, 1,651 violating elements, zero violations
on valid tokens. Factorized versus dense reconstruction passed the unchanged
elementwise criterion in every case (right-padding maximum difference `5.87e-5`).
This supports amplification of small FP32 SVD reconstruction errors at padded
positions rather than a failure unique to the factorized path; it does not prove
that all numerical issues are resolved. The diagnostic restored the selected
original weights exactly.

For a bounded replay after the primary command creates
`results/qwen-gates/verification.json`, use the same authorized GPU/cache
environment and run:

```sh
uv run --locked --no-default-groups --group laser \
  python experiments/qwen-gates/diagnose_reconstruction.py --allow-pretrained-cuda
```

The replay is capped at the three original cases and 64 input tokens. It performs
no generation, optimization, dataset loading or tolerance adjustment. Raw outputs
under `results/qwen-gates/` regenerate locally; intentional snapshots are tracked
beside the diagnostic source.

## Acceptance decision: masked padding

Following review, the owner accepts this padding-only discrepancy as nonblocking
for the current objectives. **Valid-token logit fidelity is the acceptance
criterion**, using the original numerical threshold. Weight and projection-output
checks still apply; all-position errors remain reported diagnostics.

The current [answer-only data path](gate_data.py) labels padding with `-100` and
reduces loss over actual answer tokens. The [LASER evaluator](vendor/laser/src/intervention_qwen3_counterfact.py)
crops its answer-loss inputs/logits to each real sequence length and uses left
padding for generation, whose reconstruction check passed. Consequently the
observed failing right-padding logits are excluded from the intended objective
and generation selection. Ticket 010's logit-MSE must also mask padding before
reduction. Attention masks alone do not zero padding-query outputs.

The raw reports and CLI retain the original strict failure; this documentation
records an explicit refinement of ticket acceptance rather than changing the
measurement or increasing a tolerance. A valid-token discrepancy outside the
threshold remains blocking. Future objectives, padding changes or generation
paths that consume these excluded logits require fresh review.

Ticket 006 is prepared for PR review with this numerical limitation documented;
acceptance of the padding rationale does not approve merging the PR.
