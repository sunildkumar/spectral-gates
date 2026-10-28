# Spectral gates for Qwen3

`qwen_gates.py` replaces selected Qwen3 MLP projections with learnable spectral
gates. For a singular value decomposition (SVD) `W = U diag(s) Vh`, the
replacement computes `U diag(s * g) Vh`: each gate attenuates one singular
component. Only the gate parameters are trained; the singular vectors,
singular values, biases, and other model weights stay frozen. This allows gate
optimization to change the contribution of spectral components in a fixed base
model.

The module supports independent gates for individual components and a smooth
cutoff over the ordered spectrum. It provides target selection, model patching,
checkpoints, restoration, and numerical reconstruction checks. These interfaces
support the [training runner](tickets/008-gate-training-runner.md),
[shared evaluator](tickets/009-shared-gate-evaluation.md), and
[controlled-recovery tests](tickets/010-qwen-controlled-recovery.md).

## Select projections and construct a gated model

Run Python examples from `science-dl/final-project`. Load the base model and
its tokenizer at the same immutable revision. The default is
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, matching the
[LASER baseline](experiments/laser/README.md).

```python
import torch
from qwen_gates import GateTarget, apply_gates, load_pretrained

model, tokenizer = load_pretrained()
# Move the base model to the training device before replacing its projections.
targets = [GateTarget(0, "gate_proj", "independent", initial_gates=0.9)]
handle = apply_gates(model, targets)
optimizer = torch.optim.Adam(
    [parameter for _, parameter in handle.gate_parameters()],
    lr=0.01, weight_decay=0,
)
```

Each `GateTarget` selects a zero-based transformer layer and one of `gate_proj`,
`up_proj`, or `down_proj`. Its exact path is
`model.layers.<layer>.mlp.<projection>`. Multiple targets can use different gate
settings; their configuration order is preserved.

| Formulation | Required settings | Meaning |
| --- | --- | --- |
| `independent` | `initial_gates` strictly inside `(0, 1)` in FP32 | Initial retained fraction of every singular component |
| `cutoff` | `initial_cutoff` strictly inside `(0, C)` and positive `temperature`; optional `cutoff_bound=C` | Initial cutoff position and transition width, measured in singular-component positions; default `C=rank+1` |

`BoundedCutoff` maps a logit to `c=C*sigmoid(b)`. To initialize the last
component at 0.99 with temperature 32, use
`initial_cutoff=rank+32*log(99)` and `cutoff_bound=rank+64*log(99)`.
The bound adds headroom, not singular components. Explicit bounds are frozen
buffers in version-2 `SpectralLinear` envelopes. Version-1 envelopes retain their
original `rank+1` mapping and unchanged logits; the outer model checkpoint format
remains version 1. Loading checks that the bound matches the target manifest.

Configurations can also be read with `load_config(path)`. A JSON file contains
one `targets` list whose entries use the `GateTarget` field names; unknown fields
are rejected. See [verify.json](experiments/qwen-gates/verify.json) for a two-target
example. Those targets were chosen to test the interface, rather than selected
for task performance. Initial learning experiments use one matrix.

`resolve_targets(model, targets)` validates the entire selection without changing
the model. It rejects empty selections, duplicate targets, shared target weights,
unsupported projections, invalid layer indices or gate settings, and modules
that are not ordinary linear layers. An already gated model cannot be patched
again; include all targets in one configuration.

`apply_gates` requires FP32 model parameters and floating buffers, Qwen3 model
identity, and an immutable revision matching the Hugging Face config's
`_commit_hash`. A different revision can be supplied with `model_revision`, but
it must also match when loading the resulting checkpoint. The caller loads the
tokenizer separately; the integration API does not inspect a tokenizer.

`load_pretrained` loads the pinned model/tokenizer on CPU and verifies both
configuration files against the immutable snapshot SHA. It supplies the verified
revision marker required by the integration contract, including with Transformers
5, which no longer populates that config field automatically. Loading is
cache-only unless `allow_download=True` is supplied. Both the training runner and
the reconstruction commands use this shared loader.

Each target uses one full reduced FP32 SVD, with the `gesvd` driver on CUDA.
Relative Frobenius reconstruction error must be finite and at most `1e-5`.
The resulting factors are passed directly to `SpectralLinear.from_factors`.
All replacement layers are constructed before installation; installation failures
restore the original modules and trainability flags.

After installation, `handle.gate_parameters()` returns ordered
`(full_parameter_name, parameter)` pairs for the selected logits.
`handle.gated_modules()` returns the selected modules by path. Backpropagation
must remain enabled through frozen layers during training so gradients can reach
earlier gates.

## Save gates, load checkpoints, and restore the base model

```python
from qwen_gates import load_gates

handle.save("gates.pt")
checkpoint = torch.load("gates.pt", weights_only=True, map_location="cpu")

# Restore the original base model, then reinstall the saved gate state.
base_model = handle.restore()
loaded_handle = load_gates(base_model, checkpoint)
```

`load_gates` also accepts a separately loaded copy of the same base model. It
constructs layers directly from saved factors and logits, without recomputing
an SVD, and moves each replacement to its destination linear's device. Loading
validates model/tokenizer revision metadata, target paths and shapes, bias
presence, source weight and factor hashes, reconstruction error, formulation,
temperature, and parameter counts before installation.

A version-1 checkpoint contains a JSON-serializable manifest and one existing
version-1 `SpectralLinear` checkpoint per target. Each target checkpoint stores
its factors, bias, temperature, and learned logits. Unselected backbone weights
come from the base model; they are not duplicated in gate checkpoints. Checkpoint
tensors and metadata are copied, so later training does not alter a snapshot.

`handle.manifest` records paths, shapes, initialization, gate counts, model and
tokenizer revisions, and factor provenance. Provenance includes SVD driver,
device, PyTorch version, reconstruction error, spectrum scale, and hashes of
source weights and saved factors. Hashes include tensor dtype and shape. Reuse
saved factors when comparing gate settings: a new SVD can change signs or rotate
a nearly degenerate subspace, even for the same checkpoint.

`handle.restore()` returns the exact original linear objects and their original
`requires_grad` flags. Repeated restoration is harmless; gated-module and
checkpoint access through that handle then fails. External replacement of an
owned layer is detected before the handle is used or restored.

Original modules remain in memory outside the patched model tree. Moving the
patched model does not move those originals. Construct or load gates on the
intended device, and restore before moving the original model to another device.

Gate checkpoints do not include optimizer, scheduler, RNG, or data-order state.
A training runner can embed `handle.checkpoint()` in its resume checkpoint and
load optimizer state after reconstructing the gated model.

## Reuse factors for controlled recovery

`handle.factor_artifacts()` copies each selected layer's frozen factors, bias,
and provenance. Pass that path-to-artifact mapping to
`apply_gates(..., factor_artifacts=artifacts)` to construct another gated model
in the same spectral basis. The mapping must cover exactly the requested targets;
source hashes, shapes, factor hashes, and reconstruction are checked.

`scale_factor_artifact(artifact, 2.0)` returns a copy with doubled singular values
and updated provenance. Independent gates of `0.5` then reconstruct the original
weight because `U diag(2*s*0.5) Vh = W`. This gives gate optimization a known
reachable target without another SVD. The reconstruction guard divides out the
recorded scale when checking compatibility with the source weight.

For cutoff recovery, reuse unscaled factors in teacher and student models with
different cutoff initializations and the same temperature. Factor artifacts
contain no learned gate values, so they can be reused across configurations.

## Measure numerical reconstruction error

`SpectralLinear.all_open()` temporarily sets every gate to one while executing
the factorized forward pass. It preserves the stored logit parameters and restores
normal gate evaluation on exit, including after an exception. Nesting the context
on the same layer is rejected.

`verify_all_open(handle, input_ids, attention_mask=None)` compares the original
linear modules with all selected gates open simultaneously on identical inputs.
It reports per-target weight and projection-output errors and full-model logit
errors. It restores modules, hooks, gate values, and individual training modes
afterwards. Use the original spectrum for this check; deliberately doubled
recovery spectra will not reconstruct the base model with gates set to one.

The numerical thresholds are:

- Relative Frobenius weight error: `<= 1e-5`.
- Each output/logit element: `abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)`,
  with both tensors finite.

The report's aggregate `passed` flag checks all positions, including padding.
`valid_logits` and each target's `valid_layer_output` separately report positions
selected by the attention mask. The distinction matters for the documented
[masked-padding acceptance decision](#acceptance-decision-masked-padding).

### Pretrained-model check

From `science-dl/final-project`, select a GPU and run:

```sh
CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
uv run --locked \
  python qwen_gates.py \
  --config experiments/qwen-gates/verify.json \
  --output results/qwen-gates/verification.json \
  --device cuda:0 --allow-pretrained-cuda
```

Use the general `.venv` for these commands; `.venv-laser` is reserved for the
original LASER implementation. The recorded GPU-0 results used the older LASER
runtime; new commands use the current general runtime and must be assessed
separately. `CUDA_VISIBLE_DEVICES` restricts visible GPUs; `--device` selects a
logical index within that set. The check uses eager FP32 execution, seed 0,
deterministic algorithms, and disabled TF32.

The model and tokenizer must already be cached. Set `HF_HOME` if the cache is
outside Hugging Face's default location. `--allow-download` permits fetching
missing pretrained files. `--allow-pretrained-cuda` is required to start model
loading and GPU execution; `--help` works without loading the model.

The command tests one or two matrices on three fixed inputs: an ordinary sequence,
a left-padded batch, and a right-padded batch. Its JSON report records token IDs,
masks, configuration, software versions, SVD provenance, numerical settings, and
errors. It exits unsuccessfully when the strict all-position check fails, even
when a padding-only discrepancy meets the acceptance decision below.

### Separate SVD error from factorized execution error

`experiments/qwen-gates/diagnose_reconstruction.py` compares three versions of the
same model: original linear projections, dense SVD-reconstructed projections,
and projections evaluated through separate SVD factors with all gates open.
This distinguishes error from reconstructing the weight matrix from differences
introduced by evaluating it as two matrix multiplications.

The script reads `results/qwen-gates/verification.json` for its exact inputs and
targets. After creating that report, run:

```sh
CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
uv run --locked \
  python experiments/qwen-gates/diagnose_reconstruction.py --allow-pretrained-cuda
```

It loads cached weights on logical `cuda:0` and limits the comparison to three
cases with at most 64 input tokens. Output goes to
`results/qwen-gates/numerical-isolation.json`, including error magnitudes,
threshold-violation counts and examples, repeated-base determinism, factor-hash
agreement, and restoration checks. Generated reports under `results/qwen-gates/`
are ignored by Git; selected validation snapshots are stored with the script.

## Acceptance decision: masked padding

**Valid-token logit fidelity is the acceptance criterion for masked objectives.**
The recorded pretrained check passed weight, projection-output, and valid-token
logit checks. Its right-padding outputs exceeded the strict all-position threshold
at some excluded positions. This discrepancy is accepted as nonblocking; the
[validation report](experiments/qwen-gates/README.md) preserves the measurements
and comparison with dense reconstruction.

The [answer-only data path](gate_data.py) labels padding with `-100` and reduces
loss over actual answer tokens. The [LASER evaluator](vendor/laser/src/intervention_qwen3_counterfact.py)
crops answer-loss inputs/logits to each real sequence length and uses left padding
for generation, whose reconstruction check passed. The failing right-padding
logits are therefore excluded from the objective and generation selection.
Output-matching losses must also mask padding before reduction: attention masks
do not force padding-query outputs to zero.

Raw reports retain the strict `passed: false`; numerical thresholds and the SVD
procedure are unchanged. That historical acceptance decision does not make every
valid-token tolerance violation a blocker. Apply the current
[numerical fidelity policy](AGENTS.md#numerical-fidelity-allows-documented-roundoff)
to distinguish accepted floating-point reconstruction error from unresolved
defects, retaining the original strict verdicts and evidence.
An objective or generation path that consumes right-padding logits requires a
new numerical assessment.

## Tests and recorded results

CPU tests cover target validation, replacement and restoration, gradient flow,
frozen parameters and factors, checkpoint loading without SVD, spectrum reuse,
and failure cleanup. A small randomly initialized Qwen3 model tests attention
masks and padding; CPU mocks test the pretrained-loading and report-writing paths.

```sh
CUDA_VISIBLE_DEVICES='' uv run --locked pytest -q
uv run --locked ruff check spectral_gating.py qwen_gates.py mnist_reference.py gate_data.py experiments/qwen-gates tests
uv run --locked ruff format --check spectral_gating.py qwen_gates.py mnist_reference.py gate_data.py experiments/qwen-gates tests
```

See the [validation report](experiments/qwen-gates/README.md) for tested software
versions, CPU results, pretrained reconstruction errors, and the saved JSON files.
