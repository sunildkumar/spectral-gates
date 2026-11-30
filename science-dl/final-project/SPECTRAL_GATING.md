# SpectralLinear (ticket 002)

Agreed interface and scope, October 23, 2026: a standalone PyTorch linear module,
with independent or cutoff gates. CPU float32/float64 are supported; ordinary
`.to(device=..., dtype=...)` movement works without assuming CUDA. Half precision,
Transformer patching, and experiment runners are deferred. Ticket 003 separately
audits numerical correctness; ticket 005 tests optimization recovery.

Run from `science-dl/final-project`:

```sh
uv sync --locked --group dev
uv run --locked pytest -q
uv run --locked ruff check spectral_gating.py tests
uv run --locked ruff format --check spectral_gating.py tests
```

Linux and Windows use the explicit official PyTorch CPU index; macOS uses PyPI.
The default `cpu` dependency group keeps this environment and CI CPU-only.
The separate, mutually exclusive `laser` group supplies the validated CUDA
runtime for the LASER runner; its script selects that group explicitly.
Dependencies share the project's `pyproject.toml` and `uv.lock`.

## Construction and inspection

```python
import torch
from spectral_gating import SpectralLinear

original = torch.nn.Linear(5, 3, dtype=torch.float64)
independent = SpectralLinear.from_linear(
    original, formulation="independent", initial_gates=0.8,
)
cutoff = SpectralLinear.from_linear(
    original, formulation="cutoff", initial_cutoff=2.5, temperature=0.4,
)
x = torch.randn(2, 7, 5, dtype=torch.float64)
y = independent(x)  # (2, 7, 3)
print(independent.gates)  # differentiable vector
print(cutoff.cutoff)      # differentiable scalar; raises for independent gates
weight = independent.effective_weight()  # optional full-matrix reconstruction
optimizer = torch.optim.Adam(independent.parameters(), lr=0.01)
```

`from_linear` computes one reduced SVD under `no_grad`. The module copies and
detaches the factors and original bias; it never modifies the source layer.
`gate_logits` is the only parameter. `U`, `s`, `Vh`, bias (when present), and
temperature (cutoff only) are buffers. The bias is added once, after the two
factorized projections. The module preserves arbitrary leading input dimensions.
Freezing other layers in a containing model remains the caller's responsibility.
Accessing `.cutoff` on an independent-gate module raises `ValueError`, including
after checkpoint restoration, so accidental use of the wrong formulation fails
explicitly.

Independent initialization accepts a scalar or a rank-length gate vector,
strictly inside `(0, 1)`, converted to logits. Cutoff initialization requires
`0 < initial_cutoff < r + 1` and finite positive temperature. It uses
`c = (r + 1) sigmoid(b)` and `g_i = sigmoid((c - i) / T)`, indexed from 1.
Missing, incompatible, nonfinite, or out-of-range initialization is rejected,
without clipping. Neither family has an implicit initialization or temperature.
Finite precision can round extreme sigmoid outputs to 0 or 1; exact all-open
gates are not an initialization option. Saturation can reduce useful gradients.

## Supplied factors and controlled fixtures

```python
with torch.no_grad():
    U, s, Vh = torch.linalg.svd(original.weight, full_matrices=False)
doubled = SpectralLinear.from_factors(
    U, 2 * s, Vh, original.bias,
    formulation="independent", initial_gates=0.5,
)
torch.testing.assert_close(doubled(x), original(x))
```

Use PyTorch orientation: `U` is `(out_features, r)`, `s` is `(r,)`, and `Vh`
is `(r, in_features)`, with `r = min(out_features, in_features) > 0`.
Singular values must be nonnegative and descending; all tensors must be finite
and share dtype/device. Bias is optional, with shape `(out_features,)`.
Supplied bases are assumed orthonormal; this constructor checks dimensions and
values, without an additional decomposition or expensive orthogonality check.
The cutoff fixture instead uses a known interior cutoff; it does not use a
constant-0.5 target.

## Projected per-component gates

Ticket [035](tickets/035-counterfact-wider-spectral-gates.md) uses the same
effective-value parameterization for all pilot arms. Construct a
`SpectralLinear` with `formulation="projected"`, `initial_gates` set to
the shared effective initialization, and `gate_bounds` set to `(0, 1)`,
`(0, 2)`, or `(-1, 1)`. Each gate directly multiplies its component's
singular value. The interval determines whether amplification or sign reversal
is available.

In a training loop, call `layer.project_gates_()` immediately after each
optimizer step and before any forward pass or checkpoint. Projection keeps
nonfinite values visible to the caller's integrity checks. Standalone
checkpoints store the effective values and bounds together. The Qwen trainer
projects automatically after each optimizer update, before selection and
checkpointing.

For Ticket 035, add `--projected-counterfact` to the existing
`supervised_campaign.py plan` command. The plan contains only the three matched
Qwen3-0.6B CounterFact arms. It reuses the accepted independent-gate factor
references and pins each arm's bounds in its job and checkpoint. The default
plan remains the original supervised campaign. The projected pilot must use
its own artifact root and follow the campaign's frozen-plan review before
execution.

The fit report records bound occupancy in the training history and the
effect of clipping the selected gates back to `[0,1]`. It scores that
ablation on the existing CounterFact assessment groups only when clipping
changes a gate. The saved selected checkpoint retains its original values.
Run `summarize_supervised_campaign.py` with the frozen plan and task artifact
index to report paired assessment deltas against the attenuation control and
against each arm's own clipped checkpoint. Resume and assessment reloads
require the saved gates to match the configured arm.

## Standalone checkpoints

```python
torch.save(cutoff.checkpoint(), "gates.pt")
restored = SpectralLinear.from_checkpoint(
    torch.load("gates.pt", weights_only=True, map_location="cpu")
)
torch.testing.assert_close(restored(x), cutoff(x))
```

The envelope holds `formulation` and a copied `state_dict`. Version 1 stores
legacy sigmoid or cutoff parameters, version 2 records an explicit cutoff
bound, and version 3 stores projected gate values and their bounds.
Tensor shapes encode dimensions and bias presence. The state includes frozen
factors, any bias, and the gate parameters. Tensor dtype is preserved;
`map_location` controls the restoration device. Restoration needs neither the
original layer nor an SVD. A checkpoint is an independent snapshot, so subsequent
optimizer steps do not alter it. Optimizer state and training/evaluation mode
are outside this convention (the module's behavior has no train/eval difference).
Ordinary `state_dict` loading also works into a module constructed with the
matching formulation and dimensions. Projected layers also require matching
bounds and finite saved values inside those bounds. Use the envelope for
standalone restoration.

## Validation and CI

The ticket-002 smoke suite covers both formulations and dtypes, tall/wide
matrices, bias/no bias, batched inputs, backward propagation, an optimizer step,
unchanged frozen/source tensors, controlled factor construction, input rejection,
dtype movement, and file checkpoint round trips.

The ticket-003 audit suite (`tests/test_spectral_gating_correctness.py`) adds the
independent numerical checks: explicit all-one-gate reconstruction of the original
outputs within documented per-dtype tolerance, a fixed interior-cutoff fixture
against the closed-form gate vector, gate-logit gradients against an explicit
reconstructed-weight reference and against central finite differences on tiny
float64 problems, gate bounds, cutoff monotonicity and verbatim preservation of
non-monotone independent gates, and optimizer steps that move only gate
parameters. All fixtures are full-rank and well-conditioned so every gate is
identifiable; tolerances are explicit per check.

The `Final project` GitHub Actions workflow runs locked CPU tests, lint, and
format checks for pull requests targeting `main` and pushes to `main` that change
`science-dl/final-project/**` or the workflow itself. Manual dispatch is also
available. Tests do not download datasets or models or launch research experiments;
CI verifies automated checks, not scientific results.
