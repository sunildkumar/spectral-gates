"""Ticket 003: independent numerical audit of SpectralLinear.

These checks establish mathematical and implementation correctness on small,
well-conditioned synthetic fixtures. They complement the ticket-002 smoke
suite; tests that already cover a property there are not reproduced here.
Tolerances are explicit per check: float32 reconstructions use loose bounds
dominated by SVD/float rounding, while float64 gradients use tight bounds.
"""

from unittest.mock import PropertyMock, patch

import pytest
import torch
from torch.nn import functional as F

from spectral_gating import SpectralLinear


def _random_factors(out_features, in_features, dtype, seed):
    """Full-rank, well-conditioned factors: all gates are identifiable."""
    generator = torch.Generator().manual_seed(seed)
    q1 = torch.linalg.qr(
        torch.randn(out_features, out_features, generator=generator, dtype=dtype)
    ).Q
    q2 = torch.linalg.qr(torch.randn(in_features, in_features, generator=generator, dtype=dtype)).Q
    r = min(out_features, in_features)
    s = torch.linspace(2.0, 1.0, r, dtype=dtype)
    return q1[:, :r], s, q2[:, :r].T


@pytest.mark.parametrize(
    "dtype,rtol,atol", [(torch.float32, 1e-5, 1e-5), (torch.float64, 1e-12, 1e-12)]
)
@pytest.mark.parametrize("shape,bias", [((5, 3), True), ((3, 5), False), ((4, 4), True)])
def test_all_one_gates_reconstruct_original_outputs(dtype, rtol, atol, shape, bias):
    # Reference calculation: an exact all-one gate vector must reproduce the
    # original linear outputs. Finite sigmoid parameters cannot produce exact
    # ones, so the all-one vector is injected explicitly through the gates
    # property while the module's real forward path runs.
    layer = torch.nn.Linear(*shape, bias=bias, dtype=dtype)
    module = SpectralLinear.from_linear(layer, formulation="independent", initial_gates=0.5)
    inputs = torch.randn(2, 7, shape[0], dtype=dtype)
    ones = torch.ones_like(module.gates)
    with patch.object(type(module), "gates", new_callable=PropertyMock, return_value=ones):
        outputs = module(inputs)
    torch.testing.assert_close(outputs, layer(inputs), rtol=rtol, atol=atol)
    # effective_weight must match the same factorization reference.
    reference_weight = (module.U * module.s) @ module.Vh
    with patch.object(type(module), "gates", new_callable=PropertyMock, return_value=ones):
        torch.testing.assert_close(
            module.effective_weight(), reference_weight, rtol=rtol, atol=atol
        )


@pytest.mark.parametrize("shape,bias", [((5, 3), True), ((3, 5), False)])
def test_cutoff_fixture_matches_fixed_gate_reference(shape, bias):
    # A known interior cutoff and fixed temperature must reproduce outputs
    # computed directly from the closed-form gate vector. A cutoff gate is not
    # a constant 0.5 vector, so the reference uses sigmoid((c - i) / T).
    dtype = torch.float64
    out_features, in_features = shape
    U, s, Vh = _random_factors(out_features, in_features, dtype, seed=11)
    bias_vector = torch.randn(out_features, dtype=dtype) if bias else None
    rank = s.numel()
    temperature = 0.4
    initial_cutoff = 1.5  # interior: 0 < c < rank + 1
    module = SpectralLinear.from_factors(
        U,
        s,
        Vh,
        bias_vector,
        formulation="cutoff",
        initial_cutoff=initial_cutoff,
        temperature=temperature,
    )
    indices = torch.arange(1, rank + 1, dtype=dtype)
    # The module round-trips the cutoff through c = (r + 1) sigmoid(b), so the
    # gates may differ from the direct closed form by float64 rounding.
    reference_gates = torch.sigmoid((initial_cutoff - indices) / temperature)
    torch.testing.assert_close(module.gates, reference_gates, rtol=0, atol=1e-14)
    torch.testing.assert_close(
        module.cutoff, torch.tensor(initial_cutoff, dtype=dtype), rtol=0, atol=1e-14
    )
    reference_weight = (U * (s * reference_gates)) @ Vh
    inputs = torch.randn(6, in_features, dtype=dtype)
    torch.testing.assert_close(
        module(inputs), F.linear(inputs, reference_weight, bias_vector), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_gate_gradients_match_reconstructed_weight_reference(formulation):
    # The autograd gradient reaching gate_logits must equal the gradient of an
    # explicit reconstructed-weight reference composed with dg/d(logits). This
    # catches orientation errors, incorrect indexing, and detached gradients.
    dtype = torch.float64
    U, s, Vh = _random_factors(4, 3, dtype, seed=23)
    bias_vector = torch.randn(4, dtype=dtype)
    options = (
        {"initial_gates": 0.4}
        if formulation == "independent"
        else {"initial_cutoff": 1.8, "temperature": 0.5}
    )
    module = SpectralLinear.from_factors(U, s, Vh, bias_vector, formulation=formulation, **options)
    inputs = torch.randn(5, 3, dtype=dtype)

    module.gate_logits.grad = None
    module(inputs).square().mean().backward()
    autograd_logits_grad = module.gate_logits.grad.clone()

    gates = module.gates.detach().requires_grad_()
    reference_weight = (U * (s * gates)) @ Vh
    F.linear(inputs, reference_weight, bias_vector).square().mean().backward()
    if formulation == "independent":
        # d loss / d logits = d loss / d gates * g_i (1 - g_i)
        expected = gates.grad * gates.detach() * (1 - gates.detach())
        torch.testing.assert_close(autograd_logits_grad, expected, rtol=1e-10, atol=1e-10)
    else:
        # c = (r + 1) sigmoid(b); dc/db = (r + 1) sigmoid(b) (1 - sigmoid(b))
        sigmoid_b = torch.sigmoid(module.gate_logits.detach())
        dc_db = (s.numel() + 1) * sigmoid_b * (1 - sigmoid_b)
        dg_db = gates.grad * gates.detach() * (1 - gates.detach()) * dc_db / module.temperature
        torch.testing.assert_close(autograd_logits_grad, dg_db.sum(), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_gate_logit_gradients_match_central_finite_differences(formulation):
    # Finite-difference audit through the module's real forward path, on a tiny
    # float64 problem where central differences are accurate.
    dtype = torch.float64
    U, s, Vh = _random_factors(3, 4, dtype, seed=29)
    bias_vector = torch.randn(3, dtype=dtype)
    options = (
        {"initial_gates": 0.6}
        if formulation == "independent"
        else {"initial_cutoff": 2.2, "temperature": 0.7}
    )
    module = SpectralLinear.from_factors(U, s, Vh, bias_vector, formulation=formulation, **options)
    inputs = torch.randn(4, 4, dtype=dtype)

    module.gate_logits.grad = None
    module(inputs).square().mean().backward()
    autograd_grad = module.gate_logits.grad.clone()

    epsilon = 1e-6
    finite_difference = torch.zeros_like(autograd_grad)
    flat_difference = finite_difference.view(-1)
    original_logits = module.gate_logits.detach().clone()
    flat_logits = module.gate_logits.view(-1)  # cutoff logits are a 0-dim tensor
    with torch.no_grad():
        for index in range(original_logits.numel()):
            flat_logits[index] = original_logits.view(-1)[index] + epsilon
            plus = module(inputs).square().mean()
            flat_logits[index] = original_logits.view(-1)[index] - epsilon
            minus = module(inputs).square().mean()
            flat_difference[index] = (plus - minus) / (2 * epsilon)
        module.gate_logits.copy_(original_logits)
    torch.testing.assert_close(autograd_grad, finite_difference, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_gate_bounds_and_cutoff_monotonicity(formulation):
    dtype = torch.float64
    U, s, Vh = _random_factors(5, 5, dtype, seed=31)
    options = (
        {"initial_gates": 0.5}
        if formulation == "independent"
        else {"initial_cutoff": 2.5, "temperature": 0.3}
    )
    module = SpectralLinear.from_factors(U, s, Vh, None, formulation=formulation, **options)
    gates = module.gates
    assert torch.all(gates > 0) and torch.all(gates < 1)
    if formulation == "independent":
        # Non-monotone initial gates must be preserved verbatim: independent
        # gates have no imposed ordering and no indexing/reordering is allowed.
        initial = torch.tensor([0.8, 0.2, 0.9, 0.4, 0.7], dtype=dtype)
        module = SpectralLinear.from_factors(
            U, s, Vh, None, formulation="independent", initial_gates=initial
        )
        # Gates round-trip through logits, so exact equality is not guaranteed.
        torch.testing.assert_close(module.gates, initial, rtol=0, atol=1e-14)
        return
    differences = gates[:-1] - gates[1:]
    assert torch.all(differences > 0)  # strictly decreasing with component index
    assert 0 < module.cutoff < s.numel() + 1


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
@pytest.mark.parametrize("bias", [True, False])
def test_optimizer_step_updates_only_gate_parameters(formulation, bias):
    # Gate parameters move; frozen factors, temperature, bias, and inputs' grads
    # are unaffected. Detects accidental backbone updates.
    dtype = torch.float64
    U, s, Vh = _random_factors(4, 6, dtype, seed=37)
    bias_vector = torch.randn(4, dtype=dtype) if bias else None
    options = (
        {"initial_gates": 0.5}
        if formulation == "independent"
        else {"initial_cutoff": 2.0, "temperature": 0.5}
    )
    module = SpectralLinear.from_factors(U, s, Vh, bias_vector, formulation=formulation, **options)
    inputs = torch.randn(8, 6, dtype=dtype, requires_grad=True)
    frozen = {name: tensor.clone() for name, tensor in module.named_buffers()}
    initial_logits = module.gate_logits.detach().clone()
    module(inputs).mean().backward()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.5)
    optimizer.step()
    assert not torch.equal(module.gate_logits.detach(), initial_logits)
    for name, tensor in module.named_buffers():
        torch.testing.assert_close(tensor, frozen[name], rtol=0, atol=0)
    assert inputs.grad is not None
