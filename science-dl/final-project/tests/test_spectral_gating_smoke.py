"""Ticket 002 integration checks; independent numerical audit belongs to 003."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from spectral_gating import SpectralLinear


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape,bias", [((5, 3), True), ((3, 5), False)])
def test_forward_backward_checkpoint(tmp_path, formulation, dtype, shape, bias):
    torch.manual_seed(2026)
    layer = nn.Linear(*shape, bias=bias, dtype=dtype)
    options = (
        {"initial_gates": 0.7}
        if formulation == "independent"
        else {
            "initial_cutoff": 2.2,
            "temperature": 0.6,
        }
    )
    gated = SpectralLinear.from_linear(layer, formulation=formulation, **options)
    assert list(dict(gated.named_parameters())) == ["gate_logits"]
    frozen = {name: tensor.clone() for name, tensor in gated.named_buffers()}
    original = {name: tensor.clone() for name, tensor in layer.state_dict().items()}
    inputs = torch.randn(2, 4, shape[0], dtype=dtype, requires_grad=True)
    outputs = gated(inputs)
    assert outputs.shape == (2, 4, shape[1])
    torch.testing.assert_close(outputs, F.linear(inputs, gated.effective_weight(), gated.bias))
    outputs.square().mean().backward()
    assert torch.isfinite(gated.gate_logits.grad).all()
    assert gated.gate_logits.grad.abs().sum() > 0
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert layer.weight.grad is None
    initial_logits = gated.gate_logits.detach().clone()
    torch.optim.SGD(gated.parameters(), lr=0.1).step()
    assert not torch.equal(initial_logits, gated.gate_logits)
    for name, tensor in gated.named_buffers():
        assert not tensor.requires_grad
        torch.testing.assert_close(tensor, frozen[name], rtol=0, atol=0)
    for name, tensor in layer.state_dict().items():
        torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)

    path = tmp_path / "gates.pt"
    torch.save(gated.checkpoint(), path)
    restored = SpectralLinear.from_checkpoint(
        torch.load(path, weights_only=True, map_location="cpu")
    )
    assert restored.formulation == formulation
    assert (restored.in_features, restored.out_features) == shape
    assert (restored.bias is None) == (not bias)
    torch.testing.assert_close(restored.gates, gated.gates, rtol=0, atol=0)
    torch.testing.assert_close(restored(inputs), gated(inputs), rtol=0, atol=0)
    if formulation == "cutoff":
        torch.testing.assert_close(restored.cutoff, gated.cutoff, rtol=0, atol=0)
        torch.testing.assert_close(restored.temperature, gated.temperature, rtol=0, atol=0)
    restored.to(dtype=torch.float64, device="cpu")
    assert all(t.dtype == torch.float64 for t in restored.buffers())
    assert restored(inputs.double()).dtype == torch.float64


def test_doubled_spectrum_and_detached_copies():
    torch.manual_seed(13)
    layer = nn.Linear(4, 3, dtype=torch.float64)
    U, s, Vh = torch.linalg.svd(layer.weight, full_matrices=False)
    gated = SpectralLinear.from_factors(
        U,
        2 * s,
        Vh,
        layer.bias,
        formulation="independent",
        initial_gates=0.5,
    )
    x = torch.randn(7, 4, dtype=torch.float64)
    torch.testing.assert_close(gated(x), layer(x), rtol=1e-12, atol=1e-12)
    before = gated(x).detach().clone()
    with torch.no_grad():
        U.zero_()
        layer.bias.zero_()
    torch.testing.assert_close(gated(x), before, rtol=0, atol=0)


def test_vector_initialization_and_snapshot_independence():
    layer = nn.Linear(4, 3)
    initial = torch.tensor([0.2, 0.5, 0.8])
    gated = SpectralLinear.from_linear(layer, formulation="independent", initial_gates=initial)
    torch.testing.assert_close(gated.gates, initial)
    snapshot = gated.checkpoint()
    with torch.no_grad():
        gated.gate_logits.add_(1)
    restored = SpectralLinear.from_checkpoint(snapshot)
    torch.testing.assert_close(restored.gates, initial)


def test_independent_cutoff_access_raises_after_checkpoint_restore():
    module = SpectralLinear.from_linear(
        nn.Linear(4, 3), formulation="independent", initial_gates=0.5
    )
    restored = SpectralLinear.from_checkpoint(module.checkpoint())
    for independent in (module, restored):
        with pytest.raises(ValueError, match="only defined for the cutoff formulation"):
            _ = independent.cutoff


@pytest.mark.parametrize(
    "options",
    [
        {"formulation": "independent"},
        *(
            {"formulation": "independent", "initial_gates": value}
            for value in [0, 1, -0.1, float("nan"), float("inf"), [0.2, 0.4]]
        ),
        {"formulation": "independent", "initial_gates": 0.5, "temperature": 1},
        {"formulation": "cutoff", "initial_cutoff": 2},
        *(
            {"formulation": "cutoff", "initial_cutoff": value, "temperature": 1}
            for value in [0, 4, float("nan")]
        ),
        *(
            {"formulation": "cutoff", "initial_cutoff": 2, "temperature": value}
            for value in [0, -1, float("inf")]
        ),
        {"formulation": "cutoff", "initial_cutoff": 2, "temperature": 1, "initial_gates": 0.5},
        {"formulation": "unknown"},
    ],
)
def test_invalid_initialization_is_rejected(options):
    with pytest.raises(ValueError):
        SpectralLinear.from_linear(nn.Linear(4, 3), **options)


def test_invalid_factors_are_rejected():
    U, s, Vh = torch.linalg.svd(torch.eye(3), full_matrices=False)
    for factors in [
        (U[:, :2], s, Vh),
        (U, -s, Vh),
        (U, s.double(), Vh),
        (U.half(), s.half(), Vh.half()),
    ]:
        with pytest.raises(ValueError):
            SpectralLinear.from_factors(*factors, formulation="independent", initial_gates=0.5)


@pytest.mark.parametrize("field,value", [("version", 2), ("formulation", "unknown")])
def test_unsupported_checkpoint_is_rejected(field, value):
    module = SpectralLinear.from_linear(
        nn.Linear(4, 3), formulation="independent", initial_gates=0.5
    )
    checkpoint = module.checkpoint()
    checkpoint[field] = value
    with pytest.raises(ValueError):
        SpectralLinear.from_checkpoint(checkpoint)
