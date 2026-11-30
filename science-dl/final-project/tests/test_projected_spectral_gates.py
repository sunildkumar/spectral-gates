"""Verify signed coefficients and matched updates on a fixed CPU spectrum."""

import pytest
import torch
from torch import nn

from spectral_gating import SpectralLinear


def diagonal_layer(bounds):
    """Use two orthogonal components with different singular values."""
    basis = torch.eye(2, dtype=torch.float64)
    return SpectralLinear.from_factors(
        basis,
        torch.tensor([3.0, 2.0], dtype=basis.dtype),
        basis,
        formulation="projected",
        initial_gates=0.75,
        gate_bounds=bounds,
    )


def test_matched_gradient_then_range_specific_projection():
    control = diagonal_layer((0, 1))
    amplification = diagonal_layer((0, 2))
    reversal = diagonal_layer((-1, 1))
    inputs = torch.eye(2, dtype=torch.float64)
    legacy = SpectralLinear.from_factors(
        control.U,
        control.s,
        control.Vh,
        formulation="independent",
        initial_gates=0.75,
    )
    initial_output = legacy(inputs)
    expected_gradient = inputs.new_tensor([-3.0, 2.0])

    for layer, expected in [
        (control, [3.0, 0.0]),
        (amplification, [6.0, 0.0]),
        (reversal, [3.0, -2.0]),
    ]:
        assert list(layer.parameters()) == [layer.gate_values]
        torch.testing.assert_close(layer(inputs), initial_output)
        optimizer = torch.optim.SGD(layer.parameters(), lr=1.0)
        output = layer(inputs)
        (output[1, 1] - output[0, 0]).backward()
        torch.testing.assert_close(layer.gate_values.grad, expected_gradient)
        optimizer.step()
        layer.project_gates_()
        torch.testing.assert_close(layer(inputs), torch.diag(inputs.new_tensor(expected)))
        torch.testing.assert_close(layer.effective_weight(), layer(inputs).T)
        with layer.all_open():
            torch.testing.assert_close(layer(inputs), torch.diag(inputs.new_tensor([3, 2])))
        torch.testing.assert_close(layer(inputs), torch.diag(inputs.new_tensor(expected)))


def test_wider_range_checkpoint_round_trip(tmp_path):
    layer = diagonal_layer((-1, 2))
    with torch.no_grad():
        layer.gate_values.copy_(layer.s.new_tensor([-1.0, 2.0]))
    checkpoint = tmp_path / "layer.pt"
    torch.save(layer.checkpoint(), checkpoint)
    restored = SpectralLinear.from_checkpoint(torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(restored.effective_weight(), layer.effective_weight())
    with torch.no_grad():
        restored.gate_values.fill_(3)
    restored.project_gates_()
    torch.testing.assert_close(restored.gate_values, layer.s.new_full((2,), 2))


def test_projection_does_not_hide_nonfinite_update():
    layer = diagonal_layer((0, 2))
    with torch.no_grad():
        layer.gate_values.fill_(float("inf"))
    layer.project_gates_()
    assert layer.gate_values.isinf().all()
    with pytest.raises(ValueError, match="nonfinite"):
        layer.checkpoint()


def test_nested_state_dict_cannot_change_the_pilot_arm():
    control = nn.Sequential(diagonal_layer((0, 1)))
    reversal = nn.Sequential(diagonal_layer((-1, 1)))
    with torch.no_grad():
        reversal[0].gate_values.fill_(-0.5)
    saved = reversal.state_dict()
    with pytest.raises(RuntimeError, match="0.Projected gate bounds do not match"):
        control.load_state_dict(saved)
    torch.testing.assert_close(control[0].gate_bounds, control[0].s.new_tensor([0, 1]))
    torch.testing.assert_close(control[0].gate_values, control[0].s.new_full((2,), 0.75))
    resumed = nn.Sequential(diagonal_layer((-1, 1)))
    resumed.load_state_dict(saved)
    torch.testing.assert_close(resumed[0].gate_values, reversal[0].gate_values)


@pytest.mark.parametrize("value", [-0.5, float("nan"), float("inf")])
def test_state_dict_rejects_invalid_projected_gates(value):
    layer = diagonal_layer((0, 1))
    state = layer.checkpoint()["state_dict"]
    state["gate_values"].fill_(value)
    with pytest.raises(RuntimeError, match="finite and in bounds"):
        layer.load_state_dict(state)
    torch.testing.assert_close(layer.gate_values, layer.s.new_full((2,), 0.75))


@pytest.mark.parametrize("bounds", [(0.1, 1), (-1, 0.5), (-1, float("inf"))])
def test_invalid_bounds_rejected(bounds):
    with pytest.raises(ValueError, match="finite and contain"):
        diagonal_layer(bounds)
