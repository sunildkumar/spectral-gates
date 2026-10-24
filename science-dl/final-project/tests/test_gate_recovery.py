"""Ticket 005 checks: dataset-free convergence and protocol tests."""

import json

import pytest
import torch
from torch.nn import functional as F

from gate_recovery import (
    CONFIG,
    backbone_snapshot,
    backbone_unchanged,
    build_gated_model,
    cutoff_module,
    cutoff_target_gates,
    doubled_module,
    frozen_snapshot,
    frozen_unchanged,
    optimize,
    partition_validation,
    relative_error,
)
from mnist_reference import ReferenceMLP


@pytest.fixture()
def fixture():
    torch.manual_seed(0)
    dtype = torch.float64
    weight = torch.randn(12, 16, dtype=dtype)
    bias = torch.randn(12, dtype=dtype)
    U, s, Vh = torch.linalg.svd(weight, full_matrices=False)
    return U, s, Vh, bias


def small_config():
    config = json.loads(json.dumps(CONFIG))
    config["optimization"].update(
        {
            "reconstruction_lr": 0.02,
            "max_steps": 800,
            "log_every": 50,
            "convergence_window": 50,
            "convergence_rtol": 1e-12,
        }
    )
    return config


def test_doubled_module_reproduces_reference_at_half_gates(fixture):
    U, s, Vh, bias = fixture
    module = doubled_module(U, s, Vh, bias, 0.5, torch.float64)
    assert list(dict(module.named_parameters())) == ["gate_logits"]
    x = torch.randn(64, Vh.shape[1], dtype=torch.float64)
    torch.testing.assert_close(module(x), F.linear(x, (U * s) @ Vh, bias), rtol=1e-10, atol=1e-10)


def test_independent_gate_recovery_converges(fixture):
    U, s, Vh, bias = fixture
    config = small_config()["optimization"]
    x = torch.randn(2048, Vh.shape[1], dtype=torch.float64)
    target = F.linear(x, (U * s) @ Vh, bias)
    module = doubled_module(U, s, Vh, bias, 0.2, torch.float64)
    assert relative_error(module(x), target) > 1e-2  # initialization perturbs outputs
    snapshot = frozen_snapshot(module)
    history = optimize(
        module,
        lambda: F.mse_loss(module(x), target),
        lr=0.1,
        max_steps=config["max_steps"],
        log_every=config["log_every"],
        convergence_window=config["convergence_window"],
        convergence_rtol=config["convergence_rtol"],
    )
    final = history[-1]
    assert (final["gates"] - 0.5).abs().max() < 1e-3
    assert relative_error(module(x), target) < 1e-6
    assert frozen_unchanged(module, snapshot)


def test_cutoff_recovery_converges(fixture):
    U, s, Vh, bias = fixture
    config = small_config()["optimization"]
    rank = s.numel()
    temperature = 2.0
    target_cutoff = 0.6 * (rank + 1)
    x = torch.randn(2048, Vh.shape[1], dtype=torch.float64)
    target_gates = cutoff_target_gates(rank, target_cutoff, temperature, torch.float64)
    target = F.linear(x, (U * (s * target_gates)) @ Vh, bias)
    module = cutoff_module(U, s, Vh, bias, 0.15 * (rank + 1), temperature, torch.float64)
    assert relative_error(module(x), target) > 1e-2  # initialization perturbs outputs
    snapshot = frozen_snapshot(module)
    history = optimize(
        module,
        lambda: F.mse_loss(module(x), target),
        lr=config["reconstruction_lr"],
        max_steps=config["max_steps"],
        log_every=config["log_every"],
        convergence_window=config["convergence_window"],
        convergence_rtol=config["convergence_rtol"],
    )
    final = history[-1]
    assert abs(final["cutoff"].item() - target_cutoff) < 0.02
    assert relative_error(module(x), target) < 1e-5
    assert frozen_unchanged(module, snapshot)


def test_cutoff_gates_decrease_with_index(fixture):
    U, s, Vh, bias = fixture
    module = cutoff_module(U, s, Vh, bias, U.shape[1] / 2, 1.0, torch.float64)
    gates = module.gates
    assert (gates[:-1] >= gates[1:]).all()
    assert ((gates > 0) & (gates < 1)).all()


def test_build_gated_model_trains_only_gates():
    torch.manual_seed(0)
    model = ReferenceMLP()
    # Build a genuinely rectangular fc1 replacement like the ticket-004 target.
    torch.manual_seed(1)
    weight = torch.randn(128, 784)
    b1 = torch.randn(128)
    with torch.no_grad():
        U1, s1, Vh1 = torch.linalg.svd(weight, full_matrices=False)
    module = doubled_module(U1, s1, Vh1, b1, 0.3, torch.float32)
    gated = build_gated_model(model, module)
    snapshot = backbone_snapshot(gated)
    assert "fc1.gate_logits" not in snapshot
    assert "fc2.weight" in snapshot and "fc1.U" in snapshot
    torch.optim.Adam(module.parameters(), lr=0.1).step()  # moves only gate_logits
    assert backbone_unchanged(gated, snapshot)
    with torch.no_grad():
        gated.fc2.weight.add_(1.0)
    assert not backbone_unchanged(gated, snapshot)
    trainable = [name for name, p in gated.named_parameters() if p.requires_grad]
    assert trainable == ["fc1.gate_logits"]
    x = torch.randn(4, 1, 28, 28)
    logits = gated(x)
    assert logits.shape == (4, 10)
    logits.sum().backward()
    assert gated.fc1.gate_logits.grad is not None
    assert gated.fc2.weight.grad is None
    assert gated.fc1.U.grad is None


def test_partition_validation_disjoint_and_complete():
    validation = torch.arange(10_000)
    splits = {"train": torch.arange(50_000), "validation": validation}
    parts = partition_validation(splits, CONFIG)
    assert len(parts["fit"]) == 5_000
    assert len(parts["heldout"]) == 5_000
    combined = torch.cat([parts["fit"], parts["heldout"]])
    assert combined.numel() == len(torch.unique(combined))
    assert set(combined.tolist()) == set(validation.tolist())
    # Repetition with a perturbed validation size must fail loudly.
    with pytest.raises(ValueError):
        partition_validation({"validation": torch.arange(9_999)}, CONFIG)
