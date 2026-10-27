"""Verify a constant-rate horizon extension preserves the actual training path.

Tiny CPU Qwen fixtures compare uninterrupted Adam updates with a completed run
continued through a copied checkpoint, including RNG, data order and optimizer
state. Parameter acceptance is checked directly against the known gates.
"""

import json

import pytest
import torch
from test_gate_training import Capture, config, gate_vector, make_handle, trainer

from continue_qwen_recovery import extend_constant_checkpoint, parameter_recovery
from qwen_recovery import MODULE_PATH


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_completed_constant_horizon_extension_matches_uninterrupted(tmp_path, formulation):
    common = {"optimizer": "adam", "scheduler": "constant", "validation_steps": 0}
    reference = trainer(
        tmp_path / "reference",
        make_handle(formulation, dropout=0.2),
        config(max_steps=4, **common),
        hook=None,
    )
    reference.train()
    short = trainer(
        tmp_path / "short",
        make_handle(formulation, dropout=0.2),
        config(max_steps=2, **common),
        hook=None,
    )
    short.train()
    source = tmp_path / "short/checkpoint-2"
    original = {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()}
    updated, _, migration = extend_constant_checkpoint(source, tmp_path / "migration", 4)
    capture = Capture()
    resumed = trainer(
        tmp_path / "continued",
        make_handle(formulation, dropout=0.2),
        updated,
        capture,
        hook=None,
    )
    resumed.train(resume_from_checkpoint=str(tmp_path / "migration"))
    torch.testing.assert_close(
        gate_vector(resumed.handle), gate_vector(reference.handle), rtol=1e-5, atol=1e-6
    )
    assert short.data_trace + resumed.data_trace == reference.data_trace
    assert resumed.data_position() == reference.data_position()
    assert capture.lrs == [updated.learning_rate] * 2
    for actual, expected in zip(
        resumed.optimizer.state_dict()["state"].values(),
        reference.optimizer.state_dict()["state"].values(),
        strict=True,
    ):
        for name in actual:
            torch.testing.assert_close(actual[name], expected[name])
    assert {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()} == original
    assert migration["changed_identity_fields"] == ["config.max_steps"]
    assert json.loads(original["run.json"])["config"]["max_steps"] == 2


@pytest.mark.parametrize("overrides", [{"scheduler": "linear"}, {"warmup_steps": 1}])
def test_horizon_extension_rejects_horizon_dependent_schedules(tmp_path, overrides):
    short = trainer(
        tmp_path / "short",
        cfg=config(max_steps=2, scheduler="constant", validation_steps=0, **overrides)
        if "scheduler" not in overrides
        else config(max_steps=2, validation_steps=0, **overrides),
        hook=None,
    )
    short.train()
    with pytest.raises(ValueError, match="constant schedules"):
        extend_constant_checkpoint(tmp_path / "short/checkpoint-2", tmp_path / "copy", 4)
    assert not (tmp_path / "copy").exists()


def test_independent_parameter_recovery_requires_every_gate_near_known_value():
    handle = make_handle()
    module = handle.gated_modules()[MODULE_PATH]
    teacher = torch.full_like(module.gates, 0.5)
    with torch.no_grad():
        module.gate_logits.fill_(0)
    assert parameter_recovery(module, teacher)["passed"]
    with torch.no_grad():
        module.gate_logits[0] = torch.logit(torch.tensor(0.52))
    result = parameter_recovery(module, teacher)
    assert result["gate_max_abs_error"] == pytest.approx(0.02)
    assert result["gate_rmse"] < 0.01
    assert not result["passed"]


def test_cutoff_parameter_recovery_uses_component_units():
    handle = make_handle("cutoff")
    module = handle.gated_modules()[MODULE_PATH]
    rank = len(module.gates)
    teacher_cutoff = 0.6 * (rank + 1)
    teacher_gates = torch.sigmoid(
        (teacher_cutoff - torch.arange(1, rank + 1, dtype=torch.float32)) / module.temperature
    )
    with torch.no_grad():
        module.gate_logits.copy_(torch.logit(torch.tensor((teacher_cutoff + 0.5) / (rank + 1))))
    assert parameter_recovery(module, teacher_gates)["passed"]
    with torch.no_grad():
        module.gate_logits.copy_(torch.logit(torch.tensor((teacher_cutoff + 1.5) / (rank + 1))))
    assert not parameter_recovery(module, teacher_gates)["passed"]
