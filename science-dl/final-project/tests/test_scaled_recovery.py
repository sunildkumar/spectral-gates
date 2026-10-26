"""Check dataset expansion preserves the original control and online targets.

Synthetic text verifies nested fitting sets and unchanged check assignments.
Small CPU Qwen fixtures compare online teacher targets and gradients with the
existing per-document cache, including restoration after a failed teacher pass.
"""

import json

import pytest
import torch
from test_gate_training import make_handle

from fineweb_recovery import CacheCollator, cache_teacher, make_manifest, measure
from gate_training import FullModelOutputMSE, LayerOutputMSE
from qwen_recovery import MODULE_PATH
from scaled_recovery import (
    OnlineTeacherCollator,
    behavioral_recovery,
    expanded_manifest,
    train_stage,
)


@pytest.mark.parametrize(
    ("status", "recoveries"),
    [
        ("started", {}),
        ("interrupted", {}),
        ("failed", {}),
        ("budget_limited", {"independent-full-0.2": {}}),
        ("interrupted", {"independent-full-0.2": {}}),
        ("completed", {}),
    ],
)
def test_stage_rejects_incomplete_predecessor_before_creating_output(
    tmp_path, monkeypatch, status, recoveries
):
    previous = tmp_path / "previous"
    previous.mkdir()
    (previous / "report.json").write_text(json.dumps({"status": status, "recoveries": recoveries}))
    output = tmp_path / "next"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    def unexpected(*args, **kwargs):
        pytest.fail("Incomplete predecessor must be rejected before data or model loading")

    monkeypatch.setattr("scaled_recovery.load_scaled_rows", unexpected)
    monkeypatch.setattr("scaled_recovery.load_pretrained", unexpected)
    with pytest.raises(ValueError, match="Previous stage must be completed"):
        train_stage(tmp_path / "data", tmp_path / "original", previous, output)
    assert not output.exists()


def test_completed_predecessor_with_failed_recovery_can_continue(tmp_path, monkeypatch):
    (tmp_path / "report.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "passed": False,
                "recoveries": {"independent-full-0.2": {"passed": False}},
            }
        )
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    def reached_data_loading(*args, **kwargs):
        raise RuntimeError("predecessor accepted")

    monkeypatch.setattr("scaled_recovery.load_scaled_rows", reached_data_loading)
    with pytest.raises(RuntimeError, match="predecessor accepted"):
        train_stage(tmp_path / "data", tmp_path / "original", tmp_path, tmp_path / "next")


def test_behavioral_recovery_accepts_different_gates_without_initial_loss_ratio():
    result = {
        "original_fitting": {"nmse": 1e-6},
        "check": {"nmse": 2e-6},
        "final_parameters": {"passed": False, "gate_max_abs_error": 0.4},
    }
    assessment = behavioral_recovery("independent-full-0.2", result)
    assert assessment["passed"]
    assert not assessment["numerically_near_zero"]
    result["fitting"] = {"nmse": 0.003}
    assert not behavioral_recovery("independent-full-0.2", result)["passed"]
    del result["fitting"]
    result["check"]["nmse"] = 0.002
    assert not behavioral_recovery("independent-full-0.2", result)["passed"]


def test_behavioral_recovery_supports_original_reports_and_separate_near_zero_flag():
    result = {"final": {"fitting": {"nmse": 1e-10}, "check": {"nmse": 1e-10}}}
    assert behavioral_recovery("independent-layer-0.2", result)["numerically_near_zero"]
    result["final"]["check"]["nmse"] = float("nan")
    assert not behavioral_recovery("independent-layer-0.2", result)["passed"]


def documents(count):
    return [
        {"document_id": f"doc{i}", "source_row": i, "text": f"Unique text number {i}"}
        for i in range(count)
    ]


def test_expanded_datasets_preserve_the_original_split_and_are_nested():
    source = {
        "dataset": "HuggingFaceFW/fineweb",
        "revision": "a" * 40,
        "shard": "sample/10BT/000_00000.parquet",
    }
    original = make_manifest(documents(40), source)
    first = expanded_manifest(documents(328), source, original, 320)
    second = expanded_manifest(documents(3208), source, original, 3200)
    assert first["documents"][:40] == original["documents"]
    assert second["documents"][:328] == first["documents"]
    assert first["partition_order"]["check"] == original["partition_order"]["check"]
    assert second["partition_order"]["check"] == original["partition_order"]["check"]
    assert second["partition_order"]["fitting"][:320] == first["partition_order"]["fitting"]
    assert not set(second["partition_order"]["fitting"]) & set(second["partition_order"]["check"])
    changed = documents(328)
    changed[0]["text"] = "edited source"
    with pytest.raises(ValueError, match="Original source"):
        expanded_manifest(changed, source, original, 320)
    with pytest.raises(ValueError, match="source must match"):
        expanded_manifest(documents(328), source | {"revision": "b" * 40}, original, 320)


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
@pytest.mark.parametrize("objective_name", ["layer", "full"])
def test_online_teacher_matches_cached_targets_gradients_and_restores_student(
    tmp_path, formulation, objective_name
):
    torch.set_num_threads(1)
    handle = make_handle(formulation)
    model, module = handle.model, handle.gated_modules()[MODULE_PATH]
    probability = 0.5 if formulation == "independent" else 0.6
    with torch.no_grad():
        module.gate_logits.fill_(torch.logit(torch.tensor(probability)))
    rows = [
        {"example_id": "a", "input_ids": [1, 2, 3], "partition": "fitting"},
        {"example_id": "b", "input_ids": [1, 4], "partition": "check"},
    ]
    index = cache_teacher(model, MODULE_PATH, rows, tmp_path / "teacher", identity={})
    with torch.no_grad():
        module.gate_logits.fill_(torch.logit(torch.tensor(0.2)))
    original_parameter = module.gate_logits
    before = original_parameter.detach().clone()
    model.train()
    expected_modes = [(current, current.training) for current in model.modules()]
    online = OnlineTeacherCollator(model, objective_name)(rows)
    assert module.gate_logits is original_parameter
    assert torch.equal(before, original_parameter)
    assert all(current.training == expected for current, expected in expected_modes)
    cached = CacheCollator(objective_name)(index["documents"])
    mask_key, target_key = (
        ("attention_mask", "target_logits")
        if objective_name == "full"
        else ("valid_mask", "target_outputs")
    )
    mask = online[mask_key].bool()
    torch.testing.assert_close(
        online[target_key][mask], cached[target_key][mask], rtol=1e-5, atol=1e-6
    )
    assert not online[target_key].requires_grad
    objective = FullModelOutputMSE() if objective_name == "full" else LayerOutputMSE(MODULE_PATH)
    gradients = []
    for batch in (online, cached):
        model.zero_grad(set_to_none=True)
        objective.loss_sum(model, batch).backward()
        gradients.append(original_parameter.grad.detach().clone())
    torch.testing.assert_close(*gradients, rtol=1e-5, atol=1e-6)
    single = measure(model, rows, objective, OnlineTeacherCollator(model, objective_name))
    batched = measure(
        model, rows, objective, OnlineTeacherCollator(model, objective_name), batch_size=2
    )
    assert single["elements"] == batched["elements"]
    for field in ("mse", "nmse"):
        assert batched[field] == pytest.approx(single[field], rel=1e-5, abs=1e-10)


def test_online_teacher_failure_restores_parameter_object_and_mode(monkeypatch):
    handle = make_handle()
    model, module = handle.model, handle.gated_modules()[MODULE_PATH]
    original = module.gate_logits
    model.train()
    collator = OnlineTeacherCollator(model)

    def fail(*args, **kwargs):
        raise RuntimeError("teacher failed")

    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(RuntimeError, match="teacher failed"):
        collator([{"example_id": "a", "input_ids": [1, 2]}])
    assert module.gate_logits is original
    assert model.training
