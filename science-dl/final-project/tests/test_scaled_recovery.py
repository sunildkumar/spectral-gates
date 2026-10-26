"""Check dataset expansion preserves the original control and online targets.

Synthetic text verifies nested fitting sets and unchanged check assignments.
Small CPU Qwen fixtures compare online teacher targets and gradients with the
existing per-document cache, including restoration after a failed teacher pass.
"""

import pytest
import torch
from test_gate_training import make_handle

from fineweb_recovery import CacheCollator, cache_teacher, make_manifest
from gate_training import FullModelOutputMSE, LayerOutputMSE
from qwen_recovery import MODULE_PATH
from scaled_recovery import OnlineTeacherCollator, expanded_manifest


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
