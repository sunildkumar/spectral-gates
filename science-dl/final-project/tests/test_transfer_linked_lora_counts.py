"""Keep linked native LoRA identity checks at the parameter-count boundary."""

import copy
import json

import pytest

import summarize_transfer as r


def write(path, value):
    path.write_text(json.dumps(value))
    return r.reference(path)


def fixture(tmp_path, linked=True):
    model = {"name": "Qwen/Qwen3-4B-Base", "revision": "pinned-fixture"}
    targets = [
        {"module_path": f"model.layers.{i}.mlp.{projection}", "shape": shape, "rank": 2560}
        for i in range(36)
        for projection, shape in [
            ("gate_proj", [9728, 2560]),
            ("up_proj", [9728, 2560]),
            ("down_proj", [2560, 9728]),
        ]
    ]
    adaptation = {
        "identity": {
            "rank": 1,
            "trainable_parameters": 1327104,
            "model": model["name"],
            "revision": model["revision"],
        },
        "module_paths": [t["module_path"] for t in targets],
    }
    job = {"family": "lora", "source": "fever"}
    if linked:
        job["linked_firstfit"] = {
            "kind": "linked_firstfit",
            "native_adaptation_identity": copy.deepcopy(adaptation["identity"]),
            "original_report": write(tmp_path / "native-report.json", {"adaptation": adaptation}),
        }
    else:
        job["registry_entry"] = {"adaptation": adaptation}
    plan = {
        "model": model,
        "model_spec": write(tmp_path / "model.json", {"model": model, "targets": targets}),
        "jobs": [job],
    }
    return plan, job, adaptation


@pytest.mark.parametrize("linked", [False, True])
def test_native_and_linked_counts_share_pinned_geometry_without_mutation(tmp_path, linked):
    plan, _, _ = fixture(tmp_path, linked)
    original = copy.deepcopy(plan)
    assert r.parameter_counts(plan) == {"independent": 276480, "cutoff": 108, "lora": 1327104}
    assert plan == original
    assert ("registry_entry" in plan["jobs"][0]) is (not linked)


@pytest.mark.parametrize(
    "damage",
    [
        "kind",
        "task",
        "missing_identity",
        "conflicting_identity",
        "no_identity",
        "rank",
        "count",
        "model",
        "revision",
        "paths",
        "native_disagrees",
        "missing_report",
        "unhashed_report",
    ],
)
def test_linked_identity_does_not_bypass_native_parameter_evidence(tmp_path, damage):
    plan, job, adaptation = fixture(tmp_path)
    linked = job["linked_firstfit"]
    if damage == "kind":
        linked["kind"] = "ordinary"
    elif damage == "task":
        job["source"] = "hotpotqa"
    elif damage == "missing_identity":
        linked.pop("native_adaptation_identity")
    elif damage == "conflicting_identity":
        job["registry_entry"] = {"adaptation": adaptation}
    elif damage == "no_identity":
        job.pop("linked_firstfit")
    elif damage in ("rank", "count", "model", "revision"):
        key = {"count": "trainable_parameters"}.get(damage, damage)
        value = "other" if damage in ("model", "revision") else 2
        adaptation["identity"][key] = linked["native_adaptation_identity"][key] = value
    elif damage == "paths":
        adaptation["module_paths"].reverse()
    elif damage == "native_disagrees":
        adaptation["identity"]["rank"] = 2
    if damage == "missing_report":
        (tmp_path / "native-report.json").unlink()
    elif damage == "unhashed_report":
        (tmp_path / "native-report.json").write_text("{}")
    elif damage not in ("no_identity", "conflicting_identity"):
        linked["original_report"] = write(
            tmp_path / "native-report.json", {"adaptation": adaptation}
        )
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        r.parameter_counts(plan)
