"""CPU model-manifest and native rank-one adaptation parameter-count checks."""

import copy
import json
from pathlib import Path

import pytest
import test_unmeasured_lora_reporting as fixture_support

dump, report = fixture_support.dump, fixture_support.report


def manifest_plan(tmp_path, name, layers, hidden, intermediate):
    targets = [
        {"module_path": f"model.layers.{i}.mlp.{projection}", "shape": shape, "rank": hidden}
        for i in range(layers)
        for projection, shape in [
            ("gate_proj", [intermediate, hidden]),
            ("up_proj", [intermediate, hidden]),
            ("down_proj", [hidden, intermediate]),
        ]
    ]
    model = {"name": name, "revision": "pinned-fixture"}
    p = tmp_path / "model.json"
    dump(p, {"model": model, "targets": targets})
    return {"model": model, "model_spec": report.reference(p)}


@pytest.mark.parametrize(
    "name,layers,hidden,intermediate,expected",
    [
        (
            "Qwen/Qwen3-1.7B-Base",
            28,
            2048,
            6144,
            {"independent": 172032, "cutoff": 84, "lora": 688128},
        ),
        (
            "Qwen/Qwen3-4B-Base",
            36,
            2560,
            9728,
            {"independent": 276480, "cutoff": 108, "lora": 1327104},
        ),
    ],
)
def test_model_manifest_drives_actual_counts(
    tmp_path, name, layers, hidden, intermediate, expected
):
    assert (
        report.parameter_counts(manifest_plan(tmp_path, name, layers, hidden, intermediate))
        == expected
    )


def test_parameter_manifest_wrong_model_or_geometry_rejected(tmp_path):
    plan = manifest_plan(tmp_path, "Qwen/Qwen3-1.7B-Base", 28, 2048, 6144)
    changed = copy.deepcopy(plan)
    changed["model"]["revision"] = "unbound"
    with pytest.raises(ValueError, match="manifest mismatch"):
        report.parameter_counts(changed)
    p = Path(plan["model_spec"]["path"])
    spec = json.loads(p.read_text())
    spec["targets"][0]["rank"] = 1
    dump(p, spec)
    plan["model_spec"] = report.reference(p)
    with pytest.raises(ValueError, match="geometry"):
        report.parameter_counts(plan)
    with pytest.raises(ValueError, match="pinned model manifest"):
        report.parameter_counts({"model": plan["model"]})


@pytest.mark.parametrize("defect", ["rank", "trainable_parameters", "module_paths"])
def test_native_lora_count_evidence_must_match_manifest(tmp_path, defect):
    plan = manifest_plan(tmp_path, "Qwen/Qwen3-1.7B-Base", 28, 2048, 6144)
    targets = json.loads(Path(plan["model_spec"]["path"]).read_text())["targets"]
    adaptation = {
        "identity": {
            "rank": 1,
            "trainable_parameters": 688128,
            "model": plan["model"]["name"],
            "revision": plan["model"]["revision"],
        },
        "module_paths": [target["module_path"] for target in targets],
    }
    plan["jobs"] = [
        {"family": "lora", "source": "counterfact", "registry_entry": {"adaptation": adaptation}}
    ]
    assert report.parameter_counts(plan)["lora"] == 688128
    if defect == "module_paths":
        adaptation["module_paths"].reverse()
    else:
        adaptation["identity"][defect] += 1
    with pytest.raises(ValueError, match="Native LoRA parameter evidence"):
        report.parameter_counts(plan)
