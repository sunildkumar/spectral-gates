"""Protect reproducible source snapshots and historical training exposure counts."""

import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_qwen_gates import TinyModel

import qwen_gates as qg


@pytest.fixture
def reporting(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "experiments/gates/task-learning"
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("report_joint_fitting")


def test_snapshot_preserves_sources_and_rejects_existing_root(reporting, tmp_path):
    root = tmp_path / "artifacts"
    reporting.snapshot_sources(root)
    manifest = json.loads((root / "executed-source/manifest.json").read_text())
    assert manifest == reporting.source_hashes()
    for name, digest in manifest.items():
        assert reporting.ge.file_digest(root / "executed-source" / name) == digest
    assert not list(root.rglob(".env"))
    with pytest.raises(FileExistsError):
        reporting.snapshot_sources(root)
    assert json.loads((root / "executed-source/manifest.json").read_text()) == manifest


def test_historical_token_counts_recover_the_recorded_shared_data_exposure(reporting):
    directory = Path(reporting.__file__).parent
    independent = reporting.historical_exposure(
        json.loads((directory / "independent-full/run03-lr03/report.json").read_text())
    )
    layer27 = json.loads((directory / "second-matrix/independent/report.json").read_text())
    # The two selected independent single fits used the same batches and update count.
    for key in ("steps", "examples_seen", "training_input_tokens", "training_answer_tokens"):
        assert independent[key] == layer27[key]
    cutoff = reporting.historical_exposure(
        json.loads((directory / "full-cutoff-fit/report.json").read_text())
    )
    assert cutoff["steps"] == 200
    assert cutoff["examples_seen"] == 25388
    assert cutoff["training_input_tokens"] == 430110
    assert cutoff["training_answer_tokens"] == 25731


def test_archive_compaction_preserves_metadata_vectors_and_original_identity(reporting, tmp_path):
    value = {
        "metadata": {"ids": ["second", "first"], "nested": {"score": 1.0000000000000002}},
        "evaluations": [{"step": 0, "gates": [0.1, -1e-24, 1.0000000000000002]}],
        "target_manifest": {"targets": [{"path": "a", "shape": [7, 4]}]},
    }
    source, destination = tmp_path / "source.json", tmp_path / "archive.json"
    source.write_text(json.dumps(value, indent=2) + "\n")
    identity = reporting.ge.file_digest(source)
    record = reporting.compact_run_archive(source, destination)
    assert json.loads(destination.read_text()) == value
    assert record["raw_sha256"] == identity == reporting.ge.file_digest(source)
    assert record["archive_sha256"] == reporting.ge.file_digest(destination) != identity
    assert record["parsed_equal"] and record["whitespace_only"]
    assert (
        record["line_reduction"]
        == (len(source.read_text().splitlines()) - len(destination.read_text().splitlines()))
        > 0
    )


def test_gate_rmse_uses_effective_values_and_rejects_a_different_basis(
    reporting,
    tmp_path,
    monkeypatch,
):
    paths = ["model.layers.0.mlp.down_proj", "model.layers.1.mlp.up_proj"]
    monkeypatch.setattr(reporting, "PATHS", paths)
    monkeypatch.setattr(reporting, "HERE", tmp_path)
    targets = [
        qg.GateTarget(0, "down_proj", "independent", initial_gates=0.7),
        qg.GateTarget(1, "up_proj", "independent", initial_gates=0.7),
    ]
    handle = qg.apply_gates(TinyModel(), targets)
    model = handle.model
    artifacts = handle.factor_artifacts()
    joint = tmp_path / "joint"
    joint.mkdir()
    selected = joint / "best-fitting-gates.pt"
    handle.save(selected)
    handle.restore()
    sources = []
    for index, target in enumerate(targets):
        single = qg.apply_gates(
            model,
            [qg.GateTarget(target.layer, target.projection, "independent", initial_gates=0.9)],
            factor_artifacts={paths[index]: artifacts[paths[index]]},
        )
        filename = tmp_path / f"single-{index}.pt"
        single.save(filename)
        single.restore()
        sources.append({"path": str(filename), "sha256": reporting.ge.file_digest(filename)})
    (tmp_path / "composition").mkdir()
    index = tmp_path / "composition/artifacts.json"
    index.write_text(json.dumps({"formulations": {"independent": {"sources": sources}}}))
    runs = {
        "independent": {
            "artifact_directory": str(joint),
            "checkpoint_sha256": {"best-fitting-gates.pt": reporting.ge.file_digest(selected)},
        }
    }
    result = reporting.gate_rmse(runs)["comparisons"]["independent"]
    for values in result.values():
        assert values["gate_RMSE"] == pytest.approx(0.2, abs=1e-7)
        assert values["basis_and_order_exact"]
    # A different saved spectrum must not be treated as the same component basis.
    checkpoint = torch.load(sources[0]["path"], weights_only=True)
    checkpoint["targets"][paths[0]]["state_dict"]["s"].add_(0.1)
    torch.save(checkpoint, sources[0]["path"])
    sources[0]["sha256"] = reporting.ge.file_digest(sources[0]["path"])
    index.write_text(json.dumps({"formulations": {"independent": {"sources": sources}}}))
    with pytest.raises(ValueError, match="identical original factors"):
        reporting.gate_rmse(runs)


def test_tracking_curve_ignores_null_rows_but_requires_every_measurement(
    reporting,
    tmp_path,
    monkeypatch,
):
    gradient_keys = [f"{path}/gradient_norm" for path in reporting.PATHS]
    training = [{"train/step": step, **{key: 0.01 for key in gradient_keys}} for step in (1, 2)] + [
        {"train/step": 2, **{key: None for key in gradient_keys}}
    ]
    fitting = [
        {"validation/step": 0, "validation/fitting_cross_entropy": 6.0},
        {"validation/step": 0, "validation/fitting_cross_entropy": None},
        {"validation/step": 2, "validation/fitting_cross_entropy": 5.0},
        {"validation/step": 2, "validation/fitting_cross_entropy": None},
    ]

    def upload(path, root):
        content = Path(path).read_bytes()
        return SimpleNamespace(
            size=len(content), md5=hashlib.md5(content, usedforsecurity=False).hexdigest()
        )

    remote = SimpleNamespace(
        state="finished",
        summary={
            "selected_step": 2,
            "selected/validation/primary_accuracy": 0.5,
            **{f"profiles/{phase}": {"nrows": 2048} for phase in ("initial", "selected", "final")},
        },
        history=lambda keys, samples, pandas: training if keys[0] == "train/step" else fitting,
        upload_file=upload,
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "wandb",
        SimpleNamespace(Api=lambda timeout: SimpleNamespace(run=lambda path: remote)),
    )
    for name in (
        "learning.png",
        "gate-profiles.png",
        "comparison.png",
        "conditional.png",
        "comparison.json",
        "costs.json",
    ):
        (tmp_path / name).write_text("fixture")
    (tmp_path / "gate-rmse.json").write_text(
        json.dumps(
            {
                "comparisons": {
                    "independent": {path: {"gate_RMSE": 0.2} for path in reporting.PATHS}
                },
            }
        )
    )
    runs = {
        "independent": {
            "tracking": {"url": "https://example.com/team/project/runs/test"},
            "steps": 2,
            "evaluations": [{"step": 0, "fitting_CE": 6.0}, {"step": 2, "fitting_CE": 5.0}],
            "best_fitting": {"step": 2},
            "scores": {"validation": {"metrics": {"primary_accuracy": 0.5}}},
        }
    }
    assert reporting.publish_tracking(runs, tmp_path)
    fitting[2]["validation/fitting_cross_entropy"] = None
    assert not reporting.publish_tracking(runs, tmp_path)
    checks = json.loads((tmp_path / "tracking-verification.json").read_text())["independent"][
        "checks"
    ]
    assert not checks["fitting_curve_uploaded"]
