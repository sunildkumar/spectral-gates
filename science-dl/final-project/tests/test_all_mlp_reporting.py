"""Keep source provenance strict while permitting separately identified documentation."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import gate_evaluation as ge


def test_executed_bytes_and_program_are_verified_separately(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/gates/task-learning")
    )
    report = importlib.import_module("report_all_mlp")
    project = tmp_path / "current"
    executed = tmp_path / "fitting-executed-source"
    project.mkdir()
    executed.mkdir()
    before = '"""Original documentation."""\ndef f(x):\n    return x * 2\n'
    after = '"""Updated documentation."""\ndef f(x):\n    return x * 2\n'
    (executed / "core.py").write_text(before)
    (project / "core.py").write_text(after)
    expected = {"core.py": ge.file_digest(executed / "core.py")}
    monkeypatch.setattr(report, "qg", SimpleNamespace(__file__=str(project / "qwen_gates.py")))
    monkeypatch.setattr(
        report, "source_hashes", lambda: {"core.py": ge.file_digest(project / "core.py")}
    )
    result = report.execution_sources(tmp_path, expected)
    assert result["passed"]
    assert (
        result["files"]["core.py"]["executed_sha256"]
        != result["files"]["core.py"]["current_sha256"]
    )
    (project / "core.py").write_text(after.replace("* 2", "* 3"))
    assert not report.execution_sources(tmp_path, expected)["passed"]
    (project / "core.py").write_text(after)
    (executed / "core.py").write_text(before.replace("Original", "Tampered"))
    assert not report.execution_sources(tmp_path, expected)["passed"]


def test_trajectory_chunks_preserve_values_order_and_source_identities(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/gates/task-learning")
    )
    report = importlib.import_module("report_all_mlp")
    rows = [
        {"step": step, "module_path": path, "gates": [0.9900000095367432, 1.1754943508222875e-38]}
        for step in (0, 100)
        for path in ("model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj")
    ]
    metadata = report.archive_trajectories(tmp_path, "independent", rows, chunk_records=3)
    restored = [
        row for shard in metadata["shards"] for row in report.records(tmp_path / shard["path"])
    ]
    assert restored == rows
    assert [shard["records"] for shard in metadata["shards"]] == [3, 1]
    assert metadata["parsed_sha256"] == report.canonical_digest(rows)
    assert metadata["manifest_sha256"] == ge.file_digest(tmp_path / metadata["path"])
    assert all(
        shard["sha256"] == ge.file_digest(tmp_path / shard["path"]) for shard in metadata["shards"]
    )
