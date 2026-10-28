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
