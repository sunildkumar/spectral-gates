"""Check that the generic-text runner rejects changes to frozen input bindings."""

import json
from pathlib import Path

import pytest

from gate_training import file_digest
from train_fineweb_gates import MemoryMonitor, validate_training_binding


def bindings(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    manifest = prepared / "manifest.json"
    manifest.write_text('{"fixture": true}\n')
    suite = tmp_path / "suite.json"
    suite.write_text('{"fixture": "suite"}\n')
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "lm": {"metadata": {"prepared_manifest_sha256": file_digest(manifest)}},
            }
        )
    )
    return prepared, {
        "suite": {"path": str(suite), "sha256": file_digest(suite)},
        "baseline_index": {"path": str(baseline), "sha256": file_digest(baseline)},
    }


def test_matching_frozen_data_binding(tmp_path):
    prepared, artifacts = bindings(tmp_path)
    baseline = validate_training_binding(prepared, artifacts)
    assert baseline["lm"]["metadata"]["prepared_manifest_sha256"] == file_digest(
        prepared / "manifest.json"
    )


@pytest.mark.parametrize("changed", ["suite", "baseline_index", "prepared"])
def test_changed_frozen_inputs_fail_closed(tmp_path, changed):
    prepared, artifacts = bindings(tmp_path)
    path = prepared / "manifest.json" if changed == "prepared" else artifacts[changed]["path"]
    Path(path).write_text("{}\n")
    with pytest.raises(ValueError):
        validate_training_binding(prepared, artifacts)


def test_memory_peak_survives_evaluator_counter_reset(monkeypatch):
    import torch

    from next_token_training import LMSelectionMonitor

    counters = {"allocated": 100, "reserved": 200}
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: counters["allocated"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: counters["reserved"])

    def reset_during_measure(self, **kwargs):
        counters.update(allocated=30, reserved=40)
        return {"lm": "retained event"}

    monkeypatch.setattr(LMSelectionMonitor, "measure", reset_during_measure)
    monitor = object.__new__(MemoryMonitor)
    monitor.peak_allocated = monitor.peak_reserved = 0
    assert monitor.measure(channels=("lm",)) == {"lm": "retained event"}
    assert monitor.peak_allocated == 100
    assert monitor.peak_reserved == 200
