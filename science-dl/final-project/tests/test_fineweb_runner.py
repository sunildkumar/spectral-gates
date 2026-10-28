"""Check that the generic-text runner rejects changes to frozen input bindings."""

import json
from pathlib import Path

import pytest

from gate_training import file_digest
from train_fineweb_gates import (
    MatchedFirstPassMonitor,
    MemoryMonitor,
    validate_training_binding,
)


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


def test_fresh_first_pass_ignores_plateau_and_resumes_exactly(tmp_path):
    """A five-chunk fit ends at two updates under its ten-update cosine horizon."""
    from test_fineweb_continuation import make_trainer
    from test_gate_training import Capture, gate_vector

    class NoEvaluation(MatchedFirstPassMonitor):
        def measure(self, **kwargs):
            # Simulate plateau evidence without making it a stopping signal.
            self.trainer.control_state["lm_selection"] = {"stopped": True}
            return {}

    def attach(trainer):
        monitor = object.__new__(NoEvaluation)
        monitor.channels = ("lm", "downstream")
        monitor.intervals = {"lm": 100, "downstream": 250}
        monitor.bind(trainer)
        trainer.add_callback(monitor)
        return trainer

    whole = attach(make_trainer(tmp_path / "whole"))
    whole.train()
    assert whole.state.global_step == 2
    assert whole.committed_examples == 5
    assert whole.answer_tokens == 15
    assert whole.run_config.max_steps == 10
    assert whole.control_state["lm_selection"]["stopped"]
    first = attach(make_trainer(tmp_path / "parent", capture=Capture(stop=1)))
    first.train()
    resumed = attach(make_trainer(tmp_path / "resumed"))
    resumed.train(resume_from_checkpoint=str(tmp_path / "parent/checkpoint-1"))
    assert resumed.data_trace == whole.data_trace[3:]
    assert resumed.prior_answer_tokens + resumed.answer_tokens == 15
    assert resumed.last_record["train/window_valid_targets"] == 9
    import torch

    torch.testing.assert_close(
        gate_vector(resumed.handle), gate_vector(whole.handle), rtol=0, atol=0
    )
    assert resumed.lr_scheduler.state_dict() == whole.lr_scheduler.state_dict()
