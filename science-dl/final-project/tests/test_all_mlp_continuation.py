"""Check deliberate horizon changes preserve optimizer/data state and reject other changes."""

import copy
import importlib
import json
import math
import os
import sys
from pathlib import Path

import pytest
import torch
from test_gate_training import Capture, config, gate_vector, make_handle, trainer


def continuation(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/gates/task-learning")
    )
    return importlib.import_module("continue_all_mlp")


def test_continuation_decision_uses_only_fitting(monkeypatch):
    module = continuation(monkeypatch)
    report = {
        "status": "completed",
        "stop_reason": "update_budget",
        "steps": 1000,
        "config": {"max_steps": 1000},
        "evaluations": [{"step": 800, "fitting_CE": 0.3}, {"step": 1000, "fitting_CE": 0.25}],
    }
    chosen = module.decision(report)
    assert chosen["extend"] and chosen["new_horizon"] == 1500
    assert not chosen["validation_used"]
    changed = copy.deepcopy(report)
    changed["scores"] = {"validation": {"primary_accuracy": 0}}
    assert module.decision(changed) == chosen
    changed["evaluations"][-1]["fitting_CE"] = 0.2999
    assert not module.decision(changed)["extend"]
    report["stop_reason"] = "fitting_loss_plateau"
    assert not module.decision(report)["extend"]


def test_extended_cosine_restores_adam_and_data_exactly(tmp_path, monkeypatch):
    module = continuation(monkeypatch)
    cfg = config(optimizer="adam", scheduler="cosine", validation_steps=0)
    initial = trainer(tmp_path / "initial", make_handle(dropout=0.2), cfg, hook=None)
    initial.train()
    checkpoint = tmp_path / "initial/checkpoint-4"
    optimizer = torch.load(checkpoint / "optimizer.pt", weights_only=True)
    extended_cfg = config(optimizer="adam", scheduler="cosine", validation_steps=0, max_steps=8)
    extended_class = module.continuation_trainer({4, 8})

    class CheckState(Capture):
        def on_train_begin(self, args, state, control, optimizer=None, **kw):
            torch.testing.assert_close(
                optimizer.state_dict()["state"],
                saved_optimizer["state"],
                rtol=0,
                atol=0,
            )

    saved_optimizer = optimizer
    captures, resumed = [], []
    for attempt in range(2):
        capture = CheckState()
        run = trainer(
            tmp_path / f"resume-{attempt}",
            make_handle(dropout=0.2),
            extended_cfg,
            capture,
            hook=None,
        )
        run.__class__ = extended_class
        run.train(resume_from_checkpoint=str(checkpoint))
        captures.append(capture)
        resumed.append(run)
    assert torch.equal(gate_vector(resumed[0].handle), gate_vector(resumed[1].handle))
    assert resumed[0].data_trace == resumed[1].data_trace
    assert resumed[0].committed_examples == 20
    assert captures[0].steps == [5, 6, 7, 8]
    assert captures[0].lrs[0] == 0  # Preserve the saved rate for the first resumed update.
    assert captures[0].lrs[1] == pytest.approx(0.1 * (1 + math.cos(5 * math.pi / 8)) / 2)
    saved = initial.identity()
    assert resumed[0]._compatible_identity(saved)
    saved["config"]["learning_rate"] = 0.2
    assert not resumed[0]._compatible_identity(saved)
    saved["config"]["learning_rate"] = 0.1
    saved["config"]["max_steps"] = 7
    assert not resumed[0]._compatible_identity(saved)


def test_next_horizon_restarts_with_original_environment(tmp_path, monkeypatch):
    module = continuation(monkeypatch)
    directory = tmp_path / "independent-v1"
    directory.mkdir()
    (directory / "checkpoint-1000").mkdir()
    report = {
        "status": "completed",
        "stop_reason": "update_budget",
        "steps": 1000,
        "config": {
            "max_steps": 1000,
            "scheduler": "cosine",
            "microbatch_size": 8,
            "save_total_limit": 2,
        },
        "plateau_mode": "relative_best_fitting_CE",
        "checkpoint_selection_partition": "fitting",
        "evaluations": [{"step": 800, "fitting_CE": 0.3}, {"step": 1000, "fitting_CE": 0.25}],
    }
    (directory / "report.json").write_text(json.dumps(report))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(module, "require_disk", lambda _: {"free_bytes": 30 * 2**30})
    monkeypatch.setattr(
        module,
        "snapshot",
        lambda *args: {"experiments/gates/task-learning/continue_all_mlp.py": "test-source"},
    )
    seen = []

    def run_segment():
        # This is the environment mutation in Transformers enable_full_determinism.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        seen.append(list(sys.argv))

    class Restarted(Exception):
        pass

    def restart(executable, argv, environment):
        assert executable == sys.executable
        assert argv == [sys.executable, *original_argv]
        assert environment["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
        assert json.loads((directory / "report.json").read_text())["config"]["max_steps"] == 1500
        raise Restarted

    original_argv = [
        str(Path(module.__file__)),
        "--root",
        str(tmp_path),
        "--dataset",
        str(tmp_path / "data.json"),
        "--formulation",
        "independent",
        "--physical-gpu",
        "0",
    ]
    monkeypatch.setattr(sys, "argv", original_argv)
    monkeypatch.setattr(module.fitting, "main", run_segment)
    monkeypatch.setattr(module.os, "execve", restart)
    with pytest.raises(Restarted):
        module.main()
    assert len(seen) == 1
    assert seen[0][seen[0].index("--max-steps") + 1] == "1500"
