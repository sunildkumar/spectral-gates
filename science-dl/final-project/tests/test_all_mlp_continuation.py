"""Check deliberate horizon changes preserve optimizer/data state and reject other changes."""

import copy
import importlib
import math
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
