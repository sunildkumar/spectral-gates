"""Check bounded continuation without changing the shared trainer's stop policy.

A tiny interrupted Adam/cosine fit must resume exactly, consume only the unseen
suffix, and normalize its partial final window like an uninterrupted reference.
Identity tampering must still fail; plateau evidence remains in the checkpoint.
"""

import json
from pathlib import Path

import pytest
import torch
from test_gate_training import Capture, config, gate_vector, make_handle
from test_next_token_training import rows

from complete_fineweb_first_pass import ContinuationTrainer, FirstPassMonitor
from gate_training import GateTrainer, NextTokenCrossEntropy
from next_token_training import TrainingNextTokenCollator


def make_trainer(path, *, capture=None, parent_identity=None, continuation=None, **overrides):
    cls = ContinuationTrainer if parent_identity else GateTrainer
    return cls(
        handle=make_handle(joint=True),
        run_config=config(
            optimizer="adam",
            scheduler="cosine",
            max_steps=10,
            validation_steps=0,
            save_steps=1,
            **overrides,
        ),
        train_dataset=rows(5),
        data_collator=TrainingNextTokenCollator(0),
        objective=NextTokenCrossEntropy(),
        output_dir=path,
        callbacks=[capture] if capture else [],
        cpu=True,
        **(
            {"parent_identity": parent_identity, "continuation": continuation}
            if parent_identity
            else {}
        ),
    )


class NoEvaluationMonitor(FirstPassMonitor):
    """Use actual Trainer stop dispatch without expensive fixture evaluation."""

    def on_train_begin(self, args, state, control, **kwargs):
        assert self.trainer.control_state["lm_selection"]["stopped"]

    def measure(self, **kwargs):
        return {}


def test_resume_suffix_partial_window_matches_uninterrupted_adam(tmp_path):
    reference_capture = Capture(stop=2)
    uninterrupted = make_trainer(tmp_path / "whole", capture=reference_capture)
    uninterrupted.train()
    first = make_trainer(tmp_path / "parent", capture=Capture(stop=1))
    first.control_state = {"lm_selection": {"stopped": True, "last_step": 1}}
    first.train()
    checkpoint = tmp_path / "parent/checkpoint-1"
    parent_identity = json.loads((checkpoint / "run.json").read_text())
    original_runner = (checkpoint / "runner.json").read_bytes()
    continuation = {"kind": "bounded first pass", "endpoint": 2}
    resumed = make_trainer(
        tmp_path / "continued",
        parent_identity=parent_identity,
        continuation=continuation,
    )
    monitor = object.__new__(NoEvaluationMonitor)
    monitor.trainer = resumed
    monitor.channels = ("lm", "downstream")
    monitor.intervals = {"lm": 100, "downstream": 250}
    monitor.plan = {
        "endpoint_step": 2,
        "total_chunks": 5,
        "consumed_chunks": 3,
        "final_window_targets": uninterrupted.last_record["train/window_valid_targets"],
    }
    # The production monitor's ID check assumes the fixed effective batch of 64.
    # Here the last window has only two chunks, so its slice is identical.
    resumed.add_callback(monitor)
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.state.global_step == 2
    assert resumed.data_trace == uninterrupted.data_trace[3:]
    assert not set(resumed.data_trace) & resumed.prior_seen_ids
    assert resumed.committed_examples == 5
    assert resumed.prior_answer_tokens + resumed.answer_tokens == 15
    assert (
        resumed.last_record["train/window_valid_targets"]
        == uninterrupted.last_record["train/window_valid_targets"]
    )
    torch.testing.assert_close(
        gate_vector(resumed.handle), gate_vector(uninterrupted.handle), rtol=0, atol=0
    )
    assert (
        resumed.optimizer.state_dict()["param_groups"]
        == uninterrupted.optimizer.state_dict()["param_groups"]
    )
    assert resumed.lr_scheduler.state_dict() == uninterrupted.lr_scheduler.state_dict()
    assert resumed.control_state["lm_selection"]["stopped"]
    assert resumed.resume_verification["rng_restoration"] == {
        "python": True,
        "numpy": True,
        "cpu": True,
    }
    assert (checkpoint / "runner.json").read_bytes() == original_runner
    assert (Path(resumed.args.output_dir) / "checkpoint-2/optimizer.pt").is_file()


def test_exact_identity_guard_rejects_config_and_source_changes(tmp_path):
    parent = make_trainer(tmp_path / "parent")
    identity = parent.identity()
    with pytest.raises(ValueError, match="training identity"):
        make_trainer(
            tmp_path / "bad",
            parent_identity=identity,
            continuation={"endpoint": 2},
            learning_rate=0.012,
        )
    current = make_trainer(
        tmp_path / "valid", parent_identity=identity, continuation={"endpoint": 2}
    )
    assert current._compatible_identity(identity)
    assert current._compatible_identity(current.identity())
    changed = json.loads(json.dumps(identity))
    changed["metadata"]["sources"] = {"gate_training.py": "changed"}
    assert not current._compatible_identity(changed)
