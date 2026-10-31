"""Reject stale diagnostic inputs and expanded update budgets before execution."""

import pytest

from diagnose_saved_replay import sha, tree_hashes, verify_inputs


@pytest.fixture
def plan(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "rng.pt").write_bytes(b"immutable saved state")
    original = tmp_path / "original-next.pt"
    original.write_bytes(b"immutable next tensors")
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": tree_hashes(checkpoint),
        "input_sha256": {str(original): sha(original)},
        "optimizer_update_budget": 2,
    }


def test_valid_inputs_are_not_modified(plan):
    verify_inputs(plan)
    assert tree_hashes(plan["checkpoint"]) == plan["checkpoint_sha256"]


def test_rejects_changed_original_next(plan):
    path = next(iter(plan["input_sha256"]))
    with open(path, "wb") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Input changed"):
        verify_inputs(plan)


def test_rejects_added_checkpoint_file(plan):
    from pathlib import Path

    (Path(plan["checkpoint"]) / "unexpected.pt").write_bytes(b"extra")
    with pytest.raises(ValueError, match="Saved checkpoint changed"):
        verify_inputs(plan)


def test_rejects_expanded_update_budget(plan):
    plan["optimizer_update_budget"] = 3
    with pytest.raises(ValueError, match="exactly two"):
        verify_inputs(plan)
