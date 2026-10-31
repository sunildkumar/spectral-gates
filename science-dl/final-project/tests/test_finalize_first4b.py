"""Check actual dense-graph restoration and immutable finalization evidence on CPU."""

import copy

import pytest
import torch
from test_gate_training import make_handle

import finalize_first4b as finalizer
import qwen_gates as qg
from model_spec import discover_targets
from qwen_recovery import frozen_digest
from referenced_factors import ReferencedFactors


def test_selected_codec_restores_real_dense_graph_without_forward_or_optimizer(
    tmp_path, monkeypatch
):
    model = make_handle().restore().eval().requires_grad_(False)
    targets = [
        qg.GateTarget(layer, projection, "independent", initial_gates=0.99)
        for layer in range(2)
        for projection in qg.PROJECTIONS
    ]
    originals = {
        item["module_path"]: model.get_submodule(item["module_path"])
        for item in discover_targets(model)
    }
    before = frozen_digest(model)
    sources, artifacts = [], {}
    for index, target in enumerate(targets):
        handle = qg.apply_gates(model, [target])
        path = tmp_path / f"factor-{index}.pt"
        handle.save(path)
        sources.append((handle.module_paths[0], path))
        artifacts.update(handle.factor_artifacts())
        handle.restore()
    handle = qg.apply_gates(model, targets, factor_artifacts=artifacts)
    with torch.no_grad():
        for _, parameter in handle.gate_parameters():
            parameter.add_(0.7)
    codec = ReferencedFactors(sources)
    selected = codec.snapshot(handle)
    handle.restore()
    spec = {"targets": discover_targets(model), "factors": codec.references}

    def forbidden(*args, **kwargs):
        pytest.fail("Finalization restoration must not forward or create an optimizer")

    monkeypatch.setattr(model, "forward", forbidden)
    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    monkeypatch.setattr(torch.optim, "SGD", forbidden)
    assert finalizer.restore_selected_graph(model, selected, spec) == before
    assert frozen_digest(model) == before
    assert all(model.get_submodule(path) is module for path, module in originals.items())
    assert not any(parameter.requires_grad for parameter in model.parameters())


def failure():
    return {
        "status": "incomplete",
        "steps": 126,
        "selection": {"step": 54},
        "patience": {"last_step": 126, "stop_reason": "validation_score_plateau"},
        "checks": {"frozen_training": True, "resume_extended_state": False},
        "recovery": {
            "passed": True,
            "extended_state_passed": False,
            "state_checks": {"exposure": True, "rng_sha256": False},
        },
    }


def test_only_approved_rng_failure_can_be_linked_without_reclassifying_it():
    report = failure()
    before = copy.deepcopy(report)
    proof = {
        "actual_proof_passed": True,
        "checks": {
            "no_reclassification_or_finalization": True,
            "raw_rng_components": {"python": True, "numpy": True, "torch": True, "cuda": True},
        },
    }
    finalizer.validate_failure(report, proof)
    assert report == before and report["checks"]["resume_extended_state"] is False
    report["checks"]["frozen_training"] = False
    with pytest.raises(ValueError, match="outside"):
        finalizer.validate_failure(report, proof)
    proof["actual_proof_passed"] = False
    with pytest.raises(ValueError, match="acceptance"):
        finalizer.validate_failure(failure(), proof)


def test_reuse_rejects_changed_original_scorer_profile():
    selected = {
        "identity": {},
        "tokenization": {},
        "measurement_configuration": {"scorer": "original"},
    }
    initial = copy.deepcopy(selected)
    initial["measurement_configuration"]["scorer"] = "changed"
    with pytest.raises(ValueError, match="profile mismatch"):
        finalizer.check_saved_assessments(selected, initial, {})
