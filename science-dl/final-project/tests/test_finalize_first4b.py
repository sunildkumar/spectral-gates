"""Check actual dense-graph restoration and immutable finalization evidence on CPU."""

import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace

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


def test_failed_admission_keeps_elapsed_cost_zero_updates_and_completed_rows(tmp_path, monkeypatch):
    original = failure() | {
        "job": {"id": "fever-independent-fit-lr0.3"},
        "initial_fitting": {},
        "selected_fitting": {},
        "final_fitting": {},
        "selected_assessment": {},
        "initial_assessment": {},
    }
    metadata = tmp_path / "original-plan.json"
    metadata.write_text(
        json.dumps(
            {
                "source_head": "base",
                "model_spec": {},
                "model": {"name": "Qwen/Qwen3-4B-Base"},
            }
        )
    )
    inputs = {
        name: {}
        for name in (
            "original_report",
            "proof_verdict",
            "model_spec",
            "selected_checkpoint",
            "final_checkpoint",
            "initial_checkpoint",
        )
    }
    inputs["original_plan"] = {"path": str(metadata)}
    plan = {
        "inputs": inputs,
        "base_source_head": "base",
        "optimizer_updates": 0,
        "output": str(tmp_path / "failure"),
        "lease_root": "unused",
        "device": {},
    }
    plan["identity_sha256"] = finalizer.content_digest(plan)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(finalizer.campaign, "verify_snapshot", lambda _: None)
    monkeypatch.setattr(finalizer, "validate_evidence", lambda _: (original, {}, {}, None, {}))
    monkeypatch.setattr(finalizer.campaign, "lease", lambda *args: nullcontext())
    wall, elapsed = iter((100.0, 110.25)), iter((10.0, 20.25))
    monkeypatch.setattr(
        finalizer,
        "time",
        SimpleNamespace(time=lambda: next(wall), perf_counter=lambda: next(elapsed)),
    )

    def reject(_):
        raise RuntimeError("admission rejected")

    monkeypatch.setattr(finalizer.campaign, "hardware", reject)
    with pytest.raises(RuntimeError, match="admission rejected"):
        finalizer.execute(plan, plan["identity_sha256"])
    result = json.loads((tmp_path / "failure/finalization.json").read_text())
    assert result["status"] == "incomplete"
    assert result["started_unix"] == 100.0 and result["finished_unix"] == 110.25
    assert result["elapsed_seconds"] == 10.25
    assert result["optimizer_updates"] == result["dense_assessment_row_count"] == 0
    assert result["original_historical_resume_extended_state"] is False
