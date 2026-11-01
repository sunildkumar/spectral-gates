"""Check actual dense-graph restoration and immutable finalization evidence on CPU."""

import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_gate_training import make_handle

import finalize_cutoff_first4b as finalizer
import qwen_gates as qg
from model_spec import discover_targets, near_open_settings
from qwen_recovery import frozen_digest
from referenced_factors import ReferencedFactors


def test_selected_codec_restores_real_dense_graph_without_forward_or_optimizer(
    tmp_path, monkeypatch
):
    model = make_handle().restore().eval().requires_grad_(False)
    targets = [
        qg.GateTarget(layer, projection, "cutoff", **near_open_settings(8, "cutoff"))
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
        "job": {"id": "fever-cutoff-fit-lr1"},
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
            "proof_comparison",
            "controlled_proof_plan",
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


def test_own_cutoff_proof_binding_rejects_wrong_case_or_missing_rng(tmp_path):
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return {"path": str(path), "sha256": finalizer.file_digest(path)}

    original_path = tmp_path / "original.json"
    config = {"learning_rate": 1.0, "max_steps": 288}
    original_ref = write(
        original_path, {"jobs": [{"output": str(tmp_path / "original"), "run_config": config}]}
    )
    controlled = {
        "original_plan": str(original_path),
        "job_id": "fever-cutoff-fit-lr1",
        "checkpoint": str(tmp_path / "original/resume-input"),
        "original_next": str(tmp_path / "original/next.pt"),
        "original_run_config": config,
        "output": str(tmp_path / "proof"),
        "optimizer_update_budget": 2,
    }
    control_path = tmp_path / "controlled.json"
    payload = dict.fromkeys(
        (
            "gates",
            "optimizer",
            "position",
            "scheduler",
            "exposure",
            "selection",
            "patience",
            "selected_snapshot_sha256",
            "tokenization",
            "rng_sha256",
        ),
        True,
    )
    comparison = {
        "controlled_comparison_passed": True,
        "branch_selected_snapshot_exact": True,
        "checkpoint_unchanged": True,
        "immutable_inputs_unchanged": True,
        "branch_payload_checks": payload,
        "branch_rng_components": dict.fromkeys(("torch", "cuda", "python", "numpy"), True),
        "branch_runner_scientific_fields": {"selection": True},
        "tracking_sdk_started": False,
        "original_rng_failure_reclassified": False,
        "finalization_performed": False,
        "scheduler_max_steps": 288,
        "branches": [{"optimizer_updates": 1, "frozen_unchanged": True}] * 2,
        "original_next_checks": [payload | {"rng_sha256": False}] * 2,
    }
    comparison_path, verdict_path = tmp_path / "proof/comparison.json", tmp_path / "verdict.json"

    def bind():
        comparison_ref = write(comparison_path, comparison)
        verdict_ref = write(
            verdict_path,
            {
                "actual_proof_passed": True,
                "comparison_sha256": comparison_ref["sha256"],
            },
        )
        return {
            "inputs": {
                "original_plan": original_ref,
                "controlled_proof_plan": write(control_path, controlled),
                "proof_comparison": comparison_ref,
                "proof_verdict": verdict_ref,
            }
        }

    finalizer.validate_cutoff_proof(bind())
    controlled["job_id"] = "fever-independent-fit-lr0.3"
    with pytest.raises(ValueError, match="not bound"):
        finalizer.validate_cutoff_proof(bind())
    controlled["job_id"] = "fever-cutoff-fit-lr1"
    comparison["branch_rng_components"].pop("python")
    with pytest.raises(ValueError, match="every raw RNG"):
        finalizer.validate_cutoff_proof(bind())
