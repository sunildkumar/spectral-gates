"""Check native PEFT restoration, immutable proof gates, and finalization costs on CPU."""

import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_gate_training import make_handle

import diagnose_lora_saved_replay as diagnostic
import finalize_lora_first4b as finalizer


def fixture():
    from model_spec import discover_targets, model_identity

    model = make_handle().restore().eval().requires_grad_(False)
    spec = {"model": model_identity(model), "targets": discover_targets(model)}
    handle, codec = diagnostic.install_replay_adapter(model, spec)
    with torch.no_grad():
        for _, parameter in handle.adapter_parameters():
            parameter.add_(0.3)
    selected = codec.snapshot(handle)
    handle.restore()
    return model, spec, selected


def test_native_lora_proof_codec_and_finalizer_restore_without_forward_or_optimizer(
    monkeypatch,
):
    model, spec, selected = fixture()
    originals = {t["module_path"]: model.get_submodule(t["module_path"]) for t in spec["targets"]}
    before = finalizer.backbone_digest(model)
    adaptation = {
        "identity": selected["manifest"]["adaptation_identity"],
        "module_paths": list(originals),
        "trainable_parameters": sum(sum(t["shape"]) for t in spec["targets"]),
    }
    finalizer.validate_lora_snapshot(selected, spec, adaptation)

    def forbidden(*args, **kwargs):
        pytest.fail("Codec restoration must not forward or create an optimizer")

    monkeypatch.setattr(model, "forward", forbidden)
    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    monkeypatch.setattr(torch.optim, "SGD", forbidden)
    assert finalizer.restore_selected_graph(model, selected, spec) == before
    assert finalizer.backbone_digest(model) == before and not hasattr(model, "peft_config")
    assert all(model.get_submodule(path) is original for path, original in originals.items())
    assert not any(parameter.requires_grad for parameter in model.parameters())
    selected["manifest"]["adaptation_identity"]["base_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Dense backbone"):
        finalizer.restore_selected_graph(model, selected, spec)


def test_native_lora_snapshot_rejects_nonfinite_adapter():
    _, spec, selected = fixture()
    adaptation = {
        "identity": selected["manifest"]["adaptation_identity"],
        "module_paths": [t["module_path"] for t in spec["targets"]],
        "trainable_parameters": sum(sum(t["shape"]) for t in spec["targets"]),
    }
    next(iter(selected["adapters"].values())).flatten()[0] = float("nan")
    with pytest.raises(ValueError, match="binding changed"):
        finalizer.validate_lora_snapshot(selected, spec, adaptation)


def test_proof_budget_and_immutable_checkpoint_guards(tmp_path):
    checkpoint = tmp_path / "resume-input"
    checkpoint.mkdir()
    (checkpoint / "saved").write_text("original")
    plan = {
        "input_sha256": {},
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": diagnostic.tree_hashes(checkpoint),
        "optimizer_update_budget": 2,
    }
    diagnostic.verify_inputs(plan)
    plan["optimizer_update_budget"] = 3
    with pytest.raises(ValueError, match="exactly two"):
        diagnostic.verify_inputs(plan)
    plan["optimizer_update_budget"] = 2
    (checkpoint / "saved").write_text("changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        diagnostic.verify_inputs(plan)


def failure():
    return {
        "status": "incomplete",
        "steps": 198,
        "selection": {"step": 144},
        "patience": {"last_step": 198, "stop_reason": "validation_score_plateau"},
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
            "raw_rng_components": {
                "python": True,
                "numpy": True,
                "torch": True,
                "cuda": True,
            },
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
        "job": {"id": "fever-lora-fit-lr0.001"},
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


def test_own_lora_proof_binding_rejects_wrong_case_or_missing_rng(tmp_path):
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return {"path": str(path), "sha256": finalizer.file_digest(path)}

    original_path = tmp_path / "original.json"
    config = {"learning_rate": 0.001, "max_steps": 288}
    original_ref = write(
        original_path,
        {"jobs": [{"output": str(tmp_path / "original"), "run_config": config}]},
    )
    controlled = {
        "original_plan": str(original_path),
        "job_id": "fever-lora-fit-lr0.001",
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
        "formulation": "lora",
        "checkpoint_codec": "LoRACheckpoints",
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
    comparison_path, verdict_path = (
        tmp_path / "proof/comparison.json",
        tmp_path / "verdict.json",
    )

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

    finalizer.validate_lora_proof(bind())
    controlled["job_id"] = "fever-independent-fit-lr0.3"
    with pytest.raises(ValueError, match="not bound"):
        finalizer.validate_lora_proof(bind())
    controlled["job_id"] = "fever-lora-fit-lr0.001"
    comparison["branch_rng_components"].pop("python")
    with pytest.raises(ValueError, match="every raw RNG"):
        finalizer.validate_lora_proof(bind())
