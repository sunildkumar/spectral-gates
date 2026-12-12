"""Finish the LoRA fit's missing dense FEVER control without updating adapters.

This bounded finalizer links an unchanged failed first-fit report to its accepted
controlled replay proof. It validates the original step-144 selection, step-198
final checkpoint and saved assessments, restores the selected adapter through
the maintained codec, and measures only the missing dense-base assessment.
Scientific acceptance remains a separate auditor decision.

Run from the prepared immutable source composition: the original executed c5
snapshot (including its checkpointing overlays) plus this finalizer. The source
manifest records both origins; a plain c5 Git checkout is not that execution
environment.
"""

import argparse
import json
import os
import time
from pathlib import Path

import supervised_campaign as campaign
import torch
from gate_evaluation import content_digest, file_digest
from lora_adapters import LoRACheckpoints, backbone_digest
from model_spec import discover_targets
from qwen_recovery import frozen_digest
from supervised_tasks import checked, load_contract, task_data
from transformers import set_seed

import qwen_gates as qg


def read(path):
    return json.loads(Path(path).read_text())


def check_inputs(plan):
    for reference in plan["inputs"].values():
        checked(reference)
    for path, expected in plan["original_artifacts"].items():
        if file_digest(path) != expected:
            raise ValueError(f"Original artifact changed: {path}")


def validate_failure(report, proof):
    if (
        report["status"] != "incomplete"
        or report["steps"] != 198
        or report["selection"]["step"] != 144
        or report["patience"]["last_step"] != 198
        or report["patience"]["stop_reason"] != "validation_score_plateau"
        or [key for key, value in report["checks"].items() if not value]
        != ["resume_extended_state"]
        or [key for key, value in report["recovery"]["state_checks"].items() if not value]
        != ["rng_sha256"]
        or not report["recovery"]["passed"]
        or report["recovery"]["extended_state_passed"]
    ):
        raise ValueError("Original failure is outside the approved lora RNG finalization")
    if (
        not proof["actual_proof_passed"]
        or not proof["checks"]["no_reclassification_or_finalization"]
    ):
        raise ValueError("Independent actual controlled-proof acceptance is required")
    if not all(proof["checks"]["raw_rng_components"].values()):
        raise ValueError("Controlled proof did not match all RNG streams")


def validate_lora_proof(plan):
    """Require a positive own-lora verdict bound to the exact two-branch result."""
    inputs = plan["inputs"]
    original = read(checked(inputs["original_plan"]))
    controlled = read(checked(inputs["controlled_proof_plan"]))
    comparison_ref = inputs["proof_comparison"]
    comparison = read(checked(comparison_ref))
    verdict = read(checked(inputs["proof_verdict"]))
    output = Path(original["jobs"][0]["output"])
    if (
        controlled["original_plan"] != inputs["original_plan"]["path"]
        or controlled["job_id"] != "fever-lora-fit-lr0.001"
        or controlled["checkpoint"] != str(output / "resume-input")
        or controlled["original_next"] != str(output / "next.pt")
        or controlled["original_run_config"] != original["jobs"][0]["run_config"]
        or Path(comparison_ref["path"]) != Path(controlled["output"]) / "comparison.json"
        or controlled["optimizer_update_budget"] != 2
        or verdict.get("comparison_sha256") != comparison_ref["sha256"]
        or verdict.get("actual_proof_passed") is not True
    ):
        raise ValueError("Proof verdict/comparison is not bound to this lora run")
    for name in (
        "controlled_comparison_passed",
        "branch_selected_snapshot_exact",
        "checkpoint_unchanged",
        "immutable_inputs_unchanged",
    ):
        if comparison.get(name) is not True:
            raise ValueError(f"LoRA controlled proof failed: {name}")
    for name in (
        "branch_payload_checks",
        "branch_rng_components",
        "branch_runner_scientific_fields",
    ):
        if not comparison.get(name) or not all(comparison[name].values()):
            raise ValueError(f"LoRA controlled proof failed: {name}")
    if set(comparison["branch_rng_components"]) != {"torch", "cuda", "python", "numpy"}:
        raise ValueError("Controlled proof must retain every raw RNG stream")
    payload_keys = {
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
    }
    if set(comparison["branch_payload_checks"]) != payload_keys:
        raise ValueError("Controlled proof omitted a required payload field")
    if (
        comparison.get("formulation") != "lora"
        or comparison.get("checkpoint_codec") != "LoRACheckpoints"
        or comparison.get("tracking_sdk_started") is not False
        or comparison.get("original_rng_failure_reclassified") is not False
        or comparison.get("finalization_performed") is not False
        or comparison.get("scheduler_max_steps") != 288
        or len(comparison["branches"]) != 2
        or any(branch["optimizer_updates"] != 1 for branch in comparison["branches"])
        or any(branch.get("frozen_unchanged") is not True for branch in comparison["branches"])
        or len(comparison["original_next_checks"]) != 2
        or any(set(checks) != payload_keys for checks in comparison["original_next_checks"])
        or any(
            not value
            for checks in comparison["original_next_checks"]
            for key, value in checks.items()
            if key != "rng_sha256"
        )
    ):
        raise ValueError("Controlled proof scope or historical non-RNG agreement changed")


def check_saved_assessments(selected, initial, report):
    for field in ("identity", "tokenization", "measurement_configuration"):
        if selected[field] != initial[field]:
            raise ValueError(f"Saved assessment profile mismatch: {field}")
    if (
        selected["identity"]["task"] != "fever"
        or selected["identity"]["role"] != "assessment"
        or selected["measurement_configuration"]["model"]["name"] != "Qwen/Qwen3-4B-Base"
        or len(selected["rows"]) != 1964
        or [row["example_id"] for row in selected["rows"]]
        != [row["example_id"] for row in initial["rows"]]
        or selected["metrics"] != report["selected_assessment"]["fever"]["metrics"]
        or initial["metrics"] != report["initial_assessment"]["fever"]["metrics"]
    ):
        raise ValueError("Saved original FEVER assessment binding changed")


def same_snapshot(a, b):
    return (
        a["manifest"] == b["manifest"]
        and a["adapters"].keys() == b["adapters"].keys()
        and all(torch.equal(value, b["adapters"][name]) for name, value in a["adapters"].items())
    )


def validate_lora_snapshot(snapshot, spec, adaptation):
    """Bind every finite rank-one A/B tensor to the original PEFT model identity."""
    manifest = snapshot["manifest"]
    identity = manifest["adaptation_identity"]
    expected_targets = [
        {
            "module_path": target["module_path"],
            "shape": target["shape"],
            "target": {"family": "lora", "rank": 1, "alpha": 1, "dropout": 0},
        }
        for target in spec["targets"]
    ]
    expected = {}
    for target in spec["targets"]:
        path, (rows, columns) = target["module_path"], target["shape"]
        expected[f"{path}.lora_A.weight"] = (1, columns)
        expected[f"{path}.lora_B.weight"] = (rows, 1)
    if (
        snapshot.get("version") != 2
        or snapshot.get("format") != "qwen-mlp-peft-lora"
        or manifest["targets"] != expected_targets
        or identity != adaptation["identity"]
        or identity["model"] != spec["model"]["name"]
        or identity["revision"] != spec["model"]["revision"]
        or any(
            identity[key] != value
            for key, value in {
                "family": "lora",
                "implementation": "huggingface-peft",
                "peft_version": "0.21.0",
                "rank": 1,
                "alpha": 1,
                "scaling": 1,
                "dropout": 0,
                "initialization": "kaiming-uniform-A-zero-B",
            }.items()
        )
        or identity["trainable_parameters"] != sum(sum(t["shape"]) for t in spec["targets"])
        or list(snapshot["adapters"]) != list(expected)
        or adaptation["module_paths"] != [t["module_path"] for t in spec["targets"]]
        or adaptation["trainable_parameters"] != identity["trainable_parameters"]
        or any(
            value.dtype != torch.float32
            or tuple(value.shape) != expected[name]
            or not bool(value.isfinite().all())
            for name, value in snapshot["adapters"].items()
        )
    ):
        raise ValueError("Original PEFT LoRA adapter/model binding changed")


def validate_evidence(plan):
    check_inputs(plan)
    validate_lora_proof(plan)
    inputs = plan["inputs"]
    report = read(inputs["original_report"]["path"])
    proof = read(inputs["proof_verdict"]["path"])
    validate_failure(report, proof)
    selected_result = read(inputs["selected_assessment"]["path"])
    initial_result = read(inputs["initial_assessment"]["path"])
    check_saved_assessments(selected_result, initial_result, report)
    if (
        read(inputs["selected_metadata"]["path"]) != report["selection"]
        or read(inputs["final_runner"]["path"])["global_step"] != 198
        or read(inputs["final_runner"]["path"])["selection"] != report["selection"]
        or read(inputs["final_runner"]["path"])["supervised_control"] != report["patience"]
    ):
        raise ValueError("Selection or early-stop evidence changed")
    snapshots = {
        name: torch.load(inputs[name]["path"], map_location="cpu", weights_only=True)
        for name in (
            "selected_checkpoint",
            "selected_at_final",
            "final_checkpoint",
            "final_at_checkpoint",
            "initial_checkpoint",
        )
    }
    spec = read(inputs["model_spec"]["path"])
    for snapshot in snapshots.values():
        validate_lora_snapshot(snapshot, spec, report["adaptation"])
    if not same_snapshot(snapshots["selected_checkpoint"], snapshots["selected_at_final"]):
        raise ValueError("Selected step-144 state differs from retained checkpoint selection")
    if not same_snapshot(snapshots["final_checkpoint"], snapshots["final_at_checkpoint"]):
        raise ValueError("Final step-198 state differs from retained checkpoint")
    initial_vector = torch.cat(
        [value.flatten() for value in snapshots["initial_checkpoint"]["adapters"].values()]
    )
    if any(
        bool(value.count_nonzero())
        for name, value in snapshots["initial_checkpoint"]["adapters"].items()
        if ".lora_B." in name
    ):
        raise ValueError("Original untrained LoRA B tensors are not zero")
    if qg._digest(initial_vector) != report["initial_parameters_sha256"]:
        raise ValueError("Original initial adapter state changed")
    return (
        report,
        selected_result,
        initial_result,
        snapshots["selected_checkpoint"],
        spec,
    )


def restore_selected_graph(model, selected, spec):
    """Load selected state without a forward, then restore the exact original modules."""
    model.eval().requires_grad_(False)
    before = frozen_digest(model)
    originals = {
        target["module_path"]: model.get_submodule(target["module_path"])
        for target in spec["targets"]
    }
    if backbone_digest(model) != selected["manifest"]["adaptation_identity"]["base_sha256"]:
        raise ValueError("Dense backbone differs from the original LoRA checkpoint")
    codec = LoRACheckpoints(spec=spec)
    handle = codec.load(model, selected)
    try:
        model.requires_grad_(False)
        if not same_snapshot(codec.snapshot(handle), selected):
            raise ValueError("Selected PEFT LoRA state did not load exactly")
    finally:
        handle.restore()
    if (
        hasattr(model, "peft_config")
        or any(model.get_submodule(path) is not module for path, module in originals.items())
        or discover_targets(model) != spec["targets"]
        or any(parameter.requires_grad for parameter in model.parameters())
        or frozen_digest(model) != before
    ):
        raise RuntimeError("Selected adapter did not restore the exact frozen dense graph")
    return before


def execute(plan, approval):
    started_unix, started = time.time(), time.perf_counter()
    identity = plan["identity_sha256"]
    if content_digest({k: v for k, v in plan.items() if k != "identity_sha256"}) != identity:
        raise ValueError("Finalization plan changed")
    if approval != identity or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Exact root plan approval and deterministic CUDA configuration required")
    campaign.verify_snapshot(plan)
    original, selected_result, initial_result, selected, spec = validate_evidence(plan)
    original_plan = read(plan["inputs"]["original_plan"]["path"])
    if (
        original_plan["source_head"] != plan["base_source_head"]
        or original_plan["model_spec"] != plan["inputs"]["model_spec"]
        or original_plan["model"]["name"] != "Qwen/Qwen3-4B-Base"
        or original["job"]["id"] != "fever-lora-fit-lr0.001"
        or plan["optimizer_updates"] != 0
    ):
        raise ValueError("Finalizer scope/model/source binding changed")
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "incomplete",
        "plan": identity,
        "optimizer_updates": 0,
        "started_unix": started_unix,
        "dense_assessment_row_count": 0,
        "original_report": plan["inputs"]["original_report"],
        "original_historical_resume_extended_state": False,
        "original_selection": original["selection"],
        "original_patience": original["patience"],
        "reused_fitting": {
            "initial": original["initial_fitting"],
            "selected144": original["selected_fitting"],
            "final198": original["final_fitting"],
            "scope": "Original fixed128 fitting diagnostics; no new fitting forwards",
        },
        "controlled_proof": plan["inputs"]["proof_verdict"],
        "controlled_comparison": plan["inputs"]["proof_comparison"],
        "controlled_proof_plan": plan["inputs"]["controlled_proof_plan"],
        "formulation": "lora",
        "reused_selected": original["selected_assessment"],
        "reused_initial": original["initial_assessment"],
        "selected_checkpoint": plan["inputs"]["selected_checkpoint"],
        "final_checkpoint": plan["inputs"]["final_checkpoint"],
        "initial_checkpoint": plan["inputs"]["initial_checkpoint"],
        "new_selected_scoring": False,
        "campaign_release": False,
        "checks": {},
    }
    try:
        with campaign.lease(
            plan["lease_root"], plan["device"], "finalize/first4B-lora-fever-dense"
        ):
            result["hardware"] = campaign.hardware(plan["device"])
            set_seed(original["job"]["run_config"]["initialization_seed"])
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            model, tokenizer = qg.load_pretrained(spec=spec)
            source_digest = restore_selected_graph(model, selected, spec)
            campaign.RunConfig(**original["job"]["run_config"]).configure_model(model)
            result["checks"]["selected144_loaded_and_source_graph_restored"] = True
            result["checks"]["original_checkpoint_mode"] = (
                model.is_gradient_checkpointing
                == original["job"]["run_config"]["gradient_checkpointing"]
            )
            result["source_digest"] = source_digest
            model.to("cuda:0").eval().requires_grad_(False)
            if (
                campaign.measurement_configuration(1, spec=spec)
                != selected_result["measurement_configuration"]
            ):
                raise ValueError("Finalization runtime/numerics/scorer differs from original")
            manifest, pools = load_contract(checked(original_plan["contract"]))
            role = task_data(manifest, pools, "fever", "assessment")
            if role.identity != selected_result["identity"]:
                raise ValueError("Dense-base assessment role differs from original")
            base_dir = output / "assessment/base"
            base_dir.mkdir(parents=True)
            with torch.inference_mode():
                result["base_assessment"] = campaign.assessment(
                    model, tokenizer, manifest, pools, "fever", base_dir, 1, spec=spec
                )
            dense = read(result["base_assessment"]["fever"]["path"])
            result["dense_assessment_row_count"] = len(dense["rows"])
            result["checks"]["full_dense_assessment_row_count"] = (
                result["dense_assessment_row_count"] == 1964
            )
            result["checks"]["base_profile_matches_original"] = all(
                dense[key] == selected_result[key]
                for key in ("identity", "tokenization", "measurement_configuration")
            )
            result["checks"]["base_rows_match_original"] = [
                row["example_id"] for row in dense["rows"]
            ] == [row["example_id"] for row in initial_result["rows"]]
            result["checks"]["source_digest_after_base"] = frozen_digest(model) == source_digest
            result["checks"]["dense_graph_after_base"] = discover_targets(model) == spec["targets"]
            result["checks"]["all_parameters_frozen"] = not any(
                p.requires_grad for p in model.parameters()
            )
            campaign.verify_snapshot(plan)
            check_inputs(plan)
            result["checks"]["original_artifacts_unchanged"] = True
            campaign.require_checks(result)
            result["status"] = "finalization_completed_pending_independent_acceptance"
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["elapsed_seconds"] = time.perf_counter() - started
        result["finished_unix"] = time.time()
        campaign.write_json(output / "finalization.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--approved-plan-sha256", required=True)
    args = parser.parse_args()
    result = execute(read(args.plan), args.approved_plan_sha256)
    print(json.dumps({"status": result["status"], "checks": result["checks"]}))


if __name__ == "__main__":
    main()
