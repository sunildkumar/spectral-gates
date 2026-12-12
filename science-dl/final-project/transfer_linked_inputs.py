"""Resolve native transfer inputs and three explicitly accepted first-fit links.

A linked input retains its incomplete original report and points to the exact
accepted proof and zero-update finalization. It never becomes a completed native
registry entry. Both input types expose the original selected checkpoint and
native fitting/selection identities to the transfer factory's shared validators.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

from gate_evaluation import content_digest
from gate_training import RunConfig
from supervised_tasks import checked, task_data

ACCEPTED = {
    "independent": "5857d5213e825773732d6bf16fd716201501c624818ebcbcffede43fd3a6aea9",
    "cutoff": "9f2a39de7937b8740afdfce3fd108e9179e3d8a6c0d3117c3d564188c7306860",
    "lora": "8fa4313d7bb64c2fb1bf398335370d42eb90cb2d189b9ee135a0cec6b01c2fe8",
}
ADOPTION = "cf6a151d8d195b6ea7f0381d4e6962cf2b6ce7233f0ca00a3ab4af78263b00da"
MODEL = {"name": "Qwen/Qwen3-4B-Base", "revision": "906bfd4b4dc7f14ee4320094d8b41684abff8539"}


def read(ref):
    return json.loads(checked(ref).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plan_identity(plan):
    body = dict(plan)
    identity = body.pop("identity_sha256")
    require(content_digest(body) == identity, "Native plan identity mismatch")
    return identity


def roles(identity, task, manifest, pools):
    for key, role in (("fitting", "fitting"), ("selection", "selection_validation")):
        require(
            identity[key] == task_data(manifest, pools, task, role).identity,
            "Native fitting/selection identity mismatch",
        )


def adoption(plan):
    ref = plan["reviewed_source_adoption"]
    require(ref["sha256"] == ADOPTION, "Unreviewed source adoption")
    record = read(ref)
    for key in (
        "qualified_base_source",
        "adopted_source",
        "composition",
        "patch",
        "actual_029_code_review",
        "root_acceptance",
        "runtime_manifest",
    ):
        checked(record[key])
    require(
        plan["source_snapshot"] == record["adopted_source"],
        "Native source is not the reviewed adopted source",
    )
    require(
        plan["runtime_manifest"]["sha256"] == record["runtime_manifest"]["sha256"],
        "Native runtime is not the reviewed runtime",
    )
    return record


def native_binding(report, run, native_plan, task):
    identity = plan_identity(native_plan)
    job = next((j for j in native_plan["jobs"] if j["id"] == report["job"]["id"]), None)
    require(job is not None, "Native job missing from actual parent plan")
    require(
        report["plan"] == identity and report["job"] == job, "Original report/native job mismatch"
    )
    require(
        job["task"] == task
        and run["metadata"]["task"] == task
        and run["config"] == job["run_config"]
        and report["assessment_used_for_selection"] is False,
        "Native task/config or assessment selection mismatch",
    )
    role = run["metadata"]["task_identity"]
    require(
        role["campaign_plan"] == identity
        and role["source_head"] == native_plan["source_head"]
        and role["factor_configuration"] == native_plan["factor_configuration"],
        "Native role source/plan/factor configuration mismatch",
    )
    spec = read(native_plan["model_spec"])
    require(
        role["model_manifest"] == spec["identity_sha256"]
        and role["tokenization"]["model"] == spec["model"]["name"]
        and role["tokenization"]["tokenizer_revision"] == spec["model"]["revision"],
        "Native tokenizer/model identity mismatch",
    )
    return role


def ordinary(entry):
    report = read(entry["report"])
    require(
        bool(report["checks"]) and all(report["checks"].values()), "Upstream required checks failed"
    )
    checked(entry["selected"])
    return {
        "kind": "ordinary_registry",
        "task": entry["task"],
        "family": entry["formulation"],
        "selected": entry["selected"],
        "report_ref": entry["report"],
        "report": report,
        "role_identity": entry["data"],
        "model": entry.get("model"),
        "model_spec": entry.get("model_spec"),
        "registry_entry": entry,
    }


def native_parent(parent_ref, anchor):
    """Resolve a real parent with the same frozen model and execution profile."""
    parent = read(parent_ref)
    plan_identity(parent)
    plan_identity(anchor)
    keys = (
        "model",
        "model_spec",
        "contract",
        "source_head",
        "source_snapshot",
        "factor_configuration",
        "numerics",
        "execution",
        "runtime",
        "lease_root",
    )
    require(
        all(key in parent and key in anchor and parent[key] == anchor[key] for key in keys),
        "Native parent model/source/science/execution profile mismatch",
    )
    require(
        parent["reviewed_source_adoption"]["sha256"] == anchor["reviewed_source_adoption"]["sha256"]
        and parent["runtime_manifest"]["sha256"] == anchor["runtime_manifest"]["sha256"],
        "Native parent source adoption/runtime mismatch",
    )
    read(parent["runtime_manifest"])
    read(anchor["runtime_manifest"])
    adoption(parent)
    return parent


def native_file(ref, native_plan, manifest, pools, *, parent_ref=None):
    if parent_ref is not None:
        native_plan = native_parent(parent_ref, native_plan)
    entry = read(ref)
    source = ordinary(entry)
    require(source["report"]["status"] == "completed", "Native registry report is incomplete")
    require(
        entry["formulation"] == source["report"]["job"]["formulation"]
        and entry["model"] == native_plan["model"]
        and entry["model_spec"] == native_plan["model_spec"],
        "Native registry method/model mismatch",
    )
    run_path = Path(entry["report"]["path"]).parent / "fit/run.json"
    # The native registry already binds this full identity; the exact run bytes
    # are retained separately in provenance rather than inventing a new registry.
    run = json.loads(run_path.read_text())
    from gate_evaluation import file_digest

    identity = native_binding(source["report"], run, native_plan, source["task"])
    require(
        identity == entry["data"]
        and entry["plan"] == native_plan["identity_sha256"]
        and entry["selection"] == source["report"]["selection"],
        "Native registry/run/selection mismatch",
    )
    roles(identity, source["task"], manifest, pools)
    source["provenance"] = {
        "kind": "native_registry_file",
        "registry": ref,
        "native_run": {"path": str(run_path), "sha256": file_digest(run_path)},
    }
    if parent_ref is not None:
        source["provenance"]["native_plan"] = parent_ref
    return source


def linked(ref, native_plan, manifest, pools):
    plan_identity(native_plan)
    supplement = read(ref)
    method = supplement["method"]
    acceptance_ref = supplement["own_linked_029_acceptance"]
    require(
        supplement["task"] == "fever"
        and method in ACCEPTED
        and acceptance_ref["sha256"] == ACCEPTED[method],
        "Unknown linked first-fit acceptance",
    )
    accepted = read(acceptance_ref)
    report = read(supplement["original_native_report"])
    original_plan = read(supplement["original_execution_plan"])
    run = read(supplement["native_training_run_metadata"])
    proof = read(supplement["own_actual_controlled_proof_acceptance"])
    final = read(supplement["own_actual_zero_update_finalization"])
    final_plan = read(supplement["own_zero_update_finalization_plan"])
    require(
        supplement["model"] == original_plan["model"] == native_plan["model"] == MODEL
        and supplement["model_spec"] == original_plan["model_spec"] == native_plan["model_spec"]
        and original_plan["contract"] == native_plan["contract"],
        "Linked model/spec/contract mismatch",
    )
    require(
        supplement["original_execution_identity"] == plan_identity(original_plan)
        and supplement["original_job_id"] == report["job"]["id"]
        and report["job"]["formulation"] == method,
        "Linked native job/method mismatch",
    )
    identity = native_binding(report, run, original_plan, "fever")
    roles(identity, "fever", manifest, pools)
    require(
        report["status"] == supplement["original_raw_status"] == "incomplete"
        and {k for k, v in report["checks"].items() if v is not True} == {"resume_extended_state"}
        and report["checks"]["resume_extended_state"] is False
        and supplement["original_raw_failure_retained"] is True
        and supplement["ordinary_completed_report_or_registry_created"] is False
        and supplement["common_transfer_scores_or_controls_reused"] is False,
        "Linked historical failure was altered or broadened",
    )
    require(
        accepted["actual_finalization_accepted"] is True
        and accepted["linked_firstfit_scientific_gate_satisfied"] is True
        and accepted["checks"]
        and all(v is True for v in accepted["checks"].values())
        and proof["actual_proof_passed"] is True,
        "Linked acceptance/proof failed",
    )
    for key, source_key in (
        ("original_report", "original_native_report"),
        ("controlled_proof", "own_actual_controlled_proof_acceptance"),
        ("finalization", "own_actual_zero_update_finalization"),
        ("plan", "own_zero_update_finalization_plan"),
    ):
        require(accepted[key] == supplement[source_key], "Linked acceptance evidence mismatch")
    require(
        final["optimizer_updates"] == accepted["optimizer_updates"] == 0
        and final["new_selected_scoring"] is False
        and final["campaign_release"] is False
        and final["original_historical_resume_extended_state"] is False
        and final["checks"]
        and all(v is True for v in final["checks"].values()),
        "Linked finalization changed training/selection or failed checks",
    )
    require(
        final["plan"] == plan_identity(final_plan)
        and final["original_report"] == supplement["original_native_report"]
        and final["controlled_proof"] == supplement["own_actual_controlled_proof_acceptance"]
        and final["selected_checkpoint"] == supplement["native_selected_checkpoint"]
        and final["initial_checkpoint"] == supplement["native_initial_checkpoint"]
        and final["original_selection"] == supplement["original_selection"] == report["selection"]
        and final["original_patience"] == supplement["original_patience"] == report["patience"],
        "Linked original checkpoint/selection/patience mismatch",
    )
    for key, source_key in (
        ("original_plan", "original_execution_plan"),
        ("original_report", "original_native_report"),
        ("selected_checkpoint", "native_selected_checkpoint"),
        ("initial_checkpoint", "native_initial_checkpoint"),
    ):
        require(
            final_plan["inputs"][key] == supplement[source_key],
            "Finalization native input mismatch",
        )
    for key in (
        "native_training_run_metadata",
        "original_native_report",
        "native_selected_checkpoint",
        "native_initial_checkpoint",
    ):
        bound = supplement[key]
        require(
            final_plan["original_artifacts"].get(bound["path"]) == bound["sha256"],
            "Linked native bytes are not in the accepted original artifact tree",
        )
    checked(supplement["native_selected_checkpoint"])
    checked(supplement["native_initial_checkpoint"])
    review = adoption(native_plan)
    require(
        original_plan["source_snapshot"] == supplement["original_source_snapshot"]
        and supplement["original_source_snapshot"]
        in (review["qualified_base_source"], review["adopted_source"]),
        "Linked source adoption mismatch",
    )
    checked(supplement["original_source_snapshot"])
    old_runtime = read(supplement["original_runtime_manifest"])
    runtime = read(native_plan["runtime_manifest"])
    require(
        original_plan["runtime_manifest"] == supplement["original_runtime_manifest"]
        and all(old_runtime[k] == runtime[k] for k in ("packages", "python", "peft_sources")),
        "Linked runtime equivalence mismatch",
    )
    for actual, stated in (
        (report["elapsed_seconds"], supplement["original_driver_seconds"]),
        (final["elapsed_seconds"], supplement["finalization_driver_seconds"]),
    ):
        require(
            math.isfinite(actual) and actual > 0 and actual == stated,
            "Linked cost provenance mismatch",
        )
    source = {
        "kind": "linked_firstfit",
        "task": "fever",
        "family": method,
        "selected": supplement["native_selected_checkpoint"],
        "report": report,
        "report_ref": supplement["original_native_report"],
        "role_identity": identity,
        "model": supplement["model"],
        "model_spec": supplement["model_spec"],
        "initial_checkpoint": supplement["native_initial_checkpoint"],
        "provenance": {
            "kind": "linked_firstfit",
            "supplement": ref,
            "original_report": supplement["original_native_report"],
            "native_run": supplement["native_training_run_metadata"],
            "acceptance": acceptance_ref,
            "raw_status": report["status"],
            "raw_checks": report["checks"],
            "original_selection": report["selection"],
            "original_patience": report["patience"],
        },
    }
    if method == "lora":
        adaptation = report["adaptation"]["identity"]
        require(
            adaptation == supplement["native_adaptation_identity"]
            and adaptation["rank"] == adaptation["alpha"] == adaptation["scaling"] == 1
            and adaptation["peft_version"] == runtime["packages"]["peft"] == "0.21.0"
            and adaptation["trainable_parameters"] == 1327104
            and all(
                report["initial_identity"][k] is True for k in ("exact_logits", "backbone_hash")
            ),
            "Linked native PEFT/zero-update identity mismatch",
        )
        source["provenance"]["native_adaptation_identity"] = adaptation
    return source


def scoped_native_file(ref, parent_ref, anchor, manifest, pools, *, metric=None):
    """Bind a completed native source and its own initial state, including legacy0.6B."""
    parent = read(parent_ref)
    plan_identity(parent)
    plan_identity(anchor)
    require(
        all(
            parent.get(k) == anchor.get(k)
            for k in (
                "model",
                "model_spec",
                "contract",
                "runtime",
                "runtime_manifest",
                "source_head",
                "source_snapshot",
                "factor_configuration",
                "numerics",
                "execution",
                "lease_root",
            )
        ),
        "Scoped native parent model/data/runtime/source mismatch",
    )
    entry = read(ref)
    source = ordinary(entry)
    report = source["report"]
    require(
        report.get("status") == "completed"
        and bool(report.get("checks"))
        and all(value is True for value in report["checks"].values()),
        "Scoped native report incomplete or checks failed",
    )
    job = next((j for j in parent["jobs"] if j["id"] == report["job"]["id"]), None)
    require(
        job == report["job"] and report["plan"] == entry["plan"] == parent["identity_sha256"],
        "Scoped native report/plan/job mismatch",
    )
    require(
        job["task"] == entry["task"]
        and job["formulation"] == entry["formulation"]
        and entry["model"] == parent["model"]
        and entry.get("model_spec") == parent.get("model_spec"),
        "Scoped native model/task/family mismatch",
    )
    require(
        report["assessment_used_for_selection"] is False
        and entry.get("common_transfer_assessment_measured") is False,
        "Scoped native assessment provenance mismatch",
    )
    if entry["task"] == "truthfulqa":
        require(
            job.get("truthfulqa_primary_metric") == metric,
            "Scoped native primary selection mismatch",
        )
    expected_fit = task_data(manifest, pools, entry["task"], "fitting").identity
    expected_selection = task_data(
        manifest,
        pools,
        entry["task"],
        "selection_validation",
        truthfulqa_primary_metric=metric if entry["task"] == "truthfulqa" else None,
    ).identity
    require(
        entry["data"]["fitting"] == expected_fit
        and entry["data"]["selection"] == expected_selection
        and entry["selection"] == report["selection"],
        "Scoped native role/selection mismatch",
    )
    directory = Path(entry["report"]["path"]).parent
    require(
        Path(entry["selected"]["path"]).resolve() == (directory / "fit/best/gates.pt").resolve()
        and directory.resolve() == Path(job["output"]).resolve(),
        "Scoped native selected/output path mismatch",
    )
    run_path = directory / "fit/run.json"
    run = json.loads(run_path.read_text())
    require(
        run["config"] == asdict(RunConfig(**job["run_config"]))
        and run["metadata"]["task"] == entry["task"]
        and run["metadata"]["task_identity"] == entry["data"],
        "Scoped native run config/role mismatch",
    )
    role = entry["data"]
    require(
        role["campaign_plan"] == parent["identity_sha256"]
        and role["source_head"] == parent["source_head"]
        and role["factor_configuration"] == parent.get("factor_configuration", {}),
        "Scoped native role source mismatch",
    )
    if parent.get("model_spec") is not None:
        spec = read(parent["model_spec"])
        require(
            role["model_manifest"] == spec["identity_sha256"]
            and role["tokenization"]["model"] == spec["model"]["name"]
            and role["tokenization"]["tokenizer_revision"] == spec["model"]["revision"],
            "Scoped native tokenizer/model identity mismatch",
        )
    from gate_evaluation import file_digest

    source["provenance"] = {
        "kind": "scoped_completed_native",
        "registry": ref,
        "native_plan": parent_ref,
        "report": entry["report"],
        "run_metadata": {"path": str(run_path), "sha256": file_digest(run_path)},
    }
    if entry["formulation"] != "lora":
        initial = directory / "initial-gates.pt"
        source["initial_checkpoint"] = {"path": str(initial), "sha256": file_digest(initial)}
    return source
