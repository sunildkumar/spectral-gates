"""Exercise per-job resolution and linked evidence with real files and altered bindings."""

import copy
import json
from pathlib import Path

import pytest

import summarize_supervised_campaign as reporter


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return reporter.reference(path)


def sign(path, value):
    value.pop("identity_sha256", None)
    value["identity_sha256"] = reporter.digest(value)
    return write(path, value)


def map_fixture(tmp_path):
    device = {"host": "fixture", "uuid": "uuid"}
    runtime = write(
        tmp_path / "runtime.json",
        {
            "python": "3.13",
            "packages": {"torch": "fixture"},
            "peft_sources": {"x": "sha"},
        },
    )
    source = write(tmp_path / "source.json", {"head": "original"})
    contract = write(tmp_path / "contract.json", {})
    plans, rows = [], []
    for family in reporter.SUPPORTED_FAMILIES:
        root = tmp_path / family
        jobs = [
            {
                "id": f"{task}-{family}",
                "task": task,
                "formulation": family,
                "output": str(root / "fit" / task),
                "device": device,
                "run_config": {"seed": 11},
            }
            for task in reporter.TASKS
        ]
        plan = {
            "contract": contract,
            "model": "model4B",
            "model_spec": {"manifest": "fixed"},
            "artifact_root": str(root),
            "jobs": jobs,
            "source_head": "original",
            "source_snapshot": source,
            "devices": [device],
            "runtime_manifest": runtime,
        }
        ref = sign(root / "plan.json", plan)
        write(
            root / "queue.json",
            {
                "plan": plan["identity_sha256"],
                "jobs": {job["id"]: {"status": "queued", "output": job["output"]} for job in jobs},
            },
        )
        plans.append(plan)
        for job in jobs:
            rows.append(
                {
                    "task": job["task"],
                    "method": family,
                    "declared_plan": ref,
                    "declared_identity": plan["identity_sha256"],
                    "declared_job_id": job["id"],
                    "declared_output": job["output"],
                    "actual_plan": ref,
                    "actual_identity": plan["identity_sha256"],
                    "actual_output": job["output"],
                }
            )
    return {"rows": rows}, plans


def test_map_reads_24_cases_without_claiming_completion(tmp_path):
    value, _ = map_fixture(tmp_path)
    value["rows"][-1].update(actual_plan=None, actual_identity=None, actual_output=None)
    plans, contexts, _, pending, _ = reporter.context_map_inputs(
        write(tmp_path / "map.json", value)
    )
    assert len(plans) == 3 and len(contexts) == 23
    assert pending[0]["status"] == "not_admitted"


@pytest.mark.parametrize(
    "damage", ["duplicate", "missing", "method", "model", "output", "hash", "profile"]
)
def test_map_rejects_invalid_contexts(tmp_path, damage):
    value, _ = map_fixture(tmp_path)
    if damage == "duplicate":
        value["rows"][-1] = copy.deepcopy(value["rows"][0])
    elif damage == "missing":
        value["rows"].pop()
    elif damage == "method":
        value["rows"][0]["declared_job_id"] = "counterfact-cutoff"
    elif damage == "output":
        value["rows"][0]["actual_output"] += "-wrong"
    elif damage == "hash":
        value["rows"][0]["declared_plan"]["sha256"] = "0" * 64
    else:
        row = value["rows"][0]
        plan = reporter.read(row["declared_plan"]["path"])
        plan["model" if damage == "model" else "numerics"] = "changed"
        ref = sign(tmp_path / "changed/plan.json", plan)
        # artifact root queue is intentionally still bound to original identity.
        row.update(actual_plan=ref, actual_identity=plan["identity_sha256"])
    with pytest.raises(ValueError):
        reporter.context_map_inputs(write(tmp_path / "map.json", value))


def test_mixed_single_job_keeps_real_identity(tmp_path):
    value, plans = map_fixture(tmp_path)
    row = value["rows"][0]
    plan = copy.deepcopy(plans[0])
    plan["jobs"] = [plan["jobs"][0]]
    plan["artifact_root"] = str(tmp_path / "replacement")
    plan["jobs"][0]["output"] = str(tmp_path / "replacement/fit")
    ref = sign(tmp_path / "replacement/plan.json", plan)
    write(
        tmp_path / "replacement/queue.json",
        {
            "plan": plan["identity_sha256"],
            "jobs": {
                plan["jobs"][0]["id"]: {
                    "status": "running",
                    "output": plan["jobs"][0]["output"],
                }
            },
        },
    )
    row.update(
        actual_plan=ref,
        actual_identity=plan["identity_sha256"],
        actual_output=plan["jobs"][0]["output"],
    )
    bind_admission_fixture(tmp_path / "admission-chain", row, plans[0], plan, plan["jobs"][0])
    _, contexts, metadata, _, retired = reporter.context_map_inputs(
        write(tmp_path / "map.json", value)
    )
    assert metadata[plan["jobs"][0]["id"]]["verified_admission"] is not None
    assert contexts[0][1]["identity_sha256"] == plan["identity_sha256"]
    assert len(contexts[0][1]["jobs"]) == 1 and retired[0]["elapsed_seconds"] == 0


def adoption_fixture(tmp_path, monkeypatch):
    _value, plans = map_fixture(tmp_path)
    old = plans[0]
    new = copy.deepcopy(old)
    source = write(tmp_path / "adopted-source.json", {"head": "adopted"})
    generic = write(tmp_path / "review.json", {"status": "accepted fixture"})
    adoption = {
        "qualified_base_source": old["source_snapshot"],
        "adopted_source": source,
        "runtime_manifest": old["runtime_manifest"],
        **{
            k: generic
            for k in (
                "composition",
                "patch",
                "actual_029_code_review",
                "root_acceptance",
            )
        },
    }
    ref = write(tmp_path / "adoption.json", adoption)
    monkeypatch.setattr(reporter, "REVIEWED_SOURCE_ADOPTION", ref["sha256"])
    new.update(source_head="adopted", source_snapshot=source)
    return old, new, ref


def test_only_exact_reviewed_adoption_and_runtime(tmp_path, monkeypatch):
    old, new, ref = adoption_fixture(tmp_path, monkeypatch)
    reporter.compatible_context_plans(old, new, ref)
    with pytest.raises(ValueError, match="reviewed adoption"):
        reporter.compatible_context_plans(old, new)
    bad = copy.deepcopy(new)
    bad["source_head"] = "arbitrary"
    with pytest.raises(ValueError, match="outside reviewed"):
        reporter.compatible_context_plans(old, bad, ref)
    bad = copy.deepcopy(new)
    bad["numerics"] = "reduced precision"
    with pytest.raises(ValueError, match="numerics"):
        reporter.compatible_context_plans(old, bad, ref)
    bad = copy.deepcopy(new)
    bad["runtime_manifest"] = write(
        tmp_path / "bad-runtime.json",
        {
            "python": "3.13",
            "packages": {"torch": "other"},
            "peft_sources": {"x": "sha"},
        },
    )
    with pytest.raises(ValueError, match="runtime"):
        reporter.compatible_context_plans(old, bad, ref)


def linked_fixture(tmp_path, monkeypatch):
    root = tmp_path / "fit"
    job = {
        "id": "fever-independent",
        "task": "fever",
        "formulation": "independent",
        "output": str(root),
    }
    plan = {"identity_sha256": "native-plan", "model_spec": {"sha256": "fixed"}}
    plan_ref = write(tmp_path / "native-plan.json", plan)
    raw = {
        "status": "incomplete",
        "mode": "fit",
        "plan": "native-plan",
        "job": job,
        "assessment_used_for_selection": False,
        "checks": {k: True for k in reporter.CHECKS - {"source_restored"}},
        "selection": {"step": 54},
        "patience": {"last_step": 126},
        "hardware": {"uuid": "uuid"},
        "initial_assessment": {"fever": "original-initial"},
        "selected_assessment": {"fever": "original-selected"},
    }
    raw["checks"]["resume_extended_state"] = False
    raw_ref = write(root / "report.json", raw)
    selected = write(root / "fit/best/gates.pt", {"tensor": "selected"})
    final_checkpoint = write(root / "final-gates.pt", {"tensor": "final"})
    initial_checkpoint = write(root / "initial-gates.pt", {"tensor": "initial"})
    comparison_ref = write(tmp_path / "comparison.json", {"controlled_comparison_passed": True})
    proof_plan_ref = write(
        tmp_path / "proof-plan.json",
        {
            "original_plan": plan_ref,
            "job_id": job["id"],
            "original_failed_report": raw_ref,
            "optimizer_update_budget": 2,
        },
    )
    proof_ref = write(
        tmp_path / "proof-verdict.json",
        {
            "reviewer": "029",
            "actual_proof_passed": True,
            "plan_sha256": proof_plan_ref["sha256"],
            "comparison_sha256": comparison_ref["sha256"],
            "exposure": {"examples": 256},
        },
    )
    final_plan = {
        "optimizer_updates": 0,
        "device": {"host": "fixture", "uuid": "uuid"},
        "inputs": {
            "original_report": raw_ref,
            "original_plan": plan_ref,
            "model_spec": plan["model_spec"],
            "proof_verdict": proof_ref,
            "selected_checkpoint": selected,
            "final_checkpoint": final_checkpoint,
            "initial_checkpoint": initial_checkpoint,
        },
    }
    final_plan_ref = sign(tmp_path / "final-plan.json", final_plan)
    final = {
        "plan": final_plan["identity_sha256"],
        "original_report": raw_ref,
        "original_historical_resume_extended_state": False,
        "original_selection": raw["selection"],
        "original_patience": raw["patience"],
        "optimizer_updates": 0,
        "new_selected_scoring": False,
        "checks": {str(i): True for i in range(9)},
        "controlled_proof": proof_ref,
        "selected_checkpoint": selected,
        "final_checkpoint": final_checkpoint,
        "initial_checkpoint": initial_checkpoint,
        "hardware": {"host": "fixture", "uuid": "uuid"},
        "elapsed_seconds": 10,
        "reused_initial": raw["initial_assessment"],
        "reused_selected": raw["selected_assessment"],
        "base_assessment": {"fever": "new-base"},
    }
    final_ref = write(tmp_path / "finalization.json", final)
    verdict = {
        "reviewer": "029",
        "actual_finalization_accepted": True,
        "linked_firstfit_scientific_gate_satisfied": True,
        "checks": {"binding": True},
        "original_report": raw_ref,
        "finalization": final_ref,
        "controlled_proof": proof_ref,
        "plan": final_plan_ref,
    }
    verdict_ref = write(tmp_path / "accepted-verdict.json", verdict)
    monkeypatch.setattr(
        reporter,
        "REVIEWED_LINKED_ACCEPTANCES",
        {("fever", "independent"): verdict_ref["sha256"]},
    )
    row = {
        "actual_plan": plan_ref,
        "linked_acceptance": verdict_ref,
        "zero_update_finalization": final_ref,
        "controlled_proof_plan": proof_plan_ref,
        "controlled_comparison": comparison_ref,
    }
    return row, raw_ref, raw, plan, job


def test_linked_acceptance_keeps_raw_fail_and_distinct_costs(tmp_path, monkeypatch):
    args = linked_fixture(tmp_path, monkeypatch)
    before = copy.deepcopy(args[2])
    base, evidence, costs = reporter.linked_firstfit(*args)
    assert base == {"fever": "new-base"} and args[2] == before
    assert (
        evidence["raw_status"] == "incomplete"
        and evidence["raw_checks"]["resume_extended_state"] is False
    )
    assert costs[0]["optimizer_updates"] == 2 and costs[0]["measured_driver_seconds"] is None
    assert reporter.corrective_costs(costs) == 10
    with pytest.raises(ValueError, match="Duplicate corrective"):
        reporter.corrective_costs(costs + costs)


@pytest.mark.parametrize(
    "damage", ["method", "lora", "proof", "finalizer", "checkpoint", "report_hash"]
)
def test_linked_acceptance_rejects_cross_case_or_changed_evidence(tmp_path, monkeypatch, damage):
    args = list(linked_fixture(tmp_path, monkeypatch))
    row, raw_ref, _raw, _plan, job = args
    if damage in {"method", "lora"}:
        job["formulation"] = "cutoff" if damage == "method" else "lora"
    elif damage == "proof":
        path = Path(row["controlled_proof_plan"]["path"])
        path.write_text("{}")
    elif damage == "finalizer":
        row.pop("zero_update_finalization")
    elif damage == "checkpoint":
        Path(job["output"], "fit/best/gates.pt").write_text("changed checkpoint bytes")
    else:
        raw_ref["sha256"] = "changed"
    with pytest.raises((ValueError, KeyError)):
        reporter.linked_firstfit(*args)


def bind_admission_fixture(tmp_path, row, declared, actual, job):
    """Bind immutable synthetic native admission plus a real canonical retirement parent."""
    parent = copy.deepcopy(declared)
    parent["artifact_root"] = str(tmp_path / "retirement-parent")
    for old in parent["jobs"]:
        old["output"] = str(tmp_path / "unstarted-parent" / old["id"])
    parent_ref = sign(tmp_path / "retirement-parent/plan.json", parent)
    old = next(j for j in parent["jobs"] if j["id"] == job["id"])
    before = {
        "plan": parent["identity_sha256"],
        "jobs": {
            j["id"]: {"status": "queued", "device": j["device"], "output": j["output"]}
            for j in parent["jobs"]
        },
    }
    after = copy.deepcopy(before)
    after["jobs"][job["id"]].update(
        status="superseded",
        replacement_identity=actual["identity_sha256"],
        replacement_plan=row["actual_plan"]["path"],
    )
    supersession = write(tmp_path / "supersession.json", {"before": before, "after": after})
    raw_ref = write(
        tmp_path / "admission.json",
        {
            "identity_sha256": actual["identity_sha256"],
            "plan": row["actual_plan"],
            "device": job["device"],
            "host": job["device"]["host"],
            "pid": 123,
            "supersession": supersession,
        },
    )
    view_ref = write(
        tmp_path / "admission-view.json",
        {
            "identity": actual["identity_sha256"],
            "uuid": job["device"]["uuid"],
            "host": job["device"]["host"],
            "pid": 123,
            "raw_admission": raw_ref,
            "supersession": supersession,
        },
    )
    original_job = next(j for j in declared["jobs"] if j["id"] == job["id"])
    binding = {
        "task": job["task"],
        "method": job["formulation"],
        "job": job["id"],
        "identity": actual["identity_sha256"],
        "original_plan": row["declared_plan"],
        "original_output": original_job["output"],
        "replacement_output": job["output"],
        "plan": row["actual_plan"],
        "admission": raw_ref,
        "active_descendant_plan": parent_ref,
        "active_descendant_output": old["output"],
        "active_descendant_supersession_receipt": supersession,
    }
    row["native_resource_binding"] = write(tmp_path / "native-review.json", {"jobs": [binding]})
    row["resource_binding"] = write(
        tmp_path / "view-review.json", {"jobs": [{**binding, "admission": view_ref}]}
    )
    row["active_FC0_descendant_supersession"] = supersession
    return row


def admission_fixture(tmp_path):
    value, plans = map_fixture(tmp_path)
    row, plan = value["rows"][0], plans[0]
    job = plan["jobs"][0]
    bind_admission_fixture(tmp_path / "chain", row, plan, plan, job)
    return row, plan, job


@pytest.mark.parametrize(
    "damage", [None, "pid", "uuid", "identity", "host", "hash", "supersession"]
)
def test_normalization_checks_native_admission_and_retirement(tmp_path, damage):
    row, plan, job = admission_fixture(tmp_path)
    review = reporter.read(row["resource_binding"]["path"])
    view_ref = review["jobs"][0]["admission"]
    view = reporter.read(view_ref["path"])
    if damage in {"pid", "uuid", "identity", "host"}:
        view[damage] = 999 if damage == "pid" else "forged"
        review["jobs"][0]["admission"] = write(Path(view_ref["path"]), view)
        row["resource_binding"] = write(Path(row["resource_binding"]["path"]), review)
    elif damage == "hash":
        view["raw_admission"]["sha256"] = "changed"
        write(Path(view_ref["path"]), view)
    elif damage == "supersession":
        path = Path(row["active_FC0_descendant_supersession"]["path"])
        data = reporter.read(path)
        data["after"]["jobs"][job["id"]]["status"] = "queued"
        write(path, data)
    if damage:
        with pytest.raises(ValueError):
            reporter.admission_schema_view(row, plan, job)
    else:
        assert reporter.admission_schema_view(row, plan, job)["raw"] == view["raw_admission"]


def test_collect_map_pending_and_costs_without_new_registry_rows(tmp_path):
    from test_summarize_supervised_campaign import lora_campaign_fixture

    plan_path, index = lora_campaign_fixture(tmp_path / "actual")
    plan = reporter.read(plan_path)
    plan["source_snapshot"] = write(tmp_path / "source.json", {"head": plan["source_head"]})
    ref = sign(plan_path, plan)
    queue = reporter.read(plan_path.parent / "queue.json")
    queue["plan"] = plan["identity_sha256"]
    rows = []
    for job in plan["jobs"]:
        root = Path(job["output"])
        raw = reporter.read(root / "report.json")
        raw["plan"] = plan["identity_sha256"]
        raw_ref = write(root / "report.json", raw)
        entry = reporter.read(root / "registry.json")
        entry.update(plan=plan["identity_sha256"], report=raw_ref)
        write(root / "registry.json", entry)
        rows.append(
            {
                "task": job["task"],
                "method": "lora",
                "declared_plan": ref,
                "declared_identity": plan["identity_sha256"],
                "declared_job_id": job["id"],
                "declared_output": job["output"],
                "actual_plan": ref,
                "actual_identity": plan["identity_sha256"],
                "actual_output": job["output"],
            }
        )
    write(plan_path.parent / "queue.json", queue)
    for family in ("independent", "cutoff"):
        other = copy.deepcopy(plan)
        other["artifact_root"] = str(tmp_path / family)
        for job in other["jobs"]:
            job.update(
                id=job["task"] + "-" + family,
                formulation=family,
                output=str(tmp_path / family / job["task"]),
            )
        other_ref = sign(tmp_path / family / "plan.json", other)
        write(
            tmp_path / family / "queue.json",
            {
                "plan": other["identity_sha256"],
                "jobs": {
                    j["id"]: {"status": "queued", "output": j["output"]} for j in other["jobs"]
                },
            },
        )
        rows.extend(
            {
                "task": j["task"],
                "method": family,
                "declared_plan": other_ref,
                "declared_identity": other["identity_sha256"],
                "declared_job_id": j["id"],
                "declared_output": j["output"],
                "actual_plan": None,
            }
            for j in other["jobs"]
        )
    map_ref = write(tmp_path / "map.json", {"rows": rows})
    summary = reporter.collect(plan_path, index, context_map=map_ref, repetitions=5)
    assert summary["status"] == "incomplete" and len(summary["completed"]) == 8
    assert len(summary["pending"]) == 16 and len(summary["registry"]) == 8
    assert summary["cost"]["completed_fit_driver_seconds"] == 8
    assert summary["cost"]["cumulative_measured_gpu_driver_seconds"] == 8
    assert all(r["status"] == "not_admitted" for r in summary["pending"])


def test_failed_lora_proof_retains_cost_budget_without_acceptance(tmp_path, monkeypatch):
    row, raw_ref, _raw, _plan, job = linked_fixture(tmp_path, monkeypatch)
    proof = reporter.read(row["controlled_proof_plan"]["path"])
    proof["actual_scientific_budget"] = {"optimizer_updates": 2, "new_examples": 256}
    row["controlled_proof_plan"] = write(Path(row["controlled_proof_plan"]["path"]), proof)
    row["controlled_comparison"] = write(
        Path(row["controlled_comparison"]["path"]),
        {"controlled_comparison_passed": False},
    )
    cost = reporter.failed_proof_cost(row, job, raw_ref)
    assert cost["scientific_acceptance"] is False
    assert cost["measured_driver_seconds"] is None
    assert cost["scientific_budget"]["new_examples"] == 256
    assert reporter.corrective_costs([cost]) == 0
    with pytest.raises(ValueError, match="Duplicate corrective"):
        reporter.corrective_costs([cost, cost])


@pytest.mark.parametrize(
    "key", ["model", "model_spec", "numerics", "execution", "manifest_identity_sha256"]
)
def test_scientific_profile_change_rejected_directly(tmp_path, monkeypatch, key):
    old, new, ref = adoption_fixture(tmp_path, monkeypatch)
    new[key] = "incompatible"
    with pytest.raises(ValueError, match=key):
        reporter.compatible_context_plans(old, new, ref)
