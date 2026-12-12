"""Check provenance-preserving factory resolution and rejected first-fit links."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import transfer_campaign as transfer
import transfer_linked_inputs as linked
from gate_evaluation import content_digest, file_digest
from supervised_tasks import TASKS


def ref(path):
    return {"path": str(path), "sha256": file_digest(path)}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return ref(path)


def seal(value):
    value.pop("identity_sha256", None)
    value["identity_sha256"] = content_digest(value)
    return value


def role(task, name):
    return {"task": task, "role": name, "common_transfer_assessment": False}


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    def task_data(manifest, pools, task, name):
        return SimpleNamespace(identity=role(task, name))

    monkeypatch.setattr(linked, "task_data", task_data)
    monkeypatch.setattr(transfer, "task_data", task_data)
    model = linked.MODEL
    factor = save(tmp_path / "factor.json", {"original": "fixed"})
    paths = ["model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"]
    factors = dict.fromkeys(paths, factor)
    spec = {
        "model": model,
        "identity_sha256": "prepared-model",
        "targets": [{"module_path": p} for p in paths],
        "factors": factors,
    }
    spec_ref = save(tmp_path / "model.json", spec)
    runtime = save(
        tmp_path / "runtime.json",
        {"packages": {"peft": "0.21.0"}, "python": "3.13.1", "peft_sources": {"source": "fixed"}},
    )
    qualified = save(tmp_path / "qualified.json", {"head": "qualified"})
    adopted = save(tmp_path / "adopted.json", {"head": "adopted"})
    proof_file = save(tmp_path / "review.json", {"checked": True})
    adoption_record = {
        "qualified_base_source": qualified,
        "adopted_source": adopted,
        "runtime_manifest": runtime,
    }
    for key in ("composition", "patch", "actual_029_code_review", "root_acceptance"):
        adoption_record[key] = proof_file
    adoption_ref = save(tmp_path / "adoption.json", adoption_record)
    monkeypatch.setattr(linked, "ADOPTION", adoption_ref["sha256"])
    contract = save(tmp_path / "contract.json", {"split": "fixed"})
    jobs = [
        {
            "id": task + "-independent",
            "task": task,
            "formulation": "independent",
            "run_config": {"learning_rate": 0.3},
            "output": str(tmp_path / "native" / task),
        }
        for task in TASKS
    ]
    native_plan = seal(
        {
            "jobs": jobs,
            "model": model,
            "model_spec": spec_ref,
            "source_head": "adopted",
            "source_snapshot": adopted,
            "reviewed_source_adoption": adoption_ref,
            "runtime_manifest": runtime,
            "factor_configuration": {},
            "contract": contract,
            "factors_root": str(tmp_path),
            "runtime": "existing-runtime",
            "numerics": {"dtype": "float32", "attention": "eager"},
            "execution": {"originals_on_cpu": True},
            "lease_root": "shared-leases",
            "model_cache": "existing-cache",
        }
    )
    plan_ref = save(tmp_path / "native-plan.json", native_plan)
    first = seal(
        dict(
            native_plan,
            jobs=[dict(jobs[2], id="first-fever", output=str(tmp_path / "first"))],
            source_head="qualified",
            source_snapshot=qualified,
        )
    )
    first_ref = save(tmp_path / "first-plan.json", first)
    state = {
        p: {
            "formulation": "independent",
            "factor_reference": factor,
            "state_dict": {"gate_logits": torch.tensor([0.1, 0.2])},
        }
        for p in paths
    }
    snapshot = {"format": "referenced-original-factors", "targets": state}
    entries = {}

    def fit(plan, job, failed=False):
        output = Path(job["output"])
        output.mkdir(parents=True, exist_ok=True)
        selected = output / "fit/best/gates.pt"
        selected.parent.mkdir(parents=True, exist_ok=True)
        torch.save(snapshot, selected)
        initial = output / "initial-gates.pt"
        torch.save(snapshot, initial)
        identity = {
            "fitting": role(job["task"], "fitting"),
            "selection": role(job["task"], "selection_validation"),
            "tokenization": {"model": model["name"], "tokenizer_revision": model["revision"]},
            "model_manifest": spec["identity_sha256"],
            "campaign_plan": plan["identity_sha256"],
            "source_head": plan["source_head"],
            "factor_configuration": {},
        }
        run = save(
            output / "fit/run.json",
            {
                "config": job["run_config"],
                "metadata": {"task": job["task"], "task_identity": identity},
            },
        )
        report = {
            "job": job,
            "plan": plan["identity_sha256"],
            "status": "incomplete" if failed else "completed",
            "checks": {"frozen": True, "resume_extended_state": not failed},
            "assessment_used_for_selection": False,
            "selection": {"step": 54},
            "patience": {"last_step": 126},
            "elapsed_seconds": 12.5,
        }
        report_ref = save(output / "report.json", report)
        entry = {
            "task": job["task"],
            "formulation": "independent",
            "selected": ref(selected),
            "report": report_ref,
            "model": model,
            "model_spec": spec_ref,
            "plan": plan["identity_sha256"],
            "data": identity,
            "selection": report["selection"],
        }
        return entry, run, ref(initial), report

    for job in jobs:
        entry, _, _, _ = fit(native_plan, job)
        entries[job["task"]] = save(Path(job["output"]) / "registry.json", entry)
    entry, run_ref, initial_ref, raw = fit(first, first["jobs"][0], True)
    proof = save(tmp_path / "proof.json", {"actual_proof_passed": True})
    final_plan = seal(
        {
            "inputs": {
                "original_plan": first_ref,
                "original_report": entry["report"],
                "selected_checkpoint": entry["selected"],
                "initial_checkpoint": initial_ref,
            },
            "original_artifacts": {
                r["path"]: r["sha256"]
                for r in [run_ref, entry["report"], entry["selected"], initial_ref]
            },
        }
    )
    final_plan_ref = save(tmp_path / "final-plan.json", final_plan)
    final = {
        "plan": final_plan["identity_sha256"],
        "original_report": entry["report"],
        "controlled_proof": proof,
        "selected_checkpoint": entry["selected"],
        "initial_checkpoint": initial_ref,
        "original_selection": raw["selection"],
        "original_patience": raw["patience"],
        "optimizer_updates": 0,
        "new_selected_scoring": False,
        "campaign_release": False,
        "original_historical_resume_extended_state": False,
        "checks": {"frozen": True},
        "elapsed_seconds": 3.5,
    }
    final_ref = save(tmp_path / "final.json", final)
    accepted = {
        "actual_finalization_accepted": True,
        "linked_firstfit_scientific_gate_satisfied": True,
        "checks": {"accepted": True},
        "optimizer_updates": 0,
        "original_report": entry["report"],
        "controlled_proof": proof,
        "finalization": final_ref,
        "plan": final_plan_ref,
    }
    acceptance_ref = save(tmp_path / "acceptance.json", accepted)
    monkeypatch.setattr(linked, "ACCEPTED", {"independent": acceptance_ref["sha256"]})
    supplement = {
        "task": "fever",
        "method": "independent",
        "model": model,
        "model_spec": spec_ref,
        "original_execution_plan": first_ref,
        "original_execution_identity": first["identity_sha256"],
        "original_job_id": "first-fever",
        "original_native_report": entry["report"],
        "original_raw_status": "incomplete",
        "original_raw_failure_retained": True,
        "ordinary_completed_report_or_registry_created": False,
        "common_transfer_scores_or_controls_reused": False,
        "native_training_run_metadata": run_ref,
        "own_linked_029_acceptance": acceptance_ref,
        "own_actual_controlled_proof_acceptance": proof,
        "own_actual_zero_update_finalization": final_ref,
        "own_zero_update_finalization_plan": final_plan_ref,
        "native_selected_checkpoint": entry["selected"],
        "native_initial_checkpoint": initial_ref,
        "original_selection": raw["selection"],
        "original_patience": raw["patience"],
        "original_source_snapshot": qualified,
        "original_runtime_manifest": runtime,
        "original_driver_seconds": 12.5,
        "finalization_driver_seconds": 3.5,
    }
    supplement_ref = save(tmp_path / "supplement.json", supplement)
    index_path = tmp_path / "linked-index.json"
    save(index_path, {"version": 1, "supplements": [supplement_ref]})
    artifact_path = tmp_path / "artifacts.json"
    artifact = {
        "plan": plan_ref,
        "checkpoint_registry_files": [r for t, r in entries.items() if t != "fever"],
    }
    save(artifact_path, artifact)
    monkeypatch.setattr(transfer, "plan_model_spec", lambda p: spec)
    monkeypatch.setattr(transfer, "load_contract", lambda p: ({}, {}))
    monkeypatch.setattr(
        transfer,
        "audit_membership",
        lambda m, p, *, truthfulqa_primary_metric=None: {"columns": {}},
    )
    return SimpleNamespace(
        root=tmp_path,
        native_plan=native_plan,
        supplement=supplement,
        supplement_ref=supplement_ref,
        index_path=index_path,
        artifact=artifact,
        artifact_path=artifact_path,
        entries=entries,
        report_ref=entry["report"],
        spec=spec,
        raw=raw,
    )


def test_factory_real_schema_seven_native_plus_distinct_linked_fever(bundle):
    before = Path(bundle.report_ref["path"]).read_bytes()
    plan = transfer.make_plan(
        bundle.root / "unused-output",
        "candidate",
        gate_artifacts_path=bundle.artifact_path,
        families=["independent"],
        linked_firstfit_supplements=bundle.index_path,
    )
    selected = [j for j in plan["jobs"] if j["source"] is not None]
    assert len(selected) == 8 and plan["selected_primary_cells"] == 64
    assert len(plan["jobs"]) == 10 and plan["batch_size"] == 4
    fever = next(j for j in selected if j["source"] == "fever")
    assert "registry_entry" not in fever
    assert fever["linked_firstfit"]["raw_checks"]["resume_extended_state"] is False
    assert fever["checkpoint"] == bundle.supplement["native_selected_checkpoint"]
    assert Path(bundle.report_ref["path"]).read_bytes() == before
    assert not (bundle.root / "unused-output").exists()
    assert len(plan["native_registry_files"]) == 7
    assert transfer.qualification_families(plan) == ("base", "independent")


@pytest.mark.parametrize(
    "case", ["missing", "duplicate", "wrongfamily", "initial", "factor", "model"]
)
def test_factory_rejects_incomplete_duplicate_and_changed_native_inputs(bundle, case):
    if case == "missing":
        bundle.artifact["checkpoint_registry_files"].pop()
    elif case == "duplicate":
        bundle.artifact["checkpoint_registry_files"].append(bundle.entries["fever"])
    else:
        r = bundle.artifact["checkpoint_registry_files"][0]
        entry = json.loads(Path(r["path"]).read_text())
        if case == "wrongfamily":
            entry["formulation"] = "cutoff"
        elif case == "model":
            entry["model"] = {"name": "wrong", "revision": "wrong"}
        else:
            path = (
                Path(entry["report"]["path"]).parent / "initial-gates.pt"
                if case == "initial"
                else Path(entry["selected"]["path"])
            )
            snapshot = torch.load(path, weights_only=True)
            target = next(iter(snapshot["targets"].values()))
            if case == "initial":
                target["state_dict"]["gate_logits"].add_(1)
            else:
                target["factor_reference"] = save(
                    bundle.root / "other-factor.json", {"wrong": True}
                )
            torch.save(snapshot, path)
            if case == "factor":
                entry["selected"] = ref(path)
        bundle.artifact["checkpoint_registry_files"][0] = save(Path(r["path"]), entry)
    save(bundle.artifact_path, bundle.artifact)
    with pytest.raises(ValueError):
        transfer.make_plan(
            bundle.root / "unused-output",
            "candidate",
            gate_artifacts_path=bundle.artifact_path,
            families=["independent"],
            linked_firstfit_supplements=bundle.index_path,
        )


@pytest.mark.parametrize(
    "case",
    [
        "proof-only",
        "wrongmethod",
        "model",
        "checkpoint",
        "failure",
        "role",
        "runbytes",
        "missingproof",
        "acceptance",
    ],
)
def test_linked_rejects_wrong_or_incomplete_provenance(bundle, case):
    s = copy.deepcopy(bundle.supplement)
    if case == "proof-only":
        s["own_actual_zero_update_finalization"] = s["own_actual_controlled_proof_acceptance"]
    elif case == "wrongmethod":
        s["method"] = "cutoff"
    elif case == "model":
        s["model"] = {"name": "wrong", "revision": "wrong"}
    elif case == "checkpoint":
        s["native_selected_checkpoint"] = s["native_initial_checkpoint"]
    elif case == "failure":
        report = copy.deepcopy(bundle.raw)
        report["checks"]["resume_extended_state"] = True
        s["original_native_report"] = save(bundle.root / "changed-report.json", report)
    elif case in ("role", "runbytes"):
        run = json.loads(Path(s["native_training_run_metadata"]["path"]).read_text())
        if case == "role":
            run["metadata"]["task_identity"]["fitting"] = role("fever", "assessment")
        else:
            run["extra_unbound_bytes"] = True
        s["native_training_run_metadata"] = save(bundle.root / "changed-run.json", run)
    elif case == "missingproof":
        s["own_actual_controlled_proof_acceptance"]["path"] = str(bundle.root / "missing.json")
    else:
        s["own_linked_029_acceptance"] = s["own_actual_controlled_proof_acceptance"]
    changed = save(bundle.root / "changed-supplement.json", s)
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        linked.linked(changed, bundle.native_plan, {}, {})


def test_ordinary_incomplete_report_is_not_admitted_without_explicit_link(bundle):
    entry = json.loads(Path(bundle.entries["fever"]["path"]).read_text())
    entry["report"] = bundle.report_ref
    with pytest.raises(ValueError, match="Upstream"):
        linked.ordinary(entry)


def test_legacy_jsonl_registry_path_keeps_completed_inputs_and_no_link_field(bundle):
    path = bundle.root / "ordinary.jsonl"
    path.write_text("\n".join(json.dumps(linked.read(r)) for r in bundle.entries.values()) + "\n")
    save(bundle.artifact_path, {"plan": bundle.artifact["plan"], "checkpoint_registry": ref(path)})
    plan = transfer.make_plan(
        bundle.root / "unused-output",
        "candidate",
        gate_artifacts_path=bundle.artifact_path,
        families=["independent"],
    )
    assert len([j for j in plan["jobs"] if j["source"] is not None]) == 8
    assert "linked_firstfit_supplements" not in plan
    assert "native_registry_files" not in plan
    assert all("registry_entry" in j for j in plan["jobs"] if j["source"] is not None)


@pytest.mark.parametrize("case", ["source", "runtime"])
def test_linked_requires_exact_reviewed_source_and_runtime(bundle, case):
    parent = copy.deepcopy(bundle.native_plan)
    if case == "source":
        parent["source_snapshot"] = save(bundle.root / "unreviewed-source.json", {"head": "other"})
    else:
        parent["runtime_manifest"] = save(
            bundle.root / "unreviewed-runtime.json", {"python": "other"}
        )
    seal(parent)
    with pytest.raises(ValueError, match="source|runtime"):
        linked.linked(bundle.supplement_ref, parent, {}, {})


def reparent_input(bundle):
    """Give one native record its own genuine, hash-bound canonical parent."""
    registry = bundle.artifact["checkpoint_registry_files"][1]
    entry = linked.read(registry)
    report = linked.read(entry["report"])
    parent = copy.deepcopy(bundle.native_plan)
    parent["jobs"] = [report["job"]]
    seal(parent)
    report["plan"] = parent["identity_sha256"]
    entry["report"] = save(Path(entry["report"]["path"]), report)
    run_path = Path(entry["report"]["path"]).parent / "fit/run.json"
    run = json.loads(run_path.read_text())
    run["metadata"]["task_identity"]["campaign_plan"] = parent["identity_sha256"]
    save(run_path, run)
    entry["data"] = run["metadata"]["task_identity"]
    entry["plan"] = parent["identity_sha256"]
    typed = {
        "kind": "native_registry_with_plan",
        "registry": save(Path(registry["path"]), entry),
        "plan": save(bundle.root / "actual-native-parent.json", parent),
    }
    bundle.artifact["checkpoint_registry_files"][1] = typed
    return typed, parent


def test_factory_mixed_actual_native_parents_preserves_native_identity(bundle):
    typed, parent = reparent_input(bundle)
    save(bundle.artifact_path, bundle.artifact)
    plan = transfer.make_plan(
        bundle.root / "unused-output",
        "candidate",
        gate_artifacts_path=bundle.artifact_path,
        families=["independent"],
        linked_firstfit_supplements=bundle.index_path,
    )
    job = next(j for j in plan["jobs"] if j["source"] == "hotpotqa")
    assert job["source_input"]["native_plan"] == typed["plan"]
    assert job["registry_entry"]["plan"] == parent["identity_sha256"]
    assert job["registry_entry"]["data"]["campaign_plan"] == parent["identity_sha256"]
    assert len(plan["jobs"]) == 10 and plan["selected_primary_cells"] == 64
    assert not (bundle.root / "unused-output").exists()


@pytest.mark.parametrize(
    "case",
    [
        "wrong-parent",
        "canonical",
        "planhash",
        "combined-plan",
        "model",
        "source",
        "adoption",
        "runtime",
        "numerics",
        "factor",
        "execution",
        "contract",
        "role",
        "missing-plan",
        "unknown-kind",
        "extra-field",
    ],
)
def test_factory_rejects_wrong_actual_parent_or_profile(bundle, case):
    typed, parent = reparent_input(bundle)
    if case == "wrong-parent":
        typed["plan"] = bundle.artifact["plan"]
    elif case == "planhash":
        typed["plan"]["sha256"] = "0" * 64
    elif case == "missing-plan":
        typed.pop("plan")
    elif case == "unknown-kind":
        typed["kind"] = "combined-plan"
    elif case == "extra-field":
        typed["waive_native_identity"] = True
    elif case == "role":
        entry = linked.read(typed["registry"])
        run_path = Path(entry["report"]["path"]).parent / "fit/run.json"
        run = json.loads(run_path.read_text())
        run["metadata"]["task_identity"]["selection"] = role(entry["task"], "assessment")
        save(run_path, run)
        entry["data"] = run["metadata"]["task_identity"]
        typed["registry"] = save(Path(typed["registry"]["path"]), entry)
    else:
        if case == "canonical":
            parent["identity_sha256"] = "wrong"
        elif case == "combined-plan":
            parent["jobs"] = copy.deepcopy(bundle.native_plan["jobs"])
        elif case == "model":
            parent["model"] = {"name": "wrong", "revision": "wrong"}
        elif case == "source":
            parent["source_snapshot"] = save(bundle.root / "wrong-source.json", {"head": "wrong"})
        elif case == "adoption":
            parent["reviewed_source_adoption"] = save(bundle.root / "wrong-adoption.json", {})
        elif case == "runtime":
            parent["runtime_manifest"] = save(
                bundle.root / "wrong-runtime.json", {"python": "wrong"}
            )
        elif case == "numerics":
            parent["numerics"]["dtype"] = "float16"
        elif case == "factor":
            parent["factor_configuration"] = {"wrong": True}
        elif case == "execution":
            parent["execution"]["originals_on_cpu"] = False
        else:
            parent["contract"] = save(bundle.root / "wrong-contract.json", {})
        if case != "canonical":
            seal(parent)
        typed["plan"] = save(Path(typed["plan"]["path"]), parent)
    save(bundle.artifact_path, bundle.artifact)
    with pytest.raises(ValueError):
        transfer.make_plan(
            bundle.root / "unused-output",
            "candidate",
            gate_artifacts_path=bundle.artifact_path,
            families=["independent"],
            linked_firstfit_supplements=bundle.index_path,
        )


@pytest.mark.parametrize("changed_selected", [False, True])
def test_make_plan_declares_only_exact_cutoff_step0_candidates(bundle, changed_selected):
    entries = []
    for task, registry in bundle.entries.items():
        entry = linked.read(registry)
        entry["formulation"] = "cutoff"
        entry["selection"]["step"] = 0 if task in ("hotpotqa", "bios_gender", "truthfulqa") else 54
        initial = {
            "format": "referenced-original-factors",
            "manifest": {"model": linked.MODEL},
            "targets": {
                p["module_path"]: {
                    "formulation": "cutoff",
                    "factor_reference": next(iter(bundle.spec["factors"].values())),
                    "state_dict": {"raw_cutoff": torch.tensor([0.3])},
                }
                for p in bundle.spec["targets"]
            },
        }
        initial_path = Path(entry["report"]["path"]).parent / "initial-gates.pt"
        torch.save(initial, initial_path)
        selected = copy.deepcopy(initial)
        if changed_selected and task == "hotpotqa":
            next(iter(selected["targets"].values()))["state_dict"]["raw_cutoff"].add_(1)
        selected_path = Path(entry["selected"]["path"])
        torch.save(selected, selected_path)
        entry["selected"] = ref(selected_path)
        entries.append(entry)
    path = bundle.root / "cutoff-registry.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    save(bundle.artifact_path, {"plan": bundle.artifact["plan"], "checkpoint_registry": ref(path)})
    plan = transfer.make_plan(
        bundle.root / "unused-output",
        "candidate",
        gate_artifacts_path=bundle.artifact_path,
        families=["cutoff"],
    )
    expected = {"bios_gender", "truthfulqa"} | (set() if changed_selected else {"hotpotqa"})
    assert {j["source"] for j in plan["jobs"] if "exact_state_reuse_candidate" in j} == expected
    assert len(plan["jobs"]) == 10 and plan["selected_primary_cells"] == 64
    assert all(
        j["exact_state_reuse_candidate"]["control_job"] == "cutoff-initial"
        for j in plan["jobs"]
        if "exact_state_reuse_candidate" in j
    )
