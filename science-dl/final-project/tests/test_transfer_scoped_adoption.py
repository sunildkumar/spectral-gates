"""Exercise scoped queue isolation and hash-bound reuse without model calls."""

import copy
import json

import pytest
from test_transfer_campaign import contract

import transfer_campaign as transfer
import transfer_qualification_adoption as adoption
from truthfulqa_tf import METRIC


def saved(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return transfer.reference(path)


def scoped(family="independent"):
    initial = {"path": "own-native/initial-gates.pt", "sha256": "native-initial"}
    selected = {"id": "truthfulqa-" + family, "source": "truthfulqa", "family": family}
    jobs = [{"id": "base", "source": None, "family": "base"}]
    if family != "lora":
        selected.update(initial_checkpoint=initial, initial_state_sha256="state")
        jobs.append(
            {
                "id": family + "-initial",
                "source": None,
                "family": family,
                "checkpoint": initial,
                "initial_state_sha256": "state",
            }
        )
    return {
        "source_tasks": ["truthfulqa"],
        "source_families": [family],
        "selected_primary_cells": 8,
        "lora_initial_control": None,
        "jobs": [*jobs, selected],
    }


def test_scope_limits_source_rows_and_keeps_all_destinations():
    plan = scoped()
    assert transfer.qualification_families(plan) == ("base", "independent")
    assert transfer.task_scope() == tuple(transfer.TASKS)
    assert len(transfer.destinations(*contract())) == 10
    for change in ("leak", "missing", "duplicate", "wrong_cells"):
        altered = copy.deepcopy(plan)
        if change == "leak":
            altered["jobs"][-1]["source"] = "fever"
        elif change == "missing":
            altered["jobs"].pop()
        elif change == "duplicate":
            altered["jobs"].append(copy.deepcopy(altered["jobs"][-1]))
        else:
            altered["selected_primary_cells"] = 64
        with pytest.raises(ValueError, match="scope"):
            transfer.qualification_families(altered)


@pytest.mark.parametrize("tasks", [[], ["truthfulqa", "truthfulqa"], ["unknown"]])
def test_invalid_source_scope_rejected(tasks):
    with pytest.raises(ValueError, match="scope"):
        transfer.task_scope(tasks)


def test_initial_control_requires_own_native_checkpoint_and_state():
    plan = scoped()
    plan["jobs"][1]["checkpoint"] = {"path": "historical/initial.pt", "sha256": "other"}
    with pytest.raises(ValueError, match="native source"):
        transfer.qualification_families(plan)
    plan = scoped()
    plan["jobs"][1]["initial_state_sha256"] = "different"
    with pytest.raises(ValueError, match="native source"):
        transfer.qualification_families(plan)


def test_lora_transfer_initial_is_unmeasured_even_with_native_initial():
    plan = scoped("lora")
    assert transfer.qualification_families(plan) == ("base", "lora")
    plan["lora_initial_control"] = {"native_initial": "measured"}
    with pytest.raises(ValueError, match="unmeasured/null"):
        transfer.qualification_families(plan)
    plan = scoped("lora")
    plan["jobs"].append({"id": "lora-initial", "source": None, "family": "lora"})
    with pytest.raises(ValueError, match="scope"):
        transfer.qualification_families(plan)


@pytest.fixture
def evidence(tmp_path):
    manifest, pools = contract()
    runtime = saved(
        tmp_path,
        "runtime.json",
        {"python": "3.13.1", "packages": {"peft": "0.21.0"}, "peft_sources": {"codec": "hash"}},
    )
    device = {"host": "accepted-host", "uuid": "accepted-uuid", "physical_index": 3}
    profile = {
        "batch_size": 4,
        "scorer_sha256": "accepted-scorer",
        "numerics": {"dtype": "float32", "tf32_matmul": False},
    }
    base = {"id": "base", "family": "base", "source": None}
    gate = {"id": "counterfact-independent", "family": "independent", "source": "counterfact"}
    source = {"id": "truthfulqa-independent", "family": "independent", "source": "truthfulqa"}
    old = {
        "model": {"name": "model", "revision": "pinned"},
        "contract": {"path": "contract", "sha256": "data"},
        "runtime_manifest": runtime,
        "batch_size": 4,
        "devices": [device],
        "factor_references": {"factor": "digest"},
        "audit": transfer.audit_membership(manifest, pools),
        "jobs": [base, gate, source],
    }
    old["identity_sha256"] = transfer.content_digest(old)
    old_ref = saved(tmp_path, "old-plan.json", old)
    repeat = {
        key: {"exact": True, "group_id": "first-" + key, "rows": 3}
        for key in old["audit"]["columns"]
    }
    support = {
        "plan": old["identity_sha256"],
        "job": source,
        "device": device,
        "qualification_only": False,
        "checks": {"frozen": True, "coverage": True},
        "measurement_configuration": profile,
        "repeat_fixtures": repeat,
        "columns": {key: {} for key in repeat},
    }
    support_ref = saved(tmp_path, "completed-row.json", support)
    entries = []
    for job in (base, gate):
        report = {
            **support,
            "job": job,
            "qualification_only": True,
            "device": {**device, "physical_index": 0, "uuid": "fixture-device"},
        }
        entries.append(
            {
                "family": job["family"],
                "original_plan": old_ref,
                "qualification_report": saved(tmp_path, job["id"] + ".json", report),
                "completed_device_report": support_ref,
                "capacity_qualification": None,
            }
        )
    new = {
        **old,
        **scoped(),
        "audit": transfer.audit_membership(manifest, pools, truthfulqa_primary_metric=METRIC),
    }
    new.pop("identity_sha256")
    record = {"version": 1, "target_binding": adoption.binding(new), "evidence": entries}
    new["accepted_qualification_adoption"] = saved(tmp_path, "adoption.json", record)
    return new, device, profile, record, old, support


def test_adoption_preserves_old_plan_ids_and_accepts_exact_device_evidence(evidence):
    plan, device, profile, record, old, support = evidence
    adoption.require_adoption(plan, device, profile, ("base", "independent"))
    assert support["plan"] == old["identity_sha256"]
    assert (
        record["evidence"][0]["qualification_report"]
        != record["evidence"][0]["completed_device_report"]
    )


@pytest.mark.parametrize(
    "change", ["device", "profile", "batch", "scorer", "scope", "contract", "model"]
)
def test_adoption_rejects_changed_target_or_actual_profile(evidence, change):
    plan, device, profile, *_ = evidence
    plan, device, profile = copy.deepcopy((plan, device, profile))
    if change == "device":
        device["uuid"] = "different-physical-device"
    elif change == "profile":
        profile["numerics"]["tf32_matmul"] = True
    elif change == "batch":
        profile["batch_size"] = 1
    elif change == "scorer":
        profile["scorer_sha256"] = "changed-scorer"
    elif change == "scope":
        plan["source_tasks"] = ["counterfact"]
    elif change == "contract":
        plan["contract"]["sha256"] = "other-data"
    else:
        plan["model"]["revision"] = "other-revision"
    with pytest.raises(ValueError, match="Qualification adoption"):
        adoption.require_adoption(plan, device, profile, ("base", "independent"))


@pytest.mark.parametrize(
    "change", ["strict_fail", "plan_id", "fixture", "capacity", "family", "device"]
)
def test_adoption_rejects_invalid_underlying_evidence_even_if_rehashed(tmp_path, evidence, change):
    plan, device, profile, record, _, support = copy.deepcopy(evidence)
    if change == "strict_fail":
        support["checks"]["frozen"] = False
    elif change == "plan_id":
        support["plan"] = "new-plan-id-substitution"
    elif change == "fixture":
        next(iter(support["repeat_fixtures"].values()))["exact"] = False
    elif change == "device":
        support["device"]["uuid"] = "other-uuid"
    elif change == "family":
        record["evidence"][1]["family"] = "cutoff"
    else:
        record["evidence"][0]["capacity_qualification"] = {"path": "unbound", "sha256": "changed"}
    for item in record["evidence"]:
        item["completed_device_report"] = saved(tmp_path, "altered-support.json", support)
    plan["accepted_qualification_adoption"] = saved(tmp_path, "altered-adoption.json", record)
    with pytest.raises(ValueError, match="Qualification adoption"):
        adoption.require_adoption(plan, device, profile, ("base", "independent"))


def test_scoped_transfer_cannot_fall_back_to_new_qualification():
    with pytest.raises(ValueError, match="cannot fall back"):
        transfer.require_qualification(scoped())


@pytest.mark.parametrize("family", ["independent", "lora"])
def test_scoped_native_registry_binds_selection_parent_and_own_initial(tmp_path, family):
    from dataclasses import asdict

    from gate_training import RunConfig
    from supervised_tasks import task_data
    from transfer_linked_inputs import scoped_native_file

    manifest, pools = contract()
    config = asdict(RunConfig(11, 13, 17, 0.3, "cosine", 8, 16, 132))
    job_config = dict(config)
    job_config.pop("gradient_checkpointing")  # Persisted default is False.
    job = {
        "id": "truthfulqa-" + family,
        "task": "truthfulqa",
        "formulation": family,
        "truthfulqa_primary_metric": METRIC,
        "run_config": job_config,
        "output": str(tmp_path),
    }
    parent = {
        "model": {"name": "pinned-model"},
        "contract": {},
        "runtime": "readonly-runtime",
        "runtime_manifest": {},
        "source_head": "native-source",
        "source_snapshot": {},
        "jobs": [job],
    }
    parent["identity_sha256"] = transfer.content_digest(parent)
    parent_ref = saved(tmp_path, "native-plan.json", parent)
    role = {
        "campaign_plan": parent["identity_sha256"],
        "source_head": parent["source_head"],
        "factor_configuration": {},
        "fitting": task_data(manifest, pools, "truthfulqa", "fitting").identity,
        "selection": task_data(
            manifest, pools, "truthfulqa", "selection_validation", truthfulqa_primary_metric=METRIC
        ).identity,
    }
    (tmp_path / "fit/best").mkdir(parents=True)
    selected = tmp_path / "fit/best/gates.pt"
    selected.write_bytes(b"selected-small-checkpoint")
    initial = tmp_path / "initial-gates.pt"
    initial.write_bytes(b"own-initial-small-checkpoint")
    saved(
        tmp_path,
        "fit/run.json",
        {"config": config, "metadata": {"task": "truthfulqa", "task_identity": role}},
    )
    report = {
        "status": "completed",
        "plan": parent["identity_sha256"],
        "job": job,
        "checks": {"frozen": True, "selected_reload": True},
        "selection": {"step": 117},
        "assessment_used_for_selection": False,
    }
    report_ref = saved(tmp_path, "report.json", report)
    entry = {
        "task": "truthfulqa",
        "formulation": family,
        "plan": parent["identity_sha256"],
        "model": parent["model"],
        "data": role,
        "selection": report["selection"],
        "common_transfer_assessment_measured": False,
        "report": report_ref,
        "selected": transfer.reference(selected),
    }
    entry_ref = saved(tmp_path, "registry.json", entry)
    source = scoped_native_file(entry_ref, parent_ref, parent, manifest, pools, metric=METRIC)
    if family == "independent":
        assert source["initial_checkpoint"] == transfer.reference(initial)
    else:
        assert "initial_checkpoint" not in source
    assert source["provenance"]["native_plan"] == parent_ref
    assert source["provenance"]["report"] == report_ref
    # A missing parent field means the native worker persists {}, not arbitrary factors.
    entry["data"]["factor_configuration"] = {"unexpected": "factor"}
    saved(
        tmp_path,
        "fit/run.json",
        {"config": config, "metadata": {"task": "truthfulqa", "task_identity": entry["data"]}},
    )
    bad_ref = saved(tmp_path, "registry-wrong-factors.json", entry)
    with pytest.raises(ValueError, match="role source"):
        scoped_native_file(bad_ref, parent_ref, parent, manifest, pools, metric=METRIC)
    entry["data"]["factor_configuration"] = {}
    saved(
        tmp_path,
        "fit/run.json",
        {"config": config, "metadata": {"task": "truthfulqa", "task_identity": entry["data"]}},
    )
    # Rehashing a role-incompatible registry cannot import the wrong selection.
    entry["data"]["selection"] = task_data(
        manifest, pools, "truthfulqa", "selection_validation"
    ).identity
    entry_ref = saved(tmp_path, "registry-altered.json", entry)
    with pytest.raises(ValueError, match="role/selection"):
        scoped_native_file(entry_ref, parent_ref, parent, manifest, pools, metric=METRIC)


def test_capacity_fixture_binds_declared_groups_and_completed_first_group():
    capacity = {
        "fixtures": {"column": {"groups": ["longest", "first"], "evaluation_ids": ["a", "b", "c"]}}
    }
    qualification = {
        "repeat_fixtures": {"column": {"groups": ["longest", "first"], "rows": 3, "exact": True}}
    }
    support = {"repeat_fixtures": {"column": {"group_id": "first", "rows": 1, "exact": True}}}
    adoption.require_fixture_binding(qualification, support, capacity)
    for kind in ("groups", "qualified_rows", "completed_group", "completed_rows", "coverage"):
        q, s = copy.deepcopy((qualification, support))
        if kind == "groups":
            q["repeat_fixtures"]["column"]["groups"] = ["first"]
        elif kind == "qualified_rows":
            q["repeat_fixtures"]["column"]["rows"] = 1
        elif kind == "completed_group":
            s["repeat_fixtures"]["column"]["group_id"] = "unrelated"
        elif kind == "completed_rows":
            s["repeat_fixtures"]["column"]["rows"] = 4
        else:
            s["repeat_fixtures"]["extra"] = s["repeat_fixtures"]["column"]
        with pytest.raises(ValueError, match="capacity fixture"):
            adoption.require_fixture_binding(q, s, capacity)
