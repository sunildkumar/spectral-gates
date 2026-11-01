"""Verify native work counts and reuse lineage without scoring a model."""

import copy
import json

import pytest

import summarize_transfer as r


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return r.reference(path)


def fixture(tmp_path):
    control = {
        "id": "cutoff-initial",
        "family": "cutoff",
        "source": None,
        "checkpoint": {"sha256": "control"},
    }
    job = {
        "id": "hotpotqa-cutoff",
        "family": "cutoff",
        "source": "hotpotqa",
        "registry_entry": {"selection": {"step": 0}},
        "exact_state_reuse_candidate": {
            "control_job": "cutoff-initial",
            "control_checkpoint": control["checkpoint"],
            "small_checkpoint_state_sha256": "3" * 64,
        },
    }
    plan = {
        "identity_sha256": "p" * 64,
        "artifact_root": str(tmp_path),
        "audit": {"columns": {"a": {}, "b": {}}},
        "source_snapshot": {"sha256": "source"},
        "runtime_manifest": {"sha256": "runtime"},
        "contract": {"sha256": "contract"},
        "model_spec": {"sha256": "model"},
        "execution": {"numerics": "fp32"},
        "jobs": [control, job],
        "model": {
            "name": "Qwen/Qwen3-4B-Base",
            "revision": "906bfd4b4dc7f14ee4320094d8b41684abff8539",
        },
        "devices": [{"uuid": "fixtureGPU0"}],
        "capacity_device": {"uuid": "fixtureGPU0"},
        "capacity_measurement_configuration": {"batch": 4, "model": "fixture"},
    }
    context = {
        "source_snapshot": plan["source_snapshot"],
        "runtime_manifest": plan["runtime_manifest"],
        "contract": plan["contract"],
        "model_spec": plan["model_spec"],
        "execution": plan["execution"],
        "audit_sha256": r.content_digest(plan["audit"]),
    }
    refs = {
        key: write(
            tmp_path / "runs/cutoff-initial" / (key + ".json"), {"identity": key, "fixture": True}
        )
        for key in ["a", "b"]
    }
    source = {
        "plan": plan["identity_sha256"],
        "job": control,
        "qualification_only": False,
        "columns": refs,
        "device": {"uuid": "fixtureGPU0"},
        "measurement_configuration": {"batch": 4, "model": "fixture"},
        "evaluation_context": context,
        "checks": {
            "all_state_unchanged": True,
            "original_restored": True,
            "complete_columns": True,
        },
        "state_before_sha256": "1" * 64,
        "state_after_sha256": "1" * 64,
        "original_backbone_sha256": "2" * 64,
        "repeat_fixtures": {"a": [1, 1], "b": [2, 2]},
        "seconds": 42.0,
        "evaluation_work": {
            "mode": "full_columns_performed",
            "repeat_fixture_evaluate_calls": 4,
            "full_columns_performed": ["a", "b"],
            "full_columns_reused": [],
            "full_column_evaluate_calls": 2,
            "reused_control_report": None,
            "reused_column_refs": {},
        },
    }
    source_ref = write(tmp_path / "runs/cutoff-initial/report.json", source)
    report = copy.deepcopy(source)
    report["job"] = job
    report["seconds"] = 12.0
    report["evaluation_work"] = {
        "mode": "full_columns_reused",
        "repeat_fixture_evaluate_calls": 4,
        "full_columns_performed": [],
        "full_columns_reused": ["a", "b"],
        "full_column_evaluate_calls": 0,
        "reused_control_report": source_ref,
        "reused_column_refs": refs,
    }
    return plan, job, report, source


def test_legacy_counts_stay_unreported_not_zero(tmp_path):
    plan, job, report, _ = fixture(tmp_path)
    report.pop("evaluation_work")
    assert r.evaluation_work_evidence(plan, job, report) == {
        "mode": "unreported_legacy",
        "performed_calls": None,
        "reuse_lineage_verified": None,
    }


def test_performed_control_preserves_native_counts(tmp_path):
    plan, _, _, source = fixture(tmp_path)
    original = copy.deepcopy(source)
    evidence = r.evaluation_work_evidence(plan, source["job"], source)
    assert evidence["mode"] == "full_columns_performed"
    assert evidence["native"]["full_column_evaluate_calls"] == 2
    assert source == original


def test_reused_columns_have_zero_new_calls_but_retain_driver_time(tmp_path):
    plan, job, report, _ = fixture(tmp_path)
    original = copy.deepcopy(report)
    result = r.evaluation_work_evidence(plan, job, report)
    assert result["reuse_lineage_verified"] is True
    assert result["native"]["full_column_evaluate_calls"] == 0
    assert result["native"]["repeat_fixture_evaluate_calls"] == 4
    assert report == original and report["seconds"] == 12.0


@pytest.mark.parametrize(
    "damage",
    [
        "unknown_mode",
        "bool_count",
        "full_count",
        "fixture_count",
        "missing_column",
        "duplicate_column",
        "wrong_family",
        "control_as_selected",
        "wrong_state",
        "empty_state",
        "wrong_plan",
        "qualification",
        "failed_check",
        "missing_required_check",
        "changed_context",
        "missing_fresh_fixture",
        "wrong_source_path",
        "missing_source",
        "foreign_source_plan",
        "foreign_source_job",
        "source_reused",
        "source_unreported",
        "source_bad_count",
        "source_state",
        "source_backbone",
        "source_UUID",
        "source_profile",
        "source_context",
        "source_fixtures",
        "changed_reused_refs",
        "changed_current_refs",
        "outside_control_result",
    ],
)
def test_rehashed_bad_work_or_lineage_rejects(tmp_path, damage):
    plan, job, report, source = fixture(tmp_path)
    work = report["evaluation_work"]
    if damage == "unknown_mode":
        work["mode"] = "performed_or_reused"
    elif damage == "bool_count":
        work["full_column_evaluate_calls"] = False
    elif damage == "full_count":
        work["full_column_evaluate_calls"] = 2
    elif damage == "fixture_count":
        work["repeat_fixture_evaluate_calls"] = 0
    elif damage == "missing_column":
        work["full_columns_reused"] = ["a"]
    elif damage == "duplicate_column":
        work["full_columns_reused"] = ["a", "a", "b"]
    elif damage == "wrong_family":
        job["family"] = "lora"
        report["job"] = job
    elif damage == "control_as_selected":
        job["source"] = None
        report["job"] = job
    elif damage == "wrong_state":
        report["state_after_sha256"] = "3" * 64
    elif damage == "empty_state":
        report["state_before_sha256"] = report["state_after_sha256"] = ""
    elif damage == "wrong_plan":
        report["plan"] = "other"
    elif damage == "qualification":
        report["qualification_only"] = True
    elif damage == "failed_check":
        report["checks"]["complete_columns"] = False
    elif damage == "missing_required_check":
        report["checks"].pop("original_restored")
    elif damage == "changed_context":
        report["evaluation_context"]["audit_sha256"] = "other"
    elif damage == "missing_fresh_fixture":
        report["repeat_fixtures"].pop("a")
    elif damage == "foreign_source_plan":
        source["plan"] = "other"
    elif damage == "foreign_source_job":
        source["job"] = job
    elif damage == "source_reused":
        source["evaluation_work"]["mode"] = "full_columns_reused"
    elif damage == "source_unreported":
        source.pop("evaluation_work")
    elif damage == "source_bad_count":
        source["evaluation_work"]["full_column_evaluate_calls"] = 0
    elif damage == "source_state":
        source["state_before_sha256"] = source["state_after_sha256"] = "3" * 64
    elif damage == "source_backbone":
        source["original_backbone_sha256"] = "3" * 64
    elif damage == "source_UUID":
        source["device"]["uuid"] = "other"
    elif damage == "source_profile":
        source["measurement_configuration"]["batch"] = 1
    elif damage == "source_context":
        source["evaluation_context"]["source_snapshot"] = {"sha256": "other"}
    elif damage == "source_fixtures":
        source["repeat_fixtures"]["a"] = [3, 3]
    elif damage == "changed_reused_refs":
        work["reused_column_refs"] = {}
    elif damage == "changed_current_refs":
        report["columns"] = {"a": source["columns"]["b"], "b": source["columns"]["a"]}
    elif damage == "outside_control_result":
        source["columns"]["a"] = write(tmp_path / "other/a.json", {"fixture": True})
    source_path = tmp_path / "runs/cutoff-initial/report.json"
    if damage == "wrong_source_path":
        source_path = tmp_path / "runs/base/report.json"
    work["reused_control_report"] = write(source_path, source)
    if damage == "missing_source":
        source_path.unlink()
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        r.evaluation_work_evidence(plan, job, report)


@pytest.mark.parametrize("task", ["hotpotqa", "bios_gender", "truthfulqa"])
def test_only_three_declared_step_zero_tasks_reuse(tmp_path, task):
    plan, job, report, _ = fixture(tmp_path)
    job["source"] = task
    assert r.evaluation_work_evidence(plan, job, report)["reuse_lineage_verified"] is True


@pytest.mark.parametrize(
    "damage",
    [
        "undeclared",
        "null_candidate",
        "nonzero",
        "bool_step",
        "missing_selection",
        "wrong_task",
        "wrong_model",
        "wrong_revision",
        "wrong_control_job",
        "wrong_control_checkpoint",
        "changed_plan_job",
        "duplicate_plan_job",
        "other_device",
        "multiple_devices",
        "other_capacity_device",
        "other_profile",
        "shared_foreign_device",
        "shared_foreign_profile",
    ],
)
def test_worker_ineligible_reuse_rejected_even_with_matching_state(tmp_path, damage):
    plan, job, report, source = fixture(tmp_path)
    if damage == "undeclared":
        job.pop("exact_state_reuse_candidate")
    elif damage == "null_candidate":
        job["exact_state_reuse_candidate"] = None
    elif damage == "nonzero":
        job["registry_entry"]["selection"]["step"] = 54
    elif damage == "bool_step":
        job["registry_entry"]["selection"]["step"] = False
    elif damage == "missing_selection":
        job["registry_entry"].pop("selection")
    elif damage == "wrong_task":
        job["source"] = "fever"
    elif damage == "wrong_model":
        plan["model"]["name"] = "Qwen/Qwen3-0.6B-Base"
    elif damage == "wrong_revision":
        plan["model"]["revision"] = "other"
    elif damage == "wrong_control_job":
        job["exact_state_reuse_candidate"]["control_job"] = "independent-initial"
    elif damage == "wrong_control_checkpoint":
        job["exact_state_reuse_candidate"]["control_checkpoint"] = {"sha256": "other"}
    elif damage == "changed_plan_job":
        plan["jobs"][-1] = {**job, "checkpoint": {"sha256": "other"}}
    elif damage == "duplicate_plan_job":
        plan["jobs"].append(copy.deepcopy(job))
    elif damage == "other_device":
        plan["devices"] = [{"uuid": "other"}]
    elif damage == "multiple_devices":
        plan["devices"].append({"uuid": "other"})
    elif damage == "other_capacity_device":
        plan["capacity_device"] = {"uuid": "other"}
    elif damage == "other_profile":
        plan["capacity_measurement_configuration"]["batch"] = 1
    elif damage == "shared_foreign_device":
        report["device"] = source["device"] = {"uuid": "other"}
    elif damage == "shared_foreign_profile":
        report["measurement_configuration"] = source["measurement_configuration"] = {"batch": 1}
    report["evaluation_work"]["reused_control_report"] = write(
        tmp_path / "runs/cutoff-initial/report.json", source
    )
    with pytest.raises(ValueError):
        r.evaluation_work_evidence(plan, job, report)
