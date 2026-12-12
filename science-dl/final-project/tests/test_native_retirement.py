"""Focused native receipt schema tests; no model/checkpoint/scoring execution."""

import copy
import json
import os
from pathlib import Path

import pytest
from test_campaign_contexts import sign, write
from test_replacement_admission import replacement_fixture

import summarize_supervised_campaign as r


def fixture(tmp_path, monkeypatch, *, aggregate=False, nested=False, alias="plan_sha256"):
    value, row, actual, job = replacement_fixture(tmp_path)
    declared = r.read(r.checked(row["declared_plan"]))
    parent_ref = row["declared_plan"]
    parent = declared
    before = {
        "plan": parent["identity_sha256"],
        "jobs": {
            j["id"]: {"status": "queued", "device": j["device"], "output": j["output"]}
            for j in parent["jobs"]
        },
    }
    after = copy.deepcopy(before)
    retired = after["jobs"][job["id"]]
    retired["status"] = "superseded"
    if nested:
        retired["superseded_by"] = {
            "plan": row["actual_plan"]["path"],
            "identity": actual["identity_sha256"],
            "output": job["output"],
        }
    else:
        retired.update(
            replacement_plan=row["actual_plan"]["path"],
            replacement_identity=actual["identity_sha256"],
        )
    review = write(
        tmp_path / "native/review.json",
        {
            "plan": row["actual_plan"],
            "identity": actual["identity_sha256"],
            "checks": {"exact": True},
            "state": "PASS exact fixture",
        },
    )
    mapping = {
        "queue": str(Path(parent_ref["path"]).parent / "queue.json"),
        "before": before,
        "after": after,
    }
    retirement = (
        {"review029": review, "mappings": [mapping]}
        if aggregate
        else {**mapping, "review029": review}
    )
    retirement_ref = write(tmp_path / "native/retirement.json", retirement)
    raw = {
        "pid": 123,
        "device": job["device"],
        "host": job["device"]["host"],
        "identity_sha256": actual["identity_sha256"],
        alias: row["actual_plan"] if alias == "plan" else row["actual_plan"]["sha256"],
        "review029": review,
        "supersession_receipt_sha256": retirement_ref["sha256"],
    }
    admission = write(tmp_path / "native/admission.json", raw)
    binding = {
        "kind": "native-applied-retirement-chain-v1-PROPOSED",
        "task": job["task"],
        "method": job["formulation"],
        "job": job["id"],
        "declared_plan": row["declared_plan"],
        "actual_plan": row["actual_plan"],
        "actual_identity": actual["identity_sha256"],
        "admission": admission,
        "retirement": retirement_ref,
        "retirement_parent_plans": [parent_ref],
        "exact_plan_review": review,
        "source_adoption": None,
    }
    for key in [
        "resource_binding",
        "native_resource_binding",
        "active_FC0_descendant_supersession",
    ]:
        row.pop(key)
    row["native_retirement_binding"] = write(tmp_path / "native/binding.json", binding)
    monkeypatch.setattr(
        r,
        "NATIVE_RETIREMENT_CHAIN_INPUTS",
        {(job["task"], job["formulation"]): row["native_retirement_binding"]["sha256"]},
    )
    return value, row, declared, actual, job, binding, raw, retirement


def rebind(row, job, binding, raw, retirement, monkeypatch):
    binding["retirement"] = write(Path(binding["retirement"]["path"]), retirement)
    for key in ["supersession_receipt_sha256", "supersession_sha256"]:
        if key in raw:
            raw[key] = binding["retirement"]["sha256"]
    if "supersession" in raw:
        raw["supersession"] = binding["retirement"]
    binding["admission"] = write(Path(binding["admission"]["path"]), raw)
    row["native_retirement_binding"] = write(
        Path(row["native_retirement_binding"]["path"]), binding
    )
    monkeypatch.setattr(
        r,
        "NATIVE_RETIREMENT_CHAIN_INPUTS",
        {(job["task"], job["formulation"]): row["native_retirement_binding"]["sha256"]},
    )


@pytest.mark.parametrize(
    "aggregate,nested,alias",
    [(False, False, "plan"), (False, True, "plan_sha256"), (True, True, "plan")],
)
def test_native_schema_resolves_only_applied_retirement(
    tmp_path, monkeypatch, aggregate, nested, alias
):
    value, row, declared, actual, job, *_ = fixture(
        tmp_path, monkeypatch, aggregate=aggregate, nested=nested, alias=alias
    )
    result = r.native_retirement_chain(row, declared, actual, job)
    assert result["applied_retirements"] == 1
    assert result["legacy_pool_guard_waived"] is False
    _, contexts, metadata, _, retired = r.context_map_inputs(write(tmp_path / "map.json", value))
    assert len(contexts) == 24 and len(retired) == 1
    assert metadata[job["id"]]["verified_admission"] == result


@pytest.mark.parametrize(
    "damage",
    [
        "pid_missing",
        "pid_bool",
        "pid_zero",
        "wrong_host",
        "wrong_uuid",
        "wrong_identity",
        "wrong_plan_alias",
        "wrong_review_alias",
        "wrong_supersession_alias",
        "no_plan",
        "no_review",
        "no_retirement_ref",
        "wrong_binding_job",
        "wrong_declared_ref",
        "wrong_actual_ref",
        "wrong_binding_identity",
        "wrong_kind",
        "wrong_review_checks",
        "wrong_review_status",
        "missing_retirement_review",
        "empty_review_checks",
        "wrong_review_plan",
        "wrong_review_identity",
        "missing_parent",
        "duplicate_parent",
        "queue_alias",
        "before_identity",
        "after_identity",
        "missing_job",
        "extra_job",
        "other_changed",
        "started",
        "old_output",
        "changed_device",
        "not_retired",
        "wrong_nested_plan",
        "wrong_nested_identity",
        "wrong_nested_output",
        "no_replacement",
        "conflicting_flat_alias",
        "parent_science",
        "parent_output_exists",
    ],
)
def test_native_schema_guards_reject_rehashed_tampering(tmp_path, monkeypatch, damage):
    _, row, declared, actual, job, binding, raw, retirement = fixture(
        tmp_path, monkeypatch, aggregate=True, nested=True
    )
    mapping = retirement["mappings"][0]
    before, after = mapping["before"], mapping["after"]
    status = after["jobs"][job["id"]]
    if damage == "pid_missing":
        raw.pop("pid")
    elif damage == "pid_bool":
        raw["pid"] = True
    elif damage == "pid_zero":
        raw["pid"] = 0
    elif damage == "wrong_host":
        raw["host"] = "other"
    elif damage == "wrong_uuid":
        raw["device"] = {**raw["device"], "uuid": "other"}
    elif damage == "wrong_identity":
        raw["identity_sha256"] = "other"
    elif damage == "wrong_plan_alias":
        raw["plan"] = {"path": "other", "sha256": "other"}
    elif damage == "wrong_review_alias":
        raw["review029_sha256"] = "other"
    elif damage == "wrong_supersession_alias":
        raw["supersession"] = {"path": "other", "sha256": "other"}
    elif damage == "no_plan":
        raw.pop("plan_sha256")
    elif damage == "no_review":
        raw.pop("review029")
    elif damage == "no_retirement_ref":
        raw.pop("supersession_receipt_sha256")
    elif damage == "wrong_binding_job":
        binding["job"] = "other"
    elif damage == "wrong_declared_ref":
        binding["declared_plan"] = row["actual_plan"]
    elif damage == "wrong_actual_ref":
        binding["actual_plan"] = row["declared_plan"]
    elif damage == "wrong_binding_identity":
        binding["actual_identity"] = "other"
    elif damage == "wrong_kind":
        binding["kind"] = "retained_queued_ancestor"
    elif damage.startswith("wrong_review_"):
        review = r.read(r.checked(binding["exact_plan_review"]))
        if damage == "wrong_review_checks":
            review["checks"]["exact"] = False
        if damage == "wrong_review_status":
            review["state"] = "HOLD fixture"
        if damage == "wrong_review_plan":
            review["plan"] = row["declared_plan"]
        if damage == "wrong_review_identity":
            review["identity"] = "other"
        binding["exact_plan_review"] = write(Path(binding["exact_plan_review"]["path"]), review)
        raw["review029"] = retirement["review029"] = binding["exact_plan_review"]
    elif damage == "missing_retirement_review":
        retirement.pop("review029")
    elif damage == "empty_review_checks":
        review = r.read(r.checked(binding["exact_plan_review"]))
        review["checks"] = {}
        binding["exact_plan_review"] = write(Path(binding["exact_plan_review"]["path"]), review)
        raw["review029"] = retirement["review029"] = binding["exact_plan_review"]
    elif damage == "missing_parent":
        binding["retirement_parent_plans"] = []
    elif damage == "duplicate_parent":
        binding["retirement_parent_plans"] *= 2
    elif damage == "queue_alias":
        mapping["queue"] = str(tmp_path / "other/queue.json")
    elif damage == "before_identity":
        before["plan"] = "other"
    elif damage == "after_identity":
        after["plan"] = "other"
    elif damage == "missing_job":
        after["jobs"].pop(job["id"])
    elif damage == "extra_job":
        before["jobs"]["extra"] = after["jobs"]["extra"] = {}
    elif damage == "other_changed":
        after["jobs"][next(k for k in after["jobs"] if k != job["id"])]["status"] = "running"
    elif damage == "started":
        before["jobs"][job["id"]]["status"] = "running"
    elif damage == "old_output":
        status["output"] = job["output"]
    elif damage == "changed_device":
        status["device"] = {"uuid": "other"}
    elif damage == "not_retired":
        status["status"] = "queued"
    elif damage.startswith("wrong_nested_"):
        status["superseded_by"][damage.removeprefix("wrong_nested_")] = "other"
    elif damage == "no_replacement":
        status.pop("superseded_by")
    elif damage == "conflicting_flat_alias":
        status.update(replacement_plan="other", replacement_identity=actual["identity_sha256"])
    elif damage == "parent_science":
        parent = r.read(r.checked(binding["retirement_parent_plans"][0]))
        parent["jobs"][0]["run_config"]["seed"] += 1
        binding["retirement_parent_plans"][0] = sign(tmp_path / "other-parent/plan.json", parent)
        mapping["queue"] = str(tmp_path / "other-parent/queue.json")
        before["plan"] = after["plan"] = parent["identity_sha256"]
    elif damage == "parent_output_exists":
        Path(before["jobs"][job["id"]]["output"]).mkdir(parents=True)
    rebind(row, job, binding, raw, retirement, monkeypatch)
    if damage == "wrong_supersession_alias":
        raw["supersession"] = {"path": "other", "sha256": "other"}
        binding["admission"] = write(Path(binding["admission"]["path"]), raw)
        row["native_retirement_binding"] = write(
            Path(row["native_retirement_binding"]["path"]), binding
        )
        monkeypatch.setattr(
            r,
            "NATIVE_RETIREMENT_CHAIN_INPUTS",
            {(job["task"], job["formulation"]): row["native_retirement_binding"]["sha256"]},
        )
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        r.native_retirement_chain(row, declared, actual, job)


def test_unreviewed_binding_rejected(tmp_path, monkeypatch):
    _, row, declared, actual, job, *_ = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(r, "NATIVE_RETIREMENT_CHAIN_INPUTS", {})
    with pytest.raises(ValueError, match="Unreviewed"):
        r.native_retirement_chain(row, declared, actual, job)


def test_missing_applied_retirement_cannot_be_relabelled_as_queued_exclusion(tmp_path, monkeypatch):
    _, row, declared, actual, job, binding, raw, retirement = fixture(tmp_path, monkeypatch)
    before = retirement["before"]
    retirement["after"] = copy.deepcopy(before)
    rebind(row, job, binding, raw, retirement, monkeypatch)
    with pytest.raises(ValueError):
        r.native_retirement_chain(row, declared, actual, job)


def test_native_binding_conflicts_with_existing_resource_binding(tmp_path, monkeypatch):
    value, row, *_ = fixture(tmp_path, monkeypatch)
    row["resource_binding"] = row["native_retirement_binding"]
    with pytest.raises(ValueError, match="Conflicting"):
        r.context_map_inputs(write(tmp_path / "map.json", value))


def test_outside_pool_requires_exact_qualified_hardware(tmp_path, monkeypatch):
    _, row, declared, actual, job, binding, raw, retirement = fixture(tmp_path, monkeypatch)
    declared = copy.deepcopy(declared)
    declared["devices"] = []
    row["declared_plan"] = sign(tmp_path / "outside-declared/plan.json", declared)
    binding["declared_plan"] = row["declared_plan"]
    rebind(row, job, binding, raw, retirement, monkeypatch)
    with pytest.raises((ValueError, KeyError)):
        r.native_retirement_chain(row, declared, actual, job)


@pytest.mark.skipif(
    not os.environ.get("NYU_4B_EVIDENCE_ROOT"),
    reason="Actual native chain metadata NOT VALIDATED: set NYU_4B_EVIDENCE_ROOT to opt in",
)
def test_real_five_applied_bindings_and_existing_three_views_metadata_only():
    evidence_root = Path(os.environ["NYU_4B_EVIDENCE_ROOT"])
    if not evidence_root.is_dir():
        pytest.fail("Explicit native evidence root does not exist", pytrace=False)
    root = evidence_root / "reporting-preparation/4B-actual24-native-admission-chains-r2"
    declaration = json.loads((root / "context-map-PROPOSED-NOT-EXECUTABLE.json").read_text())
    applied = existing = 0
    for row in declaration["rows"]:
        if not row.get("native_retirement_binding") and not row.get("resource_binding"):
            continue
        declared = r.read(r.checked(row["declared_plan"]))
        actual = r.read(r.checked(row["actual_plan"]))
        job = next(j for j in actual["jobs"] if j["id"] == row["declared_job_id"])
        if row.get("native_retirement_binding"):
            evidence = r.native_retirement_chain(
                row, declared, actual, job, source_adoption=declaration["source_adoption"]
            )
            assert evidence["applied_retirements"] in (1, 2)
            applied += 1
        else:
            assert r.admission_schema_view(
                row, actual, job, source_adoption=declaration["source_adoption"]
            )["raw"]
            existing += 1
    assert (applied, existing) == (5, 3)
