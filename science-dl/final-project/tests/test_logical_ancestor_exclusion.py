"""Exercise logical exclusions using synthetic authority and native-admission fixtures."""

import copy
from pathlib import Path

import pytest
from test_campaign_contexts import map_fixture, sign, write

import summarize_supervised_campaign as r


def fixture(tmp_path, monkeypatch, outside=False):
    mapping, original = map_fixture(tmp_path / "SYNTHETIC")
    parents = dict(zip(r.SUPPORTED_FAMILIES, original, strict=True))
    actuals = {}
    release_ref = None
    if outside:
        qualified_device = {
            "host": "SYNTHETIC-FC0",
            "physical_index": 0,
            "uuid": "SYNTHETIC-qualified-UUID",
            "model": "SYNTHETIC-GPU",
        }
        qualification = write(
            tmp_path / "SYNTHETIC-qualification-plan.json",
            {"model": original[0]["model"], "model_spec": original[0]["model_spec"]},
        )
        release_ref = write(
            tmp_path / "SYNTHETIC-hardware-release.json",
            {
                "method": "cutoff",
                "qualification_plan": qualification,
                "qualification_report": write(tmp_path / "SYNTHETIC-qualification-report.json", {}),
                "actual_verdict": write(tmp_path / "SYNTHETIC-qualification-verdict.json", {}),
                "qualified_resource": qualified_device,
                "runtime": "SYNTHETIC-runtime",
                "runtime_manifest": original[0]["runtime_manifest"],
            },
        )
        monkeypatch.setattr(r, "ANCESTOR_EXCLUSION_FC0_RELEASE", release_ref["sha256"])
    for family, parent in parents.items():
        actual = copy.deepcopy(parent)
        folder = tmp_path / "SYNTHETIC-actual" / family
        actual["artifact_root"] = str(folder)
        for job in actual["jobs"]:
            job["output"] = str(folder / "fit" / job["task"])
        if outside and family == "cutoff":
            actual["devices"] = [qualified_device]
            actual["runtime"] = "SYNTHETIC-runtime"
            actual["pilot_hardware_qualification_review"] = release_ref
            for job in actual["jobs"]:
                job["device"] = qualified_device
                job["review"] = {"qualification_review": release_ref}
        actual_ref = sign(folder / "plan.json", actual)
        write(
            folder / "queue.json",
            {
                "plan": actual["identity_sha256"],
                "jobs": {
                    j["id"]: {"status": "queued", "output": j["output"], "device": j["device"]}
                    for j in actual["jobs"]
                },
            },
        )
        actuals[family] = actual, actual_ref
    prep = write(tmp_path / "SYNTHETIC-lineage.json", {"scope": "SYNTHETIC fixture only"})
    cases = []
    for row in mapping["rows"]:
        if (row["task"], row["method"]) not in r.ANCESTOR_EXCLUSION_PAIRS:
            continue
        actual, actual_ref = actuals[row["method"]]
        job = next(j for j in actual["jobs"] if j["id"] == row["declared_job_id"])
        row.update(
            actual_plan=actual_ref,
            actual_identity=actual["identity_sha256"],
            actual_output=job["output"],
        )
        raw = {
            "pid": 123,
            "host": job["device"]["host"],
            "uuid": job["device"]["uuid"],
            "worker_index": 0,
            "plan_sha256": actual_ref["sha256"],
        }
        native = write(tmp_path / "SYNTHETIC-native" / (job["id"] + ".json"), raw)
        cases.append(
            {
                "task": row["task"],
                "method": row["method"],
                "job": job["id"],
                "declared_plan": row["declared_plan"],
                "actual_plan": actual_ref,
                "actual_identity": actual["identity_sha256"],
                "actual_output": job["output"],
                "native_launch": native,
                "native_preparation_or_029_lineage_review": prep,
                "retained_unexecuted_ancestors": [row["declared_plan"]],
                "applied_retirement_receipt": None,
            }
        )
    for task, method in [("counterfact", "cutoff"), ("counterfact", "lora")]:
        case = next(x for x in cases if (x["task"], x["method"]) == (task, method))
        extra = copy.deepcopy(parents[method])
        folder = tmp_path / "SYNTHETIC-retained" / method
        extra["artifact_root"] = str(folder)
        for job in extra["jobs"]:
            job["output"] = str(folder / "fit" / job["task"])
        extra_ref = sign(folder / "plan.json", extra)
        write(
            folder / "queue.json",
            {
                "plan": extra["identity_sha256"],
                "jobs": {
                    j["id"]: {"status": "queued", "output": j["output"], "device": j["device"]}
                    for j in extra["jobs"]
                },
            },
        )
        case["retained_unexecuted_ancestors"].append(extra_ref)
    case_ref = write(tmp_path / "SYNTHETIC-cases.json", {"cases": cases})
    review = {
        "reviewer": "029 SYNTHETIC",
        "state": "PASS SYNTHETIC only",
        "proposal": case_ref,
        "case_list_canonical_sha256": r.digest(cases),
        "reviewed_exact_scope": {
            "cases": 10,
            "retained_queue_representations": 12,
            "case_membership": [[c["task"], c["method"]] for c in cases],
        },
        "actual_reporting_collection_or_publication_approved": False,
    }
    review_ref = write(tmp_path / "SYNTHETIC-review.json", review)
    authority = {
        "kind": "explicit-root029-unexecuted-ancestor-reporting-exclusion-v1",
        "reporting_exclusion_authorized": True,
        "native_queue_status": "queued",
        "applied_retirement": False,
        "new_launch_authority": False,
        "fit_completion_authority": False,
        "source_parser_adoption": False,
        "actual_collection_authority": False,
        "publication_authority": False,
        "proposal": case_ref,
        "case_list_canonical_sha256": r.digest(cases),
        "actual029_review": review_ref,
        "source_adoption": None,
        "cases": cases,
        "case_count": 10,
        "retained_representation_count": 12,
    }
    if release_ref:
        authority["hardware_release"] = release_ref
    data = {
        "mapping": mapping,
        "parents": parents,
        "actuals": actuals,
        "cases": cases,
        "review": review,
        "authority": authority,
        "tmp": tmp_path,
    }
    seal(data, monkeypatch)
    return data


def seal(data, monkeypatch):
    """Refresh toy trust anchors so negative cases exercise semantic guards too."""
    tmp, cases, authority, review = data["tmp"], data["cases"], data["authority"], data["review"]
    proposal_ref = write(tmp / "SYNTHETIC-cases.json", {"cases": cases})
    case_hash = r.digest(cases)
    review.update(proposal=proposal_ref, case_list_canonical_sha256=case_hash)
    authority.update(
        proposal=proposal_ref,
        case_list_canonical_sha256=case_hash,
        actual029_review=write(tmp / "SYNTHETIC-review.json", review),
    )
    authority_ref = write(tmp / "SYNTHETIC-authority.json", authority)
    for row in data["mapping"]["rows"]:
        if (row["task"], row["method"]) in r.ANCESTOR_EXCLUSION_PAIRS:
            row["ancestor_exclusion_authority"] = authority_ref
    monkeypatch.setattr(
        r, "ANCESTOR_EXCLUSION_REVIEW_SHA256", authority["actual029_review"]["sha256"]
    )
    monkeypatch.setattr(r, "ANCESTOR_EXCLUSION_PROPOSAL_SHA256", proposal_ref["sha256"])
    monkeypatch.setattr(r, "ANCESTOR_EXCLUSION_CASES_SHA256", case_hash)
    monkeypatch.setattr(r, "REVIEWED_ANCESTOR_EXCLUSION_AUTHORITY", authority_ref["sha256"])


def selected(data, pair=("counterfact", "independent")):
    row = next(x for x in data["mapping"]["rows"] if (x["task"], x["method"]) == pair)
    case = next(x for x in data["cases"] if (x["task"], x["method"]) == pair)
    declared = r.read(r.checked(row["declared_plan"]))
    actual = r.read(r.checked(row["actual_plan"]))
    job = next(j for j in actual["jobs"] if j["id"] == row["declared_job_id"])
    return row, case, declared, actual, job


def resolve(data, pair=("counterfact", "independent")):
    row, _, declared, actual, job = selected(data, pair)
    return r.logical_ancestor_exclusion(
        row, declared, actual, job, source_adoption=data["mapping"].get("source_adoption")
    )


def test_actual_authority_branch_requires_explicit_exact_receipt():
    assert (
        r.REVIEWED_ANCESTOR_EXCLUSION_AUTHORITY
        == "b8e0074b10e708b915f495a6c6016a30f0ebd92cb85d6c0f6cbfa27e7685424a"
    )
    with pytest.raises(ValueError, match="unsealed or unreviewed"):
        r.logical_ancestor_exclusion(
            {"ancestor_exclusion_authority": {"path": "DO-NOT-READ", "sha256": "0" * 64}},
            {},
            {},
            {},
        )


@pytest.mark.parametrize("outside", [False, True])
def test_synthetic_ten_case_contexts_preserve_queues_and_distinct_provenance(
    tmp_path, monkeypatch, outside
):
    data = fixture(tmp_path, monkeypatch, outside=outside)
    queues = {p: p.read_bytes() for p in tmp_path.glob("SYNTHETIC/*/queue.json")}
    _, contexts, metadata, _, retired = r.context_map_inputs(
        write(tmp_path / "SYNTHETIC-map.json", data["mapping"])
    )
    assert len(contexts) == 24
    assert retired == []
    logical = [x["verified_admission"] for x in metadata.values() if x["verified_admission"]]
    assert len(logical) == 10
    assert all(
        x["applied_retirements"] == 0
        and x["native_queues_modified"] is False
        and x["publication_or_execution_authority"] is False
        for x in logical
    )
    assert sum(x["outside_pool"] for x in logical) == (2 if outside else 0)
    assert all(
        a["native_status"] == "queued" for x in logical for a in x["retained_unexecuted_ancestors"]
    )
    assert all(p.read_bytes() == original for p, original in queues.items())


def test_synthetic_pending_summary_exports_exclusions_without_retirement_or_cost(
    tmp_path, monkeypatch
):
    data = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        r, "expected_geometry", lambda plan: ({family: 1 for family in r.SUPPORTED_FAMILIES}, [])
    )
    index = write(
        tmp_path / "SYNTHETIC-index.json",
        {"artifacts": {"baseline-plan.json": write(tmp_path / "SYNTHETIC-baseline.json", {})}},
    )
    summary = r.collect(
        data["mapping"]["rows"][0]["declared_plan"]["path"],
        index["path"],
        context_map=write(tmp_path / "SYNTHETIC-map.json", data["mapping"]),
        repetitions=5,
    )
    assert len(summary["logical_reporting_exclusions"]) == 10
    assert summary["superseded_queued_resource_entries"] == []
    assert summary["completed"] == [] and len(summary["pending"]) == 24
    assert summary["cost"]["included_measured_driver_seconds"] == 0
    assert summary["cost"]["coverage"]["is_complete_campaign_cost"] is False


@pytest.mark.parametrize(
    "damage",
    [
        "unsealed",
        "unknown_authority",
        "wrong_kind",
        "wrong_scope",
        "root_false",
        "root_integer",
        "unknown_review",
        "execution_true",
        "applied_true",
        "reviewer",
        "review_HOLD",
        "review_no_scope",
        "review_wrong_count",
        "review_wrong_scope",
        "review_applied",
        "missing_case",
        "extra_case",
        "duplicate_case",
        "wrong_pair",
        "proposal_hash",
        "case_hash",
        "authority_case_hash",
        "review_case_hash",
    ],
)
def test_authority_and_exact_scope_guards(tmp_path, monkeypatch, damage):
    data = fixture(tmp_path, monkeypatch)
    authority, review, cases = data["authority"], data["review"], data["cases"]
    if damage == "wrong_kind":
        authority["kind"] = "other"
    elif damage == "wrong_scope":
        authority["native_queue_status"] = "superseded"
    elif damage == "root_false":
        authority["reporting_exclusion_authorized"] = False
    elif damage == "root_integer":
        authority["reporting_exclusion_authorized"] = 1
    elif damage == "execution_true":
        authority["new_launch_authority"] = True
    elif damage == "applied_true":
        authority["applied_retirement"] = True
    elif damage == "reviewer":
        review["reviewer"] = "028"
    elif damage == "review_HOLD":
        review["state"] = "HOLD toy"
    elif damage == "review_no_scope":
        review["reviewed_exact_scope"] = {}
    elif damage == "review_wrong_count":
        review["reviewed_exact_scope"]["cases"] = 9
    elif damage == "review_wrong_scope":
        review["reviewed_exact_scope"]["case_membership"] = []
    elif damage == "review_applied":
        review["actual_reporting_collection_or_publication_approved"] = True
    elif damage == "missing_case":
        cases.pop()
    elif damage == "extra_case":
        cases.append(copy.deepcopy(cases[0]))
    elif damage == "duplicate_case":
        cases[-1] = copy.deepcopy(cases[0])
    elif damage == "wrong_pair":
        cases[-1]["method"] = "other"
    seal(data, monkeypatch)
    if damage == "unsealed":
        monkeypatch.setattr(r, "REVIEWED_ANCESTOR_EXCLUSION_AUTHORITY", None)
    elif damage == "unknown_authority":
        monkeypatch.setattr(r, "REVIEWED_ANCESTOR_EXCLUSION_AUTHORITY", "0" * 64)
    elif damage == "unknown_review":
        monkeypatch.setattr(r, "ANCESTOR_EXCLUSION_REVIEW_SHA256", "0" * 64)
    elif damage == "proposal_hash":
        monkeypatch.setattr(r, "ANCESTOR_EXCLUSION_PROPOSAL_SHA256", "0" * 64)
    elif damage == "case_hash":
        monkeypatch.setattr(r, "ANCESTOR_EXCLUSION_CASES_SHA256", "0" * 64)
    elif damage in {"authority_case_hash", "review_case_hash"}:
        if damage == "authority_case_hash":
            authority["case_list_canonical_sha256"] = "other"
        else:
            review["case_list_canonical_sha256"] = "other"
            authority["actual029_review"] = write(data["tmp"] / "SYNTHETIC-review.json", review)
            monkeypatch.setattr(
                r, "ANCESTOR_EXCLUSION_REVIEW_SHA256", authority["actual029_review"]["sha256"]
            )
        authority_ref = write(data["tmp"] / "SYNTHETIC-authority.json", authority)
        for row in data["mapping"]["rows"]:
            if row.get("ancestor_exclusion_authority"):
                row["ancestor_exclusion_authority"] = authority_ref
        monkeypatch.setattr(r, "REVIEWED_ANCESTOR_EXCLUSION_AUTHORITY", authority_ref["sha256"])
    with pytest.raises((ValueError, KeyError)):
        resolve(data)


@pytest.mark.parametrize(
    "damage",
    [
        "pid_missing",
        "pid_bool",
        "pid_zero",
        "host",
        "uuid_missing",
        "uuid_wrong",
        "device_conflict",
        "physical_conflict",
        "identity_conflict",
        "plan_conflict",
        "no_plan",
        "worker_bool",
        "worker_negative",
        "worker_oob",
        "worker_device",
        "wrong_job",
        "jobs_missing_target",
        "jobs_duplicate",
        "jobs_unknown",
        "serial_jobs",
        "missing_native",
        "missing_lineage",
        "wrong_case_job",
        "wrong_case_declared",
        "wrong_case_actual",
        "wrong_case_identity",
        "wrong_case_output",
        "fake_applied_receipt",
        "no_ancestor",
        "duplicate_ancestor",
        "ancestor_not_genuine",
        "queue_running",
        "queue_completed",
        "queue_superseded",
        "queue_identity",
        "queue_missing_job",
        "queue_extra_job",
        "queue_output",
        "queue_device",
        "queue_pid",
        "old_output_exists",
        "parent_science",
        "parent_model",
        "parent_runtime",
    ],
)
def test_native_case_and_queued_ancestor_guards(tmp_path, monkeypatch, damage):
    data = fixture(tmp_path, monkeypatch)
    row, case, declared, actual, job = selected(data)
    raw = r.read(r.checked(case["native_launch"]))
    queue_path = Path(case["declared_plan"]["path"]).parent / "queue.json"
    queue = r.read(queue_path)
    if damage == "pid_missing":
        raw.pop("pid")
    elif damage == "pid_bool":
        raw["pid"] = True
    elif damage == "pid_zero":
        raw["pid"] = 0
    elif damage == "host":
        raw["host"] = "other"
    elif damage == "uuid_missing":
        raw.pop("uuid")
    elif damage == "uuid_wrong":
        raw["uuid"] = "other"
    elif damage == "device_conflict":
        raw["device"] = {"uuid": "other"}
    elif damage == "physical_conflict":
        raw["physical_gpu"] = 99
    elif damage == "identity_conflict":
        raw["identity_sha256"] = "other"
    elif damage == "plan_conflict":
        raw["plan"] = row["declared_plan"]
    elif damage == "no_plan":
        raw.pop("plan_sha256")
    elif damage == "worker_bool":
        raw["worker_index"] = True
    elif damage == "worker_negative":
        raw["worker_index"] = -1
    elif damage == "worker_oob":
        raw["worker_index"] = 2
    elif damage == "worker_device":
        actual["devices"] = [{"host": "other", "uuid": "other"}]
        row["actual_plan"] = sign(Path(row["actual_plan"]["path"]), actual)
        row["actual_identity"] = actual["identity_sha256"]
        case.update(actual_plan=row["actual_plan"], actual_identity=actual["identity_sha256"])
        raw["plan_sha256"] = row["actual_plan"]["sha256"]
    elif damage == "wrong_job":
        raw["job"] = "other"
    elif damage == "jobs_missing_target":
        raw["jobs"] = []
    elif damage == "jobs_duplicate":
        raw["jobs"] = [job["id"], job["id"]]
    elif damage == "jobs_unknown":
        raw["jobs"] = [job["id"], "other"]
    elif damage == "serial_jobs":
        raw["serial_jobs"] = 99
    elif damage == "missing_lineage":
        Path(case["native_preparation_or_029_lineage_review"]["path"]).unlink()
    elif damage == "wrong_case_job":
        case["job"] = "other"
    elif damage == "wrong_case_declared":
        case["declared_plan"] = row["actual_plan"]
    elif damage == "wrong_case_actual":
        case["actual_plan"] = row["declared_plan"]
    elif damage == "wrong_case_identity":
        case["actual_identity"] = "other"
    elif damage == "wrong_case_output":
        case["actual_output"] = "other"
    elif damage == "fake_applied_receipt":
        case["applied_retirement_receipt"] = case["native_launch"]
    elif damage == "no_ancestor":
        case["retained_unexecuted_ancestors"] = []
    elif damage == "duplicate_ancestor":
        case["retained_unexecuted_ancestors"] *= 2
    elif damage == "ancestor_not_genuine":
        case["retained_unexecuted_ancestors"] = [row["actual_plan"]]
    elif damage.startswith("queue_"):
        if damage in {"queue_running", "queue_completed", "queue_superseded"}:
            queue["jobs"][job["id"]]["status"] = damage.removeprefix("queue_")
        elif damage == "queue_identity":
            queue["plan"] = "other"
        elif damage == "queue_missing_job":
            queue["jobs"].pop(job["id"])
        elif damage == "queue_extra_job":
            queue["jobs"]["extra"] = {}
        elif damage == "queue_output":
            queue["jobs"][job["id"]]["output"] = job["output"]
        elif damage == "queue_device":
            queue["jobs"][job["id"]]["device"] = {"uuid": "other"}
        elif damage == "queue_pid":
            queue["jobs"][job["id"]]["pid"] = 123
    elif damage == "old_output_exists":
        Path(row["declared_output"]).mkdir(parents=True)
    elif damage.startswith("parent_"):
        if damage == "parent_science":
            next(j for j in declared["jobs"] if j["id"] == job["id"])["run_config"]["seed"] += 1
        elif damage == "parent_model":
            declared["model"] = "other"
        elif damage == "parent_runtime":
            declared["runtime_manifest"] = write(
                tmp_path / "SYNTHETIC-other-runtime.json",
                {"python": "other", "packages": {}, "peft_sources": {}},
            )
        row["declared_plan"] = sign(Path(row["declared_plan"]["path"]), declared)
        row["declared_identity"] = declared["identity_sha256"]
        case.update(
            declared_plan=row["declared_plan"], retained_unexecuted_ancestors=[row["declared_plan"]]
        )
        queue["plan"] = declared["identity_sha256"]
    write(queue_path, queue)
    case["native_launch"] = write(Path(case["native_launch"]["path"]), raw)
    if damage == "missing_native":
        Path(case["native_launch"]["path"]).unlink()
    seal(data, monkeypatch)
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        resolve(data)


@pytest.mark.parametrize(
    "damage",
    [
        "no_release",
        "unknown_release",
        "release_method",
        "release_model",
        "release_model_spec",
        "release_device",
        "release_runtime",
        "release_runtime_manifest",
        "actual_qualification",
        "job_qualification",
    ],
)
def test_outside_pool_qualification_guards(tmp_path, monkeypatch, damage):
    data = fixture(tmp_path, monkeypatch, outside=True)
    row, case, _, actual, job = selected(data, ("fever", "cutoff"))
    release_ref = actual["pilot_hardware_qualification_review"]
    release = r.read(r.checked(release_ref))
    if damage == "no_release":
        actual.pop("pilot_hardware_qualification_review")
    elif damage == "unknown_release":
        monkeypatch.setattr(r, "ANCESTOR_EXCLUSION_FC0_RELEASE", "0" * 64)
    elif damage == "release_method":
        release["method"] = "lora"
    elif damage == "release_model":
        release["qualification_plan"] = write(
            tmp_path / "SYNTHETIC-other-qualification.json",
            {"model": "other", "model_spec": actual["model_spec"]},
        )
    elif damage == "release_model_spec":
        release["qualification_plan"] = write(
            tmp_path / "SYNTHETIC-other-qualification.json",
            {"model": actual["model"], "model_spec": "other"},
        )
    elif damage == "release_device":
        release["qualified_resource"] = {**release["qualified_resource"], "physical_index": 1}
    elif damage == "release_runtime":
        release["runtime"] = "other"
    elif damage == "release_runtime_manifest":
        release["runtime_manifest"] = {"path": "other", "sha256": "other"}
    elif damage == "actual_qualification":
        actual["pilot_hardware_qualification_review"] = {"path": "other", "sha256": "other"}
    elif damage == "job_qualification":
        job["review"]["qualification_review"] = {"path": "other", "sha256": "other"}
    if damage.startswith("release_"):
        release_ref = write(Path(release_ref["path"]), release)
        actual["pilot_hardware_qualification_review"] = release_ref
        job["review"]["qualification_review"] = release_ref
        monkeypatch.setattr(r, "ANCESTOR_EXCLUSION_FC0_RELEASE", release_ref["sha256"])
    row["actual_plan"] = sign(Path(row["actual_plan"]["path"]), actual)
    row["actual_identity"] = actual["identity_sha256"]
    case.update(actual_plan=row["actual_plan"], actual_identity=actual["identity_sha256"])
    raw = r.read(r.checked(case["native_launch"]))
    raw["plan_sha256"] = row["actual_plan"]["sha256"]
    case["native_launch"] = write(Path(case["native_launch"]["path"]), raw)
    seal(data, monkeypatch)
    with pytest.raises((ValueError, KeyError)):
        resolve(data, ("fever", "cutoff"))


def test_exclusion_authority_conflicts_with_other_admission_paths(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    row, *_ = selected(data)
    row["resource_binding"] = row["ancestor_exclusion_authority"]
    with pytest.raises(ValueError, match="Conflicting"):
        r.context_map_inputs(write(tmp_path / "SYNTHETIC-map.json", data["mapping"]))


def test_equivalent_source_adoption_paths_retain_exact_bytes(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    original = write(tmp_path / "SYNTHETIC-adoption-r4.json", {"scope": "SYNTHETIC"})
    alias = write(tmp_path / "SYNTHETIC-adoption-r5.json", {"scope": "SYNTHETIC"})
    data["mapping"]["source_adoption"] = alias
    data["authority"]["source_adoption"] = original
    seal(data, monkeypatch)
    assert resolve(data)["applied_retirements"] == 0


@pytest.mark.parametrize(
    "damage",
    [
        "source_adoption",
        "source_head",
        "missing_second_ancestor",
        "authority_case_copy",
        "authority_case_count",
        "authority_ancestor_count",
        "ancestor_pid_none",
    ],
)
def test_rehashed_proposal_cannot_bypass_source_or_full_ancestor_scope(
    tmp_path, monkeypatch, damage
):
    data = fixture(tmp_path, monkeypatch)
    row, case, declared, _, job = selected(data)
    if damage == "source_adoption":
        data["authority"]["source_adoption"] = write(
            tmp_path / "SYNTHETIC-adoption.json", {"scope": "other"}
        )
    elif damage == "source_head":
        declared["source_head"] = "other"
        row["declared_plan"] = sign(Path(row["declared_plan"]["path"]), declared)
        row["declared_identity"] = declared["identity_sha256"]
        case.update(
            declared_plan=row["declared_plan"], retained_unexecuted_ancestors=[row["declared_plan"]]
        )
        queue_path = Path(row["declared_plan"]["path"]).parent / "queue.json"
        queue = r.read(queue_path)
        queue["plan"] = declared["identity_sha256"]
        write(queue_path, queue)
    elif damage == "missing_second_ancestor":
        next(x for x in data["cases"] if (x["task"], x["method"]) == ("counterfact", "cutoff"))[
            "retained_unexecuted_ancestors"
        ].pop()
    elif damage == "authority_case_copy":
        data["authority"]["cases"] = copy.deepcopy(data["cases"])
        data["authority"]["cases"][0]["job"] = "other"
    elif damage == "authority_case_count":
        data["authority"]["case_count"] = 9
    elif damage == "authority_ancestor_count":
        data["authority"]["retained_representation_count"] = 11
    elif damage == "ancestor_pid_none":
        queue_path = Path(row["declared_plan"]["path"]).parent / "queue.json"
        queue = r.read(queue_path)
        queue["jobs"][job["id"]]["pid"] = None
        write(queue_path, queue)
    seal(data, monkeypatch)
    with pytest.raises((ValueError, KeyError)):
        resolve(data)


def test_logical_authority_does_not_grant_other_family_new_hardware(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch, outside=True)
    row, case, _, actual, _job = selected(data, ("counterfact", "lora"))
    cutoff = data["actuals"]["cutoff"][0]
    release_ref = cutoff["pilot_hardware_qualification_review"]
    release = r.read(r.checked(release_ref))
    release["method"] = "lora"
    release_ref = write(tmp_path / "SYNTHETIC-lora-release.json", release)
    monkeypatch.setattr(r, "ANCESTOR_EXCLUSION_FC0_RELEASE", release_ref["sha256"])
    actual["devices"] = [release["qualified_resource"]]
    actual["runtime"] = release["runtime"]
    actual["pilot_hardware_qualification_review"] = release_ref
    for item in actual["jobs"]:
        item["device"] = release["qualified_resource"]
        item["review"] = {"qualification_review": release_ref}
    row["actual_plan"] = sign(Path(row["actual_plan"]["path"]), actual)
    row["actual_identity"] = actual["identity_sha256"]
    case.update(actual_plan=row["actual_plan"], actual_identity=actual["identity_sha256"])
    raw = r.read(r.checked(case["native_launch"]))
    raw.update(
        plan_sha256=row["actual_plan"]["sha256"],
        host=release["qualified_resource"]["host"],
        uuid=release["qualified_resource"]["uuid"],
    )
    case["native_launch"] = write(Path(case["native_launch"]["path"]), raw)
    seal(data, monkeypatch)
    with pytest.raises(ValueError, match="own qualified FC0"):
        resolve(data, ("counterfact", "lora"))
