"""Self-contained raw Truthful schemas and corrupted evidence; no NFS or GPU access."""

import copy
from pathlib import Path

import pytest
from test_campaign_contexts import map_fixture, sign, write

import summarize_supervised_campaign as r


def truthful_fixture(tmp, monkeypatch, method, context=None):
    declaration, plans = context if context is not None else map_fixture(tmp / "declared")
    declared = next(p for p in plans if p["jobs"][0]["formulation"] == method)
    old = next(j for j in declared["jobs"] if j["task"] == "truthfulqa")
    pilot = write(tmp / "pilot.json", {"fixture": "same pilot"})
    old["review"] = {"pilot_review": pilot, "qualification_review": pilot}
    declared["runtime"] = "fixture-runtime"
    declared_path = Path(declared["artifact_root"]) / "plan.json"
    declared_ref = sign(declared_path, declared)
    declared_queue = {
        "plan": declared["identity_sha256"],
        "jobs": {
            j["id"]: {"status": "queued", "device": j["device"], "output": j["output"]}
            for j in declared["jobs"]
        },
    }
    write(declared_path.parent / "queue.json", declared_queue)
    for row in declaration["rows"]:
        if row["method"] == method:
            row.update(
                declared_plan=declared_ref,
                declared_identity=declared["identity_sha256"],
                actual_plan=declared_ref,
                actual_identity=declared["identity_sha256"],
            )
    parent = copy.deepcopy(declared)
    parent["artifact_root"] = str(tmp / "parent")
    for j in parent["jobs"]:
        j["output"] = str(tmp / "parent/unstarted" / j["id"])
    parent_ref = sign(tmp / "parent/plan.json", parent)
    parent_job = next(j for j in parent["jobs"] if j["id"] == old["id"])
    extra_entries = []
    sources = [(parent_ref, parent)]
    for i in range(2 if method == "cutoff" else 1):
        extra = copy.deepcopy(parent)
        extra["jobs"] = [copy.deepcopy(parent_job)]
        extra["artifact_root"] = str(tmp / f"extra{i}")
        extra["jobs"][0]["output"] = str(tmp / f"extra{i}/unstarted")
        extra_ref = sign(tmp / f"extra{i}/plan.json", extra)
        extra_entries.append(
            {
                "plan": extra_ref,
                "identity": extra["identity_sha256"],
                "queued_entry_observed": {
                    "status": "queued",
                    "device": extra["jobs"][0]["device"],
                    "output": extra["jobs"][0]["output"],
                },
            }
        )
        sources.append((extra_ref, extra))
    device = {
        "host": "fixture-new",
        "physical_index": 0 if method == "cutoff" else 1,
        "uuid": "GPU-new-" + method,
        "model": "fixture",
    }
    own = write(tmp / "own-linked.json", {"fixture": "own " + method})
    adoption_ref = write(tmp / "source-adoption.json", {"fixture": "same source"})
    release = {
        "method": method,
        "model": declared["model"],
        "qualified_resource": device,
        "eligible_devices": [device],
        "runtime": declared["runtime"],
        "runtime_manifest": declared["runtime_manifest"],
        "qualification_report": write(tmp / "qualification.json", {"fixture": "bounded"}),
        "actual_verdict": write(tmp / "qualification-verdict.json", {"fixture": "accepted"}),
        "accepted_cutoff_firstfit" if method == "cutoff" else "accepted_lora_firstfit": own,
    }
    release_ref = write(tmp / "release.json", release)
    actual = copy.deepcopy(parent)
    job = copy.deepcopy(parent_job)
    job.update(device=device, output=str(tmp / "actual/fit"))
    job["review"]["qualification_review"] = release_ref
    actual.update(
        jobs=[job],
        devices=[device],
        artifact_root=str(tmp / "actual"),
        resource_qualification_review=release_ref,
        reviewed_source_adoption=adoption_ref,
        method_first_fit_gate={"linked_actual_acceptance": own},
    )
    actual_ref = sign(tmp / "actual/plan.json", actual)
    write(
        tmp / "actual/queue.json",
        {
            "plan": actual["identity_sha256"],
            "jobs": {job["id"]: {"status": "running", "device": device, "output": job["output"]}},
        },
    )
    proposal = {
        "genuine_B1_ancestor" if method == "cutoff" else "genuine_B1_original_plan": declared_ref,
        "active_FC0_descendant" if method == "cutoff" else "active_r55_plan": parent_ref,
    }
    if method == "cutoff":
        proposal["unexecuted_FC0_continuations_to_retire"] = extra_entries
    else:
        proposal["unexecuted_B1_Truthful_representation_to_retire"] = extra_entries[0]
    proposal_ref = write(tmp / "proposal.json", proposal)
    launcher_ref = write(tmp / "launcher.json", {"fixture": "existing worker"})
    review = {
        "reviewer": "029 fixture",
        "new_hardware_adoption_accepted_for_exact_plan": True,
        "checks": {"exact": True},
        "plan": actual_ref,
        "identity": actual["identity_sha256"],
        "launcher": launcher_ref,
        "device": device,
    }
    review_ref = write(tmp / "review.json", review)
    wrapper_ref = write(tmp / "review-wrapper.json", {"review": review_ref})
    aggregate = {"review029": review_ref if method == "cutoff" else wrapper_ref, "mappings": []}
    separate = []
    for i, (source_ref, source) in enumerate(sources):
        before = {
            "plan": source["identity_sha256"],
            "jobs": {
                j["id"]: {"status": "queued", "device": j["device"], "output": j["output"]}
                for j in source["jobs"]
            },
        }
        after = copy.deepcopy(before)
        status = after["jobs"][job["id"]]
        status["status"] = "superseded"
        receipt_path = tmp / f"retirement{i}.json"
        if method == "cutoff":
            status.update(
                superseded_by={
                    "plan": actual_ref["path"],
                    "identity": actual["identity_sha256"],
                    "output": job["output"],
                },
                review029=review_ref,
            )
        else:
            status.update(
                replacement_plan=actual_ref["path"],
                replacement_identity=actual["identity_sha256"],
                root_supersession_receipt=str(receipt_path),
            )
        mapping = {
            "queue": str(Path(source_ref["path"]).parent / "queue.json"),
            "before": before,
            "after": after,
        }
        if method == "lora":
            receipt = {
                "before": before,
                "after": after,
                "review029": wrapper_ref,
                "replacement_plan": actual_ref,
                "only_changed_job": job["id"],
                "other_entries_preserved": True,
                "existing_Epistemic_untouched": True,
            }
            mapping["receipt"] = write(receipt_path, receipt)
            separate.append((receipt_path, receipt))
        aggregate["mappings"].append(mapping)
    aggregate_ref = write(tmp / "aggregate.json", aggregate)
    admission = {
        "pid": 123,
        "host": device["host"],
        "device": device,
        "plan": actual_ref,
        "identity_sha256": actual["identity_sha256"],
        "launcher": launcher_ref,
        "review029": review_ref if method == "cutoff" else wrapper_ref,
    }
    if method == "cutoff":
        admission.update(
            proposed_hardware_adoption=proposal_ref,
            supersession_sha256=aggregate_ref["sha256"],
            hardware_release=release_ref,
            own_cutoff_acceptance=own,
            only_Truthful_retired_three_FC_representations=True,
            FC_Wiki_untouched=True,
            r71_Truthful_never_launch=True,
        )
    else:
        admission.update(
            proposed_new_hardware_adoption=proposal_ref,
            all_Truthful_retirements=aggregate_ref,
            supersession=aggregate["mappings"][0]["receipt"],
            unexecuted_B1_continuation_supersession=aggregate["mappings"][1]["receipt"],
            r75_B1_Truthful_NEVER_launch=True,
            existing_Epistemic_untouched=True,
        )
    admission_ref = write(tmp / "admission.json", admission)
    adopted = {
        "proposal": proposal_ref,
        "actual_admission": admission_ref,
        "actual_hardware_release": release_ref,
        "genuine_original_B1_plan": declared_ref,
    }
    if method == "cutoff":
        adopted.update(
            review029=review_ref,
            supersession=aggregate_ref,
            actual_plan=actual_ref,
            actual_UUID=device["uuid"],
            active_FC0_plan=parent_ref,
            reviewed_source_adoption=adoption_ref,
        )
    else:
        adopted.update(
            exact_review029=wrapper_ref,
            actual_B2_plan=actual_ref,
            B2_UUID=device["uuid"],
            active_r55_plan=parent_ref,
            source_adoption=adoption_ref,
            all_Truthful_retirements=aggregate_ref,
            actual_r55_retirement=aggregate["mappings"][0]["receipt"],
            unexecuted_B1_continuation_retirement=aggregate["mappings"][1]["receipt"],
        )
    adopted_ref = write(tmp / "adopted.json", adopted)
    binding = {
        "proposal": proposal_ref,
        "review": review_ref,
        "admission": admission_ref,
        "actual_adoption": adopted_ref,
        "supersession": aggregate_ref,
        "hardware_release": release_ref,
        "active_parent_plan": parent_ref,
        "source_adoption": adoption_ref,
    }
    row = next(
        row
        for row in declaration["rows"]
        if row["method"] == method and row["task"] == "truthfulqa"
    )
    row.update(
        actual_plan=actual_ref,
        actual_identity=actual["identity_sha256"],
        actual_output=job["output"],
        new_hardware_binding=write(tmp / "binding.json", binding),
    )
    anchors = copy.deepcopy(r.REVIEWED_HARDWARE_ADOPTIONS)
    anchors[("truthfulqa", method)] = (proposal_ref["sha256"], review_ref["sha256"])
    monkeypatch.setattr(r, "REVIEWED_HARDWARE_ADOPTIONS", anchors)
    pins = {
        key: ref["sha256"]
        for key, ref in {
            **{
                key: binding[key]
                for key in (
                    "admission",
                    "actual_adoption",
                    "supersession",
                    "hardware_release",
                    "source_adoption",
                )
            },
            "actual_plan": actual_ref,
            "source_snapshot": actual["source_snapshot"],
            "runtime_manifest": actual["runtime_manifest"],
        }.items()
    }
    pins.update(pid=123, device=copy.deepcopy(device))
    all_pins = copy.deepcopy(r.REVIEWED_TRUTHFUL_OPERATIONS)
    all_pins[method] = pins
    monkeypatch.setattr(r, "REVIEWED_TRUTHFUL_OPERATIONS", all_pins)
    return {
        "tmp": tmp,
        "row": row,
        "binding": binding,
        "declared": declared,
        "actual": actual,
        "job": job,
        "admission": admission,
        "adopted": adopted,
        "aggregate": aggregate,
        "separate": separate,
        "method": method,
        "context": (declaration, plans),
    }


def run_case(case):
    return r.hardware_adoption(case["row"], case["declared"], case["actual"], case["job"])


def reseal(case, monkeypatch):
    """Reseal synthetic receipt links so a negative reaches semantic checks, not just SHA checks."""
    tmp, method = case["tmp"], case["method"]
    aggregate, admission, adopted, binding = (
        case[k] for k in ("aggregate", "admission", "adopted", "binding")
    )
    if method == "lora":
        receipt_refs = [write(path, receipt) for path, receipt in case["separate"]]
        for mapping, receipt_ref in zip(aggregate["mappings"], receipt_refs):
            mapping["receipt"] = receipt_ref
        admission.update(
            supersession=receipt_refs[0], unexecuted_B1_continuation_supersession=receipt_refs[1]
        )
        adopted.update(
            actual_r55_retirement=admission["supersession"],
            unexecuted_B1_continuation_retirement=admission[
                "unexecuted_B1_continuation_supersession"
            ],
        )
    aggregate_ref = write(tmp / "aggregate.json", aggregate)
    if method == "cutoff":
        admission["supersession_sha256"] = aggregate_ref["sha256"]
        adopted["supersession"] = aggregate_ref
    else:
        admission["all_Truthful_retirements"] = adopted["all_Truthful_retirements"] = aggregate_ref
    binding["supersession"] = aggregate_ref
    binding["admission"] = adopted["actual_admission"] = write(tmp / "admission.json", admission)
    binding["actual_adoption"] = write(tmp / "adopted.json", adopted)
    pins = copy.deepcopy(r.REVIEWED_TRUTHFUL_OPERATIONS)
    for key in ("supersession", "admission", "actual_adoption"):
        pins[method][key] = binding[key]["sha256"]
    monkeypatch.setattr(r, "REVIEWED_TRUTHFUL_OPERATIONS", pins)
    case["row"]["new_hardware_binding"] = write(tmp / "binding.json", binding)


@pytest.mark.parametrize("method", ["cutoff", "lora"])
def test_truthful_raw_schemas_are_supported(tmp_path, monkeypatch, method):
    case = truthful_fixture(tmp_path, monkeypatch, method)
    assert run_case(case)["retirements"] == (3 if method == "cutoff" else 2)
    assert run_case(case)["legacy_pool_guard_waived"] is False


@pytest.mark.parametrize("method", ["cutoff", "lora"])
@pytest.mark.parametrize(
    "damage",
    [
        "pid",
        "bool_pid",
        "uuid",
        "host",
        "admission_plan",
        "adoption_plan",
        "adoption_source",
        "adoption_uuid",
        "review_link",
        "launcher_link",
        "other_entry",
        "not_queued",
        "wrong_old_output",
        "replacement",
        "replacement_output",
        "changed_device",
        "extra_mapping",
        "missing_mapping",
        "duplicate_mapping",
        "wrong_queue",
        "wrong_parent_identity",
        "dropped_other_entry",
    ],
)
def test_truthful_rejects_semantically_corrupt_receipts(tmp_path, monkeypatch, method, damage):
    case = truthful_fixture(tmp_path, monkeypatch, method)
    admission, adopted, aggregate = (case[k] for k in ("admission", "adopted", "aggregate"))
    job_id = case["job"]["id"]
    m = aggregate["mappings"][0]
    status = m["after"]["jobs"][job_id]
    if damage == "pid":
        admission["pid"] += 1
    if damage == "bool_pid":
        admission["pid"] = True
    if damage == "uuid":
        admission["device"] = {**admission["device"], "uuid": "GPU-wrong"}
    if damage == "host":
        admission["host"] = "wrong-host"
    if damage == "admission_plan":
        admission["plan"] = case["row"]["declared_plan"]
    if damage == "adoption_plan":
        adopted["actual_plan" if method == "cutoff" else "actual_B2_plan"] = case["row"][
            "declared_plan"
        ]
    if damage == "adoption_source":
        adopted["reviewed_source_adoption" if method == "cutoff" else "source_adoption"] = case[
            "row"
        ]["declared_plan"]
    if damage == "adoption_uuid":
        adopted["actual_UUID" if method == "cutoff" else "B2_UUID"] = "wrong"
    if damage == "review_link":
        admission["review029"] = case["binding"]["proposal"]
    if damage == "launcher_link":
        admission["launcher"] = case["binding"]["proposal"]
    if damage == "other_entry":
        other = next(k for k in m["after"]["jobs"] if k != job_id)
        m["after"]["jobs"][other]["status"] = "superseded"
    if damage == "not_queued":
        m["before"]["jobs"][job_id]["status"] = "running"
    if damage == "wrong_old_output":
        m["before"]["jobs"][job_id]["output"] += "-wrong"
    if damage in {"replacement", "replacement_output"}:
        if method == "cutoff":
            status["superseded_by"]["identity" if damage == "replacement" else "output"] = "wrong"
        else:
            status["replacement_identity" if damage == "replacement" else "replacement_plan"] = (
                "wrong"
            )
    if damage == "changed_device":
        status["device"] = {"uuid": "wrong"}
    if damage == "extra_mapping":
        aggregate["mappings"].append(copy.deepcopy(m))
    if damage == "missing_mapping":
        aggregate["mappings"].pop()
    if damage == "duplicate_mapping":
        aggregate["mappings"][-1] = copy.deepcopy(m)
    if damage == "wrong_queue":
        m["queue"] += "-wrong"
    if damage == "wrong_parent_identity":
        m["before"]["plan"] = "wrong"
    if damage == "dropped_other_entry":
        other = next(k for k in m["after"]["jobs"] if k != job_id)
        m["before"]["jobs"].pop(other)
        m["after"]["jobs"].pop(other)
    reseal(case, monkeypatch)
    with pytest.raises((ValueError, KeyError)):
        run_case(case)


@pytest.mark.parametrize("method", ["cutoff", "lora"])
@pytest.mark.parametrize(
    "damage",
    [
        "model",
        "source_snapshot",
        "source_head",
        "runtime_manifest",
        "runtime",
        "release",
        "source_adoption",
        "actual_plan_ref",
        "admission_ref",
        "adoption_ref",
        "supersession_ref",
        "wrong_pair",
    ],
)
def test_truthful_rejects_unreviewed_scientific_or_hardware_binding(
    tmp_path, monkeypatch, method, damage
):
    case = truthful_fixture(tmp_path, monkeypatch, method)
    if damage in {"model", "source_head", "runtime"}:
        case["actual"] = copy.deepcopy(case["actual"])
        case["actual"][damage] = "unreviewed"
    elif damage in {"source_snapshot", "runtime_manifest"}:
        case["actual"] = copy.deepcopy(case["actual"])
        case["actual"][damage] = write(tmp_path / "unreviewed.json", {"fixture": "unreviewed"})
    elif damage == "wrong_pair":
        case["job"] = {**case["job"], "task": "unreviewed-task"}
    elif damage == "actual_plan_ref":
        case["row"]["actual_plan"] = case["row"]["declared_plan"]
    else:
        key = {
            "release": "hardware_release",
            "source_adoption": "source_adoption",
            "admission_ref": "admission",
            "adoption_ref": "actual_adoption",
            "supersession_ref": "supersession",
        }[damage]
        case["binding"][key] = case["row"]["declared_plan"]
        case["row"]["new_hardware_binding"] = write(tmp_path / "binding.json", case["binding"])
    with pytest.raises((ValueError, KeyError)):
        run_case(case)


@pytest.mark.parametrize(
    "damage",
    [
        "primary_link",
        "continuation_link",
        "aggregate_link",
        "separate_review",
        "separate_preservation",
        "separate_replacement",
        "separate_before",
        "wrapper_link",
    ],
)
def test_lora_requires_both_separate_native_retirement_links(tmp_path, monkeypatch, damage):
    case = truthful_fixture(tmp_path, monkeypatch, "lora")
    if damage == "primary_link":
        case["adopted"]["actual_r55_retirement"] = case["row"]["declared_plan"]
    if damage == "continuation_link":
        case["adopted"]["unexecuted_B1_continuation_retirement"] = case["row"]["declared_plan"]
    if damage == "aggregate_link":
        case["adopted"]["all_Truthful_retirements"] = case["row"]["declared_plan"]
    if damage == "wrapper_link":
        case["adopted"]["exact_review029"] = case["binding"]["proposal"]
    if damage.startswith("separate_"):
        receipt = case["separate"][1][1]
        if damage == "separate_review":
            receipt["review029"] = case["binding"]["proposal"]
        if damage == "separate_preservation":
            receipt["other_entries_preserved"] = False
        if damage == "separate_replacement":
            receipt["replacement_plan"] = case["row"]["declared_plan"]
        if damage == "separate_before":
            receipt["before"] = {"fixture": "not the native snapshot"}
    # Resynchronization is deliberately followed by a corrupt raw cross-link where requested.
    adopted_damage = copy.deepcopy(case["adopted"])
    reseal(case, monkeypatch)
    key = {
        "primary_link": "actual_r55_retirement",
        "continuation_link": "unexecuted_B1_continuation_retirement",
        "aggregate_link": "all_Truthful_retirements",
        "wrapper_link": "exact_review029",
    }.get(damage)
    if key:
        case["adopted"][key] = adopted_damage[key]
        case["binding"]["actual_adoption"] = write(tmp_path / "adopted.json", case["adopted"])
        pins = copy.deepcopy(r.REVIEWED_TRUTHFUL_OPERATIONS)
        pins["lora"]["actual_adoption"] = case["binding"]["actual_adoption"]["sha256"]
        monkeypatch.setattr(r, "REVIEWED_TRUTHFUL_OPERATIONS", pins)
        case["row"]["new_hardware_binding"] = write(tmp_path / "binding.json", case["binding"])
    with pytest.raises((ValueError, KeyError)):
        run_case(case)


def test_full_24_contexts_resolve_both_native_truthful_mappings(tmp_path, monkeypatch):
    context = map_fixture(tmp_path / "declarations")
    cutoff = truthful_fixture(tmp_path / "cutoff", monkeypatch, "cutoff", context)
    lora = truthful_fixture(tmp_path / "lora", monkeypatch, "lora", context)
    value, _ = context
    assert len(value["rows"]) == 24
    _, contexts, metadata, pending, retired = r.context_map_inputs(
        write(tmp_path / "24-contexts.json", value)
    )
    assert len(contexts) == 24 and pending == [] and len(retired) == 2
    for case in [cutoff, lora]:
        selected = next(c for c in contexts if c[-1]["id"] == case["job"]["id"])
        assert selected[1]["identity_sha256"] == case["actual"]["identity_sha256"]
        assert (
            metadata[case["job"]["id"]]["new_hardware_binding"]
            == case["row"]["new_hardware_binding"]
        )
