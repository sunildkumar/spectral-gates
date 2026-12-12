"""Exercise accepted native PEFT evidence, distinct costs and explicit hardware adoption."""

import copy
from pathlib import Path

import pytest
import torch
from test_campaign_contexts import map_fixture, sign, write

import summarize_supervised_campaign as r


def spec_fixture(tmp):
    model = {"name": "fixture-4b", "revision": "a" * 40}
    paths = [f"model.layers.0.mlp.{x}" for x in ("gate_proj", "up_proj", "down_proj")]
    targets = [
        {"module_path": p, "shape": [2, 3] if p.endswith("down_proj") else [3, 2], "rank": 2}
        for p in paths
    ]
    spec = {
        "model": model,
        "config": {"num_hidden_layers": 1, "hidden_size": 2, "intermediate_size": 3},
        "targets": targets,
    }
    return model, sign(tmp / "spec.json", spec), paths, targets


def seal_lora(tmp, monkeypatch, plan, job, raw, base):
    model, spec_ref, paths, targets = spec_fixture(tmp)
    plan.update(model=model, model_spec=spec_ref, adapter_runtime={"peft": "0.21.0"})
    job["initialization"] = {"version": "0.21.0"}
    job["verify_portable_replay"] = True
    identity = {
        "family": "lora",
        "implementation": "huggingface-peft",
        "peft_version": "0.21.0",
        "model": model["name"],
        "revision": model["revision"],
        "rank": 1,
        "alpha": 1,
        "scaling": 1,
        "dropout": 0,
        "initialization": "kaiming-uniform-A-zero-B",
        "base_sha256": "fixture-base",
        "trainable_parameters": 15,
    }
    raw.update(
        adaptation={"identity": identity, "trainable_parameters": 15, "module_paths": paths},
        initial_identity={"exact_logits": True, "backbone_hash": True},
        status="incomplete",
        assessment_used_for_selection=False,
        job=job,
        mode="fit",
    )
    raw["checks"].pop("source_restored", None)
    raw["checks"].update(resume_extended_state=False, zero_update_identity=True)
    raw.setdefault("elapsed_seconds", 1)
    # Plan signing occurs after the job initialization is frozen.
    plan_path = tmp / "plan.json"
    plan_ref = sign(plan_path, plan)
    raw["plan"] = plan["identity_sha256"]
    root = Path(job["output"])
    raw_ref = write(root / "report.json", raw)
    snapshot = {
        "version": 2,
        "format": "qwen-mlp-peft-lora",
        "manifest": {
            "adaptation_identity": identity,
            "targets": [
                {
                    "module_path": t["module_path"],
                    "shape": t["shape"],
                    "target": {"family": "lora", "rank": 1, "alpha": 1, "dropout": 0},
                }
                for t in targets
            ],
        },
        "adapters": {},
    }
    for t in targets:
        snapshot["adapters"][t["module_path"] + ".lora_A.weight"] = torch.ones(1, t["shape"][1])
        snapshot["adapters"][t["module_path"] + ".lora_B.weight"] = torch.ones(t["shape"][0], 1)
    selected_path = root / "fit/best/gates.pt"
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(snapshot, selected_path)
    selected_ref = r.reference(selected_path)
    initial_ref = write(root / "initial-gates.pt", {"fixture": "original initial"})
    final_checkpoint = write(root / "final-gates.pt", {"fixture": "original final"})
    cold_comparison = write(tmp / "cold-comparison.json", {"controlled_comparison_passed": False})
    cold_plan = write(
        tmp / "cold-plan.json",
        {
            "original_plan": plan_ref,
            "job_id": job["id"],
            "original_failed_report": raw_ref,
            "optimizer_update_budget": 2,
        },
    )
    cold_verdict = write(
        tmp / "cold-verdict.json",
        {"actual_proof_passed": False, "plan": cold_plan, "comparison": cold_comparison},
    )
    comparison = write(tmp / "comparison.json", {"controlled_comparison_passed": True})
    proof_plan = write(
        tmp / "proof-plan.json",
        {
            "original_plan": plan_ref,
            "job_id": job["id"],
            "original_failed_report": raw_ref,
            "optimizer_update_budget": 2,
            "prefix": {"mode": "original_prefit_132"},
            "prior_failed_proof": cold_comparison,
            "prior_failure_costs": {"original_full_fit_elapsed_seconds": raw["elapsed_seconds"]},
        },
    )
    proof = write(
        tmp / "proof.json",
        {
            "reviewer": "029",
            "actual_proof_passed": True,
            "plan_sha256": proof_plan["sha256"],
            "comparison_sha256": comparison["sha256"],
            "exposure": {"examples": 256},
            "prefix_cost": {
                "started_unix": 10.0,
                "finished_unix": 1162.6361199840903,
                "elapsed_seconds": 1152.6361199840903,
                "completed_new_optimizer_updates": 2,
                "reported_new_training_examples": 256,
                "scope": "Actual observed process interval; no GPU kernel-time claim",
            },
        },
    )
    final_plan = {
        "optimizer_updates": 0,
        "device": {"host": "fixture", "uuid": "fixture"},
        "inputs": {
            "original_report": raw_ref,
            "original_plan": plan_ref,
            "model_spec": spec_ref,
            "proof_verdict": proof,
            "selected_checkpoint": selected_ref,
            "initial_checkpoint": initial_ref,
            "final_checkpoint": final_checkpoint,
        },
    }
    final_plan_ref = sign(tmp / "final-plan.json", final_plan)
    finalization = {
        "plan": final_plan["identity_sha256"],
        "optimizer_updates": 0,
        "original_report": raw_ref,
        "original_historical_resume_extended_state": False,
        "original_selection": raw["selection"],
        "original_patience": raw["patience"],
        "controlled_proof": proof,
        "formulation": "lora",
        "new_selected_scoring": False,
        "checks": {str(i): True for i in range(9)},
        "selected_checkpoint": selected_ref,
        "initial_checkpoint": initial_ref,
        "final_checkpoint": final_checkpoint,
        "hardware": {"host": "fixture", "uuid": "fixture"},
        "source_digest": "fixture-base",
        "base_assessment": base,
        "reused_initial": raw["initial_assessment"],
        "reused_selected": raw["selected_assessment"],
        "elapsed_seconds": 392.5509574301541,
        "dense_assessment_row_count": 3,
    }
    final_ref = write(tmp / "finalization.json", finalization)
    verdict = {
        "reviewer": "029",
        "actual_finalization_accepted": True,
        "linked_firstfit_scientific_gate_satisfied": True,
        "checks": {"own_evidence": True},
        "finalization": final_ref,
        "plan": final_plan_ref,
        "original_report": raw_ref,
        "controlled_proof": proof,
    }
    verdict_ref = write(tmp / "verdict.json", verdict)
    monkeypatch.setattr(
        r, "REVIEWED_LINKED_ACCEPTANCES", {("fever", "lora"): verdict_ref["sha256"]}
    )
    row = {
        "actual_plan": plan_ref,
        "linked_acceptance": verdict_ref,
        "zero_update_finalization": final_ref,
        "controlled_proof_plan": proof_plan,
        "controlled_comparison": comparison,
        "prior_failed_proof": {"plan": cold_plan, "verdict": cold_verdict},
    }
    return row, raw_ref, raw, plan, job


def lora_fixture(tmp, monkeypatch):
    job = {"id": "fever-lora", "task": "fever", "formulation": "lora", "output": str(tmp / "fit")}
    raw = {
        "checks": {k: True for k in r.CHECKS},
        "selection": {"step": 144},
        "patience": {"last_step": 198},
        "hardware": {"host": "fixture", "uuid": "fixture"},
        "initial_assessment": {"fever": "unchanged initial"},
        "selected_assessment": {"fever": "unchanged selected"},
    }
    return seal_lora(tmp, monkeypatch, {"jobs": [job]}, job, raw, {"fever": "actual dense base"})


def test_native_linked_lora_preserves_failure_and_three_costs(tmp_path, monkeypatch):
    args = lora_fixture(tmp_path, monkeypatch)
    before = copy.deepcopy(args[2])
    _, evidence, costs = r.linked_firstfit(*args)
    assert args[2] == before and evidence["raw_checks"]["resume_extended_state"] is False
    assert evidence["native_PEFT"]["trainable_parameters"] == 15
    assert len(costs) == 3 and costs[0]["scientific_acceptance"] is False
    assert costs[0]["measured_driver_seconds"] is None
    assert r.corrective_costs(costs) == 392.5509574301541
    assert r.corrective_costs(costs, measurement="measured_execution_seconds") == 1152.6361199840903
    with pytest.raises(ValueError, match="Duplicate"):
        r.corrective_costs(costs + costs[1:2])


@pytest.mark.parametrize(
    "damage",
    [
        "rank",
        "alpha",
        "dropout",
        "revision",
        "base",
        "targets",
        "shape",
        "dtype",
        "nonfinite",
        "format",
    ],
)
def test_native_peft_rejects_invalid_selected_envelope(tmp_path, monkeypatch, damage):
    row, _, raw, plan, _ = lora_fixture(tmp_path, monkeypatch)
    final = r.read(row["zero_update_finalization"]["path"])
    ref = final["selected_checkpoint"]
    snapshot = torch.load(ref["path"], map_location="cpu", weights_only=True)
    if damage in {"rank", "alpha", "dropout", "revision", "base"}:
        key = "base_sha256" if damage == "base" else damage
        snapshot["manifest"]["adaptation_identity"][key] = (
            "other" if key in {"revision", "base_sha256"} else 2
        )
    elif damage == "targets":
        snapshot["manifest"]["targets"].reverse()
    elif damage == "format":
        snapshot["format"] = "not-native-peft"
    else:
        key = next(iter(snapshot["adapters"]))
        if damage == "shape":
            snapshot["adapters"][key] = torch.ones(2, 2)
        if damage == "dtype":
            snapshot["adapters"][key] = snapshot["adapters"][key].double()
        if damage == "nonfinite":
            snapshot["adapters"][key].fill_(float("nan"))
    torch.save(snapshot, ref["path"])
    with pytest.raises(ValueError):
        r.native_lora_checkpoint(r.reference(ref["path"]), raw, plan, "fixture-base")


@pytest.mark.parametrize(
    "damage",
    [
        "missing_finalizer",
        "wrong_method",
        "cold_instead_of_prefix",
        "changed_checkpoint",
        "omitted_replay",
        "missing_cold_evidence",
    ],
)
def test_linked_lora_rejects_unaccepted_or_incomplete_lineage(tmp_path, monkeypatch, damage):
    args = list(lora_fixture(tmp_path, monkeypatch))
    row, _, _, _, job = args
    if damage == "missing_finalizer":
        row.pop("zero_update_finalization")
    if damage == "wrong_method":
        job["formulation"] = "cutoff"
    if damage == "cold_instead_of_prefix":
        row["controlled_proof_plan"] = row["prior_failed_proof"]["plan"]
    if damage == "changed_checkpoint":
        Path(job["output"], "fit/best/gates.pt").write_bytes(b"changed")
    if damage == "omitted_replay":
        job["verify_portable_replay"] = False
    if damage == "missing_cold_evidence":
        row.pop("prior_failed_proof")
    with pytest.raises((ValueError, KeyError)):
        r.linked_firstfit(*args)


def test_cost_rejects_nan_negative_and_double_measurements():
    for values in [
        {"measured_driver_seconds": -1},
        {"measured_execution_seconds": float("nan")},
        {"measured_driver_seconds": 1, "measured_execution_seconds": 1},
    ]:
        with pytest.raises(ValueError):
            r.corrective_costs([{"evidence": {"path": "x", "sha256": "y"}, **values}])


def test_collect_linked_lora_entry_none_end_to_end(tmp_path, monkeypatch):
    from test_summarize_supervised_campaign import lora_campaign_fixture

    old_path, index = lora_campaign_fixture(tmp_path / "template")
    old = r.read(old_path)
    source_job = next(j for j in old["jobs"] if j["task"] == "fever")
    raw = r.read(Path(source_job["output"]) / "report.json")
    base = raw.pop("base_assessment")
    model, _, _, _ = spec_fixture(tmp_path)
    for ref in {
        v["path"]: v
        for stage in ("initial", "selected")
        for v in raw[f"{stage}_assessment"].values()
    }.values():
        measured = r.read(ref["path"])
        measured["measurement_configuration"] = {"model": model}
        write(Path(ref["path"]), measured)
    for stage in ("initial", "selected"):
        raw[f"{stage}_assessment"] = {
            k: r.reference(v["path"]) for k, v in raw[f"{stage}_assessment"].items()
        }
    base = {k: r.reference(v["path"]) for k, v in base.items()}
    jobs = []
    for family in r.SUPPORTED_FAMILIES:
        for task in r.TASKS:
            j = copy.deepcopy(source_job)
            j.update(
                id=f"{task}-{family}",
                task=task,
                formulation=family,
                output=str(tmp_path / "unadmitted" / (task + "-" + family)),
            )
            if family == "lora" and task == "fever":
                j = source_job
            jobs.append(j)
    plan = copy.deepcopy(old)
    plan.update(
        jobs=jobs,
        artifact_root=str(tmp_path),
        source_snapshot=write(tmp_path / "source.json", {"head": old["source_head"]}),
    )
    row, _, raw, plan, job = seal_lora(tmp_path, monkeypatch, plan, source_job, raw, base)
    q = {
        "plan": plan["identity_sha256"],
        "jobs": {j["id"]: {"status": "queued", "output": j["output"]} for j in jobs},
    }
    q["jobs"][job["id"]]["status"] = "failed"
    write(tmp_path / "queue.json", q)
    rows = []
    for j in jobs:
        data = {
            "task": j["task"],
            "method": j["formulation"],
            "declared_plan": row["actual_plan"],
            "declared_identity": plan["identity_sha256"],
            "declared_job_id": j["id"],
            "declared_output": j["output"],
            "actual_plan": None,
        }
        if j["id"] == job["id"]:
            data.update(row, actual_identity=plan["identity_sha256"], actual_output=j["output"])
        rows.append(data)
    summary = r.collect(
        tmp_path / "plan.json",
        index,
        context_map=write(tmp_path / "map.json", {"rows": rows}),
        repetitions=5,
    )
    assert len(summary["completed"]) == 1 and len(summary["pending"]) == 23
    assert (
        summary["registry"] == []
        and summary["historical_linked_failures"][0]["status"] == "incomplete"
    )
    assert summary["cost"]["completed_fit_driver_seconds"] == 1
    assert summary["cost"]["failed_fit_driver_seconds"] == 0
    assert summary["cost"]["corrective_measured_execution_seconds"] == 1152.6361199840903
    assert summary["cost"]["corrective_measured_driver_seconds"] == 392.5509574301541
    with pytest.raises(ValueError, match="all native"):
        r.publish_wandb_summaries(summary)


def hardware_fixture(tmp_path, monkeypatch, case):
    """Create both historical field spellings without external data or bypassed validators."""
    task, method = [("bios_profession", "cutoff"), ("bios_gender", "lora")][case]
    old_device = {"host": "fixture-old", "physical_index": 0, "uuid": "GPU-old", "model": "fixture"}
    device = {
        "host": "fixture-new",
        "physical_index": case,
        "uuid": f"GPU-new-{case}",
        "model": "fixture",
    }
    runtime_ref = write(
        tmp_path / "runtime.json",
        {"python": "fixture", "packages": {"torch": "fixture"}, "peft_sources": {"x": "fixture"}},
    )
    source_ref = write(tmp_path / "source.json", {"head": "fixture-source"})
    adoption_ref = write(tmp_path / "source-adoption.json", {"fixture": "same-source"})
    common = {
        "source_head": "fixture-source",
        "source_snapshot": source_ref,
        "runtime_manifest": runtime_ref,
        "runtime": "fixture-unchanged-runtime",
        "model": {"name": "fixture-4b", "revision": "fixture-revision"},
    }
    job_id = f"{task}-{method}"
    original_job = {
        "id": job_id,
        "task": task,
        "formulation": method,
        "run_config": {"seed": 11},
        "device": old_device,
        "output": str(tmp_path / "never-started-original"),
    }
    declared = {**common, "devices": [old_device], "jobs": [original_job]}
    declared_ref = sign(tmp_path / "declared.json", declared)
    parent_job = {**copy.deepcopy(original_job), "output": str(tmp_path / "never-started-parent")}
    parent = {**common, "devices": [old_device], "jobs": [parent_job]}
    parent_ref = sign(tmp_path / "parent.json", parent)
    release_ref = write(
        tmp_path / "release.json",
        {
            "method": method,
            "model": common["model"],
            "eligible_devices": [device],
            "qualified_resource": device,
            "runtime_manifest": runtime_ref,
            "runtime": common["runtime"],
            "qualification_report": write(
                tmp_path / "qualification-report.json", {"fixture": "bounded"}
            ),
            "actual_verdict": write(
                tmp_path / "qualification-verdict.json", {"fixture": "accepted"}
            ),
        },
    )
    job = {
        **copy.deepcopy(parent_job),
        "device": device,
        "output": str(tmp_path / "unique-output"),
        "review": {"qualification_review": release_ref},
    }
    actual = {
        **common,
        "devices": [device],
        "jobs": [job],
        "resource_qualification_review": release_ref,
        "reviewed_source_adoption": adoption_ref,
    }
    actual_ref = sign(tmp_path / "actual.json", actual)
    proposal = {
        "genuine_B1_ancestor" if case == 0 else "genuine_B1_original_plan": declared_ref,
        "active_FC0_descendant" if case == 0 else "active_r55_plan": parent_ref,
    }
    proposal_ref = write(tmp_path / "proposal.json", proposal)
    review_ref = write(
        tmp_path / "review.json",
        {
            "new_hardware_adoption_accepted_for_exact_plan": True,
            "checks": {"fixture": True},
            "plan": actual_ref,
            "identity": actual["identity_sha256"],
        },
    )
    review_handoff_ref = write(tmp_path / "review-handoff.json", {"review": review_ref})
    before = {
        "plan": parent["identity_sha256"],
        "jobs": {
            job_id: {"status": "queued", "output": parent_job["output"]},
            "other-job": {"status": "queued", "output": str(tmp_path / "untouched-other")},
        },
    }
    after = copy.deepcopy(before)
    after["jobs"][job_id].update(
        status="superseded",
        replacement_identity=actual["identity_sha256"],
        replacement_plan=actual_ref["path"],
    )
    retirement_ref = write(tmp_path / "retirement.json", {"before": before, "after": after})
    admission_ref = write(
        tmp_path / "admission.json",
        {
            "plan": actual_ref,
            "identity_sha256": actual["identity_sha256"],
            "device": device,
            "host": device["host"],
            "pid": 123,
            "supersession": retirement_ref,
            "proposed_new_hardware_adoption": proposal_ref,
            "review029": review_handoff_ref,
        },
    )
    adopted = {
        "proposal": proposal_ref,
        "actual_admission": admission_ref,
        "actual_hardware_release": release_ref,
        "actual_B2_plan": actual_ref,
        "actual_B2_UUID" if case == 0 else "B2_UUID": device["uuid"],
        "B1_ancestor_plan" if case == 0 else "genuine_original_B1_plan": declared_ref,
        "active_FC0_plan" if case == 0 else "active_r55_plan": parent_ref,
        "reviewed_source_adoption" if case == 0 else "source_adoption": adoption_ref,
        "actual_supersession" if case == 0 else "actual_r55_retirement": retirement_ref,
        "exact_029_review" if case == 0 else "exact_review029": review_handoff_ref,
    }
    adopted_ref = write(tmp_path / "adopted.json", adopted)
    binding = {
        "proposal": proposal_ref,
        "review": review_ref,
        "admission": admission_ref,
        "supersession": retirement_ref,
        "actual_adoption": adopted_ref,
        "hardware_release": release_ref,
        "active_parent_plan": parent_ref,
        "source_adoption": adoption_ref,
    }
    monkeypatch.setattr(
        r,
        "REVIEWED_HARDWARE_ADOPTIONS",
        {(task, method): (proposal_ref["sha256"], review_ref["sha256"])},
    )
    return (
        {"declared_plan": declared_ref, "actual_plan": actual_ref},
        binding,
        declared,
        actual,
        job,
    )


@pytest.mark.parametrize("case", [0, 1])
@pytest.mark.parametrize(
    "corruption",
    [
        "none",
        "unreviewed",
        "uuid",
        "host",
        "pid",
        "release",
        "retirement",
        "adopted_plan",
        "adopted_uuid",
        "adopted_ancestor",
        "adopted_source",
        "admission_review",
    ],
)
def test_exact_hardware_evidence(tmp_path, monkeypatch, case, corruption):
    # Every reference and tensor in this unit suite is created under tmp_path.
    row, binding, declared, actual, job = hardware_fixture(tmp_path, monkeypatch, case)
    if corruption == "unreviewed":
        binding["review"]["sha256"] = "0" * 64
    elif corruption in {"uuid", "host", "pid", "admission_review"}:
        admission = r.read(r.checked(binding["admission"]))
        if corruption == "uuid":
            admission["device"]["uuid"] = "GPU-unapproved"
        if corruption == "host":
            admission["host"] = "unapproved-host"
        if corruption == "pid":
            admission["pid"] = True
        if corruption == "admission_review":
            admission["review029"] = binding["proposal"]
        binding["admission"] = write(tmp_path / "changed-admission.json", admission)
    elif corruption == "release":
        binding["hardware_release"] = binding["proposal"]
    elif corruption == "retirement":
        retirement = r.read(r.checked(binding["supersession"]))
        retirement["after"]["jobs"][job["id"]]["replacement_identity"] = "wrong"
        binding["supersession"] = write(tmp_path / "changed-retirement.json", retirement)
    elif corruption.startswith("adopted_"):
        adopted = r.read(r.checked(binding["actual_adoption"]))
        if corruption == "adopted_plan":
            adopted["actual_B2_plan"] = binding["proposal"]
        if corruption == "adopted_uuid":
            adopted["actual_B2_UUID" if case == 0 else "B2_UUID"] = "GPU-wrong"
        if corruption == "adopted_ancestor":
            adopted["B1_ancestor_plan" if case == 0 else "genuine_original_B1_plan"] = binding[
                "proposal"
            ]
        if corruption == "adopted_source":
            adopted["reviewed_source_adoption" if case == 0 else "source_adoption"] = binding[
                "proposal"
            ]
        binding["actual_adoption"] = write(tmp_path / "changed-adoption.json", adopted)
    row["new_hardware_binding"] = write(tmp_path / "binding.json", binding)
    assert job["device"] not in declared["devices"]
    if corruption == "none":
        assert r.hardware_adoption(row, declared, actual, job)["legacy_pool_guard_waived"] is False
    else:
        with pytest.raises((ValueError, KeyError)):
            r.hardware_adoption(row, declared, actual, job)


@pytest.mark.parametrize(
    "damage", ["negative", "nonfinite", "bool", "wall_mismatch", "updates", "exposure"]
)
def test_linked_prefix_cost_rejects_inconsistent_measurements(tmp_path, monkeypatch, damage):
    args = lora_fixture(tmp_path, monkeypatch)
    row = args[0]
    verdict = r.read(r.checked(row["linked_acceptance"]))
    final_plan = r.read(r.checked(verdict["plan"]))
    final = r.read(r.checked(row["zero_update_finalization"]))
    proof = r.read(r.checked(verdict["controlled_proof"]))
    timing = proof["prefix_cost"]
    if damage == "negative":
        timing["elapsed_seconds"] = -1
    if damage == "nonfinite":
        timing["elapsed_seconds"] = float("nan")
    if damage == "bool":
        timing["elapsed_seconds"] = True
    if damage == "wall_mismatch":
        timing["finished_unix"] += 0.001
    if damage == "updates":
        timing["completed_new_optimizer_updates"] += 1
    if damage == "exposure":
        timing["reported_new_training_examples"] += 1
    proof_ref = write(tmp_path / "changed-proof.json", proof)
    final_plan["inputs"]["proof_verdict"] = proof_ref
    verdict["plan"] = sign(tmp_path / "changed-final-plan.json", final_plan)
    final["plan"] = final_plan["identity_sha256"]
    final["controlled_proof"] = verdict["controlled_proof"] = proof_ref
    final_ref = write(tmp_path / "changed-final.json", final)
    row["zero_update_finalization"] = verdict["finalization"] = final_ref
    row["linked_acceptance"] = write(tmp_path / "changed-verdict.json", verdict)
    monkeypatch.setattr(
        r, "REVIEWED_LINKED_ACCEPTANCES", {("fever", "lora"): row["linked_acceptance"]["sha256"]}
    )
    with pytest.raises(ValueError, match="Invalid linked prefix execution cost"):
        r.linked_firstfit(*args)


@pytest.mark.parametrize("legacy_binding", [False, True])
def test_map_rejects_outside_pool_without_explicit_newhardware(tmp_path, legacy_binding):
    value, plans = map_fixture(tmp_path)
    row = value["rows"][0]
    actual = copy.deepcopy(plans[0])
    actual["jobs"] = [actual["jobs"][0]]
    actual["artifact_root"] = str(tmp_path / "outside-pool")
    job = actual["jobs"][0]
    job["device"] = {"host": "new-host", "uuid": "unapproved-uuid"}
    job["output"] = str(tmp_path / "outside-pool/fit")
    actual["devices"] = [job["device"]]
    actual_ref = sign(tmp_path / "outside-pool/plan.json", actual)
    write(
        tmp_path / "outside-pool/queue.json",
        {
            "plan": actual["identity_sha256"],
            "jobs": {job["id"]: {"status": "running", "output": job["output"]}},
        },
    )
    row.update(
        actual_plan=actual_ref,
        actual_identity=actual["identity_sha256"],
        actual_output=job["output"],
    )
    if legacy_binding:
        row["resource_binding"] = write(tmp_path / "legacy-review.json", {"jobs": []})
    with pytest.raises(ValueError, match="Outside original device pool"):
        r.context_map_inputs(write(tmp_path / "map.json", value))
