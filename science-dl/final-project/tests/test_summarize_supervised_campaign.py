"""Check matched-score arithmetic and coverage without a model or GPU."""

import copy
import json
import sys
from types import SimpleNamespace

import pytest

import summarize_supervised_campaign as report


def lora_campaign_fixture(tmp_path):
    return campaign_fixture(tmp_path)


def campaign_fixture(tmp_path, *, projected=False):
    """Build eight independently bound reports through the collector's real IO path."""

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return report.reference(path)

    expected = {
        "role": "assessment",
        "common_transfer_assessment": False,
        "evaluation_ids_sha256": report.digest([r["example_id"] for r in rows()]),
    }
    measured = write(
        tmp_path / "assessment.json",
        {
            "identity": expected,
            "rows": rows(),
            "metrics": report.metrics(rows()),
        },
    )
    variants = (*report.TASKS, "truthfulqa_mc2", "truthfulqa_mc1", "truthfulqa_laser_pointwise")
    baseline = write(
        tmp_path / "baseline.json",
        {
            "tasks": {task: {"assessment": {"identity": expected}} for task in variants},
        },
    )
    index = tmp_path / "index.json"
    write(index, {"artifacts": {"baseline-plan.json": baseline}})
    device = {"host": "fixture", "uuid": "fixture"}
    jobs = [
        {
            "id": task + "-lora",
            "task": task,
            "formulation": "lora",
            "output": str(tmp_path / "runs" / (task + "-lora")),
            "device": device,
            "run_config": {
                "max_steps": 1,
                "validation_steps": 1,
                "microbatch_size": 1,
                "accumulation_steps": 3,
            },
            "fitting_rows": 3,
            "fitting_diagnostic_membership": {
                "rows": 3,
                "ordered_ids_sha256": "fixture-ids",
                "full_fitting_role": True,
                "content_sha256": "plan-only-content",
                "sampling": "plan-only description",
            },
            "resolved": {"updates_per_epoch": 1},
            "policy": {"grace_epochs": 0.5, "patience_epochs": 0.75, "score_min_delta": 0.001},
        }
        for task in report.TASKS
    ]
    if projected:
        jobs = [
            jobs[0]
            | {
                "id": f"counterfact-projected-{name}",
                "formulation": "projected",
                "gate_bounds": list(bounds),
            }
            for name, bounds in report.PROJECTED_ARMS.items()
        ]
    plan = {
        "source_head": "fixture-source",
        "contract": write(tmp_path / "contract.json", {}),
        "artifact_root": str(tmp_path),
        "jobs": jobs,
        "adapter_runtime": {"peft": "0.21.0"},
        "devices": [device, {"host": "fixture", "uuid": "fixture-alternative"}],
        "runtime": str(tmp_path / "old-runtime"),
        "runtime_manifest": write(
            tmp_path / "runtime.json",
            {
                "python": "fixture-python",
                "packages": {"torch": "fixture-version"},
                "peft_sources": {"fixture.py": "fixture-source"},
            },
        ),
    }
    plan["identity_sha256"] = report.digest(plan)
    plan_path = tmp_path / "plan.json"
    write(plan_path, plan)
    queue = {"plan": plan["identity_sha256"], "jobs": {}}
    for job in jobs:
        root = tmp_path / "runs" / job["id"]
        queue["jobs"][job["id"]] = {"status": "completed", "output": str(root)}
        history = root / "fit/training-history.jsonl"
        history.parent.mkdir(parents=True)
        history.write_text(
            "\n".join(
                json.dumps(value)
                for value in (
                    {
                        "validation/step": 0,
                        "validation/primary_score": 0.5,
                        "validation/selection_ce": 1.0,
                    },
                    {"train/step": 1, "train/peak_allocated_bytes": 100},
                    {
                        "validation/step": 1,
                        "validation/primary_score": 0.7,
                        "validation/selection_ce": 0.6,
                    },
                )
            )
            + "\n"
        )
        adaptation = {
            "trainable_parameters": 344064,
            "module_paths": [f"mlp.{i}" for i in range(84)],
            "identity": {"implementation": "huggingface-peft", "rank": 1, "peft_version": "0.21.0"},
        }
        raw = {
            "status": "completed",
            "mode": "fit",
            "plan": plan["identity_sha256"],
            "job": job,
            "hardware": device,
            "checks": {key: True for key in report.CHECKS | {"zero_update_identity"}},
            "assessment_used_for_selection": False,
            "fitting_diagnostic_membership": {
                key: job["fitting_diagnostic_membership"][key]
                for key in ("rows", "ordered_ids_sha256", "full_fitting_role")
            },
            "adaptation": adaptation,
            "training_history": report.reference(history),
            "selection": {"step": 1, "primary_score": 0.7, "selection_ce": 0.6},
            "patience": {
                "anchor_score": 0.7,
                "anchor_examples": 3,
                "last_step": 1,
                "stop_reason": None,
            },
            "steps": 1,
            "stop_reason": "four_epoch_ceiling",
            "exposure": {"committed_examples": 3},
            "elapsed_seconds": 1,
            "peak_allocated_bytes": 100,
            "peak_reserved_bytes": 200,
            **{
                f"{stage}_assessment": {task: measured for task in variants}
                for stage in ("base", "initial", "selected")
            },
            **{f"{stage}_fitting": {"ce": 1.0} for stage in ("initial", "final", "selected")},
        }
        family_metadata = "adaptation"
        if projected:
            family_metadata = "factors"
            raw.pop("adaptation")
            adaptation = adaptation | {"trainable_parameters": 86016}
            raw["factors"] = adaptation
            ablation = {
                "changed_gates": 0,
                "spectral_perturbation_l2": 0.0,
                "assessment_reused": "selected_assessment",
            }
            if job["gate_bounds"] == [0, 2]:
                improved = [row | {"primary_score": 1.0} for row in rows()]
                raw["selected_assessment"] = {
                    "counterfact": write(
                        root / "selected-assessment.json",
                        {
                            "identity": expected,
                            "rows": improved,
                            "metrics": report.metrics(improved),
                        },
                    )
                }
                ablation = {
                    "changed_gates": 1,
                    "spectral_perturbation_l2": 0.25,
                    "assessment": {"counterfact": measured},
                }
            raw["selected_gate_ablation"] = ablation
        raw_ref = write(root / "report.json", raw)
        write(
            root / "registry.json",
            {
                "plan": plan["identity_sha256"],
                "task": job["task"],
                "formulation": job["formulation"],
                "report": raw_ref,
                "selection": raw["selection"],
                family_metadata: adaptation,
                "selected": write(root / "selected.json", {"fixture": "adapter checkpoint"}),
            },
        )
    write(tmp_path / "queue.json", queue)
    return plan_path, index


def test_projected_collection_pairs_control_and_ablation(tmp_path):
    plan, index = campaign_fixture(tmp_path, projected=True)
    summary = report.collect(plan, index, repetitions=10)
    assert summary["status"] == "complete"
    assert summary["macro"] == {}
    assert len(summary["completed"]) == 3
    arms = {r["id"]: r for r in summary["completed"]}
    amp = arms["counterfact-projected-amplification"]
    assert amp["selected_minus_attenuation"]["score_delta"] == 0.5
    assert amp["ablation"]["selected_minus_ablated"]["score_delta"] == 0.5
    assert amp["ablation"]["changed_gates"] == 1
    reversal = arms["counterfact-projected-reversal"]
    assert reversal["ablation"]["selected_minus_ablated"]["score_delta"] == 0
    report.publish(summary, tmp_path / "published")
    assert "[0, 2] | +50.00 | +50.00 | 1" in (tmp_path / "published/README.md").read_text()


def test_collect_and_publish_eight_lora_fits(tmp_path):
    plan, index = campaign_fixture(tmp_path)
    summary = report.collect(plan, index, repetitions=10)
    assert summary["status"] == "complete"
    assert len(summary["completed"]) == 8 and summary["families"] == ("lora",)
    assert summary["macro"]["lora"]["status"] == "complete"
    assert "truthfulqa_mc1" in summary["completed"][-1]["secondary"]
    out = tmp_path / "published"
    report.publish(summary, out)
    text = (out / "README.md").read_text()
    assert "| Dataset | Base model | LoRA |" in text and "Independent gates" not in text


def split_fixture(plan_path):
    """Rebind two execution plans and their actual reports to separate identities."""
    original = report.read(plan_path)
    original_queue = report.read(plan_path.parent / "queue.json")
    paths = []
    for number, jobs in enumerate((original["jobs"][:2], original["jobs"][2:])):
        plan = copy.deepcopy(original)
        root = plan_path.parent / f"split-{number}"
        root.mkdir()
        plan["artifact_root"] = str(root)
        plan["jobs"] = jobs
        plan.pop("identity_sha256")
        plan["identity_sha256"] = report.digest(plan)
        path = root / "plan.json"
        path.write_text(json.dumps(plan))
        queue = {"plan": plan["identity_sha256"], "jobs": {}}
        for job in jobs:
            queued = original_queue["jobs"][job["id"]]
            queue["jobs"][job["id"]] = queued
            output = report.Path(queued["output"])
            raw = report.read(output / "report.json")
            raw["plan"] = plan["identity_sha256"]
            (output / "report.json").write_text(json.dumps(raw))
            entry = report.read(output / "registry.json")
            entry["plan"] = plan["identity_sha256"]
            entry["report"] = report.reference(output / "report.json")
            (output / "registry.json").write_text(json.dumps(entry))
        (root / "queue.json").write_text(json.dumps(queue))
        paths.append(path)
    return paths


def test_collect_split_plans_preserves_original_execution_identities(tmp_path):
    plan, index = lora_campaign_fixture(tmp_path)
    first, second = split_fixture(plan)
    summary = report.collect(first, index, repetitions=10, additional_plans=[second])
    assert summary["status"] == "complete"
    assert len(summary["execution_plans"]) == 2
    identities = [report.read(path)["identity_sha256"] for path in (first, second)]
    assert [row["execution_plan_identity_sha256"] for row in summary["completed"]] == (
        [identities[0]] * 2 + [identities[1]] * 6
    )
    assert [row["plan"] for row in summary["registry"]] == (
        [identities[0]] * 2 + [identities[1]] * 6
    )
    with pytest.raises(ValueError, match="each primary task"):
        report.collect(first, index, additional_plans=[second, first])
    changed = report.read(second)
    changed["model"] = {"name": "different-model"}
    changed.pop("identity_sha256")
    changed["identity_sha256"] = report.digest(changed)
    second.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Split plans must share model"):
        report.collect(first, index, additional_plans=[second])


def retry_fixture(plan_path):
    """Bind a fresh synthetic retry to one preserved failed original attempt."""
    old = report.read(plan_path)
    job = old["jobs"][0]
    output = report.Path(job["output"])
    original_raw = report.read(output / "report.json")
    entry = report.read(output / "registry.json")
    failed = copy.deepcopy(original_raw)
    failed.update(status="incomplete", error="PackageNotFoundError: fixture", elapsed_seconds=2.5)
    (output / "report.json").write_text(json.dumps(failed))
    queue_path = plan_path.parent / "queue.json"
    queue = report.read(queue_path)
    queue["jobs"][job["id"]]["status"] = "failed"
    queue_path.write_text(json.dumps(queue))
    retry_root = plan_path.parent / "retry"
    retry_root.mkdir()
    new = copy.deepcopy(old)
    new["artifact_root"] = str(retry_root)
    new["runtime"] = str(retry_root / "durable-runtime")
    runtime_path = retry_root / "runtime.json"
    runtime_path.write_text(json.dumps(report.read(report.checked(old["runtime_manifest"]))))
    new["runtime_manifest"] = report.reference(runtime_path)
    new["jobs"] = [copy.deepcopy(job)]
    new["jobs"][0]["output"] = str(retry_root / "run")
    new.pop("identity_sha256")
    new["identity_sha256"] = report.digest(new)
    retry_plan = retry_root / "plan.json"
    retry_plan.write_text(json.dumps(new))
    retry_output = retry_root / "run"
    retry_output.mkdir()
    original_raw.update(plan=new["identity_sha256"], job=new["jobs"][0])
    (retry_output / "report.json").write_text(json.dumps(original_raw))
    entry.update(plan=new["identity_sha256"], report=report.reference(retry_output / "report.json"))
    (retry_output / "registry.json").write_text(json.dumps(entry))
    (retry_root / "queue.json").write_text(
        json.dumps(
            {
                "plan": new["identity_sha256"],
                "jobs": {job["id"]: {"status": "completed", "output": str(retry_output)}},
            }
        )
    )
    review_path = retry_root / "review.json"
    review_path.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "task": job["task"],
                        "method": job["formulation"],
                        "plan": report.reference(retry_plan),
                        "identity": new["identity_sha256"],
                        "original_failed_report": report.reference(output / "report.json"),
                    }
                ]
            }
        )
    )
    return review_path, retry_plan


def test_retry_replaces_one_fit_and_retains_failed_cost_and_identity(tmp_path):
    plan, index = lora_campaign_fixture(tmp_path)
    review, retry_plan = retry_fixture(plan)
    summary = report.collect(plan, index, retry_reviews=[review], repetitions=10)
    assert summary["status"] == "complete" and len(summary["completed"]) == 8
    assert len(summary["registry"]) == 8 and not summary["failures"]
    assert len(summary["superseded_failed_attempts"]) == 1
    assert summary["cost"]["failed_fit_driver_seconds"] == 2.5
    assert summary["cost"]["cumulative_measured_gpu_driver_seconds"] == 10.5
    identity = report.read(retry_plan)["identity_sha256"]
    assert summary["completed"][0]["execution_plan_identity_sha256"] == identity
    assert summary["registry"][0]["plan"] == identity
    assert summary["superseded_failed_attempts"][0]["error"] == "PackageNotFoundError: fixture"
    queue_path = retry_plan.parent / "queue.json"
    queue = report.read(queue_path)
    queue["jobs"][report.TASKS[0] + "-lora"]["status"] = "running"
    queue_path.write_text(json.dumps(queue))
    partial = report.collect(plan, index, retry_reviews=[review], repetitions=10)
    assert len(partial["completed"]) == 7 and len(partial["pending"]) == 1
    assert not partial["failures"] and partial["macro"]["lora"]["score"] is None


@pytest.mark.parametrize(
    "defect", ["seed", "source", "runtime", "output", "duplicate", "not_failed"]
)
def test_retry_rejects_changed_protocol_or_unmatched_attempt(tmp_path, defect):
    plan, index = lora_campaign_fixture(tmp_path)
    review_path, retry_path = retry_fixture(plan)
    new = report.read(retry_path)
    review = report.read(review_path)
    if defect == "duplicate":
        review["jobs"].append(copy.deepcopy(review["jobs"][0]))
    elif defect == "not_failed":
        queue_path = plan.parent / "queue.json"
        queue = report.read(queue_path)
        queue["jobs"][new["jobs"][0]["id"]]["status"] = "completed"
        queue_path.write_text(json.dumps(queue))
    else:
        if defect == "seed":
            new["jobs"][0]["run_config"]["training_seed"] = 99
        elif defect == "source":
            new["source_head"] = "different-source"
        elif defect == "output":
            new["jobs"][0]["output"] = report.read(plan)["jobs"][0]["output"]
        else:
            runtime_path = report.Path(new["runtime_manifest"]["path"])
            runtime = report.read(runtime_path)
            runtime["packages"]["torch"] = "different-version"
            runtime_path.write_text(json.dumps(runtime))
            new["runtime_manifest"] = report.reference(runtime_path)
        new.pop("identity_sha256")
        new["identity_sha256"] = report.digest(new)
        retry_path.write_text(json.dumps(new))
        queue_path = retry_path.parent / "queue.json"
        queue = report.read(queue_path)
        queue["plan"] = new["identity_sha256"]
        queue_path.write_text(json.dumps(queue))
        review["jobs"][0].update(plan=report.reference(retry_path), identity=new["identity_sha256"])
    review_path.write_text(json.dumps(review))
    with pytest.raises(ValueError):
        report.collect(plan, index, retry_reviews=[review_path], repetitions=10)


def resource_fixture(plan_path):
    """Convert one synthetic fixture job into a queued source and admitted move."""
    review_path, alternative_path = retry_fixture(plan_path)
    old = report.read(plan_path)
    old_job = old["jobs"][0]
    old_output = report.Path(old_job["output"])
    archived = plan_path.parent / "fixture-original-artifacts"
    old_output.rename(archived)
    old_queue_path = plan_path.parent / "queue.json"
    queue = report.read(old_queue_path)
    queue["jobs"][old_job["id"]]["status"] = "queued"
    old_queue_path.write_text(json.dumps(queue))
    alternative = report.read(alternative_path)
    new_job = alternative["jobs"][0]
    new_job["device"] = old["devices"][1]
    alternative.pop("identity_sha256")
    alternative["identity_sha256"] = report.digest(alternative)
    alternative_path.write_text(json.dumps(alternative))
    output = report.Path(new_job["output"])
    selected = output / "selected.json"
    selected.write_bytes((archived / "selected.json").read_bytes())
    history = output / "history.jsonl"
    history.write_bytes((archived / "fit/training-history.jsonl").read_bytes())
    raw = report.read(output / "report.json")
    raw.update(
        plan=alternative["identity_sha256"],
        job=new_job,
        hardware=new_job["device"],
        training_history=report.reference(history),
    )
    (output / "report.json").write_text(json.dumps(raw))
    entry = report.read(output / "registry.json")
    entry.update(
        plan=alternative["identity_sha256"],
        report=report.reference(output / "report.json"),
        selected=report.reference(selected),
    )
    (output / "registry.json").write_text(json.dumps(entry))
    queue_path = alternative_path.parent / "queue.json"
    queue = report.read(queue_path)
    queue["plan"] = alternative["identity_sha256"]
    queue_path.write_text(json.dumps(queue))
    admission_path = alternative_path.parent / "admission.json"
    admission_path.write_text(
        json.dumps(
            {
                "identity": alternative["identity_sha256"],
                "uuid": new_job["device"]["uuid"],
                "pid": 123,
            }
        )
    )
    review_path.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "task": old_job["task"],
                        "method": old_job["formulation"],
                        "original_plan": report.reference(plan_path),
                        "plan": report.reference(alternative_path),
                        "identity": alternative["identity_sha256"],
                        "admission": report.reference(admission_path),
                    }
                ]
            }
        )
    )
    return review_path, alternative_path, admission_path


def test_queued_resource_move_preserves_status_cost_and_actual_identity(tmp_path):
    plan, index = lora_campaign_fixture(tmp_path)
    review, alternative, _ = resource_fixture(plan)
    original_queue = report.reference(plan.parent / "queue.json")
    summary = report.collect(plan, index, resource_reviews=[review], repetitions=10)
    assert len(summary["completed"]) == len(summary["registry"]) == 8
    assert summary["status"] == "complete" and not summary["failures"]
    assert not summary["superseded_failed_attempts"]
    assert summary["cost"]["failed_fit_driver_seconds"] == 0
    original = summary["superseded_queued_resource_entries"][0]
    assert original["status"] == "queued" and "error" not in original and "report" not in original
    assert (
        summary["completed"][0]["execution_plan_identity_sha256"]
        == report.read(alternative)["identity_sha256"]
    )
    assert report.reference(plan.parent / "queue.json") == original_queue


@pytest.mark.parametrize(
    "defect",
    [
        "not_queued",
        "old_output",
        "admission_identity",
        "admission_uuid",
        "unapproved_device",
        "seed",
        "duplicate",
    ],
)
def test_resource_move_rejects_unadmitted_or_changed_jobs(tmp_path, defect):
    plan, index = lora_campaign_fixture(tmp_path)
    review_path, alternative_path, admission_path = resource_fixture(plan)
    review = report.read(review_path)
    new = report.read(alternative_path)
    admission = report.read(admission_path)
    if defect == "not_queued":
        path = plan.parent / "queue.json"
        queue = report.read(path)
        queue["jobs"][new["jobs"][0]["id"]]["status"] = "running"
        path.write_text(json.dumps(queue))
    elif defect == "old_output":
        report.Path(report.read(plan)["jobs"][0]["output"]).mkdir()
    elif defect == "admission_identity":
        admission["identity"] = "wrong"
    elif defect == "admission_uuid":
        admission["uuid"] = "wrong"
    elif defect == "duplicate":
        review["jobs"].append(copy.deepcopy(review["jobs"][0]))
    else:
        if defect == "seed":
            new["jobs"][0]["run_config"]["training_seed"] = 99
        else:
            new["jobs"][0]["device"]["uuid"] = "unapproved"
            admission["uuid"] = "unapproved"
        new.pop("identity_sha256")
        new["identity_sha256"] = report.digest(new)
        alternative_path.write_text(json.dumps(new))
        path = alternative_path.parent / "queue.json"
        queue = report.read(path)
        queue["plan"] = new["identity_sha256"]
        path.write_text(json.dumps(queue))
        review["jobs"][0].update(
            plan=report.reference(alternative_path), identity=new["identity_sha256"]
        )
        admission["identity"] = new["identity_sha256"]
    admission_path.write_text(json.dumps(admission))
    for binding in review["jobs"]:
        binding["admission"] = report.reference(admission_path)
    review_path.write_text(json.dumps(review))
    with pytest.raises(ValueError):
        report.collect(plan, index, resource_reviews=[review_path], repetitions=10)


def test_explicit_replay_omission_requires_all_other_checks():
    raw = {
        "checks": {key: True for key in report.CHECKS - {"resume", "frozen_resume"}},
        "portable_replay": {"performed": False, "optimizer_updates": 0},
    }
    job = {"verify_portable_replay": False}
    assert report.required_checks(raw, job)
    for defect in ("resume", "selected_reload", "performed", "updates", "recovery"):
        invalid = copy.deepcopy(raw)
        if defect == "resume":
            invalid["checks"]["resume"] = True
        elif defect == "selected_reload":
            invalid["checks"].pop("selected_reload")
        elif defect == "performed":
            invalid["portable_replay"]["performed"] = True
        elif defect == "updates":
            invalid["portable_replay"]["optimizer_updates"] = 1
        else:
            invalid["recovery"] = {}
        assert not report.required_checks(invalid, job)
    assert not report.required_checks(raw, {})


def test_geometry_uses_signed_model_manifest_without_tensor_reads(tmp_path):
    targets = [
        {"module_path": f"model.layers.0.mlp.{name}", "shape": shape, "rank": 2}
        for name, shape in (("gate_proj", [3, 2]), ("up_proj", [3, 2]), ("down_proj", [2, 3]))
    ]
    model = {"name": "fixture-model", "revision": "fixture"}
    spec = {
        "model": model,
        "config": {"num_hidden_layers": 1, "hidden_size": 2, "intermediate_size": 3},
        "targets": targets,
    }
    spec["identity_sha256"] = report.digest(spec)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    counts, paths = report.expected_geometry({"model": model, "model_spec": report.reference(path)})
    assert counts == {"independent": 6, "cutoff": 3, "lora": 15}
    assert paths == [target["module_path"] for target in targets]


def test_assessment_requires_measured_model_identity(tmp_path):
    path = tmp_path / "assessment.json"
    identity = {
        "role": "assessment",
        "common_transfer_assessment": False,
        "evaluation_ids_sha256": report.digest([r["example_id"] for r in rows()]),
    }
    model = {"name": "current-model", "revision": "pinned"}
    value = {
        "identity": identity,
        "rows": rows(),
        "metrics": report.metrics(rows()),
        "measurement_configuration": {"model": model},
    }
    path.write_text(json.dumps(value))
    report.assessment(report.reference(path), identity, model=model)
    with pytest.raises(ValueError, match="different model"):
        report.assessment(report.reference(path), identity, model={"name": "old-model"})


def test_lora_campaign_requires_all_declared_tasks_to_finish(tmp_path):
    plan, index = campaign_fixture(tmp_path)
    path = tmp_path / "queue.json"
    queue = json.loads(path.read_text())
    queue["jobs"][report.TASKS[-1] + "-lora"]["status"] = "queued"
    path.write_text(json.dumps(queue))
    summary = report.collect(plan, index, repetitions=10)
    assert summary["status"] == "incomplete" and len(summary["pending"]) == 1
    assert summary["macro"]["lora"]["status"] == "incomplete"
    assert summary["macro"]["lora"]["score"] is None
    output = tmp_path / "partial"
    report.publish(copy.deepcopy(summary), output)
    text = (output / "README.md").read_text()
    assert "Incomplete" in text and "required verification failed" not in text
    value = json.loads(plan.read_text())
    value["jobs"].pop()
    value.pop("identity_sha256")
    value["identity_sha256"] = report.digest(value)
    plan.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="each primary task"):
        report.collect(plan, index, repetitions=10)


@pytest.mark.parametrize("defect", ("count", "zero_identity", "registry", "version", "coverage"))
def test_collect_rejects_invalid_lora_intervention(tmp_path, defect):
    plan, index = campaign_fixture(tmp_path)
    root = tmp_path / "runs" / (report.TASKS[0] + "-lora")
    raw = json.loads((root / "report.json").read_text())
    entry = json.loads((root / "registry.json").read_text())
    if defect == "count":
        raw["adaptation"]["trainable_parameters"] = 84
        entry["adaptation"] = raw["adaptation"]
    elif defect == "zero_identity":
        raw["checks"].pop("zero_update_identity")
    elif defect == "registry":
        entry["adaptation"]["identity"]["rank"] = 2
    elif defect == "version":
        raw["adaptation"]["identity"]["peft_version"] = "another-version"
        entry["adaptation"] = raw["adaptation"]
    else:
        raw["adaptation"]["module_paths"][-1] = raw["adaptation"]["module_paths"][0]
        entry["adaptation"] = raw["adaptation"]
    (root / "report.json").write_text(json.dumps(raw))
    entry["report"] = report.reference(root / "report.json")
    (root / "registry.json").write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="LoRA identity|trainable count|MLP coverage"):
        report.collect(plan, index, repetitions=10)


def test_wandb_summary_requires_matching_run_and_sends_only_explicit_scalars(tmp_path, monkeypatch):
    raw = tmp_path / "report.json"
    raw.write_text(json.dumps({"tracking": {"id": "run-123"}}))
    item = {
        "id": "fever-cutoff",
        "report": report.reference(raw),
        **{
            stage: {"primary_score": score, "groups": 10, "rows": 10}
            for stage, score in (("base", 0.5), ("initial", 0.5), ("selected", 0.7))
        },
        "selected_minus_base": 0.2,
        "selected_minus_initial": 0.2,
        "supervised_assessment_ce": {"selected": 0.6},
        "selection_audit": {"passed": True},
        "selection": {"step": 4},
        "steps": 8,
        "ceiling": 12,
        "exposure": {"committed_examples": 100, "answer_tokens": 200},
        "driver_elapsed_seconds": 10,
    }
    run = SimpleNamespace(config={"plan": "bound-plan", "job": {"id": item["id"]}}, summary={})
    paths = []

    def get_run(path):
        paths.append(path)
        return run

    monkeypatch.setitem(
        sys.modules, "wandb", SimpleNamespace(Api=lambda: SimpleNamespace(run=get_run))
    )
    monkeypatch.setenv("WANDB_BASE_URL", "https://api.forge.coreweave.com")
    summary = {"plan_identity_sha256": "bound-plan", "completed": [item]}
    updates = report.publish_wandb_summaries(summary)
    assert paths == ["sunildkumar-nyu/qwen-spectral-gates/run-123"]
    assert updates[0]["values"] == run.summary
    assert run.summary["assessment/selected_primary"] == 0.7
    assert all(type(value) in (str, int, float, bool) for value in run.summary.values())
    run.summary.clear()
    run.config["job"]["id"] = "another-job"
    with pytest.raises(ValueError, match="does not match"):
        report.publish_wandb_summaries(summary)
    assert run.summary == {}
    monkeypatch.setenv("WANDB_BASE_URL", "https://another-backend")
    with pytest.raises(ValueError, match="approved"):
        report.publish_wandb_summaries(summary)


def rows():
    return [
        {
            "example_id": "a",
            "group_id": "shared",
            "primary_score": 0.0,
            "answer_nll": 1.0,
            "answer_tokens": 1,
        },
        {
            "example_id": "b",
            "group_id": "shared",
            "primary_score": 1.0,
            "answer_nll": 8.0,
            "answer_tokens": 2,
        },
        {
            "example_id": "c",
            "group_id": "other",
            "primary_score": 0.5,
            "answer_nll": 3.0,
            "answer_tokens": 3,
        },
    ]


def test_actual_token_denominator_and_unique_group_counts():
    result = report.metrics(rows())
    assert result["primary_score"] == 0.5
    assert result["scorer_ce"] == 2
    assert result["groups"] == 2 and result["rows"] == 3
    assert report.metrics(rows()[:2])["scorer_ce"] == 3
    with pytest.raises(ValueError, match="duplicate"):
        report.metrics(rows() + rows()[:1])


def test_assessment_binds_role_order_digest_and_recorded_metrics(tmp_path):
    records = rows()
    identity = {
        "role": "assessment",
        "common_transfer_assessment": False,
        "evaluation_ids_sha256": report.digest([row["example_id"] for row in records]),
    }
    result = {"identity": identity, "rows": records, "metrics": report.metrics(records)}
    path = tmp_path / "assessment.json"
    path.write_text(json.dumps(result))
    # Evaluation indices have extra identity/metric fields beyond path and SHA.
    ref = report.reference(path) | {"identity": identity, "metrics": result["metrics"]}
    assert report.assessment(ref, identity)[1]["primary_score"] == 0.5
    with pytest.raises(ValueError, match="membership"):
        report.assessment(ref, identity | {"role": "selection_validation"})
    result["rows"].reverse()
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="coverage"):
        report.assessment(report.reference(path), identity)
    result["rows"].reverse()
    result["metrics"]["primary_score"] = 0.6
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="metric"):
        report.assessment(report.reference(path), identity)


def test_paired_group_bootstrap_retains_duplicate_row_weights_and_negative_deltas():
    base = rows()
    initial = copy.deepcopy(base)
    selected = copy.deepcopy(base)
    selected[0]["primary_score"] = 0.5
    selected[1]["primary_score"] = 1.0
    selected[2]["primary_score"] = 0.0
    groups = report.paired_groups(base, initial, selected)
    assert [r["rows"] for r in groups] == [2, 1]
    interval = report.bootstrap(groups, repetitions=200)
    assert interval["selected_minus_base_95"] == pytest.approx([-0.5, 0.25])
    assert interval == report.bootstrap(groups, repetitions=200)
    selected[1]["group_id"] = "wrong"
    with pytest.raises(ValueError, match="paired"):
        report.paired_groups(base, initial, selected)


def test_macro_requires_exact_eight_primary_tasks_per_family():
    comparisons = []
    for family in report.FAMILIES:
        for task in report.TASKS:
            comparisons.append(
                {
                    "task": task,
                    "formulation": family,
                    "base": {"primary_score": 0.5},
                    "initial": {"primary_score": 0.45},
                    "selected": {"primary_score": 0.4},
                    "selected_minus_base": -0.1,
                    "selected_minus_initial": -0.05,
                }
            )
    complete = report.macro(comparisons)
    assert complete["independent"]["selected"] == 0.4
    assert complete["cutoff"]["selected_minus_base"] == -0.1
    incomplete = report.macro(comparisons[:-1])
    assert incomplete["cutoff"]["status"] == "incomplete"
    assert incomplete["cutoff"]["score"] is None
    extra = comparisons + [comparisons[0] | {"task": "truthfulqa_mc1"}]
    assert report.macro(extra)["independent"]["status"] == "incomplete"
    with pytest.raises(ValueError, match="Duplicate"):
        report.macro(comparisons + [comparisons[0]])


def test_dataset_overview_distinguishes_pending_and_negative_results():
    row = {
        "task": "fever",
        "formulation": "independent",
        "base": {"primary_score": 0.5},
        "selected": {"primary_score": 0.4},
        "selected_minus_base": -0.1,
    }
    table = report.overview([row])
    assert len(table) == 10  # Header, separator and exactly eight datasets.
    assert "| FEVER | 50.00 | 40.00 (-10.00) | Pending |" in table
    assert "| TruthfulQA | Pending | Pending | Pending |" in table
    with pytest.raises(ValueError, match="Duplicate"):
        report.overview([row, row])
    with pytest.raises(ValueError, match="base scores disagree"):
        report.overview([row, row | {"formulation": "cutoff", "base": {"primary_score": 0.6}}])


def test_device_transfer_binds_original_job_and_actual_hardware(tmp_path):
    original = {"host": "old", "uuid": "GPU-old"}
    actual = {"host": "new", "uuid": "GPU-new"}
    job = {"id": "tail", "device": original, "run_config": {"learning_rate": 0.3}}
    hardware = {"hardware": actual}
    manifest = {
        "original_plan_identity_sha256": "plan",
        "original_plan": {"path": "original.json", "sha256": "bound"},
        "original_jobs": {"tail": {"sha256": report.digest(job), "device": original}},
        "workers": [{"jobs": ["tail"], "device": actual}],
    }
    identity = report.digest(manifest)
    manifest["identity_sha256"] = identity
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    sidecar = tmp_path / "operational-transfer.json"
    sidecar.write_text(
        json.dumps(
            {
                "manifest": identity,
                "original_plan": manifest["original_plan"],
                "original_job_sha256": report.digest(job),
                "original_device": original,
                "execution_device": actual,
            }
        )
    )
    item = {
        "operational_transfer": identity,
        "operational_manifest": report.reference(path),
        "execution_device": actual,
    }
    assert (
        report.execution_provenance(item, job, hardware, tmp_path, "plan")["execution_device"]
        == actual
    )
    with pytest.raises(ValueError, match="original job"):
        report.execution_provenance(
            item, job | {"run_config": {"learning_rate": 1}}, hardware, tmp_path, "plan"
        )
    with pytest.raises(ValueError, match="Actual GPU"):
        report.execution_provenance(item, job, {"hardware": original}, tmp_path, "plan")
    with pytest.raises(ValueError, match="Actual GPU"):
        report.execution_provenance({}, job, hardware, tmp_path, "plan")


def test_selection_audit_keeps_ce_ties_separate_from_score_patience():
    job = {
        "fitting_rows": 5,
        "resolved": {"updates_per_epoch": 2},
        "run_config": {"microbatch_size": 1, "accumulation_steps": 3, "validation_steps": 1},
        "policy": {"grace_epochs": 0.5, "patience_epochs": 0.75, "score_min_delta": 0.001},
    }
    observations = [
        {"validation/step": step, "validation/primary_score": score, "validation/selection_ce": ce}
        for step, score, ce in ((0, 0.5, 3), (1, 0.502, 2), (2, 0.502, 1), (3, 0.502, 0.5))
    ]
    actual = {
        "steps": 3,
        "selection": {"step": 3, "primary_score": 0.502, "selection_ce": 0.5},
        "patience": {
            "anchor_score": 0.502,
            "anchor_examples": 3,
            "last_step": 3,
            "stop_reason": "validation_score_plateau",
        },
        "stop_reason": "validation_score_plateau",
    }
    assert report.audit_selection(observations, job, actual)["passed"]
    bad = copy.deepcopy(actual)
    bad["patience"]["anchor_examples"] = 8
    with pytest.raises(ValueError, match="replay"):
        report.audit_selection(observations, job, bad)
    with pytest.raises(ValueError, match="measurements"):
        report.audit_selection(observations[:-1], job, actual)


def test_selection_patience_uses_actual_short_epoch_exposure():
    job = {
        "fitting_rows": 9160,
        "resolved": {"updates_per_epoch": 72},
        "run_config": {"microbatch_size": 8, "accumulation_steps": 16, "validation_steps": 18},
        "policy": {"grace_epochs": 0.5, "patience_epochs": 0.75, "score_min_delta": 0.001},
    }
    observations = [
        {
            "validation/step": step,
            "validation/primary_score": 0.5 if step < 54 else 0.7,
            "validation/selection_ce": 2 - step / 100,
        }
        for step in range(0, 127, 18)
    ]
    actual = {
        "steps": 126,
        "selection": {"step": 126, "primary_score": 0.7, "selection_ce": 0.74},
        "patience": {
            "anchor_score": 0.7,
            "anchor_examples": 54 * 128,
            "last_step": 126,
            "stop_reason": "validation_score_plateau",
        },
        "stop_reason": "validation_score_plateau",
    }
    # Step 108 has only 6,856 examples since the anchor, 14 short of patience.
    assert report.audit_selection(observations, job, actual)["passed"]
