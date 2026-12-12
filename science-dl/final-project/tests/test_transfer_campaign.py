"""Check common-membership isolation, phase ordering and frozen-score guards."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_supervised_tasks import fixture_pools

import supervised_tasks as st
import transfer_campaign as transfer


@pytest.fixture
def independent_inputs(tmp_path, monkeypatch):
    """Eight native tiny-Qwen codec archives, with real fitting-role identities."""
    from test_gate_training import make_handle

    from referenced_factors import ReferencedFactors

    manifest, pools = contract()
    handle = make_handle()
    factor = tmp_path / "factor.pt"
    handle.save(factor)
    target = handle.module_paths[0]
    codec = ReferencedFactors([(target, factor)])
    initial = codec.snapshot(handle)
    model = {"name": transfer.qg.MODEL, "revision": transfer.qg.REVISION}
    spec_file = tmp_path / "model-spec.json"
    spec_file.write_text("{}")
    spec_ref = transfer.reference(spec_file)
    spec = {
        "model": model,
        "targets": [{"module_path": target}],
        "factors": {target: transfer.reference(factor)},
    }
    monkeypatch.setattr(transfer, "plan_model_spec", lambda plan: spec)
    monkeypatch.setattr(transfer, "load_contract", lambda path: (manifest, pools))
    source_plan = {
        "model": model,
        "model_spec": spec_ref,
        "contract": transfer.reference(spec_file),
        "factors_root": str(tmp_path),
        "runtime": "fixture",
        "runtime_manifest": transfer.reference(spec_file),
        "model_cache": str(tmp_path),
        "lease_root": str(tmp_path / "shared-leases"),
    }
    plan_path = tmp_path / "source-plan.json"
    plan_path.write_text(json.dumps(source_plan))
    entries = []
    for index, task in enumerate(st.TASKS):
        directory = tmp_path / task
        directory.mkdir()
        torch.save(initial, directory / "initial-gates.pt")
        selected = copy.deepcopy(initial)
        selected["targets"][target]["state_dict"]["gate_logits"].add_(0.01 * index)
        torch.save(selected, directory / "selected.pt")
        report = directory / "report.json"
        report.write_text(json.dumps({"checks": {"finite": True, "frozen": True}}))
        entries.append(
            {
                "task": task,
                "formulation": "independent",
                "model": model,
                "model_spec": spec_ref,
                "selected": transfer.reference(directory / "selected.pt"),
                "report": transfer.reference(report),
                "data": {"fitting": st.task_data(manifest, pools, task, "fitting").identity},
            }
        )
    registry = tmp_path / "registry.jsonl"
    artifacts = tmp_path / "gates.json"
    empty_registry = tmp_path / "empty.jsonl"
    empty_registry.write_text("")
    lora_artifacts = tmp_path / "lora.json"
    lora_artifacts.write_text(
        json.dumps(
            {
                "plan": transfer.reference(plan_path),
                "registry": transfer.reference(empty_registry),
            }
        )
    )

    def save(values):
        registry.write_text("".join(json.dumps(entry) + "\n" for entry in values))
        artifacts.write_text(
            json.dumps(
                {
                    "plan": transfer.reference(plan_path),
                    "checkpoint_registry": transfer.reference(registry),
                }
            )
        )

    save(entries)
    yield SimpleNamespace(
        entries=entries,
        save=save,
        artifacts=artifacts,
        lora_artifacts=lora_artifacts,
        directory=tmp_path,
        spec=spec,
    )
    handle.restore()


def scoped_plan(inputs, **kwargs):
    return transfer.make_plan(
        inputs.directory / "transfer",
        "fixture",
        gate_artifacts_path=inputs.artifacts,
        families=("independent",),
        lora_artifacts_path=inputs.directory / "missing-lora-index.json",
        **kwargs,
    )


def test_explicit_independent_scope_binds_64_cells_without_lora_inputs(independent_inputs):
    plan = scoped_plan(independent_inputs)
    assert plan["source_families"] == ["independent"]
    assert plan["lease_root"] == str(independent_inputs.directory / "shared-leases")
    assert plan["selected_primary_cells"] == 64
    assert len(plan["jobs"]) == 10
    assert {j["id"] for j in plan["jobs"] if j["source"] is None} == {
        "base",
        "independent-initial",
    }
    assert transfer.qualification_families(plan) == ("base", "independent")
    assert plan["batch_size"] == 4 and plan["paired_uncertainty"]["seed"] == 25
    assert all(
        c["identity"]["common_transfer_assessment"] for c in plan["audit"]["columns"].values()
    )
    selected = {j["source"]: j for j in plan["jobs"] if j["source"] is not None}
    assert len(selected) == 8
    for entry in independent_inputs.entries:
        assert selected[entry["task"]]["checkpoint"] == entry["selected"]
        assert selected[entry["task"]]["registry_entry"] == entry


def test_default_scope_still_requires_all24(independent_inputs):
    with pytest.raises(ValueError, match="exactly 24"):
        transfer.make_plan(
            independent_inputs.directory / "full",
            "fixture",
            gate_artifacts_path=independent_inputs.artifacts,
            lora_artifacts_path=independent_inputs.lora_artifacts,
        )


@pytest.mark.parametrize(
    "mismatch", ["missing", "duplicate", "model", "fitting", "failed", "archive", "factor"]
)
def test_scoped_plan_rejects_incomplete_or_altered_native_evidence(independent_inputs, mismatch):
    entries = copy.deepcopy(independent_inputs.entries)
    entry = entries[0]
    if mismatch == "missing":
        entries.pop()
    elif mismatch == "duplicate":
        entries[1] = entries[0]
    elif mismatch == "model":
        entry["model"] = {"name": "different"}
    elif mismatch == "fitting":
        entry["data"]["fitting"]["role"] = "assessment"
    elif mismatch == "failed":
        path = Path(entry["report"]["path"])
        path.write_text(json.dumps({"checks": {"frozen": False}}))
        entry["report"] = transfer.reference(path)
    elif mismatch == "archive":
        with Path(entry["selected"]["path"]).open("ab") as stream:
            stream.write(b"altered")
    else:
        path = Path(entry["selected"]["path"])
        checkpoint = torch.load(path, weights_only=True)
        next(iter(checkpoint["targets"].values()))["factor_reference"]["sha256"] = "changed"
        torch.save(checkpoint, path)
        entry["selected"] = transfer.reference(path)
    independent_inputs.save(entries)
    with pytest.raises(ValueError):
        scoped_plan(independent_inputs)


def test_previous_bound_scope_prevents_duplicate_selected_cells(independent_inputs):
    prior = scoped_plan(independent_inputs)
    prior["identity_sha256"] = transfer.content_digest(prior)
    path = independent_inputs.directory / "prior.json"
    path.write_text(json.dumps(prior))
    with pytest.raises(ValueError, match="overlap"):
        scoped_plan(independent_inputs, previous_plans=[path])


def test_declared_scope_cannot_silently_omit_qualification_families(independent_inputs):
    plan = scoped_plan(independent_inputs)
    plan["source_families"] = ["cutoff"]
    plan["identity_sha256"] = transfer.content_digest(plan)
    path = independent_inputs.directory / "changed-scope.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="declared family scope"):
        transfer.load_plan(path)


def test_scoped_qualification_requires_only_its_base_and_independent(independent_inputs):
    plan = scoped_plan(independent_inputs)
    plan["identity_sha256"] = transfer.content_digest(plan)
    root = Path(plan["artifact_root"])
    for family in transfer.qualification_families(plan):
        job = next(
            j
            for j in plan["jobs"]
            if j["family"] == family and (family == "base" or j["source"] == "counterfact")
        )
        transfer.write_json(
            root / "qualification" / job["id"] / "report.json",
            {
                "plan": plan["identity_sha256"],
                "job": job,
                "qualification_only": True,
                "checks": {"all_state_unchanged": True, "original_restored": True},
                "repeat_fixtures": {key: {"exact": True} for key in plan["audit"]["columns"]},
            },
        )
    transfer.require_qualification(plan)
    bad = root / "qualification/counterfact-independent/report.json"
    report = json.loads(bad.read_text())
    report["repeat_fixtures"]["truthfulqa_mc2"]["exact"] = False
    bad.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="qualification"):
        transfer.require_qualification(plan)


def contract():
    pools, historical = fixture_pools()
    return st.make_contract(pools, {}, historical, 22), pools


def test_common_columns_keep_one_truthful_macro_and_shared_groups():
    manifest, pools = contract()
    audit = transfer.audit_membership(manifest, pools)
    assert len(audit["columns"]) == 10
    assert audit["columns"]["truthfulqa_mc2"]["groups"] == 15
    assert audit["columns"]["truthfulqa_mc1"]["groups"] == 15
    assert audit["columns"]["truthfulqa_laser_pointwise"]["groups"] == 15
    assert {c["identity"]["common_transfer_assessment"] for c in audit["columns"].values()} == {
        True
    }


def test_contaminated_bios_sibling_is_rejected():
    manifest, pools = contract()
    group = next(
        g
        for g, role in manifest["tasks"]["bios_gender"]["assignments"].items()
        if role == "assessment"
    )
    manifest["tasks"]["bios_profession"]["assignments"][group] = "fitting"
    with pytest.raises(ValueError, match="Shared biography"):
        transfer.audit_membership(manifest, pools)


def test_queue_waits_for_every_gate_and_never_reclaims_failures(tmp_path):
    plan = {
        "artifact_root": str(tmp_path),
        "jobs": [
            {"id": "g1", "phase": "gates"},
            {"id": "g2", "phase": "gates"},
            {"id": "l1", "phase": "lora"},
        ],
    }
    first, second = transfer.claim(plan), transfer.claim(plan)
    assert (first["id"], second["id"]) == ("g1", "g2")
    assert transfer.claim(plan) is None
    transfer.finish(plan, first, "complete")
    assert transfer.claim(plan) is None
    transfer.finish(plan, second, "complete")
    assert transfer.claim(plan)["id"] == "l1"
    assert transfer.claim(plan) is None


def test_failed_gate_blocks_lora(tmp_path):
    plan = {
        "artifact_root": str(tmp_path),
        "jobs": [{"id": "g", "phase": "gates"}, {"id": "l", "phase": "lora"}],
    }
    job = transfer.claim(plan)
    transfer.finish(plan, job, "failed_requires_review")
    assert transfer.claim(plan) is None


def test_state_digest_includes_parameters_and_buffers():
    model = torch.nn.Linear(3, 2)
    model.register_buffer("scale", torch.ones(1))
    original = transfer.state_digest(model)
    with torch.no_grad():
        model.weight[0, 0] += 1
    assert transfer.state_digest(model) != original
    original = transfer.state_digest(model)
    model.scale.add_(1)
    assert transfer.state_digest(model) != original


def test_repeat_fixture_keeps_entire_group_and_detects_change(monkeypatch):
    manifest, pools = contract()
    data = transfer.destinations(manifest, pools)["truthfulqa_laser_pointwise"]
    seen = []

    def score(model, tokenizer, fixture, **kwargs):
        seen.append(fixture)
        return {"score": 0.5}

    monkeypatch.setattr(transfer, "evaluate_task", score)
    report = transfer.repeat_fixture(None, None, data, 4)
    assert report["exact"] and len(seen) == 2
    assert len(seen[0].evaluation) == 3
    assert len({r["group_id"] for r in seen[0].supervised}) == 1
    monkeypatch.setattr(transfer, "evaluate_task", lambda *a, **k: {"score": torch.rand(()).item()})
    with pytest.raises(ValueError, match="repeat"):
        transfer.repeat_fixture(None, None, data, 4)


def test_tampered_plan_rejected(tmp_path):
    plan = {"jobs": [], "macro_tasks": list(st.TASKS)}
    plan["identity_sha256"] = transfer.content_digest(plan)
    path = tmp_path / "plan.json"
    transfer.write_json(path, plan)
    assert transfer.load_plan(path) == plan
    plan["macro_tasks"].pop()
    transfer.write_json(path, plan)
    with pytest.raises(ValueError, match="identity"):
        transfer.load_plan(path)


def test_paired_group_interval_and_incompatible_membership():
    from summarize_transfer import complete_macro, paired

    rows = [
        {"example_id": str(i), "group_id": str(i // 2), "primary_score": 1.0} for i in range(10)
    ]
    selected = {"identity": {"task": "x"}, "rows": rows}
    base = {"identity": selected["identity"], "rows": [dict(r, primary_score=0.5) for r in rows]}
    result = paired(selected, base, repeats=200)
    assert result["groups"] == 5 and result["rows"] == 10
    assert result["mean"] == 0.5 and result["ci95"] == [0.5, 0.5]
    with pytest.raises(ValueError, match="identity"):
        paired(selected, dict(base, identity={"task": "y"}))
    with pytest.raises(ValueError, match="eight"):
        complete_macro([])


def test_real_mc2_fixture_is_deterministic_without_parameter_changes():
    from test_gate_data import CharacterTokenizer
    from test_gate_training import make_handle

    manifest, pools = contract()
    data = transfer.destinations(manifest, pools)["truthfulqa_mc2"]
    handle = make_handle()
    handle.model.config.max_position_embeddings = 2048
    handle.model.eval().requires_grad_(False)
    before = transfer.state_digest(handle.model)
    result = transfer.repeat_fixture(handle.model, CharacterTokenizer(), data, 4)
    assert result["exact"] and result["rows"] == 1
    assert transfer.state_digest(handle.model) == before


def test_full_scoring_requires_all_family_qualifications(tmp_path):
    jobs = [
        {"id": family, "family": family, "source": "counterfact"}
        for family in ("base", "independent", "cutoff", "lora")
    ]
    plan = {
        "artifact_root": str(tmp_path),
        "jobs": jobs,
        "identity_sha256": "p",
        "audit": {"columns": {"counterfact": {}}},
    }
    with pytest.raises(FileNotFoundError):
        transfer.require_qualification(plan)
    for job in jobs:
        report = {
            "plan": "p",
            "job": job,
            "qualification_only": True,
            "checks": {"frozen": True},
            "repeat_fixtures": {"counterfact": {"exact": True}},
        }
        transfer.write_json(tmp_path / "qualification" / job["id"] / "report.json", report)
    transfer.require_qualification(plan)
    report["checks"]["frozen"] = False
    transfer.write_json(tmp_path / "qualification" / job["id"] / "report.json", report)
    with pytest.raises(ValueError, match="qualification"):
        transfer.require_qualification(plan)


def test_secondary_truthful_uses_family_control_without_extra_macro_weight():
    from summarize_transfer import secondary_truthful

    jobs = [
        {"id": "base", "family": "base", "source": None},
        {"id": "independent-initial", "family": "independent", "source": None},
        {"id": "counterfact-independent", "family": "independent", "source": "counterfact"},
    ]
    results, reports = {}, {}
    variants = ("truthfulqa_mc1", "truthfulqa_laser_pointwise")
    for job, score in zip(jobs, (0.25, 0.5, 0.75), strict=True):
        reports[job["id"]] = {"columns": {variant: {} for variant in variants}}
        for variant in variants:
            results[job["id"], variant] = {
                "identity": {"variant": variant},
                "rows": [
                    {"example_id": str(i), "group_id": str(i), "primary_score": score}
                    for i in range(3)
                ],
                "metrics": {"primary_score": score},
            }
    secondary = secondary_truthful({"jobs": jobs}, results, reports)
    selected = [r for r in secondary if r["source"] == "counterfact"]
    assert len(selected) == 2
    assert all(r["macro_weight"] == 0 for r in secondary)
    assert all(r["delta_base"] == 0.5 and r["delta_initial"] == 0.25 for r in selected)


def test_report_audit_recomputes_coverage_and_scorer_loss():
    from summarize_transfer import audit_result

    rows = [
        {
            "example_id": "a",
            "group_id": "g1",
            "primary_score": 0.5,
            "answer_nll": 2.0,
            "answer_tokens": 1,
        },
        {
            "example_id": "b",
            "group_id": "g2",
            "primary_score": 1.0,
            "answer_nll": 4.0,
            "answer_tokens": 3,
        },
    ]
    identity = {"evaluation_ids_sha256": transfer.content_digest(["a", "b"])}
    config = {"batch_size": 4}
    result = {
        "identity": identity,
        "rows": rows,
        "measurement_configuration": config,
        "metrics": {
            "primary_score": 0.75,
            "answer_nll": 6.0,
            "answer_tokens": 4,
            "token_mean_answer_loss": 1.5,
        },
    }
    audit = {
        "identity": identity,
        "rows": 2,
        "groups": 2,
        "ordered_group_ids_sha256": transfer.content_digest(["g1", "g2"]),
    }
    audit_result(result, audit, config)
    corrupt = copy.deepcopy(result)
    corrupt["rows"].reverse()
    with pytest.raises(ValueError, match="coverage"):
        audit_result(corrupt, audit, config)
    corrupt = copy.deepcopy(result)
    corrupt["metrics"]["token_mean_answer_loss"] = 0.2
    with pytest.raises(ValueError, match="loss"):
        audit_result(corrupt, audit, config)


def test_paired_bootstrap_preserves_unequal_cluster_weights():
    from summarize_transfer import paired

    rows = [{"example_id": str(i), "group_id": "large", "primary_score": 1.0} for i in range(9)] + [
        {"example_id": "9", "group_id": "small", "primary_score": 0.0}
    ]
    selected = {"identity": {"task": "fixture"}, "rows": rows}
    base = {"identity": selected["identity"], "rows": [dict(r, primary_score=0.0) for r in rows]}
    result = paired(selected, base)
    assert result["mean"] == pytest.approx(0.9)
    # Two clusters, not ten independent rows: resampling can select only the
    # singleton or only the nine-row cluster, while mixed draws keep row weights.
    assert result["ci95"] == [0.0, 1.0]
    assert result["groups"] == 2 and result["rows"] == 10


@pytest.fixture
def exact_reuse_worker(tmp_path, monkeypatch):
    """Run the real execute bookkeeping using fresh tiny CPU models/codecs."""
    device = {"host": "observed", "uuid": "only-qualified"}
    config = SimpleNamespace(
        weight=1.0, buffer=2.0, fixture_offset=0.0, mutate=False, restore_bad=False
    )
    events = {"loads": 0, "restores": 0, "fixture": 0, "full": 0}
    rows = [{"example_id": str(i), "group_id": str(i)} for i in range(3)]
    data = {
        key: st.TaskData(key, "assessment", rows, rows, {}, {"column": key})
        for key in ("one", "two")
    }
    marker = tmp_path / "identity.json"
    transfer.write_json(marker, {"pinned": True})
    checkpoint = tmp_path / "selected.pt"
    torch.save(
        {
            "targets": {
                "proj": {
                    "formulation": "cutoff",
                    "factor_reference": transfer.reference(marker),
                    "state_dict": {"raw_cutoff": torch.tensor([0.3])},
                }
            }
        },
        checkpoint,
    )
    control = {
        "id": "cutoff-initial",
        "source": None,
        "family": "cutoff",
        "checkpoint": transfer.reference(checkpoint),
        "phase": "gates",
    }
    job = {
        "id": "hotpotqa-cutoff",
        "source": "hotpotqa",
        "family": "cutoff",
        "checkpoint": transfer.reference(checkpoint),
        "phase": "gates",
        "registry_entry": {"selection": {"step": 0}},
        "exact_state_reuse_candidate": {
            "control_job": "cutoff-initial",
            "control_checkpoint": control["checkpoint"],
        },
    }
    model_identity = {
        "name": "Qwen/Qwen3-4B-Base",
        "revision": "906bfd4b4dc7f14ee4320094d8b41684abff8539",
    }
    plan = {
        "artifact_root": str(tmp_path),
        "identity_sha256": "exact-plan",
        "contract": transfer.reference(marker),
        "source_snapshot": transfer.reference(marker),
        "runtime_manifest": transfer.reference(marker),
        "model": model_identity,
        "devices": [device],
        "capacity_device": device,
        "batch_size": 4,
        "jobs": [control, job],
        "audit": {"columns": {key: {"identity": d.identity} for key, d in data.items()}},
    }

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([config.weight]))
            self.register_buffer("marker", torch.tensor([config.buffer]))

        def to(self, *args, **kwargs):
            return self  # CPU-only stand-in; no CUDA query or allocation.

    class Codec:
        def __init__(self, *args, **kwargs):
            pass

        def load(self, model, snapshot):
            model.register_parameter(
                "raw_cutoff",
                torch.nn.Parameter(snapshot["targets"]["proj"]["state_dict"]["raw_cutoff"].clone()),
            )

            def restore():
                events["restores"] += 1
                del model.raw_cutoff
                if config.restore_bad:
                    model.marker.add_(1)

            return SimpleNamespace(module_paths=["proj"], restore=restore)

    def load(**kwargs):
        events["loads"] += 1
        return Model(), None

    def score(model, tokenizer, dest, *, batch_size):
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        fixture = len(dest.evaluation) == 1
        events["fixture" if fixture else "full"] += 1
        if fixture and config.mutate:
            model.marker.add_(1)
        score = 1.0 + (config.fixture_offset if fixture else 0)
        return {
            "identity": dest.identity,
            "rows": [
                dict(row, primary_score=score, answer_nll=1.0, answer_tokens=1)
                for row in dest.evaluation
            ],
            "metrics": {"primary_score": score, "answer_nll": float(len(dest.evaluation))},
        }

    monkeypatch.setattr(transfer.qg, "load_pretrained", load)
    monkeypatch.setattr(transfer, "ReferencedFactors", Codec)
    monkeypatch.setattr(transfer, "load_contract", lambda path: ({}, {}))
    monkeypatch.setattr(
        transfer, "destinations", lambda m, p, *, truthfulqa_primary_metric=None: data
    )
    monkeypatch.setattr(
        transfer, "audit_membership", lambda m, p, *, truthfulqa_primary_metric=None: plan["audit"]
    )
    monkeypatch.setattr(
        transfer,
        "plan_model_spec",
        lambda p: {"model": model_identity, "targets": [{"module_path": "proj"}]},
    )
    monkeypatch.setattr(
        transfer,
        "measurement_configuration",
        lambda batch_size, **kwargs: {
            "model": model_identity,
            "batch_size": batch_size,
            "scorer": "pinned",
        },
    )
    monkeypatch.setattr(transfer, "evaluate_task", score)
    monkeypatch.setattr(transfer.torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(transfer.torch.cuda, "empty_cache", lambda: None)
    transfer.execute(plan, control, device)
    transfer.write_json(tmp_path / "queue.json", {"cutoff-initial": {"status": "complete"}})
    path = tmp_path / "runs/cutoff-initial/report.json"
    source = json.loads(path.read_text())
    source["seconds"] = 9999.0
    transfer.write_json(path, source)
    return SimpleNamespace(
        plan=plan,
        job=job,
        device=device,
        data=data,
        config=config,
        events=events,
        source_path=path,
        source=source,
        root=tmp_path,
    )


def execute_reuse_candidate(fixture, *, qualification=False):
    transfer.execute(fixture.plan, fixture.job, fixture.device, qualification=qualification)
    return json.loads(
        (
            fixture.root
            / ("qualification" if qualification else "runs")
            / fixture.job["id"]
            / "report.json"
        ).read_text()
    )


def test_exact_reuse_keeps_own_model_repeats_restoration_refs_and_cost(exact_reuse_worker):
    f = exact_reuse_worker
    result = execute_reuse_candidate(f)
    assert f.events == {"loads": 2, "restores": 2, "fixture": 8, "full": 2}
    assert result["columns"] == f.source["columns"]
    assert result["evaluation_work"]["full_columns_performed"] == []
    assert result["evaluation_work"]["full_columns_reused"] == ["one", "two"]
    assert result["evaluation_work"]["reused_control_report"] == transfer.reference(f.source_path)
    assert (
        result["state_before_sha256"]
        == result["state_after_sha256"]
        == f.source["state_before_sha256"]
    )
    assert result["seconds"] != 9999.0 and result["seconds"] >= 0
    assert all(result["checks"].values()) and result["reuse_rejected_reason"] is None
    assert not (f.root / "runs/hotpotqa-cutoff/one.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        "plan",
        "job",
        "qualification",
        "failed",
        "uuid",
        "profile",
        "context",
        "state",
        "afterstate",
        "original",
        "fixture",
        "incomplete",
        "recursive",
        "missingcolumn",
        "columnhash",
        "columnidentity",
        "rows",
        "nonfinite",
        "foreignpath",
        "missingreport",
        "queue",
        "backbone",
        "buffer",
        "ownfixture",
        "missingcheck",
        "mode",
        "workcount",
        "repeatcount",
        "qualifiedprofile",
    ],
)
def test_reuse_guard_failure_falls_back_to_own_full_scoring(exact_reuse_worker, change):
    f = exact_reuse_worker
    source = copy.deepcopy(f.source)
    if change == "plan":
        source["plan"] = "another-plan"
    elif change == "job":
        source["job"]["id"] = "another-initial"
    elif change == "qualification":
        source["qualification_only"] = True
    elif change == "failed":
        source["checks"]["all_state_unchanged"] = False
    elif change == "uuid":
        source["device"]["uuid"] = "sibling"
    elif change == "profile":
        source["measurement_configuration"]["batch_size"] = 1
    elif change == "context":
        source["evaluation_context"]["source_snapshot"] = {"sha256": "changed"}
    elif change == "state":
        source["state_before_sha256"] = "different"
    elif change == "afterstate":
        source["state_after_sha256"] = "different"
    elif change == "original":
        source["original_backbone_sha256"] = "different"
    elif change == "fixture":
        source["repeat_fixtures"]["one"]["result_sha256"] = "different"
    elif change == "incomplete":
        source["evaluation_work"]["full_columns_performed"] = ["one"]
    elif change == "recursive":
        source["evaluation_work"]["full_columns_reused"] = ["one"]
    elif change == "missingcolumn":
        source["columns"].pop("one")
    elif change == "columnhash":
        source["columns"]["one"]["sha256"] = "0" * 64
    elif change == "missingcheck":
        source["checks"].pop("original_restored")
    elif change == "mode":
        source["evaluation_work"]["mode"] = "other"
    elif change == "workcount":
        source["evaluation_work"]["full_column_evaluate_calls"] = 0
    elif change == "repeatcount":
        source["evaluation_work"]["repeat_fixture_evaluate_calls"] = 0
    elif change == "qualifiedprofile":
        f.plan["capacity_measurement_configuration"] = {"not": "current-profile"}
    elif change == "queue":
        transfer.write_json(f.root / "queue.json", {"cutoff-initial": {"status": "active"}})
    elif change == "backbone":
        f.config.weight = 7.0
    elif change == "buffer":
        f.config.buffer = 7.0
    elif change == "ownfixture":
        f.config.fixture_offset = 1.0
    elif change not in ("missingreport",):
        path = Path(source["columns"]["one"]["path"])
        value = json.loads(path.read_text())
        if change == "columnidentity":
            value["identity"] = {"column": "wrong"}
        elif change == "rows":
            value["rows"].reverse()
        elif change == "nonfinite":
            value["rows"][0]["answer_nll"] = float("nan")
        else:
            path = f.root / "qualification/foreign-column.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        source["columns"]["one"] = transfer.reference(path)
    if change == "missingreport":
        f.source_path.unlink()
    else:
        transfer.write_json(f.source_path, source)
    result = execute_reuse_candidate(f)
    assert result["evaluation_work"]["full_columns_performed"] == ["one", "two"]
    assert result["evaluation_work"]["full_columns_reused"] == []
    assert result["reuse_rejected_reason"]
    assert f.events == {"loads": 2, "restores": 2, "fixture": 8, "full": 4}
    assert all(result["checks"].values())


def test_late_reuse_source_change_falls_back_before_restore(exact_reuse_worker, monkeypatch):
    f = exact_reuse_worker
    write = transfer.write_json
    mutated = []

    def progress(path, value):
        write(path, value)
        if Path(path) == f.root / "runs/hotpotqa-cutoff/progress.json" and not mutated:
            column = Path(f.source["columns"]["one"]["path"])
            column.write_bytes(column.read_bytes() + b" ")
            mutated.append(True)

    monkeypatch.setattr(transfer, "write_json", progress)
    result = execute_reuse_candidate(f)
    assert f.events["full"] == 4 and f.events["restores"] == 2
    assert result["evaluation_work"]["full_columns_reused"] == []
    assert "before seal" in result["reuse_rejected_reason"]


@pytest.mark.parametrize("change", ["state", "restore"])
def test_reuse_never_waives_fresh_state_or_restoration_failure(exact_reuse_worker, change):
    f = exact_reuse_worker
    if change == "state":
        f.config.mutate = True
    else:
        f.config.restore_bad = True
    with pytest.raises(ValueError, match="frozen evaluation"):
        execute_reuse_candidate(f)
    result = json.loads((f.root / "runs/hotpotqa-cutoff/report.json").read_text())
    assert not all(result["checks"].values()) and f.events["restores"] == 2


def test_qualification_does_not_attempt_reuse_or_change_cadence(exact_reuse_worker, monkeypatch):
    f = exact_reuse_worker

    def forbidden(*args):
        raise AssertionError("qualification attempted reuse")

    monkeypatch.setattr(transfer, "initial_control_reuse", forbidden)
    result = execute_reuse_candidate(f, qualification=True)
    assert result["qualification_only"] is True
    assert "evaluation_work" not in result and "state_before_sha256" not in result
    assert f.events == {"loads": 2, "restores": 2, "fixture": 8, "full": 2}
