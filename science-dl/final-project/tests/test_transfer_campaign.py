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
