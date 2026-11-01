"""Bind synthetic complete transfer archives to their real scope and controls."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from test_analyze_transfer_gates import geometry_fixture, seal_geometry_manifest

import analyze_transfer_gates as a


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))
    return a.reference(path)


def publish_summary(f):
    f["summary"]["reports"] = f["report_refs"]
    cells_path = f["summary_path"].parent / "cells.jsonl"
    cells_path.write_text("".join(json.dumps(c) + "\n" for c in f["cells"]))
    write(f["summary_path"], f["summary"])
    write(
        f["summary_path"].parent / "artifacts.json",
        {"summary.json": a.reference(f["summary_path"]), "cells.jsonl": a.reference(cells_path)},
    )


def fixture(
    tmp_path,
    groups,
    *,
    legacy=False,
    reuse=False,
    plan_damage=None,
    repeat_prior=False,
    lora_without_factors=False,
    capacity_profile=True,
):
    base, spec, manifest = geometry_fixture(tmp_path, layers=2, rank=4, intermediate=8)
    base["model"]["revision"] = spec["model"]["revision"] = spec["tokenizer"]["revision"] = (
        "906bfd4b4dc7f14ee4320094d8b41684abff8539"
    )
    seal_geometry_manifest(base, spec, manifest)
    for ref in base["factor_references"].values():
        p = Path(ref["path"])
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"stat-only tiny fixture")
        p.chmod(0o444)
    columns = [s if s != "truthfulqa" else "truthfulqa_mc2" for s in a.TASKS]
    plans, paths = [], []
    for index, families in enumerate(groups):
        root = tmp_path / f"scope{index}"
        device = {"uuid": f"fixtureUUID{index}"}
        software = {
            name: "fixture-version"
            for name in ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")
        }
        config = {
            "model": base["model"],
            "batch_size": 4,
            "fixture": True,
            "max_length": 2048,
            "software": software,
            "python": "3.13.fixture",
            "cuda_runtime": "fixture-CUDA",
            "scorer_sha256": "a" * 64,
            "numerics": {
                "dtype": "float32",
                "attention": "eager",
                "tf32_matmul": False,
                "tf32_cudnn": False,
                "deterministic_algorithms": False,
            },
        }
        runtime_ref = write(
            tmp_path / "runtime.json", {"python": "3.13.fixture", "packages": software}
        )
        source_ref = write(
            root / "sources/source-manifest.json",
            {"head": f"head{index}", "files": {"suite_scoring.py": "a" * 64}},
        )
        controls = [{"id": "base", "family": "base", "source": None}]
        controls += [
            {
                "id": f + "-initial",
                "family": f,
                "source": None,
                "checkpoint": {"path": str(root / (f + "-initial.pt")), "sha256": "d" * 64},
            }
            for f in a.FAMILIES
            if f in families
        ]
        jobs = controls + [
            {
                "id": task + "-" + family,
                "family": family,
                "source": task,
                "checkpoint": {
                    "path": str(root / (task + "-" + family + ".pt")),
                    "sha256": "e" * 64,
                },
                "registry_entry": {"selection": {"step": 0 if task == "hotpotqa" else 54}},
            }
            for family in families
            for task in a.TASKS
        ]
        if reuse and "cutoff" in families:
            job = next(j for j in jobs if j["id"] == "hotpotqa-cutoff")
            control = next(j for j in jobs if j["id"] == "cutoff-initial")
            job["exact_state_reuse_candidate"] = {
                "control_job": control["id"],
                "control_checkpoint": control["checkpoint"],
                "small_checkpoint_state_sha256": "f" * 64,
            }
        p = {
            **copy.deepcopy(base),
            "jobs": jobs,
            "artifact_root": str(root),
            "source_families": families,
            "batch_size": 4,
            "truthful_primary": "truthfulqa_mc2",
            "audit": {"columns": {key: {"identity": key} for key in columns}},
            "contract": {"sha256": "contract"},
            "source_snapshot": source_ref,
            "runtime_manifest": runtime_ref,
            "execution": {},
            "devices": [device],
            "capacity_device": device,
            "capacity_measurement_configuration": config,
            "exploratory_hypotheses": ["synthetic"],
        }
        if not capacity_profile:
            p.pop("capacity_measurement_configuration")
        if lora_without_factors and set(families) == {"lora"}:
            p["factor_references"] = None
        plans.append(p)
        paths.append(root / "plan.json")
    if plan_damage:
        plan_damage(plans)
    refs = []
    for index, (plan, path) in enumerate(zip(plans, paths, strict=True)):
        if index == len(plans) - 1:
            plan["previous_plans"] = refs.copy() + (refs[:1] if repeat_prior else [])
        plan["identity_sha256"] = a.content_digest(plan)
        refs.append(write(path, plan))
    root_ref = refs[-1]
    reports, report_refs, scopes, work_records = {}, {}, {}, {}
    for plan, plan_ref in zip(plans, refs, strict=True):
        scope_reports, scope_refs = {}, {}
        for job in plan["jobs"]:
            root = Path(plan["artifact_root"]) / "runs" / job["id"]
            column_refs = {
                key: write(root / (key + ".json"), {"fixture": True, "identity": key})
                for key in columns
            }
            report = {
                "job": job,
                "plan": plan["identity_sha256"],
                "qualification_only": False,
                "checks": {
                    "all_state_unchanged": True,
                    "original_restored": True,
                    "complete_columns": True,
                },
                "columns": column_refs,
                "device": plan["devices"][0],
                "measurement_configuration": config,
                "evaluation_context": {
                    "source_snapshot": plan["source_snapshot"],
                    "runtime_manifest": plan["runtime_manifest"],
                    "contract": plan["contract"],
                    "model_spec": plan["model_spec"],
                    "execution": {},
                    "audit_sha256": a.content_digest(plan["audit"]),
                },
                "state_before_sha256": "1" * 64,
                "state_after_sha256": "1" * 64,
                "original_backbone_sha256": "2" * 64,
                "repeat_fixtures": {key: {"exact": True} for key in columns},
                "seconds": 12.0,
            }
            result = {
                "mode": "unreported_legacy",
                "performed_calls": None,
                "reuse_lineage_verified": None,
            }
            if reuse and job["id"] in ("cutoff-initial", "hotpotqa-cutoff"):
                performed = job["id"] == "cutoff-initial"
                if not performed:
                    report["columns"] = scope_reports["cutoff-initial"]["columns"]
                work = {
                    "mode": "full_columns_performed" if performed else "full_columns_reused",
                    "repeat_fixture_evaluate_calls": 2 * len(columns),
                    "full_columns_performed": columns if performed else [],
                    "full_columns_reused": [] if performed else columns,
                    "full_column_evaluate_calls": len(columns) if performed else 0,
                    "reused_control_report": None if performed else scope_refs["cutoff-initial"],
                    "reused_column_refs": {}
                    if performed
                    else scope_reports["cutoff-initial"]["columns"],
                }
                report["evaluation_work"] = work
                result = {
                    "mode": work["mode"],
                    "native": work,
                    "reuse_lineage_verified": not performed,
                }
                if not performed:
                    result["control_report"] = scope_refs["cutoff-initial"]
            ref = write(root / "report.json", report)
            key = job["id"] if legacy else plan["identity_sha256"] + "/" + job["id"]
            reports[key] = report
            report_refs[key] = ref
            work_records[key] = result
            scope_reports[job["id"]] = report
            scope_refs[job["id"]] = ref
        for family in plan["source_families"]:
            scopes[family] = (plan_ref, scope_reports, scope_refs)
    cells = []
    for family in (*a.FAMILIES, "lora"):
        plan_ref, raw, rr = scopes[family]
        for source in a.TASKS:
            for destination in a.TASKS:
                key = "truthfulqa_mc2" if destination == "truthfulqa" else destination
                initial = None if family == "lora" else family + "-initial"
                cells.append(
                    {
                        "family": family,
                        "source": source,
                        "destination": destination,
                        "evidence": raw[source + "-" + family]["columns"][key],
                        "execution_plan": plan_ref,
                        "report_evidence": rr[source + "-" + family],
                        "base_report_evidence": rr["base"],
                        "base_evidence": raw["base"]["columns"][key],
                        "initial_evidence": None
                        if initial is None
                        else raw[initial]["columns"][key],
                        "initial": None if initial is None else 0.5,
                        "delta_initial": None if initial is None else 0.2,
                        "paired_initial": None if initial is None else {"ci95": [0.0, 0.4]},
                        "initialization_status": "unmeasured" if initial is None else "measured",
                    }
                )
    qualification_costs = {}
    for plan in plans:
        prefix = "" if legacy else plan["identity_sha256"] + "/"
        for name in ("base", *("counterfact-" + family for family in plan["source_families"])):
            key = prefix + name
            q = copy.deepcopy(reports[key])
            q["qualification_only"] = True
            q["columns"] = {}
            qref = write(Path(plan["artifact_root"]) / "qualification" / name / "report.json", q)
            qualification_costs[key] = {"report": qref, "seconds": 0.1, "peak_vram_bytes": 0}
    summary = {
        "plan": root_ref,
        "selected_cells": 192,
        "reports": report_refs,
        "qualification_costs": qualification_costs,
    }
    if not legacy:
        summary["execution_plans"] = [root_ref, *refs[:-1]]
    if reuse:
        summary["evaluation_work"] = work_records
    f = {
        "root": paths[-1],
        "summary_path": tmp_path / "published/summary.json",
        "summary": summary,
        "plans": plans,
        "reports": reports,
        "report_refs": report_refs,
        "cells": cells,
        "base": base,
    }
    f["summary_path"].parent.mkdir()
    publish_summary(f)
    return f


@pytest.mark.parametrize(
    "groups,legacy,count",
    [
        ([("independent", "cutoff", "lora")], True, 27),
        ([("independent",), ("cutoff", "lora")], False, 28),
        ([("independent",), ("cutoff",), ("lora",)], False, 29),
    ],
)
def test_exact_192_original_owners_dynamic_report_counts(tmp_path, groups, legacy, count):
    f = fixture(tmp_path, groups, legacy=legacy)
    x = a.read_analysis_inputs(f["root"], f["summary_path"])
    assert len(x["owners"]) == 24 and len(x["cells"]) == 192
    assert sum(len(s["reports"]) for s in x["scopes"].values()) == count
    assert len(x["execution_plans"]) == len(groups)
    assert all(w["performed_calls"] is None for w in x["evaluation_work"].values())
    assert all(not guard["stat"]["st_mode"] & 0o222 for guard in x["basis_stat_guards"])


def test_legacy_sole_scope_derivation_without_native_relabeling(tmp_path):
    f = fixture(tmp_path, [("independent", "cutoff", "lora")], legacy=True)
    for cell in f["cells"]:
        for k in (
            "execution_plan",
            "report_evidence",
            "base_report_evidence",
            "base_evidence",
            "initial_evidence",
        ):
            cell.pop(k)
    publish_summary(f)
    x = a.read_analysis_inputs(f["root"], f["summary_path"])
    assert "execution_plan" not in x["cells"][0]
    assert len(x["owners"]) == 24


def test_reused_control_columns_keep_selected_logical_report_and_time(tmp_path):
    f = fixture(tmp_path, [("independent",), ("cutoff", "lora")], reuse=True)
    x = a.read_analysis_inputs(f["root"], f["summary_path"])
    scope, job = x["owners"]["cutoff", "hotpotqa"]
    report = scope["reports"][job["id"]]
    assert report["columns"] == scope["reports"]["cutoff-initial"]["columns"]
    assert report["seconds"] == 12.0 and report["job"]["id"] == "hotpotqa-cutoff"
    assert (
        x["evaluation_work"][scope["plan"]["identity_sha256"] + "/hotpotqa-cutoff"][
            "reuse_lineage_verified"
        ]
        is True
    )


@pytest.mark.parametrize(
    "damage",
    [
        "128",
        "duplicate_cell",
        "missing_cell",
        "extra_report",
        "missing_report",
        "missing_scope",
        "duplicate_scope",
        "extra_scope",
        "cell_plan",
        "selected_report",
        "base_report",
        "base_column",
        "initial_column",
        "missing_joined_ref",
        "lora_initial",
        "lora_delta",
        "lora_ci",
        "lora_label",
        "unaccepted_work",
        "changed_work",
        "writable_basis",
    ],
)
def test_rehashed_invalid_archives_fail_before_checkpoint_or_output(tmp_path, monkeypatch, damage):
    f = fixture(
        tmp_path,
        [("independent",), ("cutoff", "lora")],
        reuse=damage in ("unaccepted_work", "changed_work"),
    )
    cells, summary = f["cells"], f["summary"]
    gate = next(c for c in cells if c["family"] == "cutoff")
    other = next(c for c in cells if c["family"] == "independent")
    lora = next(c for c in cells if c["family"] == "lora")
    if damage == "128":
        summary["selected_cells"] = 128
    elif damage == "duplicate_cell":
        cells[-1] = copy.deepcopy(cells[0])
    elif damage == "missing_cell":
        cells.pop()
    elif damage == "extra_report":
        f["report_refs"]["extraneous"] = next(iter(f["report_refs"].values()))
    elif damage == "missing_report":
        f["report_refs"].pop(next(iter(f["report_refs"])))
    elif damage == "missing_scope":
        summary["execution_plans"].pop()
    elif damage == "duplicate_scope":
        summary["execution_plans"].append(summary["execution_plans"][0])
    elif damage == "extra_scope":
        summary["execution_plans"].append(
            {"path": str(tmp_path / "extra.json"), "sha256": "f" * 64}
        )
    elif damage == "cell_plan":
        gate["execution_plan"] = other["execution_plan"]
    elif damage == "selected_report":
        gate["report_evidence"] = other["report_evidence"]
    elif damage == "base_report":
        gate["base_report_evidence"] = other["base_report_evidence"]
    elif damage == "base_column":
        gate["base_evidence"] = other["base_evidence"]
    elif damage == "initial_column":
        gate["initial_evidence"] = other["initial_evidence"]
    elif damage == "missing_joined_ref":
        gate.pop("execution_plan")
    elif damage == "lora_initial":
        lora["initial"] = 0.0
    elif damage == "lora_delta":
        lora["delta_initial"] = 0.0
    elif damage == "lora_ci":
        lora["paired_initial"] = {"ci95": [0, 0]}
    elif damage == "lora_label":
        lora["initialization_status"] = "measured"
    elif damage == "unaccepted_work":
        summary.pop("evaluation_work")
    elif damage == "changed_work":
        next(w for w in summary["evaluation_work"].values() if w["mode"] == "full_columns_reused")[
            "reuse_lineage_verified"
        ] = False
    elif damage == "writable_basis":
        Path(next(iter(f["base"]["factor_references"].values()))["path"]).chmod(0o644)
    publish_summary(f)

    def forbidden(*args, **kwargs):
        raise AssertionError("No checkpoint or plot before valid input gate")

    monkeypatch.setattr(a, "checkpoint_outputs", forbidden)
    monkeypatch.setattr(a, "plot", forbidden)
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        a.analyze(f["root"], f["summary_path"], tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_no_hidden_large_reads_or_heavy_plan_loaders(tmp_path, monkeypatch):
    f = fixture(tmp_path, [("independent",), ("cutoff",), ("lora",)])
    original = Path.open

    def small_only(path, *args, **kwargs):
        assert path.suffix != ".pt" and path.suffix != ".safetensors", (
            "Forbidden factor/model/checkpoint read"
        )
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", small_only)

    def forbidden(*args, **kwargs):
        raise AssertionError("Heavy loader forbidden")

    monkeypatch.setattr(a, "load_plan", forbidden, raising=False)
    import supervised_campaign
    import transfer_campaign

    monkeypatch.setattr(transfer_campaign, "load_plan", forbidden)
    monkeypatch.setattr(supervised_campaign, "plan_model_spec", forbidden)
    assert len(a.read_analysis_inputs(f["root"], f["summary_path"])["cells"]) == 192


def test_existing_analysis_loop_routes_each_original_scope_without_new_math(tmp_path, monkeypatch):
    f = fixture(tmp_path, [("independent",), ("cutoff",), ("lora",)], lora_without_factors=True)
    calls = []

    def outputs(ref, family, factors, geometry):
        calls.append((ref, family))
        return np.full(
            (geometry["target_count"], geometry["rank"]), 1.0 if "initial" in ref["path"] else 0.5
        )

    monkeypatch.setattr(a, "checkpoint_outputs", outputs)

    def plot_stub(pairs, profiles, output, geometry):
        for name in ("distances.png", "profiles.png"):
            (output / name).write_bytes(b"synthetic unit-test plot placeholder")

    monkeypatch.setattr(a, "plot", plot_stub)
    result = a.analyze(f["root"], f["summary_path"], tmp_path / "output")
    assert len(calls) == 18
    profiles = [
        json.loads(line) for line in (tmp_path / "output/profiles.jsonl").read_text().splitlines()
    ]
    assert len(profiles) == 16
    for p in profiles:
        scope = f["plans"][0 if p["family"] == "independent" else 1]
        assert p["execution_plan"] == a.reference(Path(scope["artifact_root"]) / "plan.json")
        assert p["initial_report_evidence"]["path"].startswith(scope["artifact_root"])
    # Existing analyze returns its result summary to the CLI.
    assert result is None or result["execution_plans"] == f["summary"]["execution_plans"]


@pytest.mark.parametrize(
    "damage",
    [
        "overlap",
        "missing_source",
        "duplicate_job",
        "batch",
        "model",
        "canonical",
        "conflicting_parent",
    ],
)
def test_rehashed_plan_defects_fail_closed_at_metadata_gate(tmp_path, damage):
    f = fixture(tmp_path, [("independent",), ("cutoff", "lora")])
    plan = f["plans"][-1]
    if damage == "overlap":
        for job in plan["jobs"]:
            if job["family"] == "lora":
                job["family"] = "independent"
        plan["source_families"] = ["independent", "cutoff"]
    elif damage == "missing_source":
        plan["jobs"].pop()
    elif damage == "duplicate_job":
        plan["jobs"].append(copy.deepcopy(plan["jobs"][0]))
    elif damage == "batch":
        plan["batch_size"] = 2
    elif damage == "model":
        plan["model"]["revision"] = "other"
    elif damage == "conflicting_parent":
        plan["previous_plans"][0]["sha256"] = "f" * 64
    if damage != "canonical":
        plan.pop("identity_sha256")
        plan["identity_sha256"] = a.content_digest(plan)
    else:
        plan["batch_size"] = 2
    root_ref = write(f["root"], plan)
    f["summary"]["plan"] = root_ref
    f["summary"]["execution_plans"][0] = root_ref
    publish_summary(f)
    with pytest.raises(ValueError):
        a.read_analysis_inputs(f["root"], f["summary_path"])


@pytest.mark.parametrize(
    "damage", ["plan", "job", "qualification", "check", "required_check", "columns"]
)
def test_rehashed_raw_report_is_verified_against_own_original_scope(tmp_path, damage):
    f = fixture(tmp_path, [("independent",), ("cutoff", "lora")])
    key = next(k for k in f["reports"] if k.endswith("/fever-cutoff"))
    report = f["reports"][key]
    if damage == "plan":
        report["plan"] = "other"
    elif damage == "job":
        report["job"] = {**report["job"], "source": "other"}
    elif damage == "qualification":
        report["qualification_only"] = True
    elif damage == "check":
        report["checks"]["complete_columns"] = False
    elif damage == "required_check":
        report["checks"].pop("original_restored")
    elif damage == "columns":
        report["columns"].pop(next(iter(report["columns"])))
    f["report_refs"][key] = write(Path(f["report_refs"][key]["path"]), report)
    publish_summary(f)
    with pytest.raises(ValueError, match="original full scoring verification"):
        a.read_analysis_inputs(f["root"], f["summary_path"])


def test_repeated_identical_prior_reference_is_visited_once(tmp_path):
    f = fixture(tmp_path, [("independent",), ("cutoff", "lora")], repeat_prior=True)
    x = a.read_analysis_inputs(f["root"], f["summary_path"])
    assert len(x["scopes"]) == 2 and len(x["owners"]) == 24


@pytest.mark.parametrize(
    "damage", ["device", "model", "batch", "scope_profile", "gate_initial", "gate_status"]
)
def test_own_scope_profile_and_measured_gate_initialization_retained(tmp_path, damage):
    f = fixture(tmp_path, [("independent",), ("cutoff", "lora")])
    if damage.startswith("gate"):
        c = next(c for c in f["cells"] if c["family"] == "cutoff")
        c["initial" if damage == "gate_initial" else "initialization_status"] = None
    else:
        key = next(k for k in f["reports"] if k.endswith("/fever-cutoff"))
        report = f["reports"][key]
        if damage == "device":
            report["device"] = {"uuid": "other"}
        elif damage == "model":
            report["measurement_configuration"] = {
                **report["measurement_configuration"],
                "model": {"name": "other"},
            }
        elif damage == "batch":
            report["measurement_configuration"] = {
                **report["measurement_configuration"],
                "batch_size": 1,
            }
        elif damage == "scope_profile":
            report["measurement_configuration"] = {
                **report["measurement_configuration"],
                "fixture": "other",
            }
        f["report_refs"][key] = write(Path(f["report_refs"][key]["path"]), report)
    publish_summary(f)
    with pytest.raises(ValueError):
        a.read_analysis_inputs(f["root"], f["summary_path"])


def test_actual_factory_lora_only_none_basis_uses_original_gate_scope_geometry(tmp_path):
    f = fixture(tmp_path, [("independent",), ("cutoff",), ("lora",)], lora_without_factors=True)
    original = a.reference(f["root"])
    assert f["plans"][-1]["factor_references"] is None
    x = a.read_analysis_inputs(f["root"], f["summary_path"])
    scope, _ = x["owners"]["lora", "fever"]
    assert scope["plan"]["factor_references"] is None
    assert scope["geometry_source_plan"] == x["families"]["independent"]["reference"]
    assert scope["geometry"] == x["families"]["cutoff"]["geometry"]
    assert len(x["basis_stat_guards"]) == 6
    assert a.reference(f["root"]) == original


def test_lora_only_cannot_introduce_a_different_unused_basis_mapping(tmp_path):
    def changed(plans):
        plans[-1]["factor_references"] = {"foreign": {"path": "unread.pt", "sha256": "f" * 64}}

    f = fixture(
        tmp_path,
        [("independent",), ("cutoff",), ("lora",)],
        lora_without_factors=True,
        plan_damage=changed,
    )
    with pytest.raises(ValueError, match="inconsistent unused basis"):
        a.read_analysis_inputs(f["root"], f["summary_path"])


def rebind_reports(f):
    by_path = {}
    for key, report in f["reports"].items():
        updated = write(Path(f["report_refs"][key]["path"]), report)
        f["report_refs"][key] = updated
        by_path[updated["path"]] = updated
    for cell in f["cells"]:
        for name in ("report_evidence", "base_report_evidence"):
            if name in cell:
                cell[name] = by_path[cell[name]["path"]]
    publish_summary(f)


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("capacity_profile", [True, False])
@pytest.mark.parametrize("damage", ["profile", "scorer", "runtime", "numerics", "batch", "model"])
def test_uniform_rehashed_unqualified_profiles_reject_before_checkpoint(
    tmp_path, monkeypatch, legacy, capacity_profile, damage
):
    groups = (
        [("independent", "cutoff", "lora")] if legacy else [("independent",), ("cutoff", "lora")]
    )
    f = fixture(tmp_path, groups, legacy=legacy, capacity_profile=capacity_profile)
    wrong = copy.deepcopy(next(iter(f["reports"].values()))["measurement_configuration"])
    if damage == "profile":
        wrong["max_length"] = 512
    elif damage == "scorer":
        wrong["scorer_sha256"] = "f" * 64
    elif damage == "runtime":
        wrong["software"]["torch"] = "unqualified"
        wrong["python"] = "unqualified"
        wrong["cuda_runtime"] = "unqualified"
    elif damage == "numerics":
        wrong["numerics"]["tf32_matmul"] = True
        wrong["numerics"]["tf32_cudnn"] = True
    elif damage == "batch":
        wrong["batch_size"] = 1
    elif damage == "model":
        wrong["model"]["revision"] = "unqualified"
    for report in f["reports"].values():
        report["measurement_configuration"] = copy.deepcopy(wrong)
    rebind_reports(f)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unqualified uniform profiles must stop before checkpoints/plots")

    monkeypatch.setattr(a, "checkpoint_outputs", forbidden)
    monkeypatch.setattr(a, "plot", forbidden)
    with pytest.raises(ValueError, match="profile"):
        a.analyze(f["root"], f["summary_path"], tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("capacity_profile", [True, False])
def test_exact_qualified_profiles_allow_original_scope_uuid_differences(
    tmp_path, legacy, capacity_profile
):
    groups = (
        [("independent", "cutoff", "lora")] if legacy else [("independent",), ("cutoff", "lora")]
    )
    f = fixture(tmp_path, groups, legacy=legacy, capacity_profile=capacity_profile)
    x = a.read_analysis_inputs(f["root"], f["summary_path"])
    assert len(x["cells"]) == 192
    assert len({str(s["plan"]["devices"]) for s in x["scopes"].values()}) == len(groups)
    for scope in x["scopes"].values():
        assert all(
            r["measurement_configuration"] == scope["qualified_profile"]
            for r in scope["reports"].values()
        )
        assert bool(scope["qualification_profile_evidence"]) is (not capacity_profile)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_qualification",
        "qualification_job",
        "qualification_device",
        "qualification_check",
        "qualification_plan",
        "qualification_scorer",
        "qualification_runtime",
        "cell_profile",
    ],
)
def test_legacy_qualification_is_original_plan_bound_not_self_declared(tmp_path, damage):
    f = fixture(tmp_path, [("independent",), ("cutoff", "lora")], capacity_profile=False)
    costs = f["summary"]["qualification_costs"]
    key = next(iter(costs))
    if damage == "missing_qualification":
        costs.pop(key)
    elif damage == "cell_profile":
        f["cells"][0]["measurement_configuration"] = {"scorer_sha256": "unqualified"}
    else:
        path = Path(costs[key]["report"]["path"])
        q = json.loads(path.read_text())
        if damage == "qualification_job":
            q["job"] = {**q["job"], "id": "other"}
        elif damage == "qualification_device":
            q["device"] = {"uuid": "other"}
        elif damage == "qualification_check":
            q["checks"]["all_state_unchanged"] = False
        elif damage == "qualification_plan":
            q["plan"] = "other"
        elif damage == "qualification_scorer":
            q["measurement_configuration"]["scorer_sha256"] = "unqualified"
        elif damage == "qualification_runtime":
            q["measurement_configuration"]["software"]["torch"] = "unqualified"
        costs[key]["report"] = write(path, q)
    publish_summary(f)
    with pytest.raises((ValueError, KeyError)):
        a.read_analysis_inputs(f["root"], f["summary_path"])
