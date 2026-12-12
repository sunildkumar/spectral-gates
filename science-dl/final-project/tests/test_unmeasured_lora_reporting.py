"""CPU-only regression of published claims on synthetic full transfer reports."""

import copy
import json
import sys
from pathlib import Path

import pytest

# This works in a normal repository checkout. For the unexecuted overlay review,
# dependencies are supplied by the pinned parent source on PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import summarize_transfer as report
import transfer_campaign as transfer


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


@pytest.fixture(scope="module")
def full_reports(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_full_transfer")
    jobs = [{"id": "base", "family": "base", "source": None, "phase": "gates"}]
    jobs += [
        {"id": f + "-initial", "family": f, "source": None, "phase": "gates"}
        for f in ("independent", "cutoff")
    ]
    jobs += [
        {
            "id": task + "-" + family,
            "family": family,
            "source": task,
            "phase": "lora" if family == "lora" else "gates",
        }
        for family in report.FAMILIES
        for task in report.TASKS
    ]
    columns = [t for t in report.TASKS if t != "truthfulqa"] + [
        "truthfulqa_mc2",
        "truthfulqa_mc1",
        "truthfulqa_laser_pointwise",
    ]
    audit = {}
    for col in columns:
        audit[col] = {
            "rows": 2,
            "groups": 2,
            "ordered_group_ids_sha256": report.content_digest([col + ":g0", col + ":g1"]),
            "identity": {
                "evaluation_ids_sha256": report.content_digest([col + ":r0", col + ":r1"]),
                "destination": col,
            },
        }
    plan = {
        "model": {"name": transfer.qg.MODEL, "revision": transfer.qg.REVISION},
        "batch_size": 4,
        "artifact_root": str(root / "runs"),
        "jobs": jobs,
        "audit": {"columns": audit},
        "truthful_primary": "truthfulqa_mc2",
        "source_families": list(report.FAMILIES),
        "selected_primary_cells": 192,
        "reuse": "Legacy claim LoRAzero-updateisbase deliberately does not authorize substitution.",
    }
    plan["identity_sha256"] = report.content_digest(plan)
    plan_path = root / "plan.json"
    dump(plan_path, plan)
    config = {
        "model": plan["model"],
        "batch_size": 4,
        "fixture": "syntheticCPUonly; not scientific results",
    }
    raw = {}
    for job in jobs:
        if job["id"] == "base":
            scores = [0.25, 0.25]
        elif job["source"] is None:
            scores = [0.5, 0.25]
        else:
            scores = [1.0, 0.5]
        refs = {}
        for col in columns:
            rows = [
                {
                    "example_id": col + f":r{i}",
                    "group_id": col + f":g{i}",
                    "primary_score": v,
                    "answer_nll": 1.0 + i,
                    "answer_tokens": 1,
                }
                for i, v in enumerate(scores)
            ]
            m = report.row_metrics(rows)
            result = {
                "identity": audit[col]["identity"],
                "measurement_configuration": config,
                "rows": rows,
                "metrics": {
                    "primary_score": m["primary_score"],
                    "answer_nll": m["answer_nll"],
                    "answer_tokens": m["answer_tokens"],
                    "token_mean_answer_loss": m["scorer_ce"],
                },
            }
            path = root / "runs/runs" / job["id"] / (col + ".json")
            dump(path, result)
            refs[col] = report.reference(path)
        raw_report = {
            "job": job,
            "plan": plan["identity_sha256"],
            "checks": {"frozen": True, "complete_columns": True},
            "measurement_configuration": config,
            "columns": refs,
            "seconds": 1.0,
            "peak_vram_bytes": 0,
            "device": {"host": "syntheticCPUonly"},
        }
        path = root / "runs/runs" / job["id"] / "report.json"
        dump(path, raw_report)
        raw[job["id"]] = raw_report
    for name in (
        "base",
        "counterfact-independent",
        "counterfact-cutoff",
        "counterfact-lora",
    ):
        job = next(j for j in jobs if j["id"] == name)
        dump(
            root / "runs/qualification" / name / "report.json",
            {
                "plan": plan["identity_sha256"],
                "job": job,
                "qualification_only": True,
                "checks": {"frozen": True},
                "repeat_fixtures": {c: {"exact": True} for c in columns},
                "seconds": 0.1,
                "peak_vram_bytes": 0,
            },
        )
    report.summarize(plan_path, root / "candidate")
    return root, plan_path, plan, raw


def records(root, name):
    return [json.loads(line) for line in (root / name).read_text().splitlines()]


def test_primary_lora_initial_unmeasured_and_dense_base_contrasts_preserved(
    full_reports,
):
    root, *_ = full_reports
    new = records(root / "candidate", "cells.jsonl")
    assert len(new) == 192
    for row in new:
        assert (row["score"], row["base"], row["delta_base"]) == (0.75, 0.25, 0.5)
        assert row["paired_base"] == {
            "mean": 0.5,
            "ci95": [0.25, 0.75],
            "groups": 2,
            "rows": 2,
            "bootstrap_repeats": 2000,
            "seed": 25,
        }
        assert row["initialization_status"] == (
            "unmeasured" if row["family"] == "lora" else "measured"
        )
        if row["family"] == "lora":
            assert row["initial"] is row["delta_initial"] is row["paired_initial"] is None
        else:
            assert row["initial"] == 0.375 and row["delta_initial"] == 0.375
            assert row["paired_initial"] == {
                "mean": 0.375,
                "ci95": [0.25, 0.5],
                "groups": 2,
                "rows": 2,
                "bootstrap_repeats": 2000,
                "seed": 25,
            }


def test_secondary_lora_initial_unmeasured_preserves_base_and_gate_contrasts(
    full_reports,
):
    root, *_ = full_reports
    new = records(root / "candidate", "truthful-secondary.jsonl")
    assert len(new) == 54
    for row in new:
        assert row["macro_weight"] == 0
        if row["source"] is not None:
            assert row["score"] == 0.75 and row["delta_base"] == 0.5
            assert row["paired_base"]["ci95"] == [0.25, 0.75]
        if row["family"] == "lora":
            assert row["delta_initial"] is row["paired_initial"] is None
        elif row["source"] is not None:
            assert row["delta_initial"] == 0.375
            assert row["paired_initial"]["ci95"] == [0.25, 0.5]


def test_macros_and_overview_never_fabricate_lora_initial(full_reports):
    root, *_ = full_reports
    for row in records(root / "candidate", "macros.jsonl"):
        assert row["score"] == 0.75 and row["base"] == 0.25 and row["delta_base"] == 0.5
        if row["family"] == "lora":
            assert row["initial"] is row["delta_initial"] is None
        else:
            assert row["initial"] == 0.375 and row["delta_initial"] == 0.375
    summary = json.loads((root / "candidate/summary.json").read_text())
    assert summary["initialization_comparisons"]["lora"] == "unmeasured"
    for role in ("diagonal", "off_diagonal"):
        assert summary["overview"]["lora"][role]["delta_initial"] is None
        assert summary["overview"]["lora"][role]["delta_base"] == 0.5


def test_readable_outputs_mark_unmeasured_and_plot_exists(full_reports):
    root, *_ = full_reports
    text = (root / "candidate/source-macros.md").read_text()
    assert text.count("N/A (unmeasured)") >= 8
    assert "LoRA initialization is unmeasured" in (root / "candidate/results.md").read_text()
    assert (root / "candidate/transfer.png").read_bytes().startswith(b"\x89PNG")


def test_complete_macro_rejects_partial_initial_coverage():
    cells = [
        {
            "destination": t,
            "score": 0.75,
            "base": 0.25,
            "initial": None,
            "delta_base": 0.5,
            "delta_initial": None,
        }
        for t in report.TASKS
    ]
    assert report.complete_macro(cells)["delta_initial"] is None
    cells[0]["initial"] = 0.1
    with pytest.raises(ValueError, match="Partial initialization"):
        report.complete_macro(cells)


def test_complete_macro_still_requires_all_eight_destinations():
    with pytest.raises(ValueError, match="exactly eight"):
        report.complete_macro([])


def test_paired_identity_order_and_group_fail_closed():
    selected = {
        "identity": {"scope": "fixed"},
        "rows": [
            {"example_id": "a", "group_id": "g1", "primary_score": 1.0},
            {"example_id": "b", "group_id": "g2", "primary_score": 0.5},
        ],
    }
    for defect in ("identity", "order", "group"):
        changed = copy.deepcopy(selected)
        if defect == "identity":
            changed["identity"] = {"scope": "different"}
        elif defect == "order":
            changed["rows"].reverse()
        else:
            changed["rows"][0]["group_id"] = "different"
        with pytest.raises(ValueError):
            report.paired(selected, changed)


@pytest.mark.parametrize("key", ["score", "base", "delta_base"])
def test_required_macro_measurements_cannot_be_unmeasured(key):
    cells = [
        {
            "destination": task,
            "score": 0.75,
            "base": 0.25,
            "initial": None,
            "delta_base": 0.5,
            "delta_initial": None,
        }
        for task in report.TASKS
    ]
    for row in cells:
        row[key] = None
    with pytest.raises(ValueError, match="coverage"):
        report.complete_macro(cells)


def test_coverage_and_metric_tampering_still_rejected():
    config = {"model": "fixture"}
    audit = {
        "identity": {"evaluation_ids_sha256": report.content_digest(["row"])},
        "rows": 1,
        "groups": 1,
        "ordered_group_ids_sha256": report.content_digest(["group"]),
    }
    value = {
        "identity": audit["identity"],
        "measurement_configuration": config,
        "rows": [
            {
                "example_id": "row",
                "group_id": "group",
                "primary_score": 1.0,
                "answer_nll": 1.0,
                "answer_tokens": 1,
            }
        ],
        "metrics": {
            "primary_score": 1.0,
            "answer_nll": 1.0,
            "answer_tokens": 1,
            "token_mean_answer_loss": 1.0,
        },
    }
    report.audit_result(value, audit, config)
    changed = copy.deepcopy(value)
    changed["rows"][0]["example_id"] = "other"
    with pytest.raises(ValueError, match="coverage"):
        report.audit_result(changed, audit, config)
    changed = copy.deepcopy(value)
    changed["metrics"]["primary_score"] = 0.0
    with pytest.raises(ValueError, match="arithmetic"):
        report.audit_result(changed, audit, config)
