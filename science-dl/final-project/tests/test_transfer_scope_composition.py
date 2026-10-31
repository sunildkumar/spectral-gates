"""CPU fixtures for model-bound counts and original two-scope provenance."""

import copy
import json
from pathlib import Path

import pytest
import test_unmeasured_lora_reporting as fixture_support

# Reuse the complete-report fixture without suppressing unused-import checks.
dump, records, report = fixture_support.dump, fixture_support.records, fixture_support.report
full_reports = fixture_support.full_reports


def make_scopes(full_reports, tmp_path):
    _, _, original, raw = full_reports
    scopes = []
    for name, families, base_score, initial_score in [
        ("independent64", ["independent"], 0.25, 0.375),
        ("cutoff_lora128", ["cutoff", "lora"], 0.5, 0.625),
    ]:
        p = copy.deepcopy(original)
        p["artifact_root"] = str(tmp_path / name)
        p["source_families"] = families
        p["selected_primary_cells"] = len(families) * 64
        p["jobs"] = [j for j in p["jobs"] if j["family"] in families + ["base"]]
        if scopes:
            p["previous_plans"] = [report.reference(scopes[0])]
        p.pop("identity_sha256")
        p["identity_sha256"] = report.content_digest(p)
        path = tmp_path / (name + ".json")
        dump(path, p)
        for job in p["jobs"]:
            saved = copy.deepcopy(raw[job["id"]])
            saved["plan"] = p["identity_sha256"]
            saved["columns"] = {}
            for col, source_ref in raw[job["id"]]["columns"].items():
                result = json.loads(Path(source_ref["path"]).read_text())
                if job["id"] == "base" or job["source"] is None:
                    score = base_score if job["id"] == "base" else initial_score
                    for row in result["rows"]:
                        row["primary_score"] = score
                    result["metrics"]["primary_score"] = score
                archive = Path(p["artifact_root"]) / "runs" / job["id"] / (col + ".json")
                dump(archive, result)
                saved["columns"][col] = report.reference(archive)
            dump(Path(p["artifact_root"]) / "runs" / job["id"] / "report.json", saved)
        for family in ["base"] + families:
            job = next(
                j
                for j in p["jobs"]
                if j["id"] == ("base" if family == "base" else "counterfact-" + family)
            )
            dump(
                Path(p["artifact_root"]) / "qualification" / job["id"] / "report.json",
                {
                    "job": job,
                    "plan": p["identity_sha256"],
                    "qualification_only": True,
                    "checks": {"frozen": True},
                    "repeat_fixtures": {c: {"exact": True} for c in p["audit"]["columns"]},
                    "seconds": 0.1,
                    "peak_vram_bytes": 0,
                },
            )
        scopes.append(path)
    return scopes


def test_two_original_scopes_keep_distinct_base_and_initializer_provenance(full_reports, tmp_path):
    scopes = make_scopes(full_reports, tmp_path)
    original_refs = {str(p): report.reference(p) for p in tmp_path.rglob("*.json")}
    out = tmp_path / "summary"
    summary = report.summarize(scopes[1], out)
    cells = records(out, "cells.jsonl")
    assert len(cells) == 192
    assert (
        len(summary["execution_plans"]) == 2
        and len(summary["reports"]) == 28
        and summary["shared_controls"] == 4
    )
    assert summary["total_process_seconds"] == 28.0
    assert len(summary["qualification_costs"]) == 5
    assert summary["qualification_process_seconds"] == pytest.approx(0.5)
    for c in cells:
        family = c["family"]
        scope = json.loads((scopes[0] if family == "independent" else scopes[1]).read_text())
        assert c["base"] == (0.25 if family == "independent" else 0.5)
        assert c["delta_base"] == (0.5 if family == "independent" else 0.25)
        base = json.loads((Path(scope["artifact_root"]) / "runs/base/report.json").read_text())
        key = "truthfulqa_mc2" if c["destination"] == "truthfulqa" else c["destination"]
        assert c["base_evidence"] == base["columns"][key]
        assert (
            c["execution_plan"]["sha256"]
            == report.reference(scopes[0] if family == "independent" else scopes[1])["sha256"]
        )
        assert c["report_evidence"] == report.reference(
            Path(scope["artifact_root"]) / "runs" / (c["source"] + "-" + family) / "report.json"
        )
        assert c["base_report_evidence"] == report.reference(
            Path(scope["artifact_root"]) / "runs/base/report.json"
        )
        if family == "lora":
            assert c["initial"] is c["delta_initial"] is c["initial_evidence"] is None
        else:
            assert c["initial"] == (0.375 if family == "independent" else 0.625)
            initial = json.loads(
                (
                    Path(scope["artifact_root"]) / "runs" / (family + "-initial") / "report.json"
                ).read_text()
            )
            assert c["initial_evidence"] == initial["columns"][key]
    secondary = records(out, "truthful-secondary.jsonl")
    assert len(secondary) == 56 and all(row["macro_weight"] == 0 for row in secondary)
    for row in secondary:
        if row["family"] == "lora":
            assert row["delta_initial"] is row["paired_initial"] is None
            assert row["delta_base"] == 0.25
    assert summary["shared_base_identity"]["passed"] is False
    assert summary["shared_base_identity"]["absolute_tolerance"] == 1e-12
    assert all(
        c["maximum_absolute_row_difference"] == 0.25
        for c in summary["shared_base_identity"]["comparisons"]
    )
    assert "FAILED" in (out / "results.md").read_text()
    for path, reference in original_refs.items():
        assert report.reference(path) == reference


def test_scope_coverage_duplicates_and_missing_family_reject_before_publication(
    full_reports, tmp_path
):
    scopes = make_scopes(full_reports, tmp_path)
    with pytest.raises(ValueError, match="192 disjoint"):
        report.summarize(scopes[0], tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()
    duplicate = copy.deepcopy(json.loads(scopes[0].read_text()))
    duplicate["artifact_root"] = str(tmp_path / "another")
    duplicate.pop("identity_sha256")
    duplicate["identity_sha256"] = report.content_digest(duplicate)
    d = tmp_path / "duplicate.json"
    dump(d, duplicate)
    combined = json.loads(scopes[1].read_text())
    combined["previous_plans"].append(report.reference(d))
    combined.pop("identity_sha256")
    combined["identity_sha256"] = report.content_digest(combined)
    p = tmp_path / "overlap.json"
    dump(p, combined)
    with pytest.raises(ValueError, match="192 disjoint"):
        report.summarize(p, tmp_path / "overlap-output")


def test_source_report_identity_cannot_be_relabelled(full_reports, tmp_path):
    scopes = make_scopes(full_reports, tmp_path)
    p = json.loads(scopes[1].read_text())
    f = Path(p["artifact_root"]) / "runs/counterfact-lora/report.json"
    d = json.loads(f.read_text())
    d["plan"] = "fabricated-combined-plan"
    dump(f, d)
    with pytest.raises(ValueError, match="Report job/plan mismatch"):
        report.summarize(scopes[1], tmp_path / "invalid")


def test_duplicate_prior_reference_is_hashed_and_counted_once(full_reports, tmp_path):
    scopes = make_scopes(full_reports, tmp_path)
    combined = json.loads(scopes[1].read_text())
    combined["previous_plans"] *= 2
    combined.pop("identity_sha256")
    combined["identity_sha256"] = report.content_digest(combined)
    path = tmp_path / "repeated-reference.json"
    dump(path, combined)
    # Pure input validation: execution-report identity checks remain unchanged
    # and are exercised against the original plans by the end-to-end test.
    contexts = report.reporting_plans(path)
    assert len(contexts) == 2
    assert len({str(p) for p, _ in contexts}) == 2


def test_strict_shared_base_diagnostic_checks_every_scope_pair():
    scopes = []
    for index, score in enumerate([0.5, 0.5 + 9e-13, 0.5 - 9e-13]):
        scopes.append(
            {
                "plan": {"audit": {"columns": {"task": {}}}},
                "results": {
                    ("base", "task"): {
                        "rows": [{"primary_score": score}],
                        "metrics": {"primary_score": score},
                    }
                },
                "reports": {
                    "base": {
                        "columns": {"task": {"path": f"synthetic-{index}", "sha256": str(index)}}
                    }
                },
            }
        )
    check = report.shared_base_identity(scopes)
    assert len(check["comparisons"]) == 3
    assert check["passed"] is False
    assert sum(not row["passed"] for row in check["comparisons"]) == 1
