"""Bounded cost coverage and synthetic publication labels; no actual campaign IO."""

import copy
import json

import pytest
from test_campaign_contexts import write
from test_summarize_supervised_campaign import lora_campaign_fixture, retry_fixture

import summarize_supervised_campaign as r


@pytest.mark.parametrize("local_smoke", [False, True])
def test_external_measured_attempts_are_explicitly_uncounted(tmp_path, local_smoke):
    plan, index = lora_campaign_fixture(tmp_path)
    # These measured attempts exist but are outside artifact_root/smoke/*/report.json.
    write(tmp_path / "pilots/lora/report.json", {"status": "completed", "elapsed_seconds": 41})
    write(
        tmp_path / "fit-qualification/hardware/report.json",
        {"status": "completed", "elapsed_seconds": 43},
    )
    if local_smoke:
        write(
            tmp_path / "smoke/completed/report.json", {"status": "completed", "elapsed_seconds": 2}
        )
        write(tmp_path / "smoke/failed/report.json", {"status": "failed", "elapsed_seconds": 3})
    summary = r.collect(plan, index, repetitions=5)
    cost = summary["cost"]
    expected_smoke = 5 if local_smoke else 0
    assert cost["completed_fit_driver_seconds"] == 8
    assert (
        cost["included_smoke_driver_seconds"]
        == cost["qualification_driver_seconds"]
        == expected_smoke
    )
    assert cost["included_measured_driver_seconds"] == 8 + expected_smoke
    assert (
        cost["included_measured_attempt_seconds"]
        == cost["cumulative_measured_attempt_seconds"]
        == 8 + expected_smoke
    )
    assert (
        cost["cumulative_measured_gpu_driver_seconds"] == cost["included_measured_driver_seconds"]
    )
    coverage = cost["coverage"]
    assert coverage["is_complete_campaign_cost"] is False
    assert coverage["external_lr_pilot_attempts_included"] is False
    assert coverage["external_hardware_qualification_attempts_included"] is False
    assert coverage["external_lr_pilot_driver_seconds"] is None
    assert coverage["external_hardware_qualification_driver_seconds"] is None
    assert coverage["complete_campaign_seconds"] is None
    assert coverage["local_smoke_search_roots"] == [str(tmp_path / "smoke")]
    assert coverage["local_smoke_report_glob"] == "*/report.json"
    assert coverage["local_smoke_report_count"] == (2 if local_smoke else 0)
    if local_smoke:
        assert {row["status"] for row in cost["qualification_reports"]} == {"completed", "failed"}
    output = tmp_path / "synthetic-published"
    r.publish(copy.deepcopy(summary), output)
    text = (output / "README.md").read_text()
    assert "local-smoke minutes" in text
    assert "not complete campaign cost" in text
    assert "their omitted costs are not zero" in text
    assert "External LR-selection pilots" in text
    assert "Cumulative measured GPU driver time" not in text
    assert " qualification minutes" not in text
    saved = json.loads((output / "summary.json").read_text())
    assert saved["cost"]["coverage"]["complete_campaign_seconds"] is None


def test_bounded_cost_aliases_preserve_known_failed_retry_seconds(tmp_path):
    plan, index = lora_campaign_fixture(tmp_path)
    review, _ = retry_fixture(plan)
    failed_ref = r.read(review)["jobs"][0]["original_failed_report"]
    summary = r.collect(plan, index, retry_reviews=[review], repetitions=5)
    cost = summary["cost"]
    assert cost["superseded_failed_fit_driver_seconds"] == 2.5
    assert cost["failed_fit_driver_seconds"] == 2.5
    assert (
        cost["included_measured_driver_seconds"]
        == cost["cumulative_measured_gpu_driver_seconds"]
        == 10.5
    )
    assert summary["superseded_failed_attempts"][0]["report"] == failed_ref
    assert cost["coverage"]["is_complete_campaign_cost"] is False
