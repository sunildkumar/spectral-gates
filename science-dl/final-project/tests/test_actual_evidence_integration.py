"""Opt-in actual evidence checks; skipped evidence is explicitly NOT VALIDATED.

Set NYU_4B_EVIDENCE_ROOT to the actual scaling artifact root. A supplied but
unavailable root fails; it never silently falls back to synthetic evidence.
Run with pytest -ra so unrequested integration checks remain visible as skips.
"""

import importlib
import os
from pathlib import Path

import pytest
from test_campaign_contexts import write

import summarize_supervised_campaign as r


@pytest.fixture(scope="module")
def actual_evidence():
    configured = os.environ.get("NYU_4B_EVIDENCE_ROOT")
    if not configured:
        pytest.skip("Actual 4B evidence NOT VALIDATED: set NYU_4B_EVIDENCE_ROOT to opt in")
    root = Path(configured).expanduser().resolve()
    if not root.is_dir():
        pytest.fail(f"Explicit 4B evidence root does not exist: {root}", pytrace=False)
    # Import only after explicit data-availability gating; no NFS read at collection.
    return importlib.import_module("validate_real_inputs")


@pytest.mark.parametrize("case", [0, 1])
def test_actual_reviewed_hardware_adoption(tmp_path, actual_evidence, case):
    row, binding, declared, actual, job = actual_evidence.hardware_case(
        *actual_evidence.CASES[case]
    )
    row["new_hardware_binding"] = write(tmp_path / "actual-binding.json", binding)
    assert job["device"] not in declared["devices"]
    assert r.hardware_adoption(row, declared, actual, job)["legacy_pool_guard_waived"] is False


def test_actual_lora_evidence_and_distinct_costs(actual_evidence):
    row, report_ref, raw, plan, job = actual_evidence.lora_case()
    _, evidence, costs = r.linked_firstfit(row, report_ref, raw, plan, job)
    assert raw == r.read(r.checked(report_ref))
    assert raw["status"] == "incomplete" and raw["checks"]["resume_extended_state"] is False
    assert evidence["native_PEFT"]["trainable_parameters"] == 1327104
    assert costs[0]["measured_driver_seconds"] is None
    assert costs[1]["measured_execution_seconds"] == 1152.6361199840903
    assert costs[2]["measured_driver_seconds"] == 392.5509574301541
    assert r.corrective_costs(costs) == 392.5509574301541
    assert r.corrective_costs(costs, measurement="measured_execution_seconds") == 1152.6361199840903


@pytest.mark.parametrize("method", ["cutoff", "lora"])
def test_actual_truthful_native_retirement_schemas(tmp_path, actual_evidence, method):
    row, binding, declared, actual, job = actual_evidence.truthful_case(method)
    row["new_hardware_binding"] = write(tmp_path / "truthful-binding.json", binding)
    evidence = r.hardware_adoption(row, declared, actual, job)
    assert evidence["retirements"] == (3 if method == "cutoff" else 2)
    assert evidence["legacy_pool_guard_waived"] is False


def test_actual_in_pool_admission_has_exact_retirement_parent(actual_evidence):
    declaration = r.read(
        actual_evidence.B
        / "reporting-preparation/4B-native-context-composition-r1/4B-declared-and-actual-contexts.json"
    )
    row = next(
        row
        for row in declaration["rows"]
        if row["task"] == "epistemic" and row["method"] == "cutoff"
    )
    actual = r.read(r.checked(row["actual_plan"]))
    evidence = r.admission_schema_view(
        row, actual, actual["jobs"][0], source_adoption=declaration.get("source_adoption")
    )
    native = r.read(r.checked(row["native_resource_binding"]))
    assert evidence["retirement_parent_plan"] == native["jobs"][0]["active_descendant_plan"]
    assert evidence["raw"] == native["jobs"][0]["admission"]
