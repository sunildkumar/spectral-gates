"""Validate unchanged forward profiles against accepted existing transfer evidence.

Old qualification reports retain their original plan IDs. A completed row from
that same original plan supplies exact device evidence when its fixture ran on
another device. Every new job still performs its own repeat and frozen checks.
"""

from __future__ import annotations

import copy
import json

from gate_evaluation import content_digest
from supervised_tasks import checked
from truthfulqa_tf import METRIC


def read(reference):
    return json.loads(checked(reference).read_text())


def require(condition, message):
    if not condition:
        raise ValueError("Qualification adoption: " + message)


def forward_audit(audit):
    """Remove only the declared post-forward aligned-T/F metric envelope."""
    result = copy.deepcopy(audit)
    identity = result["columns"]["truthfulqa_laser_pointwise"]["identity"]
    if identity.get("primary_metric") == METRIC:
        identity["protocol_sha256"] = identity.pop("source_protocol_sha256")
        identity.pop("primary_metric")
        identity.pop("aggregation")
    return result


def binding(plan):
    """Noncircular target binding: no new plan ID or credential contents."""
    return {
        key: plan.get(key)
        for key in (
            "model",
            "model_spec",
            "contract",
            "runtime_manifest",
            "execution",
            "batch_size",
            "devices",
            "source_families",
            "source_tasks",
        )
    } | {"forward_audit": forward_audit(plan["audit"])}


def checks(report):
    return bool(report.get("checks")) and all(v is True for v in report["checks"].values())


def runtime(reference):
    data = read(reference)
    return {key: data[key] for key in ("python", "packages", "peft_sources")}


def require_fixture_binding(qualification, support, capacity=None):
    """Bind the historical first-group or declared multi-group capacity fixture."""
    qualified = qualification["repeat_fixtures"]
    completed = support["repeat_fixtures"]
    if capacity is None:
        require(
            all(
                (v["group_id"], v["rows"]) == (completed[key]["group_id"], completed[key]["rows"])
                for key, v in qualified.items()
            ),
            "fixture group binding mismatch",
        )
        return
    fixtures = capacity["fixtures"]
    require(set(qualified) == set(completed) == set(fixtures), "capacity fixture coverage mismatch")
    for key, declared in fixtures.items():
        require(
            qualified[key].get("groups") == declared["groups"]
            and qualified[key]["rows"] == len(declared["evaluation_ids"])
            and completed[key]["group_id"] in declared["groups"]
            and 0 < completed[key]["rows"] <= qualified[key]["rows"],
            "capacity fixture group/row binding mismatch",
        )


def require_adoption(plan, device, measurement, families):
    record = read(plan["accepted_qualification_adoption"])
    require(
        record.get("version") == 1 and record.get("target_binding") == binding(plan),
        "target binding mismatch",
    )
    entries = record.get("evidence", [])
    require(
        len(entries) == len(families) and {e["family"] for e in entries} == set(families),
        "family coverage mismatch",
    )
    require(plan["devices"] == [device], "exact singleton device required")
    for entry in entries:
        family = entry["family"]
        old = read(entry["original_plan"])
        body = dict(old)
        identity = body.pop("identity_sha256")
        require(content_digest(body) == identity, "original plan identity changed")
        qualification = read(entry["qualification_report"])
        support = read(entry["completed_device_report"])
        require(
            old["model"] == plan["model"]
            and old.get("model_spec") == plan.get("model_spec")
            and old["contract"] == plan["contract"],
            "model or data mismatch",
        )
        require(
            old.get("execution") == plan.get("execution")
            and runtime(old["runtime_manifest"]) == runtime(plan["runtime_manifest"]),
            "execution or runtime mismatch",
        )
        require(
            old["batch_size"] == plan["batch_size"] == measurement["batch_size"],
            "evaluation batch mismatch",
        )
        require(
            forward_audit(old["audit"]) == forward_audit(plan["audit"]),
            "forward membership or protocol mismatch",
        )
        require(
            device in old["devices"] and support["device"] == device,
            "exact device evidence missing",
        )
        require(
            qualification["measurement_configuration"]
            == support["measurement_configuration"]
            == measurement,
            "forward profile or scorer mismatch",
        )
        for report in (qualification, support):
            job = next((j for j in old["jobs"] if j["id"] == report["job"]["id"]), None)
            require(
                report["plan"] == identity and job == report["job"] and checks(report),
                "original report/job/check binding failed",
            )
            require(
                set(report["repeat_fixtures"]) == set(old["audit"]["columns"])
                and all(v.get("exact") is True for v in report["repeat_fixtures"].values()),
                "repeat coverage failed",
            )
        require(
            qualification.get("qualification_only") is True
            and qualification["job"]["family"] == family,
            "qualification family or mode mismatch",
        )
        require(
            support.get("qualification_only") is False
            and set(support["columns"]) == set(old["audit"]["columns"]),
            "completed device row missing",
        )
        require(
            support["job"]["family"] in plan["source_families"]
            and (family == "base" or support["job"]["family"] == family),
            "device row family mismatch",
        )
        capacity = old.get("capacity_qualification")
        require(entry.get("capacity_qualification") == capacity, "capacity binding mismatch")
        capacity_manifest = read(capacity) if capacity is not None else None
        require_fixture_binding(qualification, support, capacity_manifest)
        if family not in ("base", "lora"):
            require(
                old["factor_references"] == plan["factor_references"], "factor references changed"
            )
        if capacity is not None:
            from transfer_capacity import require_report

            require(device == old["capacity_device"], "capacity device mismatch")
            require_report(capacity_manifest, qualification, old)
        elif "capacity_qualification" in plan:
            require(False, "new unbound capacity declaration")
