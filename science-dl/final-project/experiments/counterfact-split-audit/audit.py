"""Verify and compare CounterFact prompt, fact, and subject memberships.

The audit uses the original CounterFact release, frozen manifests, and scoped
campaign evidence. It emits aggregate overlaps without copying dataset text.
"""

import argparse
import hashlib
import json
import unicodedata
from collections import defaultdict
from itertools import permutations
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
GATE_MANIFEST = PROJECT / "experiments/gates/data/counterfact-split-v1.json"
SUPERVISED = PROJECT / "experiments/supervised-tasks/artifacts.json"
LASER = PROJECT / "experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact"
ARTIFACT_ROOT = Path("/millcreek/home/sunil/nyu-artifacts/science-dl")
FIT_CATALOGS = {
    "0.6B gates": "ticket023/reports/final-v1/comparisons.jsonl",
    "0.6B LoRA": "ticket024/execution-v1/full-fit-summary-final-v1/comparisons.jsonl",
    "1.7B": "scaling/reporting/1.7B-all24-three-resources-r19/comparisons.jsonl",
    "4B": "scaling/reporting/4B-own-run-24accepted-PROPOSED-r6/comparisons.jsonl",
}
TRANSFER_CATALOGS = {
    "0.6B": PROJECT / "experiments/transfer/cells.jsonl",
    "1.7B": "scaling/reporting/1.7B-transfer192-scoped-controls-r1/cells.jsonl",
    "4B": "scaling/reporting/4B-transfer192-own-scopes-PROPOSED-r3/cells.jsonl",
}
PLAN_INDEXES = {
    "gate-plan.json": PROJECT / "experiments/gates/supervised-campaign/artifacts.json",
    "lora-plan.json": PROJECT / "experiments/lora/supervised-baseline/artifacts.json",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, expected=None, *, lines=False):
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    require(expected is None or expected == actual, f"SHA-256 mismatch: {path}")
    if lines:
        return [json.loads(line) for line in data.splitlines()]
    return json.loads(data)


def digest(value, *, ensure_ascii=True):
    canonical = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=ensure_ascii
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def subject(entry):
    value = entry["requested_rewrite"].get("subject")
    if not isinstance(value, str):
        return None
    return " ".join(unicodedata.normalize("NFC", value.casefold()).split()) or None


def subject_facts(rows, subjects):
    groups = defaultdict(set)
    for row in rows:
        fact = row["fact_id"]
        if subjects[fact] is not None:
            groups[subjects[fact]].add(fact)
    return groups


def coverage(rows, subjects):
    facts = {row["fact_id"] for row in rows}
    return {
        "prompts": len(rows),
        "facts": len(facts),
        "distinct_normalized_subjects": len(subject_facts(rows, subjects)),
        "unresolved_subject_facts": sum(subjects[fact] is None for fact in facts),
        "unresolved_subject_prompts": sum(subjects[row["fact_id"]] is None for row in rows),
        "ordered_prompt_ids_sha256": digest(ids(rows)),
    }


def compare(source, destination, subjects):
    source_ids = set(ids(source))
    source_facts = {row["fact_id"] for row in source}
    destination_facts = {row["fact_id"] for row in destination}
    source_subjects = subject_facts(source, subjects)
    dest_subjects = subject_facts(destination, subjects)
    matched = {
        name
        for name in source_subjects.keys() & dest_subjects.keys()
        if len(source_subjects[name] | dest_subjects[name]) > 1
    }
    cross_fact_rows = sum(
        bool(source_subjects.get(subjects[row["fact_id"]], set()) - {row["fact_id"]})
        for row in destination
    )
    counts = {
        "shared_prompt_ids": sum(row["example_id"] in source_ids for row in destination),
        "shared_fact_ids": len(source_facts & destination_facts),
        "destination_prompts_with_shared_fact_id": sum(
            row["fact_id"] in source_facts for row in destination
        ),
        "shared_normalized_subjects_across_distinct_facts": len(matched),
        "destination_prompts_with_cross_fact_subject_match": cross_fact_rows,
    }
    return counts | {
        "destination_prompts": len(destination),
        "destination_fraction_with_shared_fact_id": (
            counts["destination_prompts_with_shared_fact_id"] / len(destination)
        ),
        "destination_fraction_with_cross_fact_subject_match": cross_fact_rows / len(destination),
    }


def ids(rows):
    return [row["example_id"] for row in rows]


def reconstruct(raw, historical):
    subjects = {}
    rows = []
    for fact_index, entry in enumerate(raw):
        fact = entry["case_id"]
        require(fact not in subjects, f"Repeated fact ID: {fact}")
        subjects[fact] = subject(entry)
        rewrite = entry["requested_rewrite"]
        prompts = [rewrite["prompt"].format(rewrite["subject"]), *entry["paraphrase_prompts"]]
        require(len(prompts) == 3, f"Prompt expansion changed for fact {fact}")
        for variant, prompt in enumerate(prompts):
            rows.append(
                {
                    "processed_index": len(rows),
                    "fact_index": fact_index,
                    "fact_id": fact,
                    "variant": variant,
                    "example_id": f"{fact}:{variant}",
                    "question": prompt,
                    "answer": " " + rewrite["target_true"]["str"],
                }
            )
    require(list(subjects) == historical["ordered_fact_ids"], "Fact order changed")
    require(ids(rows) == historical["ordered_example_ids"], "Prompt order changed")
    return subjects, rows


def checked_role(rows, evidence, label):
    require(len(rows) == evidence["evaluation_rows"], f"Evaluation coverage changed: {label}")
    require(digest(ids(rows)) == evidence["evaluation_ids_sha256"], f"Role hash changed: {label}")
    require(len(rows) == evidence["supervised"]["rows"], f"Supervised coverage changed: {label}")
    require(
        digest(ids(rows)) == evidence["supervised"]["ordered_ids_sha256"],
        f"Supervised role hash changed: {label}",
    )
    require(
        len({row["fact_id"] for row in rows}) == evidence["supervised"]["groups"],
        f"Fact coverage changed: {label}",
    )
    return rows


def frozen_inputs(inputs):
    index = read(SUPERVISED)
    refs = index["artifacts"]
    manifest = read(inputs / "manifest.json", refs["manifest.json"]["sha256"])
    identity = manifest.pop("identity_sha256")
    require(
        digest(manifest) == identity == index["manifest_canonical_identity_sha256"],
        "Campaign manifest identity does not match published evidence",
    )
    source = read(inputs / "counterfact-source.json", refs["counterfact-source.json"]["sha256"])
    require(
        manifest["sources"]["counterfact"] == refs["counterfact-source.json"], "Source pin changed"
    )
    pool = read(
        inputs / "counterfact-calibration.jsonl",
        refs["counterfact-calibration.jsonl"]["sha256"],
        lines=True,
    )
    require(source["pool"] == refs["counterfact-calibration.jsonl"], "Pool pin changed")
    historical = read(GATE_MANIFEST, manifest["counterfact_guard"]["historical_manifest_sha256"])
    require(
        source["historical_manifest"]["sha256"]
        == manifest["counterfact_guard"]["historical_manifest_sha256"],
        "Historical manifest pin changed",
    )
    raw_sha = source["raw"]["sha256"]
    require(raw_sha == historical["dataset"]["sha256"], "CounterFact release pin changed")
    raw = read(inputs / "counterfact.json", raw_sha)
    require(
        digest(raw, ensure_ascii=False) == historical["dataset"]["canonical_json_sha256"],
        "Canonical dataset digest changed",
    )
    plans = {}
    for name, evidence in PLAN_INDEXES.items():
        ref = read(evidence)["plan"]
        plan = read(inputs / name, ref["sha256"])
        require(plan["contract"] == refs["manifest.json"], f"Campaign contract changed: {name}")
        require(plan["manifest_identity_sha256"] == identity, f"Manifest identity changed: {name}")
        require(
            all(
                job["fitting_rows"]
                == manifest["tasks"]["counterfact"]["roles"]["fitting"]["evaluation_rows"]
                for job in plan["jobs"]
                if job["task"] == "counterfact"
            )
            and any(job["task"] == "counterfact" for job in plan["jobs"]),
            f"CounterFact jobs do not bind fitting cohort: {name}",
        )
        plans[name] = plan["identity_sha256"]
    return manifest, identity, historical, raw, pool, plans


def execution_evidence(executions, manifest, identity, plans):
    """Verify run plans and report-level assessment membership."""
    task = manifest["tasks"]["counterfact"]
    reference = task["roles"]["assessment"]["evaluation_ids_sha256"]
    common = task["common_transfer_assessment"]["evaluation_ids_sha256"]
    contract = read(SUPERVISED)["manifest"]

    def check_plan(plan):
        require(plan["contract"] == contract, "Execution contract bytes changed")
        require(
            plan.get("manifest_identity_sha256", identity) == identity,
            "Execution manifest identity changed",
        )
        return plan.get("identity_sha256", plan.get("identity"))

    def check_assessment(record, common_pool=False):
        expected = common if common_pool else reference
        require(
            record["manifest_identity_sha256"] == identity
            and record["common_transfer_assessment"] == common_pool
            and record["task"] == "counterfact"
            and record["role"] == "assessment"
            and record["protocol_sha256"] == task["protocol_sha256"]
            and record["supervised_ids_sha256"] == record["evaluation_ids_sha256"] == expected,
            "Execution assessment membership changed",
        )

    def checked_fit(report, plan_identity):
        fitting_rows = task["roles"]["fitting"]["evaluation_rows"]
        exposure = report["exposure"]
        require(
            report["plan"] == plan_identity
            and report["job"]["task"] == "counterfact"
            and report["job"]["fitting_rows"] == exposure["unique_examples"] == fitting_rows
            and exposure["ordered_ids_sha256"] == exposure["expected_ordered_ids_sha256"]
            and all(
                report["checks"][key] is True
                for key in ("data_order", "input_coverage", "committed_exposure")
            )
            and report["assessment_used_for_selection"] is False,
            "CounterFact fit binding or committed exposure changed",
        )
        check_assessment(report["selected_assessment"]["counterfact"]["identity"])

    fits = {}
    for model, filename in FIT_CATALOGS.items():
        catalog = executions / filename
        selected = [row for row in read(catalog, lines=True) if row["task"] == "counterfact"]
        expected = {"independent", "cutoff", "lora"}
        if model == "0.6B gates":
            expected = {"independent", "cutoff"}
        elif model == "0.6B LoRA":
            expected = {"lora"}
        require({row["formulation"] for row in selected} == expected, "Fit coverage changed")
        fits[model] = {"catalog_sha256": sha256(catalog), "fits": {}}
        for row in selected:
            plan_ref = row.get("execution_plan")
            if plan_ref:
                local = executions / Path(plan_ref["path"]).relative_to(ARTIFACT_ROOT)
                plan_identity = check_plan(read(local, plan_ref["sha256"]))
                require(
                    plan_identity == row["execution_plan_identity_sha256"],
                    "Reported execution-plan identity changed",
                )
            else:
                plan_identity = plans[
                    "lora-plan.json" if model.endswith("LoRA") else "gate-plan.json"
                ]
            ref = row["report"]
            report = read(executions / Path(ref["path"]).relative_to(ARTIFACT_ROOT), ref["sha256"])
            checked_fit(report, plan_identity)
            fits[model]["fits"][row["formulation"]] = {
                "plan_identity": plan_identity,
                "report": ref,
            }

    transfer_plan = executions / "ticket025/execution-v1/plan.json"
    transfer = {"0.6B_plan_identity": check_plan(read(transfer_plan))}
    for model, filename in TRANSFER_CATALOGS.items():
        catalog = executions / filename
        cells = [row for row in read(catalog, lines=True) if row["destination"] == "counterfact"]
        require(len(cells) == 24, "CounterFact transfer destination coverage changed")
        for row in cells:
            check_assessment(row["identity"], common_pool=True)
            require(
                row["rows"] == task["common_transfer_assessment"]["evaluation_rows"],
                "CounterFact transfer row count changed",
            )
        transfer[model] = {"catalog_sha256": sha256(catalog), "checked_cells": len(cells)}

    joint = {}
    for name in ("0.6b-fc2-r1", "1.7b-fc0-r2"):
        run = executions / "ticket036" / name
        plan = read(run / "plan.json")
        report = read(run / "fit/report.json")
        assessment_path = run / "fit/selected-assessment/counterfact.json"
        assessment = read(assessment_path)
        require(
            report["plan"] == check_plan(plan)
            and plan["fitting_sizes"]["counterfact"] == task["roles"]["fitting"]["evaluation_rows"]
            and report["unique_examples_by_task"]["counterfact"]
            == plan["fitting_sizes"]["counterfact"],
            "Joint CounterFact fit binding changed",
        )
        check_assessment(assessment["identity"], common_pool=True)
        require(digest(ids(assessment["rows"])) == common, "Joint assessment rows differ")
        joint[name] = {
            "plan_identity": report["plan"],
            "report_sha256": sha256(run / "fit/report.json"),
            "assessment_sha256": sha256(assessment_path),
        }

    wider_run = executions / "ticket035/counterfact-fc2-r1"
    wider_plan = check_plan(read(wider_run / "plan.json"))
    wider = {}
    for formulation in ("attenuation", "amplification", "reversal"):
        report_path = wider_run / f"runs/counterfact-projected-{formulation}/report.json"
        checked_fit(read(report_path), wider_plan)
        wider[formulation] = {"plan_identity": wider_plan, "report_sha256": sha256(report_path)}

    return {"fits": fits, "transfer": transfer, "joint": joint, "wider": wider}


def audit(inputs, executions):
    manifest, identity, historical, raw, pool, plans = frozen_inputs(inputs)
    subjects, ordered = reconstruct(raw, historical)
    indexed = {row["example_id"]: row for row in ordered}
    archive = read(LASER / "archive.json")
    laser_run = read(LASER / "run.json", archive["sha256"]["run.json"])
    laser_summary = read(LASER / "summary.json", archive["sha256"]["summary.json"])
    boundary = historical["baseline_split"]
    require(
        laser_run["data_sha256"] == historical["dataset"]["sha256"]
        and laser_run["calibration_indices"] == boundary["calibration_range"]
        and laser_run["calibration_examples"] == boundary["calibration_range"][1]
        and laser_run["manifest_id"] == laser_summary["manifest_id"]
        and laser_run["full_calibration"] is True
        and laser_summary["full_calibration"] is True,
        "The archived LASER run does not bind the declared full calibration",
    )
    laser_roles = {
        "calibration": ordered[slice(*boundary["calibration_range"])],
        "reserved_test": ordered[slice(*boundary["test_range"])],
    }
    require(
        sorted(
            {row["fact_id"] for row in laser_roles["calibration"]}
            & {row["fact_id"] for row in laser_roles["reserved_test"]}
        )
        == boundary["boundary_crossing_fact_ids"],
        "Historical boundary overlap changed",
    )
    old_roles = {
        role: [indexed[row_id] for row_id in row_ids]
        for role, row_ids in historical["partition_example_ids"].items()
    }
    task = manifest["tasks"]["counterfact"]
    roles = {
        role: checked_role(
            [row for row in pool if task["assignments"][row["group_id"]] == role], evidence, role
        )
        for role, evidence in task["roles"].items()
    }
    require(
        ids(pool) == [row["example_id"] for row in ordered[: len(pool)]]
        and len(pool) == boundary["calibration_range"][1] // 3 * 3
        and len(task["assignments"]) == len({row["fact_id"] for row in pool}),
        "Published pool differs from the complete LASER calibration prefix",
    )
    for row in pool:
        current = indexed[row["example_id"]]
        require(
            row == current | {"group_id": f"counterfact:{current['fact_id']}"},
            "Campaign prompt does not replay from the pinned raw data",
        )
    require(
        ids(roles["assessment"]) == ids(old_roles["validation"])
        and set(ids(roles["fitting"]) + ids(roles["selection_validation"]))
        == set(ids(old_roles["fitting"])),
        "Historical fitting or monitoring membership changed",
    )
    excluded = set(manifest["overlap_audit"]["common_assessment_excluded_groups"]["counterfact"])
    common = checked_role(
        [row for row in roles["assessment"] if row["group_id"] not in excluded],
        task["common_transfer_assessment"],
        "common_transfer_assessment",
    )
    cohorts = {
        "laser": laser_roles,
        "historical_gate": old_roles,
        "supervised": roles,
        "supervised_common_transfer": roles | {"assessment": common},
    }
    return {
        "raw_sha256": historical["dataset"]["sha256"],
        "raw_facts": len(raw),
        "canonical_subject_ids_available": False,
        "subject_matching": "NFC after casefold, trim and collapse whitespace",
        "supervised_manifest_identity_sha256": identity,
        "execution_evidence": execution_evidence(executions, manifest, identity, plans),
        "laser_manifest_id": laser_run["manifest_id"],
        "laser_reserved_test_evaluated": laser_summary["test_evaluated"],
        "laser_boundary_fact_ids": boundary["boundary_crossing_fact_ids"],
        "cohorts": {
            cohort: {
                "roles": {role: coverage(rows, subjects) for role, rows in groups.items()},
                "comparisons": {
                    f"{left}->{right}": compare(groups[left], groups[right], subjects)
                    for left, right in permutations(groups, 2)
                },
            }
            for cohort, groups in cohorts.items()
        },
        "supervised_fitting_and_selection_to_assessment": compare(
            roles["fitting"] + roles["selection_validation"], roles["assessment"], subjects
        ),
        "laser_calibration_to_supervised_assessment": compare(
            laser_roles["calibration"], roles["assessment"], subjects
        ),
        "laser_calibration_to_supervised_common_transfer": compare(
            laser_roles["calibration"], common, subjects
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Directory of pinned input files")
    parser.add_argument("executions", type=Path, help="Root of the shared experiment archive")
    args = parser.parse_args()
    print(
        json.dumps(audit(args.inputs, args.executions), indent=2, allow_nan=False, sort_keys=True)
    )


if __name__ == "__main__":
    main()
