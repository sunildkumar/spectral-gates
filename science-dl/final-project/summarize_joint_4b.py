"""Audit the distributed joint fit and pair its assessment with 4B specialists."""

import argparse
import hashlib
import json
from pathlib import Path

from summarize_joint_spectral_campaign import (
    TASKS,
    compare_identity,
    digest,
    measurements,
    paired,
    read,
)

CELLS = "scaling/reporting/4B-transfer192-own-scopes-PROPOSED-r3/cells.jsonl"
CELLS_SHA256 = "19bbdf16cb9024453f2be4c32bee6b82bd0563271d0d57d471c11bc22385728e"
TF = (
    "scaling/truthfulqa-tf-followup-2026-11-01/native-COREWEAVE-r1/"
    "4B-independent-FC0-r1/fit/truthfulqa-tf-independent-fit-lr0.3/registry.json"
)
TF_SHA256 = "0b775c5cd68e0a3c1915d6f7e3ccb98c04d2f0ce319ae64e486f35e10e0e3b97"


def verified(reference):
    path = Path(reference["path"])
    if digest(path) != reference["sha256"]:
        raise ValueError(f"Artifact digest changed: {path}")
    return path


def historical(root):
    """Bind diagonal transfer evidence and the audited native T/F assessment."""
    cells = verified({"path": root / CELLS, "sha256": CELLS_SHA256})
    registry = read(verified({"path": root / TF, "sha256": TF_SHA256}))
    if read(verified(registry["report"]))["status"] != "completed":
        raise ValueError("TruthfulQA specialist was not completed")
    comparisons = {}
    for line in cells.read_text().splitlines():
        row = json.loads(line)
        if row["family"] == "independent" and row["source"] == row["destination"]:
            task = row["source"]
            if task in comparisons:
                raise ValueError(f"Duplicate archived specialist for {task}")
            comparisons[task] = row["evidence"]
    comparisons["truthfulqa"] = registry["reference_assessment"]["truthfulqa_laser_pointwise"]
    if set(comparisons) != set(TASKS):
        raise ValueError("Archived specialists do not cover the joint tasks")
    return {task: verified(ref) for task, ref in comparisons.items()}


def summarize(root, run):
    fit = run / "fit"
    plan, report = read(run / "plan.json"), read(fit / "report.json")
    identity = plan.pop("identity")
    payload = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if (
        hashlib.sha256(payload).hexdigest() != identity
        or report["plan"] != identity
        or report["status"] != "completed"
        or report["assessment_used_for_selection"]
        or report["ranks"] != 4
        or report["trainable_parameters"] != 276480
        or not report["first_update"]["passed"]
        or not all(
            report[key]
            for key in ("optimization_checks", "selected_reload_verified", "original_restored")
        )
        or report["unique_examples_by_task"] != plan["fitting_sizes"]
        or set(report["examples_by_task"]) != set(TASKS)
        or set(report["examples_by_task"].values()) != {report["steps"] * 16}
        or digest(fit / "best-gates.pt") != report["selected_sha256"]
        or len(read(fit / "lease-release.json")["uuids"]) != 4
    ):
        raise ValueError("Joint fit completion, exposure, checkpoint or GPU release is unverified")
    progress = [json.loads(line) for line in (fit / "progress.jsonl").read_text().splitlines()]
    validation = [row for row in progress if row["event"] == "validation"]
    steps = report["steps"]
    cadence = plan["run_config"]["validation_steps"]
    expected_steps = sorted({*range(0, steps + 1, cadence), steps})
    if [row["step"] for row in validation] != expected_steps:
        raise ValueError("Validation cadence or final observation changed")
    selected = min(
        validation, key=lambda row: (-row["primary_score"], row["selection_ce"], row["step"])
    )
    if report["selection"] != {
        key: selected[key] for key in ("step", "primary_score", "selection_ce")
    }:
        raise ValueError("Checkpoint selection does not reproduce")
    update_rows = [row for row in progress if row["event"] == "update"]
    if [row["step"] for row in update_rows] != list(range(1, steps + 1)):
        raise ValueError("Missing optimizer updates")
    if sum(row["answer_tokens"] for row in update_rows) != report["answer_tokens"]:
        raise ValueError("Answer token total does not reproduce")

    archived = historical(root)
    tasks = {}
    for task in TASKS:
        evidence = {
            "dense": fit / "dense-assessment" / f"{task}.json",
            "initial": fit / "initial-assessment" / f"{task}.json",
            "joint": fit / "selected-assessment" / f"{task}.json",
            "specialist": archived[task],
        }
        identity = read(evidence["dense"])["identity"]
        if not identity["common_transfer_assessment"]:
            raise ValueError("Expected common transfer assessment")
        score, values, pairs = {}, {}, None
        for name, path in evidence.items():
            outcome = read(path)
            compare_identity(identity, outcome["identity"], task)
            membership, values[name], weights, score[name] = measurements(outcome, task)
            if pairs is not None and membership != pairs:
                raise ValueError(f"Ordered assessment rows/groups changed: {task}/{name}")
            pairs = membership
        tasks[task] = {
            "scores": score,
            "paired_joint_minus": {
                name: paired(values["joint"], vector, weights)
                for name, vector in values.items()
                if name != "joint"
            },
            "assessment_groups": len(weights),
            "evidence": {
                name: {"path": str(path), "sha256": digest(path)} for name, path in evidence.items()
            },
        }
    return {
        "fit": report,
        "tasks": tasks,
        "equal_task_means": {
            label: sum(row["scores"][label] for row in tasks.values()) / len(tasks)
            for label in tasks[TASKS[0]]["scores"]
        },
        "bootstrap": {"draws": 2000, "seed": 36025, "unit": "assessment group"},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.run), indent=2, allow_nan=False))
