"""Verify a complete joint fit and calculate paired assessment contrasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TASKS = (
    "counterfact",
    "hotpotqa",
    "fever",
    "bios_gender",
    "bios_profession",
    "epistemic",
    "wikidataqa",
    "truthfulqa",
)
TF_METRIC = "truthfulqa_tf_correct_label_probability"
TF_AGGREGATION = "candidate_mean_within_question_then_equal_question_mean"
RUNS = {"0.6B": "0.6b-fc2-r1", "1.7B": "1.7b-fc0-r2"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare_identity(current, archival, task):
    """The T/F follow-up declared a normalized metric wrapper around the same scorer."""
    archival = dict(archival)
    if task == "truthfulqa" and "source_protocol_sha256" in archival:
        if (
            archival.pop("primary_metric") != TF_METRIC
            or archival.pop("aggregation") != TF_AGGREGATION
        ):
            raise ValueError("Unexpected TruthfulQA normalization wrapper")
        archival["protocol_sha256"] = archival.pop("source_protocol_sha256")
        # Native 1.7B TruthfulQA assessment uses exactly the same ordered rows.
        archival["common_transfer_assessment"] = current["common_transfer_assessment"]
    if archival != current:
        raise ValueError("Assessment protocol or ordered membership identity changed")


def measurements(result, task):
    pairs = [(r["example_id"], r["group_id"]) for r in result["rows"]]
    if not pairs or len({example_id for example_id, _ in pairs}) != len(pairs):
        raise ValueError("Missing or duplicate assessment examples")
    groups = {}
    for row in result["rows"]:
        value = row["primary_score"]
        if not 0 <= value <= 1:
            raise ValueError("Invalid assessment score")
        groups.setdefault(row["group_id"], []).append(value)
    metrics = result.get("metrics", result.get("reuse", {}).get("matched_metrics"))
    means = np.array([np.mean(values) for values in groups.values()])
    weights = np.array([1 if task == "truthfulqa" else len(values) for values in groups.values()])
    score = float(np.average(means, weights=weights))
    if not np.isclose(score, metrics["primary_score"], rtol=0, atol=1e-10):
        raise ValueError("Assessment score does not reproduce")
    if task == "truthfulqa" and metrics["primary_metric"] != TF_METRIC:
        raise ValueError("TruthfulQA comparison requires question-macro normalized T/F")
    return pairs, means, weights, score


def specialist(root, size, task, archive):
    if task == "truthfulqa":
        followup = root / "scaling/truthfulqa-tf-followup-2026-11-01"
        if size == "0.6B":
            return (
                followup
                / "transfer-COREWEAVE-r1/0.6B-independent-B1gpu4-r1"
                / "runs/truthfulqa-independent/truthfulqa_laser_pointwise.json"
            )
        native = (
            followup
            / "native-COREWEAVE-r1/1.7B-independent-B1gpu0-r1"
            / "fit/truthfulqa-tf-independent-fit-lr0.3"
        )
        if read(native / "report.json")["status"] != "completed":
            raise ValueError("1.7B TruthfulQA specialist did not complete")
        return native / "assessment/selected/truthfulqa_laser_pointwise.json"
    if size == "0.6B":
        return root / "ticket025/execution-v1/runs" / f"{task}-independent" / f"{task}.json"
    ref = archive[task]
    path = Path(ref["path"])
    if digest(path) != ref["sha256"]:
        raise ValueError("Archived 1.7B specialist digest changed")
    return path


def paired(candidate, reference, weights):
    delta = candidate - reference
    rng = np.random.default_rng(36025)
    sampled = rng.integers(len(delta), size=(2000, len(delta)))
    estimates = (delta[sampled] * weights[sampled]).sum(axis=1) / weights[sampled].sum(axis=1)
    return {
        "delta": float(np.average(delta, weights=weights)),
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
    }


def summarize(root, size):
    run = root / "ticket036" / RUNS[size]
    fit = run / "fit"
    plan, fit_report = read(run / "plan.json"), read(fit / "report.json")
    plan_id = plan.pop("identity")
    raw = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if (
        hashlib.sha256(raw).hexdigest() != plan_id
        or fit_report["plan"] != plan_id
        or fit_report["status"] != "completed"
        or fit_report["assessment_used_for_selection"]
        or not all(
            fit_report[k]
            for k in (
                "optimization_checks",
                "selected_reload_verified",
                "original_restored",
            )
        )
        or fit_report["unique_examples_by_task"] != plan["fitting_sizes"]
        or len(fit_report["examples_by_task"]) != 8
        or set(fit_report["examples_by_task"].values()) != {fit_report["steps"] * 16}
        or digest(fit / "fit/best/gates.pt") != fit_report["selected_sha256"]
    ):
        raise ValueError("Fit completion, exposure or selected gate proof failed")
    validation = [json.loads(line) for line in (fit / "validation.jsonl").read_text().splitlines()]
    best = min(
        validation,
        key=lambda r: (-r["macro"]["primary_score"], r["macro"]["selection_ce"], r["step"]),
    )
    if fit_report["selection"] != {"step": best["step"], **best["macro"]}:
        raise ValueError("Checkpoint selection does not reproduce")
    archive = {}
    if size == "1.7B":
        p = root / "scaling/reporting/1.7B-transfer192-scoped-controls-r1/cells.jsonl"
        for line in p.read_text().splitlines():
            cell = json.loads(line)
            if cell["family"] == "independent" and cell["source"] == cell["destination"]:
                archive[cell["destination"]] = cell["evidence"]
    rows = {}
    for task in TASKS:
        evidence = {
            "dense": fit / "dense-assessment" / f"{task}.json",
            "initial": fit / "initial-assessment" / f"{task}.json",
            "joint": fit / "selected-assessment" / f"{task}.json",
            "specialist": specialist(root, size, task, archive),
        }
        if size == "0.6B":
            evidence["held_out_median"] = (
                root / "ticket034/median-fc0-r1/scores" / task / "median.json"
            )
        score, values, pairs = {}, {}, None
        identity = read(evidence["dense"])["identity"]
        if not identity["common_transfer_assessment"]:
            raise ValueError("Expected common transfer assessment")
        for label, path in evidence.items():
            result = read(path)
            compare_identity(identity, result["identity"], task)
            membership, values[label], weights, score[label] = measurements(result, task)
            if pairs is not None and membership != pairs:
                raise ValueError(f"Ordered row/group membership differs for {task}/{label}")
            pairs = membership
        rows[task] = {
            "scores": score,
            "paired_joint_minus": {
                label: paired(values["joint"], vector, weights)
                for label, vector in values.items()
                if label != "joint"
            },
            "assessment_rows": len(pairs),
            "assessment_groups": len(weights),
            "evidence": {
                label: {"path": str(path), "sha256": digest(path)}
                for label, path in evidence.items()
            },
        }
    return {
        "model": plan["model"],
        "size": size,
        "fit": fit_report,
        "tasks": rows,
        "equal_task_means": {
            name: float(np.mean([row["scores"][name] for row in rows.values()]))
            for name in rows[TASKS[0]]["scores"]
        },
        "bootstrap": {"draws": 2000, "seed": 36025, "unit": "assessment group"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("size", choices=RUNS)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.size), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
