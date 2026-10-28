"""Audit completed generic-text gate runs and export compact curves and evidence.

Raw checkpoints, token data and per-example scorer outputs stay in persistent
storage. This report retains their hashes, exact LM sums/counts, all task scores
and regressions, gate movement and measured cost. Diagnostic profiles remain
explicitly separate from fresh scientific runs.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "experiments/gates/task-learning"))
from full_fitting import write_json

from gate_training import file_digest
from multidataset_evaluation import EvaluationJournal
from plot_multidataset_evaluation import plot_history


def reference(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": file_digest(path), "bytes": path.stat().st_size}


def gate_changes(initial, current):
    result = {}
    for path, before in initial["targets"].items():
        after = current["targets"][path]
        deltas = [b - a for a, b in zip(before["gates"], after["gates"], strict=True)]
        gates = after["gates"]
        result[path] = {
            "mean": math.fsum(gates) / len(gates),
            "minimum": min(gates),
            "maximum": max(gates),
            "gate_delta_l2": math.sqrt(math.fsum(x * x for x in deltas)),
            "gate_delta_max_absolute": max(map(abs, deltas)),
            "below_001": sum(g < 0.01 for g in gates),
            "above_0999": sum(g > 0.999 for g in gates),
            "cutoff": after["cutoff"],
        }
    return result


def summarize(run, output):
    report = json.loads((run / "report.json").read_text())
    if report["status"] not in ("complete", "profile_complete"):
        raise ValueError(f"Incomplete run {run}: {report['status']}")
    rows = EvaluationJournal(run / "evaluation.jsonl").read()
    completed = [r for r in rows if r["status"] == "completed"]
    events = []
    for row in completed:
        result = row["result"]
        event = {
            "phase": row["key"]["phase"],
            "step": row["key"]["step"],
            "channel": row["key"]["channel"],
            "metrics": result["metrics"],
            "duration_seconds": row["duration_seconds"],
            "preflight_seconds": row["preflight_seconds"],
            "gate_identity": row["key"],
            "output_dir": row["output_dir"],
        }
        if "tasks" in result:
            event["tasks"] = {
                task: {key: entry[key] for key in ("metrics", "primary_score_delta", "weight")}
                for task, entry in result["tasks"].items()
            }
        events.append(event)
    required = {
        ("training", 0, "lm"),
        ("training", 0, "downstream"),
        ("training", report["final_step"], "lm"),
        ("selected_reload", report["selection"]["step"], "lm"),
    }
    if not report["diagnostic_only"]:
        required |= {
            ("training", report["final_step"], "downstream"),
            ("selected_reload", report["selection"]["step"], "downstream"),
        }
    actual = {(r["phase"], r["step"], r["channel"]) for r in events}
    if not required <= actual:
        raise ValueError("Initial, final or selected-reload evaluation is missing")
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    updates = [r for r in metrics if "train/window_valid_targets" in r]
    unique = {r["train/step"]: r for r in updates}
    updates = [unique[step] for step in sorted(unique)]
    if len(updates) != report["final_step"]:
        raise ValueError("Update diagnostics have incomplete coverage")
    paths = report["target_manifest"]["module_paths"]
    if len(paths) != 84:
        raise ValueError("Expected all 84 targets")
    if any(
        not math.isfinite(r[f"{path}/gradient_norm"]) or not math.isfinite(r[f"{path}/update_norm"])
        for r in updates
        for path in paths
    ):
        raise ValueError("Nonfinite target learning diagnostics")
    if report["frozen_before"] != report["frozen_after"]:
        raise ValueError("Frozen tensors changed")
    if (
        sum(r["train/window_valid_targets"] for r in updates)
        != report["actual_exposure"]["valid_targets"]
    ):
        raise ValueError("Per-update target totals disagree")
    initial = json.loads((run / "initial-profile.json").read_text())
    final = json.loads((run / "final-profile.json").read_text())
    selected = json.loads((run / "selected-profile.json").read_text())
    # For an uninterrupted short profile, updates 2..N have no intervening
    # validation. Recover their elapsed interval from the exact cumulative rate;
    # it includes periodic checkpoint I/O and excludes the full initial suite.
    timing = None
    if report["diagnostic_only"] and len(updates) > 1:
        first, last = updates[0], updates[-1]
        count = last["train/valid_targets_seen"] - first["train/valid_targets_seen"]
        seconds = (
            last["train/valid_targets_seen"] / last["train/valid_targets_per_second"]
            - first["train/valid_targets_seen"] / first["train/valid_targets_per_second"]
        )
        timing = {
            "updates": [2, last["train/step"]],
            "valid_targets": count,
            "seconds_including_checkpoint_io": seconds,
            "valid_targets_per_second": count / seconds,
        }
    summary = {
        "status": report["status"],
        "diagnostic_only": report["diagnostic_only"],
        "dependency_head": report["dependency_head"],
        "formulation": report["formulation"],
        "config": report["config"],
        "actual_exposure": report["actual_exposure"],
        "declared_horizon_exposure": report["declared_horizon_exposure"],
        "selection": report["selection"],
        "stopping_state": report["stopping_state"],
        "trainable_parameters": report["trainable_parameters"],
        "elapsed_seconds": report["elapsed_seconds"],
        "training_profile_interval": timing,
        "peak_allocated_bytes": report["peak_allocated_bytes"],
        "peak_reserved_bytes": report["peak_reserved_bytes"],
        "training_loss": [
            {
                "step": r["train/step"],
                "ce": r["train/loss"],
                "valid_targets": r["train/window_valid_targets"],
            }
            for r in updates
        ],
        "gradient_norm_min": min(r[f"{path}/gradient_norm"] for r in updates for path in paths),
        "gradient_norm_max": max(r[f"{path}/gradient_norm"] for r in updates for path in paths),
        "final_gate_changes": gate_changes(initial, final),
        "selected_gate_changes": gate_changes(initial, selected),
        "events": events,
        "tracking": report["tracking"],
        "numerical_controls": report["numerical_controls"],
        "factor_sources": report["factor_sources"],
        "executed_sources": report["sources"],
        "files": {
            name: reference(run / name)
            for name in (
                "report.json",
                "evaluation.jsonl",
                "metrics.jsonl",
                "initial-gates.pt",
                "best/gates.pt",
                "final/gates.pt",
                "initial-profile.json",
                "selected-profile.json",
                "final-profile.json",
            )
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"{report['formulation']}-summary.json", summary)
    plot_history(
        run / "evaluation.jsonl",
        output / f"{report['formulation']}-evaluation.png",
        title=f"FineWeb {report['formulation']}: "
        + ("diagnostic profile" if report["diagnostic_only"] else "LM-selected training"),
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for run in args.runs:
        summary = summarize(run, args.output)
        print(
            json.dumps(
                {
                    key: summary[key]
                    for key in (
                        "formulation",
                        "status",
                        "selection",
                        "actual_exposure",
                        "training_profile_interval",
                    )
                }
            )
        )


if __name__ == "__main__":
    main()
