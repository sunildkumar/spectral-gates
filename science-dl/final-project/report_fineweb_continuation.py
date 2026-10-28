"""Audit a bounded FineWeb continuation while preserving its parent study.

Recompute raw evaluation arithmetic, earliest-minimum LM selection, diagnostic
patience, seeded exposure and the partial final window. Require immutable parent
artifacts, exact checkpoint/source lineage and observed resume checks. Export
complete numeric trajectories and plots separately from the original report.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from complete_fineweb_first_pass import parent_files
from gate_training import file_digest
from multidataset_evaluation import EvaluationJournal
from plot_multidataset_evaluation import plot_history
from report_fineweb_gates import (
    audit_events,
    audit_exposure,
    compare_behavior,
    gate_changes,
    plot_learning,
    reference,
    write_json,
)


def audit_lm_control(report, events):
    measurements = sorted(
        (r for r in events if r["phase"] == "training" and r["channel"] == "lm"),
        key=lambda r: r["step"],
    )
    best = min(measurements, key=lambda r: (r["metrics"]["token_mean_ce"], r["step"]))
    if report["selection"] != {
        "step": best["step"],
        "token_mean_ce": best["metrics"]["token_mean_ce"],
    }:
        raise ValueError(
            "Selection differs from the earliest minimum, including the parent history"
        )
    state = report["stopping_state"]["lm_selection"]
    rule = state["rule"]
    anchor, misses, would_stop = None, 0, []
    for event in measurements:
        ce = event["metrics"]["token_mean_ce"]
        if anchor is None or (anchor - ce) / anchor >= rule["relative_delta"]:
            anchor, misses = ce, 0
        else:
            misses += 1
        if event["step"] >= rule["minimum_steps"] and misses >= rule["patience"]:
            would_stop.append(event["step"])
    expected = {
        "rule": rule,
        "anchor": anchor,
        "bad_measurements": misses,
        "last_step": measurements[-1]["step"],
        "last_ce": measurements[-1]["metrics"]["token_mean_ce"],
        "stopped": report["final_step"] in would_stop,
    }
    if state != expected:
        raise ValueError("Diagnostic patience was not preserved across the explicit override")
    return {"earliest_minimum": True, "patience_replay": True, "diagnostic_stop_steps": would_stop}


def plot_overview(report, updates, events, output):
    """Show observed loss/score trajectories and the explicit continuation boundary."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    losses = [row["train/loss"] for row in updates]
    ema = [losses[0]]
    for value in losses[1:]:
        ema.append(0.05 * value + 0.95 * ema[-1])
    steps = [row["train/step"] for row in updates]
    axes[0].plot(steps, losses, alpha=0.2, linewidth=0.7, label="Raw window CE")
    axes[0].plot(steps, ema, linewidth=1.8, label="EMA α=0.05")
    axes[0].set(title="Training loss", ylabel="CE (nats / valid target)")
    for axis, channel, metric, title, baseline in (
        (axes[1], "lm", "token_mean_ce", "Fixed LM validation", report["baseline"]["lm_ce"]),
        (
            axes[2],
            "downstream",
            "macro_task_score",
            "Eight-task macro score",
            report["baseline"]["macro_task_score"],
        ),
    ):
        measured = sorted(
            (r for r in events if r["phase"] == "training" and r["channel"] == channel),
            key=lambda r: r["step"],
        )
        axis.plot(
            [r["step"] for r in measured],
            [r["metrics"][metric] for r in measured],
            "o--",
            label="Measured checkpoints",
        )
        selected = next(
            r
            for r in reversed(events)
            if r["phase"] == "selected_reload"
            and r["channel"] == channel
            and r["step"] == report["selection"]["step"]
        )
        axis.scatter(
            [selected["step"]],
            [selected["metrics"][metric]],
            s=130,
            facecolors="none",
            edgecolors="tab:orange",
            linewidths=1.7,
            label="LM-selected reload",
            zorder=5,
        )
        axis.axhline(baseline, color="black", linestyle=":", label="Untouched base")
        axis.set(
            title=title, ylabel="CE (nats / target)" if channel == "lm" else "Macro score (0–100)"
        )
    for axis in axes:
        axis.axvline(400, color="gray", linestyle=":", label="Continuation starts")
        axis.set(xlabel="Optimizer updates")
        axis.grid(alpha=0.2)
        axis.ticklabel_format(useOffset=False, axis="y")
        axis.legend(fontsize=7)
    figure.suptitle("Independent gates: original run and remaining first pass")
    figure.savefig(output / "overview.png", dpi=180)
    plt.close(figure)


def audit_optimizer_scheduler(run, report, updates):
    """Check Adam's final clock and every update's original cosine learning rate."""
    config = report["config"]
    step = report["final_step"]
    checkpoint = run / f"checkpoint-{step}"
    optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    scheduler = torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=True)
    groups = optimizer["param_groups"]
    if (
        config["scheduler"] != "cosine"
        or config["warmup_steps"] != 0
        or len(groups) != 1
        or len(groups[0]["params"]) != 84
        or set(groups[0]["params"]) != set(optimizer["state"])
        or any(float(state["step"]) != step for state in optimizer["state"].values())
        or scheduler["last_epoch"] != step
        or scheduler["_step_count"] != step + 1
        or groups[0]["betas"] != (config["adam_beta1"], config["adam_beta2"])
        or groups[0]["eps"] != config["adam_epsilon"]
        or groups[0]["weight_decay"] != 0
        or groups[0]["initial_lr"] != config["learning_rate"]
    ):
        raise ValueError("Final Adam/scheduler state differs from the original continued schedule")

    def expected_lr(clock):
        return config["learning_rate"] * 0.5 * (1 + math.cos(math.pi * clock / config["max_steps"]))

    if any(
        not math.isclose(
            row["train/learning_rate"],
            expected_lr(row["train/step"] - 1),
            rel_tol=0,
            abs_tol=1e-15,
        )
        for row in updates
    ) or any(
        not math.isclose(value, expected_lr(step), rel_tol=0, abs_tol=1e-15)
        for value in (groups[0]["lr"], *scheduler["_last_lr"])
    ):
        raise ValueError("Learning rates changed or restarted across the continuation")
    return {
        "adam_parameter_tensors": len(optimizer["state"]),
        "all_adam_steps": step,
        "scheduler_last_epoch": scheduler["last_epoch"],
        "scheduler_horizon": config["max_steps"],
        "all_update_learning_rates_match_original_cosine": True,
        "first_resumed_learning_rate": updates[400]["train/learning_rate"],
        "last_update_learning_rate": updates[-1]["train/learning_rate"],
        "next_scheduled_learning_rate": groups[0]["lr"],
    }


def summarize(run, output):
    report = json.loads((run / "report.json").read_text())
    lineage = json.loads((run / "lineage.json").read_text())
    continuation = report["continuation"]
    parent = Path(continuation["parent_report"]["path"]).parent
    prior = json.loads((parent / "report.json").read_text())
    plan = continuation["plan"]
    if (
        report["status"] != "complete"
        or not report["parent_artifacts_unchanged"]
        or parent_files(parent) != lineage["parent_files"]
        or report["final_step"] != plan["endpoint_step"]
        or report["actual_exposure"]["chunks"] != plan["total_chunks"]
        or report["actual_exposure"]["valid_targets"] != plan["total_targets"]
    ):
        raise ValueError("Incomplete first pass or changed parent artifacts")
    for ref in [continuation["parent_report"], *continuation["parent_checkpoint"].values()]:
        if file_digest(ref["path"]) != ref["sha256"]:
            raise ValueError("Parent checkpoint/report lineage changed")
    if file_digest(run / "executed-continuation.py") != continuation["driver"]["sha256"]:
        raise ValueError("Executed continuation driver differs from its declared identity")
    for name, digest in report["sources"].items():
        if file_digest(parent / "executed-source" / name) != digest:
            raise ValueError("Original executed source archive changed")
    for ref in report["factor_sources"].values():
        if file_digest(ref["path"]) != ref["sha256"]:
            raise ValueError("Original factor bytes changed")
    ref = report["target_configuration"]
    if file_digest(ref["path"]) != ref["sha256"]:
        raise ValueError("Original target configuration bytes changed")
    for name in ("metrics.jsonl", "evaluation.jsonl"):
        if not (run / name).read_bytes().startswith((parent / name).read_bytes()):
            raise ValueError("Imported parent history was rewritten")
    verified = report["resume_verification"]
    if (
        not all(verified["before_training"].values())
        or not all(verified["rng_restoration"].values())
        or not verified["initial_events_reused"]
        or not verified["first_window_exact_unseen_ids"]
        or verified["final_window_targets"] != plan["final_window_targets"]
        or verified["final_window_chunks"] != plan["final_window_chunks"]
    ):
        raise ValueError("Required observed resume/partial-window checks are incomplete")
    stopped = report["stopping_state"]["bounded_first_pass"]
    if stopped["original_stopping_state"] != prior["stopping_state"] or stopped["plan"] != plan:
        raise ValueError("Original stopped-state evidence or continuation endpoint changed")
    if report["frozen_before"] != report["frozen_after"] or (
        report["source_before"] != report["source_after"]
    ):
        raise ValueError("Frozen factors/backbone changed")
    rows = EvaluationJournal(run / "evaluation.jsonl").read()
    completed = [row for row in rows if row["status"] == "completed"]
    raw_audit = audit_events(completed)
    events = []
    for row in completed:
        result = row["result"]
        events.append(
            {
                "phase": row["key"]["phase"],
                "step": row["key"]["step"],
                "channel": row["key"]["channel"],
                "metrics": result["metrics"],
                "tasks": {
                    name: {
                        key: entry[key]
                        for key in ("metrics", "primary_metric", "primary_score_delta", "weight")
                    }
                    for name, entry in result["tasks"].items()
                }
                if "tasks" in result
                else None,
                "output_dir": row["output_dir"],
                "gate_identity": row["key"],
                "duration_seconds": row["duration_seconds"],
                "preflight_seconds": row["preflight_seconds"],
            }
        )
    selection_audit = audit_lm_control(report, events)
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    updates = [r for r in metrics if "train/window_valid_targets" in r]
    if [r["train/step"] for r in updates] != list(range(1, report["final_step"] + 1)):
        raise ValueError("Training windows have missing, duplicate or out-of-order updates")
    paths = prior["target_manifest"]["module_paths"]
    if any(
        not math.isfinite(r[f"{path}/gradient_norm"]) or not math.isfinite(r[f"{path}/update_norm"])
        for r in updates
        for path in paths
    ):
        raise ValueError("Missing/nonfinite all-target learning diagnostics")
    optimizer_audit = audit_optimizer_scheduler(run, report, updates)
    runner = json.loads((run / "final/runner.json").read_text())
    exposure_audit = audit_exposure(report, updates, runner)
    if (
        exposure_audit["unique_chunks"] != plan["total_chunks"]
        or sum(r["train/window_valid_targets"] for r in updates[plan["start_step"] :])
        != plan["remaining_targets"]
        or runner["cumulative_exposure"]["answer_tokens"] != plan["total_targets"]
        or runner["cumulative_exposure"]["input_tokens"]
        != plan["total_targets"] + plan["total_chunks"]
    ):
        raise ValueError("Exact unique first-pass exposure failed")
    required = (
        {("training", step, "lm") for step in range(500, report["final_step"], 100)}
        | {("training", step, "downstream") for step in range(500, report["final_step"], 250)}
        | {
            (phase, step, channel)
            for phase, step in (
                ("training", report["final_step"]),
                ("selected_reload", report["selection"]["step"]),
            )
            for channel in ("lm", "downstream")
        }
    )
    actual = {(r["phase"], r["step"], r["channel"]) for r in events}
    if not required <= actual:
        raise ValueError("Required continuation cadence/final/selected events are missing")
    behavior = compare_behavior(report, events)
    if (
        behavior["states"]["selected"]["lm"]["token_mean_ce"]
        != report["selection"]["token_mean_ce"]
    ):
        raise ValueError("Selected reload did not reproduce the selected LM metric")
    reload_comparison = {}
    for channel in ("lm", "downstream"):
        training = [
            event
            for event in events
            if event["phase"] == "training"
            and event["channel"] == channel
            and event["step"] == report["selection"]["step"]
        ]
        selected_event = next(
            event
            for event in reversed(events)
            if event["phase"] == "selected_reload"
            and event["channel"] == channel
            and event["step"] == report["selection"]["step"]
        )
        exact = None
        if training:
            exact = training[-1]["metrics"] == selected_event["metrics"] and (
                training[-1]["tasks"] == selected_event["tasks"]
            )
            if not exact:
                raise ValueError(f"Selected reload differs from training event: {channel}")
        reload_comparison[channel] = {
            "training_event_exists": bool(training),
            "metrics_exact": exact,
        }
    parent_rows = EvaluationJournal(parent / "evaluation.jsonl").read()
    new_completed = [r for r in rows[len(parent_rows) :] if r["status"] == "completed"]
    preflights = {
        (
            r["key"]["phase"],
            r["key"]["step"],
            r["key"]["model_state_sha256"],
            r["preflight_seconds"],
        )
        for r in new_completed
    }
    evaluation_seconds = math.fsum(r["duration_seconds"] for r in new_completed) + math.fsum(
        key[-1] for key in preflights
    )
    initial = json.loads((run / "initial-profile.json").read_text())
    final = json.loads((run / "final-profile.json").read_text())
    selected = json.loads((run / "selected-profile.json").read_text())
    summary = {
        "status": "complete",
        "plan": plan,
        "lineage": reference(run / "lineage.json"),
        "report": reference(run / "report.json"),
        "launch_source": continuation["driver"],
        "parent_artifact_files_unchanged": len(lineage["parent_files"]),
        "original_study": {
            "selection": prior["selection"],
            "selected_reload": prior["selected_reload"],
        },
        "selection": report["selection"],
        "stopping_state": report["stopping_state"],
        "resume_verification": verified,
        "optimizer_scheduler_audit": optimizer_audit,
        "selected_reload_comparison": reload_comparison,
        "raw_evaluation_audit": raw_audit,
        "selection_audit": selection_audit,
        "exposure_audit": exposure_audit,
        "behavior_comparison": behavior,
        "cost": {
            "elapsed_seconds": report["elapsed_seconds"],
            "allocated_gpu_hours": report["elapsed_seconds"] / 3600,
            "new_evaluation_seconds": evaluation_seconds,
            "other_setup_training_io_cached_preflight_seconds": report["elapsed_seconds"]
            - evaluation_seconds,
            "peak_allocated_bytes": report["peak_allocated_bytes"],
            "peak_reserved_bytes": report["peak_reserved_bytes"],
        },
        "tracking": report["tracking"],
        "artifacts": {
            name: reference(run / name)
            for name in (
                "metrics.jsonl",
                "evaluation.jsonl",
                "run.json",
                "resume-verification.json",
                "final/runner.json",
                "final/gates.pt",
                "best/gates.pt",
            )
        },
        "gate_changes": {
            "initial_to_final": gate_changes(initial, final),
            "initial_to_selected": gate_changes(initial, selected),
            "step400_to_final": gate_changes(
                json.loads((parent / "final-profile.json").read_text()), final
            ),
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", summary)
    (output / "trajectory.jsonl").write_text(
        "".join(json.dumps(event, allow_nan=False) + "\n" for event in events)
    )
    (output / "training-loss.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "step": r["train/step"],
                    "ce": r["train/loss"],
                    "valid_targets": r["train/window_valid_targets"],
                    "cumulative_valid_targets": r["train/valid_targets_seen"],
                    "learning_rate": r["train/learning_rate"],
                },
                allow_nan=False,
            )
            + "\n"
            for r in updates
        )
    )
    (output / "reporting-source.py").write_bytes(Path(__file__).read_bytes())
    plot_history(
        run / "evaluation.jsonl",
        output / "evaluation.png",
        title="Independent first-pass continuation",
    )
    plot_learning(
        run, report | {"target_manifest": prior["target_manifest"]}, updates, events, output
    )
    plot_overview(report, updates, events, output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run, args.output)
    print(
        json.dumps(
            {
                "status": result["status"],
                "selection": result["selection"],
                "exposure": result["exposure_audit"],
            }
        )
    )


if __name__ == "__main__":
    main()
