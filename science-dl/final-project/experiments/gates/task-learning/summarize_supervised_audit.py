"""Archive compact procedure evidence and derive supervised fitting cost estimates.

Read completed audit reports without rerunning models. Recompute checkpoint
ordering and patience from recorded validation events, compare equal-objective
microbatch profiles, and separate update, validation, persistence and setup costs.
The immutable raw-file hashes remain distinct from parsed-data identities.
"""

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from supervised_training import ExposurePolicy, ScoreProgress


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024**2):
            hasher.update(block)
    return hasher.hexdigest()


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def summarize(directory, output):
    path = directory / "report.json"
    report = json.loads(path.read_text())
    if report["status"] != "completed" or not all(report["checks"].values()):
        raise ValueError(f"DO NOT MERGE: incomplete required verification in {path}")
    archive = directory.parent / (
        "executed-source-v1" if report["formulation"] == "independent" else "executed-source-v2"
    )
    for key, expected in report["source_sha256"].items():
        category = (
            "driver" if key.startswith("experiments/") or key == "audit_supervised.py" else "shared"
        )
        assert digest(archive / category / Path(key).name) == expected
    # Initial/cadence/final precede selected reload and resumed-update diagnostics.
    final_index = next(
        i for i, r in enumerate(report["evaluations"]) if r["step"] == report["steps"]
    )
    main = report["evaluations"][: final_index + 1]
    best = min(
        main,
        key=lambda row: (
            -row["metrics"]["primary_accuracy"],
            row["metrics"]["token_mean_answer_loss"],
            row["step"],
        ),
    )
    assert report["selection"] == {
        "step": best["step"],
        "primary_accuracy": best["metrics"]["primary_accuracy"],
        "token_mean_answer_loss": best["metrics"]["token_mean_answer_loss"],
    }
    progress = ScoreProgress(ExposurePolicy(**report["policy"]), report["data"]["examples"])
    for row in main:
        progress.observe(row["metrics"]["primary_accuracy"], row["examples_seen"], row["step"])
    assert progress.state == report["control"]
    timings = defaultdict(float)
    for row in report["timings"]:
        timings[row["kind"]] += row["seconds"]
    profiles = [records(directory / f"profile-{n}/metrics.jsonl") for n in (8, 16)]
    pilot_metrics = records(directory / "pilot/metrics.jsonl")
    reference_update = torch.load(directory / "next.pt", map_location="cpu", weights_only=True)
    replayed_update = torch.load(directory / "replayed.pt", map_location="cpu", weights_only=True)
    assert (
        reference_update["optimizer"]["param_groups"]
        == replayed_update["optimizer"]["param_groups"]
    )
    next_step = report["config"]["validation_steps"] + 1
    next_metrics = [
        next(
            row
            for row in records(directory / name / "metrics.jsonl")
            if row.get("train/step") == next_step
        )
        for name in ("pilot", "recovery")
    ]
    assert next_metrics[0]["train/learning_rate"] == next_metrics[1]["train/learning_rate"]
    assert next_metrics[0]["train/examples_seen"] == next_metrics[1]["train/examples_seen"]
    objective = {
        "same_examples": report["profiles"][0]["examples"] == report["profiles"][1]["examples"],
        "same_valid_targets": report["profiles"][0]["answer_tokens"]
        == report["profiles"][1]["answer_tokens"],
        "max_window_CE_difference": max(
            abs(a["train/loss"] - b["train/loss"]) for a, b in zip(*profiles, strict=True)
        ),
        # Historical raw field uses a concatenated gate-logit vector.
        "max_gate_logit_difference": report["profile_gate_max_abs_difference"],
        "max_final_gate_summary_difference": max(
            abs(profiles[0][-1][key] - profiles[1][-1][key])
            for key in profiles[0][-1]
            if key.endswith(("gate_min", "gate_mean", "gate_max"))
        ),
    }
    assert objective["same_examples"] and objective["same_valid_targets"]
    update_seconds = sum(row["seconds"] for row in report["update_times"])
    validation_seconds = [
        row["seconds"] for row in report["timings"] if row["kind"] == "validation_total"
    ]
    # Files bracket each profile's updates; fs timestamps and sampler timestamps
    # share the server clock. This excludes setup and later validation phases.
    utilization = records(directory / "utilization.jsonl")
    enriched_profiles = []
    for profile in report["profiles"]:
        root = directory / f"profile-{profile['microbatch']}"
        metrics = profiles[0 if profile["microbatch"] == 8 else 1]
        end = (root / "metrics.jsonl").stat().st_mtime
        elapsed_final = (
            metrics[-1]["train/examples_seen"] / metrics[-1]["train/examples_per_second"]
        )
        elapsed_warmup = metrics[1]["train/examples_seen"] / metrics[1]["train/examples_per_second"]
        # Map cumulative Trainer timers to the final metric-file wall timestamp.
        # This brackets updates 3--8; NVML utilization itself has a rolling window.
        start = end - (elapsed_final - elapsed_warmup)
        samples = [
            row["utilization_percent"]
            for row in utilization
            if start <= row["time"] <= end and row["phase"] == "optimizer"
        ]
        enriched_profiles.append(
            profile
            | {
                "optimizer_utilization_samples": len(samples),
                "mean_optimizer_utilization_percent": statistics.mean(samples) if samples else None,
                "examples_per_second": 128 / profile["median_update_seconds"],
            }
        )
    chosen = next(
        row for row in enriched_profiles if row["microbatch"] == report["chosen_microbatch"]
    )
    full_budget_steps = 4 * report["resolved"]["updates_per_epoch"]
    cadence = report["config"]["validation_steps"]
    eval_count = 1 + full_budget_steps // cadence + bool(full_budget_steps % cadence)
    median_validation = statistics.median(validation_seconds)
    checkpoint_rows = [
        row["seconds"] for row in report["timings"] if row["kind"] == "resumable_checkpoint"
    ]
    estimate = {
        "counterfact_only": True,
        "four_epoch_ceiling_updates": full_budget_steps,
        "selection_evaluations_including_initial_final": eval_count,
        "optimizer_seconds": full_budget_steps * chosen["median_update_seconds"],
        "selection_validation_seconds": eval_count * median_validation,
        "recommended_resumable_checkpoint_epochs": 1,
        "resumable_checkpoint_seconds": 4 * statistics.median(checkpoint_rows),
        "selected_write_seconds_measured": timings["selected_checkpoint"],
        "full_fitting_loss_seconds_measured": timings["full_fitting_loss"],
        "setup_and_verification_seconds_measured": sum(
            value
            for key, value in timings.items()
            if key
            not in (
                "validation_total",
                "resumable_checkpoint",
                "selected_checkpoint",
                "full_fitting_loss",
            )
        ),
        "selected_reload_validation_seconds": median_validation,
    }
    estimate["estimated_total_seconds"] = sum(
        value for key, value in estimate.items() if key.endswith(("_seconds", "_seconds_measured"))
    )
    summary = {
        "formulation": report["formulation"],
        "data": report["data"],
        "config": report["config"],
        "policy": report["policy"],
        "resolved": report["resolved"],
        "trainable_parameters": report["trainable_parameters"],
        "profiles": enriched_profiles,
        "profile_objective": objective,
        "selection": report["selection"],
        "control": report["control"],
        "stop_reason": report["control"]["stop_reason"] or "epoch_budget",
        "steps": report["steps"],
        "examples_seen": report["examples_seen"],
        "answer_tokens_seen": report["answer_tokens_seen"],
        "input_tokens_seen": report["input_tokens_seen"],
        "unique_examples_seen": report["unique_examples_seen"],
        "pilot_peak_allocated_bytes": max(
            row.get("train/peak_allocated_bytes", 0) for row in pilot_metrics
        ),
        "pilot_peak_reserved_bytes": max(
            row.get("train/peak_reserved_bytes", 0) for row in pilot_metrics
        ),
        "checks": report["checks"],
        "initial_fitting_CE": report["initial_fitting_CE"],
        "final_fitting_CE": report["final_fitting_CE"],
        "selected_fitting_CE": report["selected_fitting_CE"],
        "selected_reload": report["selected_reload"],
        "reload_score_error": report["reload_score_error"],
        "reload_CE_error": report["reload_CE_error"],
        "resume_gate_max_abs_error": report["resume_gate_max_abs_error"],
        "resume_optimizer_max_abs_error": report["resume_optimizer_max_abs_error"],
        "resume_optimizer_groups_match": True,
        "resume_learning_rate_matches": True,
        "resume_next_window_CE_error": abs(
            next_metrics[0]["train/loss"] - next_metrics[1]["train/loss"]
        ),
        "timings_seconds": dict(timings),
        "pilot_seconds": report["pilot_seconds"],
        "optimizer_seconds_measured": update_seconds,
        "driver_seconds_including_profile_and_verification": report["elapsed_seconds"],
        "counterfact_four_epoch_estimate": estimate,
        "tracking": report["tracking"],
        "raw_report": {
            "path": str(path),
            "sha256": digest(path),
            "parsed_sha256": canonical(report),
        },
        "source_sha256": report["source_sha256"],
        "executed_source_directory": str(archive),
        "executed_source_bytes_verified": True,
        "summary_source_sha256": digest(__file__),
        "factor_sources_parsed_sha256": canonical(report["factor_sources"]),
        "numerical_acceptance_sha256": report["numerical_acceptance_sha256"],
        "utilization": {
            "path": str(directory / "utilization.jsonl"),
            "sha256": digest(directory / "utilization.jsonl"),
        },
    }
    name = report["formulation"]
    artifact_path = output / f"{name}-artifacts.jsonl"
    files = [
        path,
        directory / "pilot/run.json",
        directory / "pilot/best/gates.pt",
        directory / "pilot/best/selection.json",
        directory / "final-gates.pt",
        directory / "next.pt",
        directory / "replayed.pt",
        *sorted((directory / "resume-input").iterdir()),
    ]
    artifact_path.write_text(
        "".join(
            json.dumps(
                {
                    "name": str(artifact.relative_to(directory)),
                    "path": str(artifact),
                    "sha256": digest(artifact),
                    "bytes": artifact.stat().st_size,
                }
            )
            + "\n"
            for artifact in files
            if artifact.is_file()
        )
    )
    summary["artifact_index"] = {"file": artifact_path.name, "sha256": digest(artifact_path)}
    factors = [{"module_path": key, **value} for key, value in report["factor_sources"].items()]
    factor_path = output / "factor-sources.jsonl"
    if factor_path.exists():
        assert records(factor_path) == factors
    else:
        factor_path.write_text("".join(json.dumps(row) + "\n" for row in factors))
    (output / f"{name}.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (output / f"{name}-validation.jsonl").open("w") as stream:
        for i, row in enumerate(report["evaluations"]):
            role = (
                "selection"
                if i <= final_index
                else ("selected_reload" if i == final_index + 1 else "resume_check")
            )
            stream.write(json.dumps({"role": role, **row}, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-counts", type=Path)
    parser.add_argument("--task-counts-head")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.task_counts:
        if not args.task_counts_head:
            parser.error("--task-counts-head must bind the published data-contract source")
        policy = ExposurePolicy()
        metadata = {
            "source_head": args.task_counts_head,
            "source_path": "science-dl/final-project/experiments/supervised-tasks/counts.jsonl",
            "source_sha256": digest(args.task_counts),
            "policy": asdict(policy),
            "effective_batch": 128,
            "steps_invariant_across_divisor_microbatches": True,
            "microbatch_requires_task_length_profile": True,
            "campaign_execution": False,
        }
        (args.output / "task-policy-source.json").write_text(json.dumps(metadata, indent=2) + "\n")
        with (args.output / "resolved-task-policy.jsonl").open("w") as stream:
            for row in records(args.task_counts):
                size = row["supervised_rows"][0]
                resolved = policy.resolve(size, 16, 8)
                stream.write(
                    json.dumps(
                        {
                            "task": row["task"],
                            "fitting_rows": size,
                            "fitting_groups": row["groups"][0],
                            "selection_supervised_rows": row["supervised_rows"][1],
                            "selection_scoring_rows": row["evaluation_rows"][1],
                            "primary_metric": row["primary_metric"],
                            **resolved,
                            "save_steps": resolved["updates_per_epoch"],
                        }
                    )
                    + "\n"
                )
    summaries = []
    for name in ("independent", "cutoff"):
        result = summarize(args.root / f"{name}-v1", args.output)
        summaries.append(result)
        print(name, result["selection"], result["counterfact_four_epoch_estimate"])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.3), constrained_layout=True)
    for summary in summaries:
        name = summary["formulation"]
        curve = [
            row
            for row in records(args.output / f"{name}-validation.jsonl")
            if row["role"] == "selection"
        ]
        exposure = [row["examples_seen"] / summary["data"]["examples"] for row in curve]
        for axis, metric, scale in (
            (axes[0], "primary_accuracy", 100),
            (axes[1], "token_mean_answer_loss", 1),
        ):
            values = [scale * row["metrics"][metric] for row in curve]
            (line,) = axis.plot(exposure, values, marker="o", markersize=3, label=name)
            chosen = next(
                i for i, row in enumerate(curve) if row["step"] == summary["selection"]["step"]
            )
            axis.scatter(
                exposure[chosen],
                values[chosen],
                marker="*",
                s=110,
                color=line.get_color(),
                zorder=4,
            )
    for axis, ylabel in zip(
        axes, ("Validation accuracy (%)", "Validation answer CE (nats)"), strict=True
    ):
        axis.set(xlabel="Fitting epochs", ylabel=ylabel)
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    figure.savefig(args.output / "validation.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
