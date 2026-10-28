"""Compare two independent-gate initializations at identical first-pass exposure.

Audit the fresh run with the maintained raw-result reporter, retain the previous
continuation's audited evidence, and compare behavior and coefficient shapes in
the same original singular coordinates. Saved GPU gate outputs are authoritative;
CPU checkpoint logits check their identity without new model evaluations or SVDs.
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from gate_training import file_digest
from report_fineweb_continuation import audit_optimizer_scheduler
from report_fineweb_gates import reference, summarize, write_json

QUANTILES = [0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]


def read(path):
    return json.loads(Path(path).read_text())


def updates(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    unique = {r["train/step"]: r for r in rows if "train/window_valid_targets" in r}
    return [unique[step] for step in sorted(unique)]


def selected_event(item, channel):
    """Exclude the historical parent's selected reload after a continuation."""
    step = item["behavior"]["states"]["selected"]["step"]
    return next(
        r
        for r in item["events"]
        if r["phase"] == "selected_reload" and r["channel"] == channel and r["step"] == step
    )


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "count": values.size,
        "mean": float(values.mean()),
        "quantiles_linear": dict(
            zip(map(str, QUANTILES), np.quantile(values, QUANTILES).tolist(), strict=True)
        ),
        "below_strict": {str(x): int((values < x).sum()) for x in (0.01, 0.1, 0.5, 0.9)},
        "at_least": {str(x): int((values >= x).sum()) for x in (0.9, 0.99, 0.999, 0.9999)},
        "exact_zero": int((values == 0).sum()),
        "exact_one": int((values == 1).sum()),
        "interior_001_099_strict": int(((values > 0.01) & (values < 0.99)).sum()),
    }


def movement(values, initial):
    delta = values - initial
    return {
        "deadband": 1e-4,
        "mean_delta": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "mean_absolute_delta": float(np.abs(delta).mean()),
        "up_strict": int((delta > 1e-4).sum()),
        "down_strict": int((delta < -1e-4).sum()),
        "within_deadband": int((np.abs(delta) <= 1e-4).sum()),
    }


def profile(run, phase):
    path = run / f"{phase}-profile.json"
    targets = read(path)["targets"]
    checkpoint = (
        run
        / {
            "initial": "initial-gates.pt",
            "final": "final/gates.pt",
            "selected": "best/gates.pt",
        }[phase]
    )
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True)
    paths = snapshot["manifest"]["module_paths"]
    if list(targets) != paths or len(paths) != 84:
        raise ValueError("Profiles and checkpoints must preserve all 84 original matrix rows")
    maximum_error = 0
    for name in paths:
        logits = snapshot["targets"][name]["state_dict"]["gate_logits"]
        recorded = torch.tensor(targets[name]["gate_logits"], dtype=torch.float32)
        if logits.shape != (1024,) or not torch.equal(logits, recorded):
            raise ValueError("Profile logits differ from the saved checkpoint")
        error = float((logits.sigmoid() - torch.tensor(targets[name]["gates"])).abs().max())
        maximum_error = max(maximum_error, error)
    if maximum_error > 2e-7:
        raise ValueError("Saved GPU outputs disagree with the checkpoint sigmoid")
    return {
        "values": np.asarray([targets[name]["gates"] for name in paths]),
        "paths": paths,
        "factors": {name: snapshot["targets"][name]["factor_reference"] for name in paths},
        "profile": reference(path),
        "checkpoint": reference(checkpoint),
        "cpu_sigmoid_max_error": maximum_error,
    }


def plot_curves(runs, destination):
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for label, item in runs.items():
        loss = item["updates"]
        lm = [r for r in item["events"] if r["phase"] == "training" and r["channel"] == "lm"]
        for row in (0, 1):
            fitting = [r for r in loss if row == 0 or r["train/step"] >= 100]
            validation = [r for r in lm if row == 0 or r["step"] >= 100]
            axes[row, 0].plot(
                [r["train/step"] for r in fitting],
                [r["train/loss"] for r in fitting],
                linewidth=0.8,
                alpha=0.8,
                label=label,
            )
            axes[row, 1].plot(
                [r["step"] for r in validation],
                [r["metrics"]["token_mean_ce"] for r in validation],
                "o-",
                label=label,
            )
    axes[0, 0].set_title("Training windows: complete range")
    axes[0, 1].set_title("LM validation: includes initialization")
    axes[1, 0].set_title("Training windows: steps 100 onward")
    axes[1, 1].set_title("LM validation: steps 100 onward")
    for axis in axes.flat:
        axis.set(xlabel="Optimizer updates", ylabel="Token CE (nats)")
        axis.grid(alpha=0.2)
        axis.legend()
        axis.ticklabel_format(useOffset=False, axis="y")
    figure.savefig(destination / "learning.png", dpi=170)
    plt.close(figure)

    tasks = sorted(next(iter(runs.values()))["behavior"]["states"]["final"]["tasks"])
    figure, axes = plt.subplots(3, 4, figsize=(17, 10), constrained_layout=True)
    for index, task in enumerate(["macro"] + tasks):
        axis = axes.flat[index]
        for label, item in runs.items():
            events = [
                r
                for r in item["events"]
                if r["phase"] == "training" and r["channel"] == "downstream"
            ]

            def score(event, task=task):
                return (
                    event["metrics"]["macro_task_score"]
                    if task == "macro"
                    else 100 * event["tasks"][task]["metrics"]["primary_score"]
                )

            line = axis.plot(
                [r["step"] for r in events], [score(r) for r in events], "o-", label=label
            )
            selected = selected_event(item, "downstream")
            axis.scatter(
                selected["step"],
                score(selected),
                s=110,
                facecolors="none",
                edgecolors=line[0].get_color(),
                linewidths=1.7,
            )
        axis.set(title=task, xlabel="Updates", ylabel="Score (0–100)")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
    for axis in list(axes.flat)[len(tasks) + 1 :]:
        axis.set_visible(False)
    figure.suptitle("Frozen downstream scores; rings mark LM-selected reloads")
    figure.savefig(destination / "downstream.png", dpi=170)
    plt.close(figure)


def plot_gates(runs, destination):
    figure, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for label, item in runs.items():
        for axis, phase in zip(axes[0], ("final", "selected"), strict=True):
            gates = item["profiles"][phase]["values"]
            axis.hist(gates.ravel(), bins=np.linspace(0, 1, 101), histtype="step", label=label)
            axis.set(
                title=f"{phase.capitalize()} gates", xlabel="Normalized gate g", ylabel="Count"
            )
            axis.set_yscale("log")
            axis.legend()
    for axis, (label, item) in zip(axes[1], runs.items(), strict=True):
        image = axis.imshow(
            item["profiles"]["final"]["values"],
            aspect="auto",
            interpolation="nearest",
            vmin=0,
            vmax=1,
        )
        axis.set(
            title=f"{label}: final (84 × 1,024)",
            xlabel="Original component index",
            ylabel="Matrix row",
        )
        ticks = list(range(0, 84, 6))
        axis.set_yticks(ticks, [f"L{i // 3} gate" for i in ticks], fontsize=8)
        figure.colorbar(image, ax=axis, label="g")
    figure.suptitle("Same original SVD coordinates; full [0,1] scale")
    figure.savefig(destination / "gates.png", dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    old_run = args.root / "independent-first-pass-v1"
    new_run = args.root / "independent-init05-first-pass-v1"
    published = read(
        Path(__file__).parent / "experiments/fineweb-next-token/continuation/artifacts.json"
    )
    for key in ("summary", "raw_report"):
        ref = published[key]
        if file_digest(ref["path"]) != ref["sha256"]:
            raise ValueError("Previously published continuation evidence changed")
    old = read(args.root / "independent-first-pass-report-v1/summary.json")
    for ref in old["artifacts"].values():
        if file_digest(ref["path"]) != ref["sha256"]:
            raise ValueError("Original continued-run history or checkpoint changed")
    fresh = summarize(new_run, args.output / "fresh-audit")
    new_report, old_report = read(new_run / "report.json"), read(old_run / "report.json")
    for key in ("config", "data", "factor_sources", "actual_exposure"):
        if new_report[key] != old_report[key]:
            raise ValueError(f"Matched comparison differs in {key}")
    if (
        new_report["initial_gate"] != 0.5
        or new_report["final_step"] != 956
        or old_report["final_step"] != 956
        or new_report["actual_exposure"]["chunks"] != 61133
        or new_report["actual_exposure"]["valid_targets"] != 22284357
    ):
        raise ValueError("Initialization comparison has the wrong exposure or initialization")
    runs = {
        "Initial g=0.99": {
            "updates": updates(old_run / "metrics.jsonl"),
            "events": [
                json.loads(line)
                for line in (args.root / "independent-first-pass-report-v1/trajectory.jsonl")
                .read_text()
                .splitlines()
            ],
            "behavior": old["behavior_comparison"],
        },
        "Initial g=0.5": {
            "updates": updates(new_run / "metrics.jsonl"),
            "events": fresh["events"],
            "behavior": fresh["behavior_comparison"],
        },
    }
    optimizer_audit = audit_optimizer_scheduler(
        new_run, new_report, runs["Initial g=0.5"]["updates"]
    )
    optimizer_audit["step401_learning_rate"] = optimizer_audit.pop("first_resumed_learning_rate")
    for label, item in runs.items():
        run = old_run if label == "Initial g=0.99" else new_run
        item["profiles"] = {
            phase: profile(
                args.root / "independent-v1" if phase == "initial" and run == old_run else run,
                phase,
            )
            for phase in ("initial", "final", "selected")
        }
    reference_profile = runs["Initial g=0.99"]["profiles"]["initial"]
    for item in runs.values():
        for phase in item["profiles"].values():
            if (
                phase["paths"] != reference_profile["paths"]
                or phase["factors"] != reference_profile["factors"]
            ):
                raise ValueError("Comparison changed original component coordinates or factors")
    for label, expected in (("Initial g=0.99", 0.9900000691413879), ("Initial g=0.5", 0.5)):
        if not np.all(runs[label]["profiles"]["initial"]["values"] == expected):
            raise ValueError("Initial gate values differ from the paired plan")
    if any(
        not math.isfinite(row["train/loss"]) for item in runs.values() for row in item["updates"]
    ):
        raise ValueError("Nonfinite learning curve")
    plot_curves(runs, args.output)
    plot_gates(runs, args.output)
    result = {
        "status": "complete",
        "matched_config_data_factors_exposure": True,
        "fresh_audit": reference(args.output / "fresh-audit/independent-summary.json"),
        "prior_audit": reference(args.root / "independent-first-pass-report-v1/summary.json"),
        "optimizer_scheduler_audit": optimizer_audit,
        "raw_reports": [reference(old_run / "report.json"), reference(new_run / "report.json")],
        "tracking": {
            "live_online": reference(new_run / "online-tracking.json"),
            "remote_initial_verification": reference(new_run / "online-tracking-verified-v1.json"),
            "offline_backup": new_report["tracking"],
        },
        "states": {},
        "profiles": {},
        "behavior": {},
        "limits": "One paired lineage; unweighted coefficients; no causal/semantic attribution or binarization ablation.",
    }
    for label, item in runs.items():
        initial_values = item["profiles"]["initial"]["values"]
        result["states"][label] = {
            phase: stats(data["values"])
            | {"movement_from_initial": movement(data["values"], initial_values)}
            for phase, data in item["profiles"].items()
        }
        result["profiles"][label] = {
            phase: {
                key: value
                for key, value in data.items()
                if key not in ("values", "factors", "paths")
            }
            for phase, data in item["profiles"].items()
        }
        result["behavior"][label] = item["behavior"]
    matrix_rows = []
    for index, path in enumerate(reference_profile["paths"]):
        matrix_rows.append(
            {
                "module_path": path,
                "runs": {
                    label: {
                        phase: stats(item["profiles"][phase]["values"][index])
                        | {
                            "movement_from_initial": movement(
                                item["profiles"][phase]["values"][index],
                                item["profiles"]["initial"]["values"][index],
                            )
                        }
                        for phase in ("final", "selected")
                    }
                    for label, item in runs.items()
                },
            }
        )
    (args.output / "per-matrix.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in matrix_rows)
    )
    result["per_matrix"] = reference(args.output / "per-matrix.jsonl")
    for label, item in runs.items():
        selected_lm = selected_event(item, "lm")
        original_lm = next(
            r
            for r in item["events"]
            if r["phase"] == "training"
            and r["channel"] == "lm"
            and r["step"] == selected_lm["step"]
        )
        for channel in ("lm", "downstream"):
            reloaded = selected_event(item, channel)
            for identity in ("gate_sha256", "model_state_sha256"):
                if reloaded["gate_identity"][identity] != original_lm["gate_identity"][identity]:
                    raise ValueError("Selected reload changed gate or complete model identity")
        if selected_lm["metrics"] != original_lm["metrics"]:
            raise ValueError("Selected LM reload differs from its original measurement")
        selected = selected_event(item, "downstream")
        trained = (
            next(
                r
                for r in item["events"]
                if r["phase"] == "training"
                and r["channel"] == "downstream"
                and r["step"] == selected["step"]
            )
            if any(
                r["phase"] == "training"
                and r["channel"] == "downstream"
                and r["step"] == selected["step"]
                for r in item["events"]
            )
            else None
        )
        if trained is not None and (
            selected["metrics"] != trained["metrics"] or selected["tasks"] != trained["tasks"]
        ):
            raise ValueError("Selected downstream reload differs from its original event")
    source = args.output / "reporting-source.py"
    shutil.copyfile(__file__, source)
    result["source"] = reference(source)
    result["figures"] = {
        name: reference(args.output / name)
        for name in ("learning.png", "downstream.png", "gates.png")
    }
    result["cuda_initialized"] = torch.cuda.is_initialized()
    write_json(args.output / "summary.json", result)
    (args.output / "trajectory.jsonl").write_text(
        "".join(
            json.dumps({"run": label, **row}) + "\n"
            for label, item in runs.items()
            for row in item["events"]
        )
    )
    write_json(
        args.output / "training-loss.json",
        {
            label: {
                "step": [r["train/step"] for r in item["updates"]],
                "loss": [r["train/loss"] for r in item["updates"]],
                "valid_targets": [r["train/window_valid_targets"] for r in item["updates"]],
            }
            for label, item in runs.items()
        },
    )
    print(json.dumps({"output": str(args.output), "states": result["states"]}, indent=2))


if __name__ == "__main__":
    main()
