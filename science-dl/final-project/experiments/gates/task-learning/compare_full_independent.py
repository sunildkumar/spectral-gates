"""Compare completed independent-gate experiments using fitting-selected results.

Combine archived full-fitting trajectories, gate profiles and post-training
validation diagnostics into one figure and scalar table. Choose the best run by
fitting CE only, retain all attempted configurations and compare validation with
the untouched base and learned cutoff on the same ordered example IDs.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    cutoff = json.loads((root / "full-cutoff-fit/report.json").read_text())
    base = json.loads((root / "full-cutoff-fit/base-validation.json").read_text())
    paths = sorted(args.directory.glob("run*/report.json"))
    if not 1 <= len(paths) <= 10:
        raise ValueError("Expected between one and ten completed experiments")
    runs = []
    for path in paths:
        report = json.loads(path.read_text())
        assessment = json.loads(path.with_name("assessment.json").read_text())
        if report["status"] != "completed" or not assessment["verification_passed"]:
            raise ValueError(f"Experiment not verified: {path}")
        if report["data"] != cutoff["data"]:
            raise ValueError("Every experiment must use the same fitting data")
        validation = report["best_validation"]
        for key in (
            "example_ids_sha256",
            "scoring",
            "model",
            "tokenization",
            "numerics",
            "software",
            "batch_size",
        ):
            if validation["metadata"][key] != base["metadata"][key]:
                raise ValueError(f"Validation comparison mismatch: {path}: {key}")
        trajectories = [
            json.loads(line)
            for line in path.with_name("gate-trajectories.jsonl").read_text().splitlines()
        ]
        best = min(trajectories, key=lambda point: point["fitting_CE"])
        runs.append(
            {
                "name": path.parent.name,
                "learning_rate": report["config"]["learning_rate"],
                "scheduler": report["config"]["scheduler"],
                "initialization": report["initialization"],
                "steps": report["steps"],
                "examples_seen": report["examples_seen"],
                "initial_fitting_CE": report["evaluations"][0]["fitting_CE"],
                "best_fitting_CE": best["fitting_CE"],
                "best_step": best["step"],
                "validation_accuracy": validation["metrics"]["accuracy"],
                "validation_correct": validation["correct"],
                "validation_CE": validation["metrics"]["answer_cross_entropy_token_mean"],
                "gate_change_l2": assessment["gate_change_l2"],
                "gates_changed_above_0.01": assessment["gates_changed_above_0.01"],
                "stop_reason": report["stop_reason"],
                "verified": assessment["verification_passed"],
                "evaluations": [
                    {"step": x["step"], "fitting_CE": x["fitting_CE"]} for x in trajectories
                ],
                "best_gates": best["gates"],
            }
        )
    best = min(runs, key=lambda run: run["best_fitting_CE"])
    summary = {
        "completed_runs": len(runs),
        "maximum_authorized_runs": 10,
        "selection_partition": "fitting",
        "best_run": best["name"],
        "best_fitting_CE": best["best_fitting_CE"],
        "test_evaluated": False,
        "fitting_examples": 10518,
        "fitting_facts": 3506,
        "validation_examples": 2631,
        "validation_facts": 877,
        "runs": [{key: value for key, value in run.items() if key != "best_gates"} for run in runs],
    }
    (args.directory / "comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    for index, run in enumerate(runs):
        color = colors(index)
        name = f"Run {index + 1}: LR {run['learning_rate']:g}"
        if run["initialization"]["method"] != "uniform":
            name += " (warm start)"
        points = run["evaluations"]
        axes[0, 0].plot(
            [x["step"] for x in points],
            [x["fitting_CE"] for x in points],
            "o-",
            markersize=3,
            color=color,
            label=name,
        )
        gates = np.array(run["best_gates"]).reshape(32, 32).mean(axis=1)
        axes[0, 1].plot(
            np.arange(32) * 32 + 16.5, gates, "o-", markersize=3, color=color, label=name
        )
    axes[0, 0].axhline(
        cutoff["best_fitting"]["fitting_CE"],
        color="#777777",
        linestyle="--",
        label="Learned cutoff",
    )
    axes[0, 0].set_xlabel("Optimizer updates")
    axes[0, 0].set_ylabel("Full-fitting answer CE (nats/token)")
    axes[0, 0].set_title("All 10,518 fitting examples")
    axes[0, 1].set_xlabel("Singular-component rank")
    axes[0, 1].set_ylabel("Mean gate in each block of 32 components")
    axes[0, 1].set_ylim(-0.03, 1.03)
    axes[0, 1].set_title("Learned gate structure (best fitting checkpoints)")
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].legend(fontsize=7)
    names = ["Base", "Cutoff"] + [f"Run {i + 1}" for i in range(len(runs))]
    ce = [
        base["metrics"]["answer_cross_entropy_token_mean"],
        cutoff["final_validation"]["metrics"]["answer_cross_entropy_token_mean"],
    ]
    accuracy = [base["metrics"]["accuracy"], cutoff["final_validation"]["metrics"]["accuracy"]]
    ce += [run["validation_CE"] for run in runs]
    accuracy += [run["validation_accuracy"] for run in runs]
    palette = ["#999999", "#444444"] + [colors(i) for i in range(len(runs))]
    axes[1, 0].bar(names, ce, color=palette)
    axes[1, 0].set_ylabel("Validation answer CE (nats/token)")
    axes[1, 0].set_title("Validation loss: fitting-selected checkpoints")
    bars = axes[1, 1].bar(names, np.array(accuracy) * 100, color=palette)
    axes[1, 1].bar_label(bars, fmt="%.2f%%", fontsize=8)
    axes[1, 1].set_ylabel("Validation completion accuracy (%)")
    axes[1, 1].set_ylim(0, max(accuracy) * 115)
    axes[1, 1].set_title("2,631 prompts / 877 facts; up to 10 generated tokens")
    for axis in axes.flat:
        axis.grid(alpha=0.2, axis="y")
    fig.suptitle(
        f"Independent gates · {len(runs)} sequential experiments · "
        f"best fitting: {best['name']}\n"
        "Validation never selects configurations; historical matrix-selection access applies"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(args.directory / f"comparison.{suffix}", dpi=170)
    plt.close(fig)
    table = [
        "| Run | LR | Updates | Best fitting CE | Validation CE | Correct / 2,631 | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        table.append(
            f"| {run['name']} | {run['learning_rate']:g} | {run['steps']} | "
            f"{run['best_fitting_CE']:.6f} | {run['validation_CE']:.6f} | "
            f"{run['validation_correct']} | {100 * run['validation_accuracy']:.2f}% |"
        )
    (args.directory / "results-table.md").write_text("\n".join(table) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()
