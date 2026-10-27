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
                "initial_gate_value": report["initial_gates"],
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
    best_gates = np.array(best["best_gates"])
    gate_comparisons = {}
    for run in runs:
        gates = np.array(run["best_gates"])
        correlation = (
            float(np.corrcoef(gates, best_gates)[0, 1])
            if gates.std() > 0 and best_gates.std() > 0
            else None
        )
        gate_comparisons[run["name"]] = {
            "pearson_correlation_with_best_run": correlation,
            "mean_absolute_difference_from_best_run": float(np.abs(gates - best_gates).mean()),
            "agreement_above_0.5_with_best_run": float(
                ((gates > 0.5) == (best_gates > 0.5)).mean()
            ),
        }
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
        "gate_comparisons_to_best_fitting_run": gate_comparisons,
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
        else:
            name += f", init {run['initial_gate_value']:g}"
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
    first_trajectory = json.loads(
        paths[0].with_name("gate-trajectories.jsonl").read_text().splitlines()[0]
    )
    maps = [
        ("Run 1 initialization", first_trajectory["gates"]),
        ("Learned cutoff reference", cutoff["final_gate_state"]["gates"]),
    ] + [
        (
            f"Run {index + 1}: LR {run['learning_rate']:g}, "
            + (
                f"init {run['initial_gate_value']:g}"
                if run["initial_gate_value"] is not None
                else "warm start"
            ),
            run["best_gates"],
        )
        for index, run in enumerate(runs)
    ]
    columns = min(3, len(maps))
    height = (len(maps) + columns - 1) // columns
    fig, axes = plt.subplots(
        height,
        columns,
        figsize=(4.2 * columns, 3.8 * height),
        squeeze=False,
        constrained_layout=True,
    )
    active_axes = []
    for axis, (name, gates) in zip(axes.flat, maps, strict=False):
        image = axis.imshow(
            np.array(gates).reshape(32, 32),
            vmin=0,
            vmax=1,
            cmap="viridis",
            interpolation="nearest",
            aspect="equal",
        )
        axis.set_title(name)
        axis.set_xticks([0, 15, 31], ["1", "16", "32"])
        axis.set_yticks([0, 8, 16, 24, 31], ["1", "257", "513", "769", "993"])
        axis.set_xlabel("Component offset within row")
        axis.set_ylabel("First component rank in row")
        active_axes.append(axis)
    for axis in list(axes.flat)[len(maps) :]:
        axis.set_visible(False)
    fig.colorbar(
        image, ax=active_axes, label="Effective gate (0 = suppressed, 1 = retained)", shrink=0.85
    )
    fig.suptitle(
        "Learned gate assignments across all 1,024 singular components\n"
        "Each row holds 32 consecutive ranks, ordered by descending singular value"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(args.directory / f"gate-maps.{suffix}", dpi=170)
    plt.close(fig)
    table = [
        "| Run | LR | Initial gates | Updates | Best fitting CE | Validation CE | Correct / 2,631 | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        table.append(
            f"| {run['name']} | {run['learning_rate']:g} | {run['initial_gate_value']} | "
            f"{run['steps']} | "
            f"{run['best_fitting_CE']:.6f} | {run['validation_CE']:.6f} | "
            f"{run['validation_correct']} | {100 * run['validation_accuracy']:.2f}% |"
        )
    (args.directory / "results-table.md").write_text("\n".join(table) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()
