"""Archive and plot a full-data independent-gate optimization experiment.

Read the training report and scalar log without loading a model. Export fitting
loss, gate profiles, gate changes and optimization diagnostics alongside compact
provenance and complete gate trajectories. Compare with the learned cutoff as
a reference, while keeping fitting-selected validation scores separate from
training loss. Partial runs require explicit labeling.
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def export(fig, output, name):
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{name}.{suffix}", dpi=170)
    plt.close(fig)


def gate_summary(state):
    gates = np.array(state["gates"])
    return {
        "minimum": float(gates.min()),
        "maximum": float(gates.max()),
        "mean": float(gates.mean()),
        "mass": float(gates.sum()),
        "below_0.1": int((gates < 0.1).sum()),
        "above_0.9": int((gates > 0.9).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-running", action="store_true")
    args = parser.parse_args()
    report = json.loads((args.run_dir / "report.json").read_text())
    if report["status"] == "running" and not args.allow_running:
        raise ValueError("Use --allow-running to label partial progress explicitly")
    evaluations = report["evaluations"]
    if not evaluations:
        raise ValueError("At least one full-fitting evaluation is required")
    directory = Path(__file__).resolve().parent
    reference = json.loads((directory / "full-cutoff-fit/report.json").read_text())
    if report["data"] != reference["data"]:
        raise ValueError("Training and cutoff reference must use identical fitting data")
    path = args.run_dir / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    train = [row for row in rows if "train/step" in row]
    args.output.mkdir(parents=True, exist_ok=False)
    archived = json.loads(json.dumps(report))
    if "best_validation" in archived:
        archived["best_validation"]["metadata"].pop("example_ids", None)
    for state in archived["evaluations"]:
        state["gate_summary"] = gate_summary(state)
        state.pop("gates")
        state.pop("gate_logits")
    for name in ("final_gate_state", "evaluated_gate_state"):
        if name in archived:
            archived[name] = gate_summary(archived[name])
    archived["gate_trajectories_file"] = "gate-trajectories.jsonl"
    (args.output / "report.json").write_text(json.dumps(archived, indent=2, allow_nan=False) + "\n")
    (args.output / "gate-trajectories.jsonl").write_text(
        "".join(json.dumps(point, allow_nan=False) + "\n" for point in evaluations)
    )
    if path.exists():
        shutil.copyfile(path, args.output / "metrics.jsonl")
    xs = [point["step"] for point in evaluations]
    losses = [point["fitting_CE"] for point in evaluations]
    prefix = "model.layers.26.mlp.down_proj/"
    initial = evaluations[0]
    best = min(evaluations, key=lambda point: point["fitting_CE"])
    final = evaluations[-1]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes[0, 0].plot(xs, losses, "o-", color="#1565c0", label="All 10,518 fitting examples")
    axes[0, 0].axhline(
        report["reference_cutoff_CE"],
        color="#777777",
        linestyle="--",
        label="Previously learned cutoff",
    )
    axes[0, 0].set_title("Full-fitting loss")
    axes[0, 0].set_ylabel("Answer CE (nats/token)")
    if train:
        steps = [row["train/step"] for row in train]
        axes[0, 1].plot(
            steps,
            [row["train/loss"] for row in train],
            color="#90caf9",
            linewidth=0.8,
            label="Training window: up to 128 examples",
        )
        axes[0, 1].plot(xs, losses, "o-", color="#1565c0", label="All 10,518 fitting examples")
        for key, label, color in (
            ("gate_mean", "Mean", "#1565c0"),
            ("gate_min", "Minimum", "#d55e00"),
            ("gate_max", "Maximum", "#009e73"),
        ):
            axes[1, 0].plot(steps, [row[prefix + key] for row in train], color=color, label=label)
        axes[1, 1].semilogy(
            steps,
            [row["train/gradient_norm"] for row in train],
            color="#1565c0",
            label="Gate-logit gradient norm",
        )
        axes[1, 1].semilogy(
            steps,
            [row[prefix + "update_norm"] for row in train],
            color="#009e73",
            alpha=0.7,
            label="Gate-logit update norm",
        )
    axes[0, 1].set_title("Training-window noise and full-fitting measurements")
    axes[0, 1].set_ylabel("Answer CE (nats/token)")
    axes[1, 0].set_title("Independent gate range")
    axes[1, 0].set_ylim(-0.03, 1.03)
    axes[1, 0].set_ylabel("Effective gate")
    axes[1, 1].set_title("Optimization diagnostics")
    axes[1, 1].set_ylabel("Euclidean norm")
    for axis in axes.flat:
        axis.set_xlabel("Optimizer updates")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
    title = (
        f"Independent gates · LR {report['config']['learning_rate']:g} · {report['status']}\n"
        "All fitting data; backbone and original FP32 factors frozen"
    )
    fig.suptitle(title)
    export(fig, args.output, "learning")

    ranks = np.arange(1, 1025)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), constrained_layout=True)
    axes[0].plot(ranks, initial["gates"], "--", color="#777777", label="Initial gates")
    axes[0].plot(
        ranks,
        reference["final_gate_state"]["gates"],
        ":",
        color="#009e73",
        label="Previously learned cutoff (reference)",
    )
    axes[0].plot(
        ranks,
        best["gates"],
        color="#1565c0",
        linewidth=0.9,
        label=f"Best fitting: step {best['step']}",
    )
    if best["step"] != final["step"]:
        axes[0].plot(
            ranks,
            final["gates"],
            color="#d55e00",
            alpha=0.55,
            linewidth=0.7,
            label=f"Final: step {final['step']}",
        )
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Effective gate")
    axes[0].set_title("Learned independent gates in singular-value order")
    delta = np.array(best["gates"]) - np.array(initial["gates"])
    axes[1].plot(ranks, delta, color="#1565c0", linewidth=0.8)
    axes[1].axhline(0, color="#777777", linestyle="--")
    axes[1].set_ylabel("Best fitting gate − initial gate")
    axes[1].set_title("Which components changed?")
    for axis in axes:
        axis.set_xlabel("Singular-component rank (largest singular value first)")
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    export(fig, args.output, "gate-profiles")

    summary = {
        "status": report["status"],
        "config": report["config"],
        "initial_fitting_CE": initial["fitting_CE"],
        "best_fitting_CE": best["fitting_CE"],
        "best_step": best["step"],
        "final_fitting_CE": final["fitting_CE"],
        "loss_reduction": initial["fitting_CE"] - best["fitting_CE"],
        "improvement_over_learned_cutoff": report["reference_cutoff_CE"] - best["fitting_CE"],
        "gate_change_l2": float(np.linalg.norm(delta)),
        "gate_change_max_absolute": float(np.abs(delta).max()),
        "gates_changed_above_0.01": int((np.abs(delta) > 0.01).sum()),
        "initial_gates": gate_summary(initial),
        "best_gates": gate_summary(best),
    }
    if "best_validation" in report:
        summary["best_validation"] = {
            "correct": report["best_validation"]["correct"],
            "examples": report["best_validation"]["metrics"]["examples"],
            "accuracy": report["best_validation"]["metrics"]["accuracy"],
            "answer_CE": report["best_validation"]["metrics"]["answer_cross_entropy_token_mean"],
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
