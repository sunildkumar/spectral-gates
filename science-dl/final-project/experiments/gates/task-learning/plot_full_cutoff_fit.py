"""Plot full-data cutoff learning against the directly measured loss landscape.

Read fitting evaluations and scalar optimizer logs without running a model.
Show loss versus updates, cutoff movement, the path across the ten-point scan,
gradient/update norms and learned gate profiles. Archive reports/logs and export
PNG/PDF figures. Progress output is explicitly labeled as running; completed
reports retain final validation metrics separately from the fitting stop rule.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-running", action="store_true")
    args = parser.parse_args()
    report = json.loads((args.run_dir / "report.json").read_text())
    if report["status"] == "running" and not args.allow_running:
        raise ValueError("Use --allow-running to label partial progress explicitly")
    if not report["evaluations"]:
        raise ValueError("At least one full-fitting evaluation is required")
    directory = Path(__file__).resolve().parent
    scan = json.loads((directory / "cutoff-landscape-full/report.json").read_text())
    if report["data"] != scan["data"]:
        raise ValueError("Training and scan must use identical fitting data")
    rows = []
    path = args.run_dir / "metrics.jsonl"
    if path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    train = [row for row in rows if "train/step" in row]
    args.output.mkdir(parents=True, exist_ok=False)
    archived = json.loads(json.dumps(report))
    if "final_validation" in archived:
        archived["final_validation"]["metadata"].pop("example_ids", None)
    (args.output / "report.json").write_text(json.dumps(archived, indent=2, allow_nan=False) + "\n")
    if path.exists():
        shutil.copyfile(path, args.output / "metrics.jsonl")
    evaluations = report["evaluations"]
    xs = [point["step"] for point in evaluations]
    losses = [point["fitting_CE"] for point in evaluations]
    cutoffs = [point["cutoff"] for point in evaluations]
    prefix = "model.layers.26.mlp.down_proj/"
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), constrained_layout=True)
    axes[0, 0].plot(xs, losses, "o-", color="#1565c0", label="All 10,518 fitting examples")
    axes[0, 0].axhline(
        report["best_sampled_CE"],
        color="#555555",
        linestyle="--",
        label=f"Best sampled scan CE: {report['best_sampled_CE']:.6f}",
    )
    axes[0, 0].axhline(
        report["target_CE"],
        color="#009e73",
        linestyle=":",
        label="Declared loss neighborhood (+0.001)",
    )
    axes[0, 0].set_title("Full-fitting loss")
    axes[0, 0].set_ylabel("Answer CE (nats/token)")
    if train:
        axes[0, 1].plot(
            [row["train/step"] for row in train],
            [row[prefix + "cutoff"] for row in train],
            color="#1565c0",
            label="Learned cutoff: every update",
        )
    axes[0, 1].scatter(xs, cutoffs, color="#1565c0", label="Full-fitting evaluation")
    axes[0, 1].axhline(
        report["best_sampled_cutoff"],
        color="#555555",
        linestyle="--",
        label="Best sampled cutoff (reference)",
    )
    axes[0, 1].set_title("Single learned parameter")
    axes[0, 1].set_ylabel("Smooth cutoff c")
    axes[1, 0].plot(
        [point["actual_cutoff"] for point in scan["measurements"]],
        [point["answer_cross_entropy"] for point in scan["measurements"]],
        "o--",
        color="#999999",
        label="Prior ten-point scan",
    )
    axes[1, 0].plot(
        cutoffs,
        losses,
        "-",
        color="#1565c0",
        alpha=0.5,
        label="Learning path: full-fitting evaluations",
    )
    scatter = axes[1, 0].scatter(cutoffs, losses, c=xs, cmap="viridis", s=55, zorder=4)
    fig.colorbar(scatter, ax=axes[1, 0], label="Optimizer updates")
    axes[1, 0].set_title("Learned states on the loss landscape")
    axes[1, 0].set_xlabel("Smooth cutoff c")
    axes[1, 0].set_ylabel("Full-fitting answer CE")
    if train:
        steps = [row["train/step"] for row in train]
        axes[1, 1].semilogy(
            steps,
            [row["train/gradient_norm"] for row in train],
            color="#1565c0",
            label="Cutoff-logit gradient norm",
        )
        axes[1, 1].semilogy(
            steps,
            [row[prefix + "update_norm"] for row in train],
            color="#009e73",
            alpha=0.8,
            label="Cutoff-logit update norm",
        )
    axes[1, 1].set_title("Optimization diagnostics")
    axes[1, 1].set_ylabel("Euclidean norm")
    for axis in (axes[0, 0], axes[0, 1], axes[1, 1]):
        axis.set_xlabel("Optimizer updates (effective batch up to 128)")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
    fig.suptitle(
        f"Full-data cutoff learning · {report['status']}\n"
        "Original FP32 factors, temperature 32; validation is not used for stopping"
    )
    export(fig, args.output, "learning")

    if train:
        fig, axis = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
        axis.plot(
            [row["train/step"] for row in train],
            [row["train/loss"] for row in train],
            color="#90caf9",
            linewidth=0.9,
            label="Training window: up to 128 examples",
        )
        axis.plot(xs, losses, "o-", color="#1565c0", label="Full fitting: 10,518 examples")
        axis.axhline(
            report["best_sampled_CE"], color="#555555", linestyle="--", label="Best sampled scan CE"
        )
        axis.set_xlabel("Optimizer updates")
        axis.set_ylabel("Answer CE (nats/token)")
        axis.set_title("Training-window noise versus full-fitting progress")
        axis.grid(alpha=0.2)
        axis.legend()
        export(fig, args.output, "training-window-loss")

    ranks = np.arange(1, 1025)
    initial, final = evaluations[0], evaluations[-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    for axis in axes:
        axis.plot(ranks, initial["gates"], "--", color="#777777", label="Initial c = 922.5")
        axis.plot(
            ranks,
            final["gates"],
            color="#1565c0",
            label=f"Learned c = {final['cutoff']:.2f}, step {final['step']}",
        )
        axis.plot(
            ranks,
            1 / (1 + np.exp((ranks - report["best_sampled_cutoff"]) / 32)),
            ":",
            color="#009e73",
            label="Best sampled c = 512 (reference)",
        )
        axis.set_ylim(-0.03, 1.03)
        axis.set_xlabel("Singular-component rank (largest singular value first)")
        axis.set_ylabel("Effective gate")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    axes[0].set_title("Full rank range")
    axes[1].set_xlim(
        max(1, min(final["cutoff"], 512) - 96), min(1024, max(final["cutoff"], 512) + 96)
    )
    axes[1].set_title("Learned transition and scan reference")
    fig.suptitle("Learned cutoff gates · reference values never enter the training objective")
    export(fig, args.output, "gate-profiles")


if __name__ == "__main__":
    main()
