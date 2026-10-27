"""Plot CounterFact fitting losses, learned gate profiles and update diagnostics.

Read a completed fit.py report and its per-update metrics without loading model
weights, data or checkpoints. Distinguish noisy four-example training windows
from evaluations on all 24 fitting examples, and show untouched-base/fixed-LASER
references. Plot initial/final gates in descending singular-value order, with
detail views for independent-gate changes and the smooth cutoff transition.
Export each figure as PNG and PDF; these fitting-only plots imply no held-out
performance or known target gate vector.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"independent": "#1565c0", "cutoff": "#d55e00"}


def finish(fig, output, name):
    for axis in fig.axes:
        axis.grid(True, alpha=0.2)
        axis.legend(fontsize=8)
    fig.savefig(output / f"{name}.png", dpi=170)
    fig.savefig(output / f"{name}.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run_dir / "report.json").read_text())
    if report["status"] != "completed":
        raise ValueError("Plot completed runs only; preserve failed/partial evidence separately")
    archive = json.loads(Path(__file__).with_name("gpu-verification.json").read_text())
    if report["data"] != archive["fidelity"]["data"]:
        raise ValueError("Reference and fitting examples must match")
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = {
        name: [
            row
            for line in (args.run_dir / name / "metrics.jsonl").read_text().splitlines()
            if "train/step" in (row := json.loads(line))
        ]
        for name in COLORS
    }
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.8), constrained_layout=True)
    for row, (name, color) in zip(axes, COLORS.items(), strict=True):
        item = report["formulations"][name]
        evaluations = item["evaluations"]
        steps = [point["step"] for point in evaluations]
        train = metrics[name]
        row[0].plot(
            [point["train/step"] for point in train],
            [point["train/loss"] for point in train],
            color=color,
            alpha=0.25,
            linewidth=1,
            label="Training window: 4 examples",
        )
        row[0].plot(
            steps,
            [point["metrics"]["token_mean_answer_loss"] for point in evaluations],
            "o-",
            color=color,
            label="Full fitting set: 24 examples",
        )
        row[1].plot(
            steps,
            [point["metrics"]["token_mean_answer_loss"] for point in evaluations],
            "o-",
            color=color,
            label="Full fitting set: 24 examples",
        )
        row[2].plot(
            steps,
            [100 * point["metrics"]["primary_accuracy"] for point in evaluations],
            "o-",
            color=color,
            label="Full fitting set: 24 examples",
        )
        for method, style, reference_color in (
            ("base", "--", "#555555"),
            ("laser", ":", "#009e73"),
        ):
            reference = archive["references"]["references"][method]["metrics"]
            row[1].axhline(
                reference["token_mean_answer_loss"],
                color=reference_color,
                linestyle=style,
                label=f"Fixed {method.upper()} reference",
            )
            row[2].axhline(
                100 * reference["primary_accuracy"],
                color=reference_color,
                linestyle=style,
                label=f"Fixed {method.upper()} reference",
            )
        for axis, title in zip(
            row,
            ("Training-window loss", "Full-fitting loss", "Generation accuracy"),
            strict=True,
        ):
            axis.set_title(f"{name.capitalize()} · {title}")
            axis.set_xlabel("Optimizer updates")
        row[0].set_ylabel("Answer cross-entropy (nats/token)")
        row[1].set_ylabel("Answer cross-entropy (nats/token)")
        row[2].set_ylabel("Completion accuracy (%)")
        row[2].set_ylim(0, 100)
    fig.suptitle(
        "CounterFact one-batch fitting · same 24 examples throughout\n"
        "Full-fitting loss and accuracy; no held-out evaluation"
    )
    finish(fig, args.output, "fitting-loss-and-accuracy")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), constrained_layout=True)
    for row, (name, color) in zip(axes, COLORS.items(), strict=True):
        states = report["formulations"][name]["gate_trajectory"]
        initial, final = states[0], states[-1]
        ranks = list(range(1, len(final["gates"]) + 1))
        for axis in row:
            axis.set_xlabel("Singular-component rank (largest singular value first)")
            axis.set_ylabel("Effective gate")
        row[0].plot(ranks, initial["gates"], "--", color="#777777", label="Initial")
        row[0].plot(ranks, final["gates"], color=color, linewidth=1, label="Learned: step 200")
        row[0].step(
            ranks,
            [float(rank <= 614) for rank in ranks],
            where="mid",
            color="#009e73",
            linestyle=":",
            label="Fixed LASER rank 614 (reference)",
        )
        row[0].set_ylim(-0.03, 1.03)
        row[0].set_title(f"{name.capitalize()} · full rank range")
        if name == "independent":
            differences = [
                last - first for first, last in zip(initial["gates"], final["gates"], strict=True)
            ]
            row[1].plot(ranks, differences, color=color, linewidth=1, label="Learned − initial")
            row[1].axhline(0, color="#777777", linestyle="--", label="No change")
            row[1].set_ylabel("Change in effective gate")
            row[1].set_title("Independent gates · componentwise change")
        else:
            for state, style, state_color, label in (
                (initial, "--", "#777777", "Initial"),
                (final, "-", color, "Learned"),
            ):
                row[1].plot(
                    ranks,
                    state["gates"],
                    linestyle=style,
                    color=state_color,
                    label=f"{label} c = {state['cutoff']:.2f}",
                )
            row[1].set_xlim(
                max(1, min(initial["cutoff"], final["cutoff"]) - 96),
                min(len(ranks), max(initial["cutoff"], final["cutoff"]) + 96),
            )
            row[1].set_ylim(-0.03, 1.03)
            row[1].set_title("Smooth cutoff · transition detail (temperature 32)")
    fig.suptitle(
        "Learned spectral attenuation · original FP32 SVD factors\n"
        "LASER is a behavioral reference, not a known target gate"
    )
    finish(fig, args.output, "gate-profiles")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), constrained_layout=True)
    prefix = "model.layers.26.mlp.down_proj/"
    for column, (name, color) in enumerate(COLORS.items()):
        train = metrics[name]
        steps = [row["train/step"] for row in train]
        axes[0, column].semilogy(
            steps,
            [row["train/gradient_norm"] for row in train],
            color=color,
            label="Gradient norm before update",
        )
        axes[0, column].semilogy(
            steps,
            [row[prefix + "update_norm"] for row in train],
            color="#009e73",
            alpha=0.8,
            label="Gate-logit update norm",
        )
        states = report["formulations"][name]["gate_trajectory"]
        xs = [state["step"] for state in states]
        if name == "cutoff":
            axes[1, column].plot(
                xs,
                [state["cutoff"] for state in states],
                "o-",
                color=color,
                label="Smooth cutoff c",
            )
            axes[1, column].axhline(
                614, color="#009e73", linestyle=":", label="Fixed LASER rank 614 (reference)"
            )
            axes[1, column].set_ylabel("Cutoff in component units")
        else:
            axes[1, column].plot(
                xs,
                [sum(state["gates"]) / len(state["gates"]) for state in states],
                "o-",
                color=color,
                label="Gate mean",
            )
            axes[1, column].fill_between(
                xs,
                [min(state["gates"]) for state in states],
                [max(state["gates"]) for state in states],
                color=color,
                alpha=0.15,
                label="Gate min–max",
            )
            axes[1, column].set_ylabel("Effective gate value")
        axes[0, column].set_title(f"{name.capitalize()} · gradients and updates")
        axes[0, column].set_ylabel("Euclidean norm")
        axes[1, column].set_title(f"{name.capitalize()} · gate trajectory")
        for axis in axes[:, column]:
            axis.set_xlabel("Optimizer updates")
    fig.suptitle("Gate optimization diagnostics · fixed backbone and singular factors")
    finish(fig, args.output, "optimization-diagnostics")


if __name__ == "__main__":
    main()
