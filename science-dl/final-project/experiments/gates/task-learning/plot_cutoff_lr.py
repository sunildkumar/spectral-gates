"""Archive and plot cutoff learning-rate trials against the original 0.01 run.

Use completed fitting reports and scalar logs to compare loss, accuracy, cutoff
movement and gradient norms at matched update counts. Plot final effective gates
by singular-component rank against their common initialization and fixed LASER
reference. Preserve trial measurements and logs alongside PNG/PDF figures without
copying raw examples, model weights or large SVD checkpoints.
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    report = json.loads((args.run_dir / "report.json").read_text())
    if report["status"] != "completed":
        raise ValueError("Expected completed learning-rate diagnostic")
    baseline = json.loads((directory / "fitting/report.json").read_text())
    references = json.loads((directory / "gpu-verification.json").read_text())["references"][
        "references"
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.run_dir / "report.json", args.output / "report.json")
    cases = [
        (
            "0.01 (original)",
            baseline["formulations"]["cutoff"],
            directory / "fitting/cutoff/metrics.jsonl",
            "#777777",
            "--",
        )
    ]
    for (key, item), color in zip(
        report["trials"].items(), ("#1565c0", "#d55e00", "#009e73"), strict=False
    ):
        destination = args.output / key
        destination.mkdir()
        path = args.run_dir / key / "metrics.jsonl"
        shutil.copyfile(path, destination / "metrics.jsonl")
        cases.append((f"{item['learning_rate']:g}", item, path, color, "-"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), constrained_layout=True)
    for label, item, path, color, style in cases:
        evaluations = item["evaluations"]
        steps = [entry["step"] for entry in evaluations]
        axes[0, 0].plot(
            steps,
            [entry["metrics"]["token_mean_answer_loss"] for entry in evaluations],
            marker="o",
            linestyle=style,
            color=color,
            label=f"LR {label}",
        )
        axes[0, 1].plot(
            steps,
            [100 * entry["metrics"]["primary_accuracy"] for entry in evaluations],
            marker="o",
            linestyle=style,
            color=color,
            label=f"LR {label}",
        )
        axes[1, 0].plot(
            [entry["step"] for entry in item["gate_trajectory"]],
            [entry["cutoff"] for entry in item["gate_trajectory"]],
            marker="o",
            linestyle=style,
            color=color,
            label=f"LR {label}",
        )
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records = [entry for entry in records if "train/gradient_norm" in entry]
        axes[1, 1].semilogy(
            [entry["train/step"] for entry in records],
            [entry["train/gradient_norm"] for entry in records],
            linestyle=style,
            color=color,
            alpha=0.8,
            label=f"LR {label}",
        )
    for name, color, style in (("base", "#555555", "--"), ("laser", "#009e73", ":")):
        metric = references[name]["metrics"]
        axes[0, 0].axhline(
            metric["token_mean_answer_loss"],
            color=color,
            linestyle=style,
            label=f"Fixed {name.upper()} reference",
        )
        axes[0, 1].axhline(
            100 * metric["primary_accuracy"],
            color=color,
            linestyle=style,
            label=f"Fixed {name.upper()} reference",
        )
    axes[1, 0].axhline(614, color="#009e73", linestyle=":", label="Fixed LASER rank 614")
    for axis, title, ylabel in zip(
        axes.flat,
        (
            "Full-training-set loss",
            "Greedy generation accuracy",
            "Learned cutoff",
            "Gradient norm before update",
        ),
        (
            "Answer CE (nats/token)",
            "Completion accuracy (%)",
            "Cutoff (component units)",
            "Absolute gradient of cutoff logit",
        ),
        strict=True,
    ):
        axis.set_title(title)
        axis.set_xlabel("Optimizer updates")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    axes[0, 1].set_ylim(0, 100)
    fig.suptitle(
        "Cutoff learning-rate comparison · same 24 fitting examples\n"
        "Common initialization c = 922.5; temperature 32; original FP32 factors"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(args.output / f"learning-rates.{suffix}", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    initial = cases[0][1]["gate_trajectory"][0]
    ranks = list(range(1, len(initial["gates"]) + 1))
    for axis in axes:
        axis.plot(
            ranks, initial["gates"], color="#333333", linestyle=":", label="Common initial gates"
        )
        axis.step(
            ranks,
            [float(rank <= 614) for rank in ranks],
            where="mid",
            color="#009e73",
            linestyle=":",
            label="Fixed LASER (reference)",
        )
        for label, item, _, color, style in cases:
            final = item["gate_trajectory"][-1]
            axis.plot(
                ranks,
                final["gates"],
                linestyle=style,
                color=color,
                label=f"LR {label}: c = {final['cutoff']:.2f}",
            )
        axis.set_xlabel("Singular-component rank (largest singular value first)")
        axis.set_ylabel("Effective gate")
        axis.set_ylim(-0.03, 1.03)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    axes[0].set_title("Learned gates over the full rank range")
    cutoffs = [item["gate_trajectory"][-1]["cutoff"] for _, item, _, _, _ in cases]
    axes[1].set_xlim(max(1, min(cutoffs) - 96), min(1024, max(cutoffs) + 96))
    axes[1].set_title("Learned transition detail")
    fig.suptitle("Cutoff gate learning · learning rate changes only")
    for suffix in ("png", "pdf"):
        fig.savefig(args.output / f"gate-profiles.{suffix}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
