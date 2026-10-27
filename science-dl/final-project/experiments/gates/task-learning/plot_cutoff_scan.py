"""Plot a ten-point cutoff-loss scan with previously measured training endpoints.

Read scalar scan measurements and saved fitting reports without loading a model
or evaluating more cutoffs. Export the measurements and PNG/PDF loss curves,
including a magnified view of the original high-cutoff region. Dashed segments
connect observed samples as a visual guide; they are not additional evaluations
or a claim to have located every minimum.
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
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if report["status"] != "completed" or len(report["measurements"]) > 10:
        raise ValueError("Expected completed scan of at most ten measurements")
    directory = Path(__file__).resolve().parent
    baseline = json.loads((directory / "fitting/report.json").read_text())
    trials = json.loads((directory / "cutoff-lr/report.json").read_text())
    if report["data"] != baseline["data"] or report["data"] != trials["data"]:
        raise ValueError("Prior fitting endpoints must use identical data")
    verification = json.loads((directory / "gpu-verification.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.report, args.output / "report.json")
    points = sorted(report["measurements"], key=lambda p: p["actual_cutoff"])
    x = [point["actual_cutoff"] for point in points]
    y = [point["answer_cross_entropy"] for point in points]
    cases = [("0.01", baseline["formulations"]["cutoff"], "#777777", "s")]
    for (_, item), color, marker in zip(
        trials["trials"].items(),
        ("#d55e00", "#7b3294", "#009e73"),
        ("^", "v", "D"),
        strict=True,
    ):
        cases.append((f"{item['learning_rate']:g}", item, color, marker))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), constrained_layout=True)
    for axis in axes:
        axis.plot(
            x,
            y,
            "o--",
            color="#1565c0",
            linewidth=1.3,
            markersize=6,
            label=f"New scan: {len(points)} measured cutoffs",
        )
        for label, item, color, marker in cases:
            cutoff = item["gate_trajectory"][-1]["cutoff"]
            loss = item["evaluations"][-1]["metrics"]["token_mean_answer_loss"]
            axis.scatter(
                [cutoff],
                [loss],
                color=color,
                marker=marker,
                s=70,
                zorder=4,
                label=f"Prior LR {label}: c = {cutoff:.1f}",
            )
        initial = baseline["formulations"]["cutoff"]["evaluations"][0]["metrics"][
            "token_mean_answer_loss"
        ]
        axis.scatter(
            [922.5],
            [initial],
            marker="*",
            s=160,
            color="#222222",
            zorder=5,
            label="Original initialization: c = 922.5",
        )
        axis.set_xlabel("Smooth cutoff c (component units; temperature 32)")
        axis.set_ylabel("Training answer CE (nats/token; all 24 examples)")
        axis.grid(alpha=0.2)
    for name, color, style in (("base", "#555555", "--"), ("laser", "#009e73", ":")):
        value = verification["references"]["references"][name]["metrics"]["token_mean_answer_loss"]
        axes[0].axhline(
            value,
            color=color,
            linestyle=style,
            linewidth=1,
            label=f"Fixed {name.upper()} reference",
        )
    axes[0].set_title("Full cutoff range")
    axes[0].set_xlim(0, 1025)
    axes[0].legend(fontsize=7)
    axes[1].set_title("Detail near the original training region")
    axes[1].set_xlim(700, 970)
    local_y = [p["answer_cross_entropy"] for p in points if 700 <= p["actual_cutoff"] <= 970]
    for _, item, _, _ in cases:
        if 700 <= item["gate_trajectory"][-1]["cutoff"] <= 970:
            local_y.append(item["evaluations"][-1]["metrics"]["token_mean_answer_loss"])
    span = max(max(local_y) - min(local_y), 0.002)
    axes[1].set_ylim(min(local_y) - span * 0.2, max(local_y) + span * 0.2)
    axes[1].legend(fontsize=7)
    fig.suptitle(
        "Loss versus cutoff · 10 new measurements, zero optimizer updates\n"
        "Dashed connections are visual guides; prior training points are reused"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(args.output / f"loss-versus-cutoff.{suffix}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
