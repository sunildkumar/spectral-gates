"""Render all three LASER figures directly from collected run-specific results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE.parent / "runs/2026-10-24-qwen3-0.6b-counterfact"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
FIELDS = (
    "candidate_id",
    "layer",
    "projection",
    "fraction",
    "accuracy",
    "answer_cross_entropy_token_mean",
    "examples",
)


def read_results(run):
    """Read the collected run, without a hand-maintained intermediate metric table."""
    manifest = json.loads((run / "run.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    collected = json.loads((run / "results.json").read_text())
    baseline = next(record for record in collected if record["kind"] == "baseline")
    records = [record for record in collected if record["kind"] == "intervention"]
    expected = {
        f"layer{job['layer']:02d}-{job['projection']}-rho{fraction}"
        for job in manifest["jobs"]
        for fraction in job["ranks"]
    }
    assert summary["manifest_id"] == manifest["manifest_id"]
    assert summary["completed_candidates"] == summary["expected_candidates"] == len(expected)
    assert len(records) == len(expected)
    assert {r["candidate_id"] for r in records} == expected
    for record in [baseline, *records]:
        assert record["manifest_id"] == manifest["manifest_id"]
        assert record["metrics"]["examples"] == manifest["calibration_examples"]
    assert all(r["restoration_exact"] for r in records)
    if (run / "archive.json").exists():
        archive = json.loads((run / "archive.json").read_text())
        for name, checksum in archive["sha256"].items():
            assert hashlib.sha256((run / name).read_bytes()).hexdigest() == checksum, name
    rows = [{key: {**record, **record["metrics"]}[key] for key in FIELDS} for record in records]
    metadata = {
        "manifest_id": manifest["manifest_id"],
        "model": manifest["model"],
        "revision": manifest["revision"],
        "data_sha256": manifest["data_sha256"],
        "calibration_examples": manifest["calibration_examples"],
        "completed_candidates": len(records),
        "expected_candidates": sum(len(j["ranks"]) for j in manifest["jobs"]),
        "layers": sorted({j["layer"] for j in manifest["jobs"]}),
        "fractions": sorted({f for j in manifest["jobs"] for f in j["ranks"]}, reverse=True),
        "baseline_metrics": baseline["metrics"],
        "test_evaluated": summary["test_evaluated"],
    }
    return rows, metadata


def scatter(output, rows, metadata, fractions, colors):
    """Compare changes against baseline; positive means improvement on either axis."""
    baseline = metadata["baseline_metrics"]
    points = []
    for row in rows:
        point = dict(row)
        point["loss_improvement"] = baseline["answer_cross_entropy_token_mean"] - float(
            row["answer_cross_entropy_token_mean"]
        )
        point["accuracy_improvement_pp"] = 100 * (float(row["accuracy"]) - baseline["accuracy"])
        loss_gain, accuracy_gain = point["loss_improvement"], point["accuracy_improvement_pp"]
        point["outcome"] = (
            "baseline_boundary"
            if loss_gain == 0 or accuracy_gain == 0
            else "both_improve"
            if loss_gain > 0 and accuracy_gain > 0
            else "accuracy_only"
            if accuracy_gain > 0
            else "loss_only"
            if loss_gain > 0
            else "both_worse"
        )
        points.append(point)
    with (output / "loss-vs-accuracy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    fig, ax = plt.subplots(figsize=(11, 7.7))
    for projection, marker in zip(PROJECTIONS, ("o", "s", "^")):
        for fraction, color in zip(fractions, colors):
            subset = [
                p
                for p in points
                if p["projection"] == projection and float(p["fraction"]) == fraction
            ]
            ax.scatter(
                [p["loss_improvement"] for p in subset],
                [p["accuracy_improvement_pp"] for p in subset],
                color=color,
                marker=marker,
                s=36,
                alpha=0.7,
                edgecolors="white",
                linewidths=0.35,
            )
    ax.set_xscale("asinh", linear_width=0.1)
    ax.set_yscale("asinh", linear_width=0.5)
    for axis, limits, candidates in (
        (ax.xaxis, ax.get_xlim(), [-5, -2, -1, -0.5, -0.2, -0.1, 0, 0.1, 0.2, 0.5]),
        (ax.yaxis, ax.get_ylim(), [-20, -10, -5, -2, -1, 0, 1, 2, 5]),
    ):
        axis.set_ticks([value for value in candidates if limits[0] <= value <= limits[1]])
        axis.set_major_formatter(FormatStrFormatter("%g"))
    ax.axhline(0, color="#374151", linestyle="--", linewidth=1)
    ax.axvline(0, color="#374151", linestyle="--", linewidth=1)
    ax.scatter([0], [0], marker="*", color="#111827", s=170, zorder=5)
    ax.set(
        xlabel="Loss improvement (baseline − intervention; nats) →",
        ylabel="Accuracy improvement (percentage points) →",
    )
    ax.grid(alpha=0.15)
    quadrant_specs = [
        (-1, 1, "Higher accuracy, worse loss", 0.02, 0.98, "left", "top"),
        (1, 1, "BOTH IMPROVE", 0.98, 0.98, "right", "top"),
        (-1, -1, "Both worse", 0.02, 0.02, "left", "bottom"),
        (1, -1, "Lower loss, worse accuracy", 0.98, 0.02, "right", "bottom"),
    ]
    for xsign, ysign, label, x, y, ha, va in quadrant_specs:
        count = sum(
            p["loss_improvement"] * xsign > 0 and p["accuracy_improvement_pp"] * ysign > 0
            for p in points
        )
        ax.text(
            x,
            y,
            f"{label}\n{count} interventions",
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    best_accuracy = max(points, key=lambda p: p["accuracy_improvement_pp"])
    best_loss = max(points, key=lambda p: p["loss_improvement"])
    counts = {
        name: sum(p["outcome"] == name for p in points)
        for name in (
            "both_improve",
            "accuracy_only",
            "loss_only",
            "both_worse",
            "baseline_boundary",
        )
    }
    both_matrices = sorted(
        {(int(p["layer"]), p["projection"]) for p in points if p["outcome"] == "both_improve"}
    )
    analysis = {
        "manifest_id": metadata["manifest_id"],
        "completed_candidates": len(points),
        "test_evaluated": metadata["test_evaluated"],
        "baseline_metrics": baseline,
        "best_accuracy": best_accuracy,
        "best_loss": best_loss,
        "outcome_counts": counts,
        "both_improve_unique_matrices": [
            {"layer": layer, "projection": projection} for layer, projection in both_matrices
        ],
    }
    (output / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    for point, offset in ((best_accuracy, (-130, -35)), (best_loss, (-180, 20))):
        label = (
            f"L{point['layer']} {point['projection']}, "
            f"{100 * (1 - float(point['fraction'])):g}% removed"
        )
        ax.annotate(
            label,
            (point["loss_improvement"], point["accuracy_improvement_pp"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
            arrowprops={"arrowstyle": "->", "color": "#374151"},
            bbox={"facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.9},
        )
    rank_handles = [
        Line2D([], [], color=color, marker="o", linestyle="", label=f"{100 * (1 - fraction):g}%")
        for fraction, color in zip(fractions, colors)
    ]
    projection_handles = [
        Line2D([], [], color="#475569", marker=marker, linestyle="", label=projection)
        for projection, marker in zip(PROJECTIONS, ("o", "s", "^"))
    ]
    fig.legend(
        handles=rank_handles + projection_handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.045),
        title="Color: rank removed · Shape: projection",
    )
    ties = sum(p["loss_improvement"] == 0 or p["accuracy_improvement_pp"] == 0 for p in points)
    fig.suptitle(
        f"Loss versus accuracy · Qwen3-0.6B Base · "
        f"{len(points)}/{metadata['expected_candidates']} interventions",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        f"Calibration only · Star: unchanged baseline · "
        f"{ties} points on baseline boundaries\n"
        "Both axes use nonlinear asinh scaling; all completed points retained",
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"loss-vs-accuracy.{extension}", dpi=180)
    plt.close(fig)


def render(output, run=DEFAULT_RUN):
    rows, metadata = read_results(run)
    assert len(rows) == metadata["completed_candidates"]
    layers = metadata["layers"]
    fractions = metadata["fractions"]
    colors = plt.colormaps["magma_r"](np.linspace(0.12, 0.94, len(fractions)))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    metrics = [
        (
            "answer_cross_entropy_token_mean",
            "Answer cross-entropy (nats; lower is better)",
            "loss",
            1,
        ),
        ("accuracy", "Completion accuracy (%; higher is better)", "accuracy", 100),
    ]
    for metric, ylabel, filename, scale in metrics:
        baseline = metadata["baseline_metrics"][metric] * scale
        # Asinh is approximately linear near baseline and compresses the tails.
        # Preserve original metric units and include every observation in the limits.
        width = 0.1 if filename == "loss" else 0.5

        def forward(values, baseline=baseline, width=width):
            return np.arcsinh((np.asarray(values) - baseline) / width)

        def inverse(values, baseline=baseline, width=width):
            return baseline + width * np.sinh(values)

        observed_values = [float(row[metric]) * scale for row in rows] + [baseline]
        lower, upper = min(observed_values), max(observed_values)
        transformed = forward(np.array([lower, upper]))
        padding = max(float(transformed[1] - transformed[0]) * 0.04, 0.1)
        limits = inverse(transformed + np.array([-padding, padding]))
        step = 0.1 if filename == "loss" else 1
        fine_lower = lower if filename == "loss" else baseline - step
        fine_upper = baseline + step if filename == "loss" else upper
        ticks = list(
            np.arange(
                np.floor(fine_lower / step) * step,
                np.ceil(fine_upper / step) * step + step / 2,
                step,
            )
        )
        for tick in MaxNLocator(nbins=6).tick_values(lower, upper):
            if all(abs(float(forward(tick) - forward(other))) > 0.55 for other in ticks):
                ticks.append(tick)
        ticks = sorted(tick for tick in ticks if limits[0] <= tick <= limits[1])
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7), sharex=True, sharey=True)
        for ax, projection in zip(axes, PROJECTIONS):
            subset = [r for r in rows if r["projection"] == projection]
            for fraction, color in zip(fractions, colors):
                values = {
                    int(r["layer"]): float(r[metric]) * scale
                    for r in subset
                    if float(r["fraction"]) == fraction
                }
                # NaN explicitly breaks lines across unfinished layers.
                ax.plot(
                    layers,
                    [values.get(layer, np.nan) for layer in layers],
                    color=color,
                    marker="o",
                    markersize=4,
                    linewidth=1.3,
                )
            observed = {int(r["layer"]) for r in subset}
            for layer in layers:
                if layer not in observed:
                    ax.axvspan(layer - 0.5, layer + 0.5, color="#f0f1f3", linewidth=0)
            ax.axhline(
                metadata["baseline_metrics"][metric] * scale,
                color="#374151",
                linestyle="--",
                linewidth=1.3,
            )
            ax.set(
                title=projection,
                xlabel="Transformer layer (zero-based)",
                xlim=(layers[0] - 0.5, layers[-1] + 0.5),
                xticks=[0, 5, 10, 15, 20, 25, 27],
            )
            ax.set_yscale("function", functions=(forward, inverse))
            ax.set_ylim(*limits)
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax.grid(axis="y", alpha=0.2)
        axes[0].set_ylabel(ylabel)
        handles = [
            Line2D([], [], color=c, marker="o", label=f"{100 * (1 - f):g}%")
            for f, c in zip(fractions, colors)
        ]
        handles.append(Line2D([], [], color="#374151", linestyle="--", label="Unchanged"))
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=len(handles),
            title="Rank removed from one matrix",
            frameon=False,
            bbox_to_anchor=(0.5, 0.055),
        )
        fig.suptitle(
            f"Qwen3-0.6B Base · CounterFact calibration · "
            f"{len(rows)}/{metadata['expected_candidates']} interventions completed",
            fontsize=14,
            y=0.98,
        )
        fig.text(
            0.5,
            0.012,
            f"{metadata['calibration_examples']:,} calibration prompts · "
            "Gray bands: no completed candidates · Missing rank settings omitted · "
            "Complete calibration search; test untouched\n"
            "Nonlinear asinh y-axis: expanded near baseline; all completed points retained",
            ha="center",
            fontsize=9,
            color="#4b5563",
        )
        fig.tight_layout(rect=(0, 0.20, 1, 0.91))
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{filename}.{extension}", dpi=180)
        plt.close(fig)
    scatter(output, rows, metadata, fractions, colors)
    print(json.dumps({"completed": len(rows), "output": str(output.resolve())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=DEFAULT_RUN,
        help="Collected results directory; defaults to the committed completed run",
    )
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.output, args.run)


if __name__ == "__main__":
    main()
