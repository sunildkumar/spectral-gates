"""Snapshot completed calibration metrics and render partial Figure-2-style plots."""

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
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


def snapshot(run, output):
    manifest = json.loads((run / "run.json").read_text())
    baseline = json.loads((run / "baseline.json").read_text())
    # Candidate JSONs are atomic completion markers; partial JSONL files are excluded.
    records = [json.loads(p.read_text()) for p in sorted((run / "candidates").glob("*.json"))]
    assert records, "No completed candidates"
    for record in [baseline, *records]:
        assert record["manifest_id"] == manifest["manifest_id"]
        assert record["metrics"]["examples"] == manifest["calibration_examples"]
    assert all(r["restoration_exact"] for r in records)
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for record in records:
            row = {**record, **record["metrics"]}
            writer.writerow({key: row[key] for key in FIELDS})
    metadata = {
        "snapshot_utc": datetime.now(UTC).isoformat(),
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
        "test_evaluated": False,
    }
    (output / "snapshot.json").write_text(json.dumps(metadata, indent=2) + "\n")


def render(output):
    metadata = json.loads((output / "snapshot.json").read_text())
    with (output / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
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
            "Partial snapshot; test untouched",
            ha="center",
            fontsize=9,
            color="#4b5563",
        )
        fig.tight_layout(rect=(0, 0.20, 1, 0.91))
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{filename}.{extension}", dpi=180)
        plt.close(fig)
    print(json.dumps({"completed": len(rows), "output": str(output.resolve())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Read-only snapshot of a live search directory")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.run:
        snapshot(args.run, args.output)
    render(args.output)


if __name__ == "__main__":
    main()
