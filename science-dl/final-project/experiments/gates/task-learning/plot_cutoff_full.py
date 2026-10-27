"""Compare cutoff-loss curves for all fitting data and the tiny diagnostic subset.

Merge two disjoint five-point GPU reports after verifying completion, matching
data/source identities, frozen-state checks and the ten-point limit. Archive
aggregate losses with hashes of local per-example NLL records, then plot the
full 10,518-example curve and within-subset loss changes from cutoff 922.5.
The 24-example curve is reused without further inference. No validation/test
performance, model fitting or unmeasured interpolation minima are claimed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scan_cutoff import CUTOFFS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-0-report", type=Path, required=True)
    parser.add_argument("--gpu-1-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = (args.gpu_0_report, args.gpu_1_report)
    reports = [json.loads(path.read_text()) for path in paths]
    for index, report in enumerate(reports):
        if (
            report["status"] != "completed"
            or not report["frozen_unchanged"]
            or not report["source_frozen_unchanged"]
            or report["physical_gpu"] != str(index)
            or len(report["measurements"]) != 5
        ):
            raise ValueError("Both five-point processes must complete and retain frozen state")
    for key in (
        "model",
        "data",
        "entry_sha256",
        "source_sha256",
        "target_manifest",
        "frozen_sha256_before",
        "answer_tokens_per_measurement",
    ):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f"GPU processes disagree on {key}")
    points = [point for report in reports for point in report["measurements"]]
    if sorted(point["requested_cutoff"] for point in points) != list(CUTOFFS):
        raise ValueError("Expected exactly the ten declared cutoffs, without duplicate scoring")
    data = reports[0]["data"]
    expected_ids = data.pop("example_ids")
    for point in points:
        if (
            point["examples"] != 10518
            or [row["example_id"] for row in point["per_example"]] != expected_ids
        ):
            raise ValueError("Each point must score all fitting examples in manifest order")
        raw = point.pop("per_example")
        encoded = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        point["per_example_nll_sha256"] = hashlib.sha256(encoded).hexdigest()
    points.sort(key=lambda point: point["actual_cutoff"])
    tiny_path = Path(__file__).with_name("cutoff-landscape-ten") / "report.json"
    tiny = json.loads(tiny_path.read_text())
    if tiny["data"]["manifest_sha256"] != data["manifest_sha256"]:
        raise ValueError("Tiny/full curves must share the saved split")
    archive = {
        "status": "completed",
        "data": data,
        "model": reports[0]["model"],
        "temperature": 32,
        "global_measurements": len(points),
        "optimization_steps": 0,
        "test_evaluated": False,
        "generation_scored": False,
        "measurements": points,
        "entry_sha256": reports[0]["entry_sha256"],
        "source_sha256": reports[0]["source_sha256"],
        "target_manifest": reports[0]["target_manifest"],
        "frozen_state_verified": True,
        "processes": [
            {
                key: report[key]
                for key in (
                    "physical_gpu",
                    "elapsed_seconds",
                    "peak_allocated_bytes",
                    "frozen_sha256_before",
                    "frozen_sha256_after",
                    "source_frozen_unchanged",
                    "batch_limit",
                    "padded_token_limit",
                    "batches_per_measurement",
                    "answer_tokens_per_measurement",
                    "subset_loss_parity_atol",
                )
            }
            | {"raw_report_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for report, path in zip(reports, paths, strict=True)
        ],
        "tiny_scan_report_sha256": hashlib.sha256(tiny_path.read_bytes()).hexdigest(),
        "plot_entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(json.dumps(archive, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), constrained_layout=True)
    x = [point["actual_cutoff"] for point in points]
    y = [point["answer_cross_entropy"] for point in points]
    axes[0].plot(x, y, "o--", color="#1565c0", label="All fitting: 10,518 examples")
    best = min(points, key=lambda point: point["answer_cross_entropy"])
    axes[0].scatter(
        [best["actual_cutoff"]],
        [best["answer_cross_entropy"]],
        marker="*",
        s=170,
        color="#d55e00",
        zorder=5,
        label=f"Best sampled cutoff: {best['actual_cutoff']:.1f}",
    )
    axes[0].set_title("Full training split · absolute loss")
    axes[0].set_ylabel("Answer CE (nats/token)")
    for measurements, label, color in (
        (points, "All fitting: 10,518 examples", "#1565c0"),
        (tiny["measurements"], "Tiny fitting subset: 24 examples", "#d55e00"),
    ):
        reference = next(
            point["answer_cross_entropy"]
            for point in measurements
            if point["requested_cutoff"] == 922.5
        )
        axes[1].plot(
            [point["actual_cutoff"] for point in measurements],
            [point["answer_cross_entropy"] - reference for point in measurements],
            "o--",
            color=color,
            label=label,
        )
    axes[1].axhline(0, color="#777777", linewidth=1)
    axes[1].set_title("Loss change from the same starting cutoff")
    axes[1].set_ylabel("CE(c) − CE(c = 922.5), nats/token")
    for axis in axes:
        axis.set_xlabel("Smooth cutoff c (component units; temperature 32)")
        axis.set_xlim(0, 1025)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle(
        "Loss versus cutoff · all 3,506 fitting facts, three prompt variants each\n"
        "10 measured cutoffs; dashed connections are visual guides"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(args.output / f"loss-versus-cutoff.{suffix}", dpi=170)
    plt.close(fig)
    print(
        json.dumps(
            {
                "examples": data["examples"],
                "measurements": len(points),
                "best_sampled_cutoff": best["actual_cutoff"],
                "best_sampled_CE": best["answer_cross_entropy"],
                "max_tiny_subset_parity_error": max(
                    p["diagnostic_subset_parity_error"] for p in points
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
