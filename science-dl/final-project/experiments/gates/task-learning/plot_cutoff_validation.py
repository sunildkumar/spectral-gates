"""Archive held-out validation accuracy and plot it against cutoff and training CE.

Merge the two disjoint validation jobs only after all ten cutoffs finish with
unchanged frozen state. Retain aggregate counts, scorer provenance and hashes
of local raw prediction rows; do not export prompts or completions. Plot full
fitting/validation answer loss and validation completion accuracy. Validation
is held out from gate fitting but belongs to the historical LASER calibration
pool used to select the matrix; these results are not final-test estimates.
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
            or report["test_evaluated"]
            or len(report["measurements"]) != 5
        ):
            raise ValueError("Both five-point validation jobs must complete with frozen state")
    for key in (
        "model",
        "data",
        "entry_sha256",
        "source_sha256",
        "target_manifest",
        "frozen_sha256_before",
        "batch_size",
    ):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f"Validation jobs disagree on {key}")
    points = [point for report in reports for point in report["measurements"]]
    if sorted(point["requested_cutoff"] for point in points) != list(CUTOFFS):
        raise ValueError("Exactly the ten fixed cutoff measurements required")
    ids = reports[0]["data"]["example_ids"]
    for point in points:
        if (
            point["examples"] != 2631
            or point["metadata"]["example_ids"] != ids
            or point["metadata"]["test_evaluated"]
            or abs(point["metrics"]["primary_accuracy"] - point["correct"] / 2631) > 1e-12
        ):
            raise ValueError("Validation IDs/counts or accuracy do not match")
        point["metadata"].pop("example_ids")
    points.sort(key=lambda point: point["actual_cutoff"])
    data = {key: value for key, value in reports[0]["data"].items() if key != "example_ids"}
    archive = {
        "status": "completed",
        "model": reports[0]["model"],
        "data": data,
        "measurements": points,
        "global_measurements": 10,
        "optimization_steps": 0,
        "held_out_from_gate_fitting": True,
        "held_out_from_historical_matrix_selection": False,
        "selection_caveat": reports[0]["selection_caveat"],
        "temperature": 32,
        "test_evaluated": False,
        "frozen_state_verified": True,
        "entry_sha256": reports[0]["entry_sha256"],
        "source_sha256": reports[0]["source_sha256"],
        "target_manifest": reports[0]["target_manifest"],
        "processes": [
            {
                key: report[key]
                for key in (
                    "physical_gpu",
                    "elapsed_seconds",
                    "peak_allocated_bytes",
                    "batch_size",
                    "frozen_sha256_before",
                    "frozen_sha256_after",
                    "source_frozen_unchanged",
                )
            }
            | {"raw_report_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for report, path in zip(reports, paths, strict=True)
        ],
        "plot_entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    directory = Path(__file__).resolve().parent
    fitting = json.loads((directory / "cutoff-landscape-full/report.json").read_text())
    if data["manifest_sha256"] != fitting["data"]["manifest_sha256"]:
        raise ValueError("Fitting/validation splits must come from the same manifest")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(json.dumps(archive, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), constrained_layout=True)
    axes[0].plot(
        [p["actual_cutoff"] for p in fitting["measurements"]],
        [p["answer_cross_entropy"] for p in fitting["measurements"]],
        "o--",
        color="#1565c0",
        label="Fitting: 10,518 examples",
    )
    axes[0].plot(
        [p["actual_cutoff"] for p in points],
        [p["metrics"]["token_mean_answer_loss"] for p in points],
        "o--",
        color="#d55e00",
        label="Validation: 2,631 examples",
    )
    axes[0].set_title("Answer loss")
    axes[0].set_ylabel("Answer CE (nats/token)")
    axes[1].plot(
        [p["actual_cutoff"] for p in points],
        [100 * p["metrics"]["primary_accuracy"] for p in points],
        "o--",
        color="#d55e00",
        label="Validation completion accuracy",
    )
    axes[1].set_title("Validation generation accuracy")
    axes[1].set_ylabel("Correct completions (%)")
    for axis in axes:
        axis.set_xlabel("Smooth cutoff c (component units; temperature 32)")
        axis.set_xlim(0, 1025)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle(
        "Ten fixed cutoffs · validation is held out from gate fitting\n"
        "Historical matrix selection used the broader calibration pool; no final-test scoring"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(args.output / f"validation-versus-cutoff.{suffix}", dpi=170)
    plt.close(fig)
    for point in points:
        print(
            f"{point['requested_cutoff']:g}: {point['correct']}/2631 "
            f"({100 * point['metrics']['primary_accuracy']:.2f}%), "
            f"CE {point['metrics']['token_mean_answer_loss']:.6f}"
        )


if __name__ == "__main__":
    main()
