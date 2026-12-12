"""Plot the original ticket-005 MNIST gate-recovery losses from W&B.

The four logged reconstruction runs compare an independently gated matrix
against the frozen original and a learned smooth cutoff against a known
cutoff-modified target. The resulting JPEG uses only logged optimizer steps;
the companion JSON preserves those sampled values and their run provenance.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wandb


RUN_PATH = "sunildkumar-nyu/mnist-gate-recovery/tfgivivg"
EXPECTED_BASE_URL = "https://api.forge.coreweave.com"
SERIES = (
    ("Independent gates", "0.2", "independent-mnist-seed0-init0.2"),
    ("Independent gates", "0.8", "independent-mnist-seed0-init0.8"),
    ("Smooth cutoff", "0.15", "cutoff-mnist-seed0-init0.15"),
    ("Smooth cutoff", "0.90", "cutoff-mnist-seed0-init0.9"),
)
OUT_DIR = Path(__file__).with_name("figures")


def main() -> None:
    if os.environ.get("WANDB_BASE_URL") != EXPECTED_BASE_URL:
        raise RuntimeError(f"Set WANDB_BASE_URL={EXPECTED_BASE_URL}")
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("A local WANDB_API_KEY is required to fetch the source run")

    run = wandb.Api(timeout=30).run(RUN_PATH)
    if run.id != "tfgivivg" or run.state != "finished":
        raise RuntimeError("The expected completed source run was not returned")

    data: dict[str, object] = {
        "source_run": f"https://forge.coreweave.com/wandb/{RUN_PATH}",
        "source_run_id": run.id,
        "description": "Original logged ticket-005 MNIST reconstruction losses; no rerun",
        "series": [],
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout="constrained")
    for panel, initial, namespace in SERIES:
        step_key, loss_key = f"{namespace}/step", f"{namespace}/loss"
        records = [
            {"step": int(row[step_key]), "loss": float(row[loss_key])}
            for row in run.scan_history(keys=[step_key, loss_key], page_size=500)
            if row.get(step_key) is not None and row.get(loss_key) is not None
        ]
        records.sort(key=lambda row: row["step"])
        if not records or records[0]["step"] != 0 or any(
            row["loss"] <= 0 for row in records
        ):
            raise RuntimeError(f"Incomplete or invalid history for {namespace}")
        label = f"Initial {'gate' if panel == 'Independent gates' else 'cutoff fraction'} {initial}"
        axis = axes[0 if panel == "Independent gates" else 1]
        axis.semilogy(
            [row["step"] for row in records],
            [row["loss"] for row in records],
            marker="o",
            markersize=3.3,
            linewidth=1.7,
            label=label,
        )
        data["series"].append(
            {"panel": panel, "initial": initial, "metric_namespace": namespace, "records": records}
        )

    for axis, title in zip(axes, ("Independent gates", "Smooth cutoff"), strict=True):
        axis.set_title(title, fontsize=12)
        axis.set_xlabel("Optimizer step")
        axis.grid(True, which="major", alpha=0.25)
        axis.legend(fontsize=8.5, frameon=False, loc="upper right")
    axes[0].text(
        0.04, 0.08, "The two traces nearly coincide", transform=axes[0].transAxes, fontsize=8.5
    )
    axes[0].set_ylabel("Fit reconstruction MSE (log scale)")
    fig.suptitle("MNIST gate recovery: original logged losses", fontsize=13)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mnist-recovery-loss-history.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    fig.savefig(OUT_DIR / "mnist-recovery-loss.jpg", dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
