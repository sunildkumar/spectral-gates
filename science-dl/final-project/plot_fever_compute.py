"""Render FEVER accuracy against fitting and search FLOPs from verified results.

Read finished Ticket 039 workers' compact exports, check the trajectories and
training data exposure, and report the best observed validation accuracy at
jointly reachable budgets. The calculator excludes measurement-only evaluation.
"""

import argparse
import json
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = {
    "independent": ("Independent gates", "#007a83"),
    "lora-r1": ("LoRA rank 1", "#bc4a2b"),
    "lora-r8": ("LoRA rank 8", "#7251ae"),
    "laser-compose": ("Composed LASER", "#435365"),
}


def read(path):
    return json.loads(path.read_text())


def load_curves(root):
    methods = {method: read(root / method / "result.json") for method in METHODS}
    exposure = {
        row["ordered_ids_sha256"] for method, row in methods.items() if method != "laser-compose"
    }
    if len(exposure) != 1:
        raise ValueError("Learned methods used different training exposure")
    curves = {}
    for method, report in methods.items():
        first = (0, report["initial"]["primary_score"])
        trials = [(row["cumulative_flops"], row["accuracy"]) for row in report["curve"]]
        if not trials or any(left[0] >= right[0] for left, right in zip([first, *trials], trials)):
            raise ValueError(f"Incomplete or unordered FLOP trace for {method}")
        if method == "laser-compose" and len(trials) != 588:
            raise ValueError("Compose must score 588 candidates")
        if not report["test"]:
            raise ValueError(f"Final test score missing for {method}")
        costs, scores = zip(first, *trials, strict=True)
        curves[method] = {
            "costs": costs,
            "observations": scores,
            "best": tuple(accumulate(scores, max)),
        }
    return methods, curves


def budget_summary(curves):
    # Evaluate at the learned checkpoint budgets that all methods can reach.
    maximum = min(curve["costs"][-1] for curve in curves.values())
    grid = sorted(
        {
            cost
            for method, curve in curves.items()
            if method != "laser-compose"
            for cost in curve["costs"]
            if 0 < cost <= maximum
        }
    )
    return [
        {
            "flops": budget,
            "accuracy": {
                method: max(
                    score
                    for cost, score in zip(curve["costs"], curve["best"], strict=True)
                    if cost <= budget
                )
                for method, curve in curves.items()
            },
        }
        for budget in grid
    ]


def plot(root, output):
    reports, curves = load_curves(root)
    base = read(root / "laser-compose" / "baseline.json")["primary_score"]
    base_test = read(root / "laser-compose" / "base-test.json")["primary_score"]
    output.mkdir(parents=True, exist_ok=False)
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    ax.axhline(100 * base, color="0.55", linestyle="--", label="Dense baseline")
    for method, curve in curves.items():
        name, color = METHODS[method]
        count = reports[method]["trainable_parameters"]
        label = f"{name} ({count:,} trainable)" if count else name
        x = [cost / 1e15 for cost in curve["costs"]]
        ax.step(x, [100 * value for value in curve["best"]], where="post", label=label, color=color)
        ax.scatter(
            x, [100 * value for value in curve["observations"]], color=color, s=12, alpha=0.4
        )
    ax.set_xscale("symlog", linthresh=0.05)
    ax.set_title("FEVER accuracy versus fitting or search compute", loc="left", weight="bold")
    ax.set_xlabel("Cumulative fitting or search FLOPs (PFLOPs, log beyond 0.05)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9")
    ax.legend(frameon=False)
    fig.savefig(output / "fever-compute.png", dpi=180)
    plt.close(fig)
    summary = {
        "baseline": {"validation": base, "test": base_test},
        "common_budgets": budget_summary(curves),
        "methods": {
            method: {
                "trainable_parameters": row["trainable_parameters"],
                "best_validation_accuracy": max(curves[method]["best"]),
                "total_fitting_or_search_flops": curves[method]["costs"][-1],
                "test_accuracy": row["test"]["primary_score"],
                "mean_flops_per_step": row.get("mean_flops_per_step"),
                "mean_flops_per_candidate": row.get("mean_flops_per_candidate"),
            }
            for method, row in reports.items()
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.run, args.output)
