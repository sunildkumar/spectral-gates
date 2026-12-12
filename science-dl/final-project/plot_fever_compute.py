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
    "full-finetune": ("Full fine-tuning", "#427744"),
}


def read(path):
    return json.loads(path.read_text())


def load_curves(root):
    names = [method for method in METHODS if method != "full-finetune"]
    if (root / "full-finetune").is_dir():
        names.append("full-finetune")
    methods = {method: read(root / method / "result.json") for method in names}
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


def draw_curve(path, reports, curves, base, *, limit=None):
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    for method, curve in curves.items():
        name, color = METHODS[method]
        count = reports[method]["trainable_parameters"]
        label = name
        if count:
            amount = f"{count / 1e6:.3g}M" if count >= 1e6 else f"{count / 1e3:.0f}K"
            label = f"{name} ({amount} trainable)"
        points = [
            (cost / 1e15, 100 * observed, 100 * best)
            for cost, observed, best in zip(
                curve["costs"], curve["observations"], curve["best"], strict=True
            )
            if limit is None or cost <= limit
        ]
        x, observed, best = zip(*points, strict=True)
        step_x, step_y = x, best
        if limit is not None and x[-1] < limit / 1e15:
            step_x, step_y = (*x, limit / 1e15), (*best, best[-1])
        ax.step(step_x, step_y, where="post", label=label, color=color, linewidth=2)
        ax.scatter(x, observed, color=color, s=12, alpha=0.4)
    ax.axhline(100 * base, color="0.55", linestyle="--", label="Dense baseline")
    if limit is None:
        ax.set_xscale("symlog", linthresh=0.05)
        ax.set_xlim(0, max(curve["costs"][-1] for curve in curves.values()) * 1.07 / 1e15)
        ax.set_xticks([0, 0.1, 1, 10, 100], ["0", "0.1", "1", "10", "100"])
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        ax.set_title(
            "FEVER accuracy across all fitting and search budgets", loc="left", weight="bold"
        )
        ax.set_xlabel("Cumulative fitting or search FLOPs (PFLOPs)")
    else:
        ax.set_xlim(0, limit / 1e15)
        ax.legend(loc="center right", frameon=False)
        ax.set_title("FEVER accuracy at shared compute budgets", loc="left", weight="bold")
        ax.set_xlabel("Cumulative fitting or search FLOPs (PFLOPs)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9")
    if limit is not None:
        fig.supxlabel(
            "Dots are measured scores. Steps show the best score observed by each budget.", fontsize=9
        )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot(root, output):
    reports, curves = load_curves(root)
    base = read(root / "laser-compose" / "baseline.json")["primary_score"]
    base_test = read(root / "laser-compose" / "base-test.json")["primary_score"]
    shared_max = min(curve["costs"][-1] for curve in curves.values())
    output.mkdir(parents=True, exist_ok=False)
    draw_curve(output / "fever-compute.png", reports, curves, base)
    draw_curve(output / "fever-shared-compute-budget.png", reports, curves, base, limit=shared_max)
    summary = {
        "baseline": {"validation": base, "test": base_test},
        "shared_budget_limit_flops": shared_max,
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
    header = json.dumps(summary, indent=2, allow_nan=False).removesuffix("\n}")
    budgets = ",\n".join(
        "    " + json.dumps(row, allow_nan=False) for row in budget_summary(curves)
    )
    (output / "summary.json").write_text(
        header + ',\n  "common_budgets": [\n' + budgets + "\n  ]\n}\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.run, args.output)
