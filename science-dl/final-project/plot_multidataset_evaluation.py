"""Plot every diagnostic task trajectory and LM loss from durable event records.

Failed suite attempts create gaps in macro curves, and each task retains its own
score and baseline delta. Selected reloads are marked separately from training
measurements. Inputs are local journal JSONL; output is a standalone figure.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from base_evaluation import PRIMARY, SECONDARY
from multidataset_evaluation import EvaluationJournal


def plot_history(history_path, output, *, title="Evaluation diagnostics"):
    rows = [
        r
        for r in EvaluationJournal(history_path).read()
        if r["status"] in ("completed", "incomplete") and "result" in r
    ]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for phase, marker in (("training", "o"), ("selected_reload", "x")):
        lm = [r for r in rows if r["key"]["channel"] == "lm" and r["key"]["phase"] == phase]
        downstream = [
            r for r in rows if r["key"]["channel"] == "downstream" and r["key"]["phase"] == phase
        ]
        if not lm and not downstream:
            continue
        axes[0, 0].plot(
            [r["key"]["step"] for r in lm],
            [r["result"]["metrics"]["token_mean_ce"] for r in lm],
            marker=marker,
            label=phase,
        )
        axes[0, 1].plot(
            [r["key"]["step"] for r in downstream],
            [
                r["result"]["metrics"]["macro_task_score"]
                if r["result"]["metrics"]["macro_task_score"] is not None
                else math.nan
                for r in downstream
            ],
            marker=marker,
            label=phase,
        )
        for task in PRIMARY + SECONDARY:
            measured = [(r["key"]["step"], r["result"]["tasks"].get(task, {})) for r in downstream]
            for axis, field, scale in (
                (axes[1, 0], "metrics", 100),
                (axes[1, 1], "primary_score_delta", 100),
            ):
                values = [
                    scale * (item[field]["primary_score"] if field == "metrics" else item[field])
                    if field in item
                    else math.nan
                    for _, item in measured
                ]
                axis.plot(
                    [step for step, _ in measured],
                    values,
                    marker=marker,
                    linestyle="--" if task in SECONDARY else "-",
                    label=f"{task} ({phase})",
                )
    for axis, ylabel in zip(
        axes.flat,
        (
            "LM token-mean CE",
            "Macro task score (%)",
            "Task primary score (%)",
            "Task delta (percentage points)",
        ),
        strict=True,
    ):
        axis.set(xlabel="Optimizer updates", ylabel=ylabel)
        axis.grid(alpha=0.25)
    axes[1, 1].axhline(0, color="black", linewidth=0.5)
    axes[1, 0].legend(fontsize=6, loc="best")
    axes[0, 0].legend(fontsize=8)
    figure.suptitle(title)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Evaluation diagnostics")
    args = parser.parse_args()
    plot_history(args.history, args.output, title=args.title)


if __name__ == "__main__":
    main()
