"""Render descriptive figures for the midterm experiment story.

selected-scores.csv transcribes the accepted full-fit table in PR 106 at
55f862746a27864c1054fba603fa3943786f352c. The transfer values below come
from the historical-MC2 scaling summary at the same commit. No pilot scores.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
TASKS = [
    "CounterFact",
    "FEVER",
    "Bios Gender",
    "Bios Profession",
    "HotpotQA",
    "WikidataQA",
    "Epistemic",
    "TruthfulQA T/F",
]
SIZES = ["0.6B", "1.7B", "4B"]
def load_scores() -> dict[tuple[str, str], dict[str, float]]:
    with (HERE / "selected-scores.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(TASKS) * len(SIZES)
    scores = {
        (row["task"], row["size"]): {
            key: float(row[key]) for key in ("base", "independent", "cutoff", "lora")
        }
        for row in rows
    }
    assert set(scores) == {(task, size) for task in TASKS for size in SIZES}
    return scores


def task_gain_heatmap(scores: dict[tuple[str, str], dict[str, float]]) -> None:
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.6, 4.0), constrained_layout=True)
    values = [
        [scores[(task, size)]["independent"] - scores[(task, size)]["base"] for size in SIZES]
        for task in TASKS
    ]
    image = ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=55, aspect="auto")
    ax.set_title("Independent-gate gains across eight tasks", weight="bold", pad=8)
    ax.set_xticks(range(len(SIZES)), SIZES)
    ax.set_yticks(range(len(TASKS)), TASKS)
    ax.tick_params(length=0)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(j, i, f"+{value:.1f}", ha="center", va="center", color="white" if value > 32 else "#202020", fontsize=9)
    ax.set_xticks([0.5, 1.5], minor=True)
    ax.set_yticks([i + 0.5 for i in range(7)], minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.colorbar(image, ax=ax, shrink=0.9, label="Change from each task's own base (points)")
    fig.savefig(OUT / "task-gains.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def transfer_bars() -> None:
    # Historical MC2 transfer summary; the revised T/F grid was incomplete.
    transfer = {
        "Independent gates": [-0.39, -1.86, -2.10],
        "Smooth cutoff": [1.03, -3.11, -4.09],
        "Rank-one LoRA": [1.44, -0.10, -0.64],
    }
    colors = ["#2563a5", "#e07a38", "#39956c"]
    fig, ax = plt.subplots(figsize=(7.8, 3.15), constrained_layout=True)
    width = 0.23
    for k, ((label, values), color) in enumerate(zip(transfer.items(), colors, strict=True)):
        xs = [i + (k - 1) * width for i in range(3)]
        bars = ax.bar(xs, values, width=width, label=label, color=color)
        for bar, value in zip(bars, values, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, value + (0.13 if value >= 0 else -0.13), f"{value:+.2f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set_xticks(range(3), SIZES)
    ax.set_ylim(-5.2, 2.5)
    ax.set_ylabel("Mean transfer change (points)")
    ax.set_title("Historical cross-task transfer (MC2 version)", fontsize=12, weight="bold")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.27))
    fig.savefig(OUT / "transfer-summary.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    task_gain_heatmap(load_scores())
    transfer_bars()


if __name__ == "__main__":
    main()
