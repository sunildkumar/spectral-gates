"""Render the post's mechanism schematic and the measured comparison figures."""

from csv import DictReader
from itertools import accumulate
from math import exp
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "assets/img/2026-04-27-spectral-gates"
TASKS = {
    "counterfact": "CounterFact",
    "fever": "FEVER",
    "bios_gender": "Bios Gender",
    "bios_profession": "Bios Profession",
    "hotpotqa": "HotpotQA",
    "wikidataqa": "WikidataQA",
    "epistemic": "Epistemic Reasoning",
    "truthfulqa": "TruthfulQA T/F",
}
BLUE, ORANGE, PURPLE = "#006b81", "#b44824", "#66538c"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "#183140",
        "axes.labelcolor": "#183140",
        "xtick.color": "#183140",
        "ytick.color": "#183140",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    fig.savefig(OUTPUT / name, dpi=180, bbox_inches="tight", pad_inches=0.17)
    plt.close(fig)


def read(name):
    with (ROOT / "figure-data" / name).open(newline="") as stream:
        return list(DictReader(stream))


def mechanism():
    """Use illustrative values to show which multipliers the three rules permit."""
    positions = range(1, 13)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True, layout="constrained")
    curves = [
        ("LASER", [1] * 7 + [0] * 5, ORANGE),
        ("Smooth cutoff", [1 / (1 + exp((i - 7.5) / 0.78)) for i in positions], PURPLE),
        (
            "Independent gates",
            [0.98, 0.95, 0.26, 0.92, 0.86, 0.08, 1, 0.4, 0.94, 0.11, 0.96, 0.79],
            BLUE,
        ),
    ]
    for ax, (title, values, color) in zip(axes, curves, strict=True):
        ax.bar(positions, values, color=color, width=0.67, zorder=3)
        ax.set(title=title, xlabel="Singular-value rank", ylim=(0, 1.09), xticks=[1, 6, 12])
        ax.grid(axis="y", color="#dbe5eb", linewidth=0.8)
        ax.tick_params(length=0)
    axes[0].set(ylabel="Gate multiplier", yticks=[0, 0.5, 1])
    save(fig, "gate-mechanism.png")


def contrast_plot(name, table, arms, colors, offset, xlabel, spacing, limits=None):
    """Draw paired task effects with exact assessment-group bootstrap limits."""
    fig, ax = plt.subplots(figsize=(8.6, 5.1), layout="constrained")
    rank = {task: index for index, task in enumerate(TASKS)}
    for i, (arm, color) in enumerate(zip(arms, colors, strict=True)):
        rows = [row for row in table if row[offset] == arm]
        assert {row["task"] for row in rows} == set(TASKS)
        for j, row in enumerate(rows):
            y = rank[row["task"]] + (i - (len(arms) - 1) / 2) * spacing
            d, lo, hi = (100 * float(row[key]) for key in ("delta", "lower", "upper"))
            ax.plot([lo, hi], [y, y], color=color, alpha=0.65, linewidth=1.6)
            ax.scatter(d, y, color=color, s=28, zorder=3, label=arm if j == 0 else None)
    ax.axvline(0, color="#203a45", alpha=0.75, linewidth=1)
    ax.set(yticks=range(len(TASKS)), yticklabels=TASKS.values(), xlabel=xlabel)
    ax.invert_yaxis()
    ax.grid(axis="y", color="#e1e9ee", linewidth=0.65)
    ax.tick_params(length=0, pad=7)
    if limits:
        ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(MultipleLocator(2 if len(arms) == 2 else 10))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.013), ncol=len(arms), frameon=False)
    save(fig, name)


def fever_compute():
    """Plot the three finished learned trajectories while LASER is still running."""
    rows = read("fever-learned.csv")
    fig, ax = plt.subplots(figsize=(8.6, 4.1), layout="constrained")
    for name, color in zip(
        ("Independent gates", "Rank-1 LoRA", "Rank-8 LoRA"),
        (BLUE, ORANGE, PURPLE),
        strict=True,
    ):
        curve = [row for row in rows if row["method"] == name]
        cost = [float(row["cumulative_flops"]) / 1e15 for row in curve]
        score = [100 * float(row["validation_accuracy"]) for row in curve]
        ax.step(
            cost, list(accumulate(score, max)), where="post", color=color, linewidth=1.8, label=name
        )
        ax.scatter(cost, score, color=color, alpha=0.45, s=16)
    ax.axvline(1, color="#68808c", linestyle=":", linewidth=1)
    ax.set(
        xlabel="Cumulative fitting compute (PFLOPs)",
        ylabel="FEVER validation accuracy (%)",
        ylim=(50, 83),
    )
    ax.grid(axis="y", color="#e1e9ee", linewidth=0.65)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "fever-learned-compute.png")


def specialist_gains():
    """Show every task-specific assessment gain using the published native scores."""
    rows = read("specialist-scores.csv")
    fields = ("independent", "cutoff", "lora")
    labels = ("Independent", "Cutoff", "Rank-1 LoRA")
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 5.4), sharey=True, layout="constrained")
    colors = LinearSegmentedColormap.from_list("gains", ("#bf603a", "#f3f6f7", "#006778"))
    scale = TwoSlopeNorm(vmin=-5, vcenter=0, vmax=56)
    for ax, size in zip(axes, ("0.6B", "1.7B", "4B"), strict=True):
        matching = {row["task"]: row for row in rows if row["size"] == size}
        task_order = [name for name in TASKS.values() if name != "Epistemic Reasoning"]
        task_order.insert(6, "Epistemic")
        assert set(matching) == set(task_order)
        values = [
            [float(matching[task][field]) - float(matching[task]["dense"]) for field in fields]
            for task in task_order
        ]
        ax.imshow(values, cmap=colors, norm=scale, aspect="auto")
        for iy, line in enumerate(values):
            for ix, gain in enumerate(line):
                label = f"{gain:+.1f}" if abs(gain) >= 0.05 else "0.0"
                ax.text(
                    ix,
                    iy,
                    label,
                    ha="center",
                    va="center",
                    color="white" if gain > 33 else "#162b34",
                    fontsize=10,
                )
        ax.set(
            title=f"Qwen3-{size}",
            xticks=range(3),
            xticklabels=labels,
            yticks=range(8),
            yticklabels=TASKS.values(),
        )
        ax.tick_params(length=0, pad=7)
    save(fig, "specialist-gains.png")


def transfer_matrix():
    """Show what one source-to-destination cell means in the original grid."""
    rows = read("transfer-specialists-0.6b.csv")
    pairs = {(row["source"], row["destination"]): float(row["delta_base"]) for row in rows}
    assert len(rows) == len(pairs) == len(TASKS) ** 2
    values = [[100 * pairs[source, target] for target in TASKS] for source in TASKS]
    fig, ax = plt.subplots(figsize=(8.5, 6.6), layout="constrained")
    colors = LinearSegmentedColormap.from_list(
        "transfer", ("#a33920", "#f6f8f9", "#00576e")
    )
    image = ax.imshow(values, cmap=colors, vmin=-67, vmax=67)
    for iy, row in enumerate(values):
        for ix, delta in enumerate(row):
            ax.text(
                ix,
                iy,
                f"{delta:+.1f}" if abs(delta) >= 0.05 else "0.0",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(delta) > 43 else "#183140",
            )
        ax.add_patch(
            plt.Rectangle((iy - 0.5, iy - 0.5), 1, 1, fill=False, linewidth=1, edgecolor="#254654")
        )
    labels = (
        "CounterFact",
        "FEVER",
        "Bios Gender",
        "Bios Prof.",
        "HotpotQA",
        "WikidataQA",
        "Epistemic",
        "TruthfulQA",
    )
    ax.set(
        xticks=range(8),
        xticklabels=labels,
        yticks=range(8),
        yticklabels=labels,
        xlabel="Task used for evaluation",
        ylabel="Task the gate was fitted on",
    )
    ax.tick_params(axis="both", length=0, pad=6)
    ax.tick_params(axis="x", labelrotation=34)
    fig.colorbar(image, ax=ax, shrink=0.75, label="Change versus frozen base (percentage points)")
    save(fig, "specialist-transfer-matrix.png")


def main():
    mechanism()
    specialist_gains()
    transfer_matrix()
    fever_compute()
    joint = read("joint.csv")
    for row in joint:
        row["size"] = row["size"].upper()
    contrast_plot(
        "joint-vs-specialist.png",
        joint,
        ("0.6B", "1.7B"),
        (BLUE, ORANGE),
        "size",
        "Joint gate minus specialist (percentage points)",
        0.24,
    )
    contrast_plot(
        "held-out-transfer.png",
        read("transfer.csv"),
        ("Median", "Sparse consensus", "Any-donor union"),
        (BLUE, PURPLE, ORANGE),
        "method",
        "Held-out intervention minus dense base (percentage points)",
        0.23,
    )


if __name__ == "__main__":
    main()
