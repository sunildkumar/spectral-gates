"""Plot all saved selected gate weights, using identical bins for every task."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "counterfact": "CounterFact",
    "hotpotqa": "HotpotQA",
    "fever": "FEVER",
    "bios_gender": "Bios Gender",
    "bios_profession": "Bios Profession",
    "epistemic": "Epistemic",
    "wikidataqa": "WikidataQA",
    "truthfulqa": "TruthfulQA T/F",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as archive:
        tasks = archive["tasks"].tolist()
        selected = archive["selected"]
        initial = archive["initial"]
    if len(tasks) != len(LABELS) or set(tasks) != set(LABELS):
        raise ValueError("Expected the eight Ticket 033 tasks")
    if selected.shape != initial.shape or selected.shape != (len(tasks), 84, 1024):
        raise ValueError("Expected all 86,016 gate values per task")
    if not np.isfinite(selected).all() or np.any((selected < 0) | (selected > 1)):
        raise ValueError("Gate weights must be finite and inside [0, 1]")
    if not np.all(initial == initial.flat[0]):
        raise ValueError("Expected a shared scalar gate initialization")

    fig, axes = plt.subplots(
        3, 3, figsize=(10.6, 8.0), sharex=True, sharey=True, layout="constrained"
    )
    bins = np.linspace(0, 1, 51)
    fig.suptitle("Final spectral gate weights across eight tasks", fontsize=16)
    fig.supxlabel("Gate weight  (0 = suppressed, 1 = fully retained)")
    fig.supylabel("Percent of weights per bin  (log scale)")
    for ax, label, values in zip(
        axes.flat,
        [*(LABELS[task] for task in tasks), "All tasks pooled"],
        [*selected, selected],
        strict=True,
    ):
        counts, _ = np.histogram(values, bins)
        percent = 100 * counts / values.size
        assert counts.sum() == values.size
        ax.bar(
            bins[:-1],
            np.where(counts > 0, percent, np.nan),
            width=np.diff(bins),
            align="edge",
            color="#206f92" if values.ndim == 2 else "#7841a1",
        )
        ax.axvline(initial.flat[0], color="#5a5860", linestyle="--", linewidth=1.0)
        ax.set_title(label, loc="left", fontsize=11)
        ax.set(yscale="log", ylim=(0.0001, 100), xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="y", color="#dedee1", linewidth=0.55)
        ax.set_axisbelow(True)
        print(
            f"{label}: {values.size:,} gates, median {np.median(values):.3f}, "
            f"{100 * (values >= 0.95).mean():.1f}% ≥ .95, {100 * (values <= 0.05).mean():.1f}% ≤ .05"
        )
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
