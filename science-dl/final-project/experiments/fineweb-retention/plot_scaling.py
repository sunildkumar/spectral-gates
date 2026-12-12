"""Plot paired FineWeb loss changes by training task on a shared scale.

The input is the verified 0.6B LoRA comparison followed by the complete 1.7B
and 4B summaries. Each dot is the change from that model's own dense base.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

LABELS = {
    "counterfact": "CounterFact",
    "wikidataqa": "WikidataQA",
    "bios_profession": "Bios Profession",
    "bios_gender": "Bios Gender",
    "truthfulqa": "TruthfulQA T/F",
    "fever": "FEVER",
    "hotpotqa": "HotpotQA",
    "epistemic": "Epistemic Reasoning",
}
SIZES = ("0.6B", "1.7B", "4B")


def plot(paths, output):
    figure, axes = plt.subplots(
        1, 3, figsize=(12, 4.3), layout="constrained", sharex=True, sharey=True
    )
    rows = list(range(len(LABELS)))
    for size, path, ax in zip(SIZES, paths, axes, strict=True):
        comparison = json.loads(path.read_text())
        tasks = comparison["tasks"]
        if set(tasks) != set(LABELS) or comparison.get("size", "0.6B") != size:
            raise ValueError(f"Unexpected reporting coverage for {size}: {path}")
        gate = [tasks[task]["gate_minus_dense"]["delta_ce"] for task in LABELS]
        lora = [tasks[task]["lora_minus_dense"]["delta_ce"] for task in LABELS]
        ax.set_title(size)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="0.9")
        ax.axvline(0, color="0.55", linewidth=1)
        ax.hlines(rows, lora, gate, color="0.8", linewidth=1.4)
        ax.scatter(gate, rows, label="Independent gates", color="tab:blue", s=35, zorder=3)
        ax.scatter(lora, rows, label="Rank-1 LoRA", color="tab:orange", s=35, zorder=3)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(rows, list(LABELS.values()))
    axes[0].invert_yaxis()
    axes[-1].legend(loc="lower right", frameon=False)
    figure.supxlabel("Change in FineWeb loss from the base model (nats/token)")
    figure.savefig(output, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs=3, type=Path, metavar="SUMMARY")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.inputs, args.output)
