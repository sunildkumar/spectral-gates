"""Plot verified assessment scores and the logged LoRA selection/loss curves.

Read the completed comparison archive and its hash-bound reports and training
histories. Write figures and a compact copy of every plotted scalar, without
loading models or choosing checkpoints. Training losses describe individual
optimizer windows; validation losses describe the full selection role.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASKS = (
    "counterfact",
    "hotpotqa",
    "fever",
    "bios_gender",
    "bios_profession",
    "epistemic",
    "wikidataqa",
    "truthfulqa",
)
NAMES = (
    "CounterFact",
    "HotpotQA",
    "FEVER",
    "Bios Gender",
    "Bios Profession",
    "Epistemic",
    "WikidataQA",
    "TruthfulQA (MC2)",
)
FAMILIES = ("independent", "cutoff", "lora")


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def checked(ref):
    path = Path(ref["path"])
    if reference(path)["sha256"] != ref["sha256"]:
        raise ValueError(f"Evidence hash mismatch: {path}")
    return path


def read(path):
    return json.loads(Path(path).read_text())


def plot(summary_path, output):
    summary = read(summary_path)
    if summary["status"] != "complete" or len(summary["completed"]) != 8:
        raise ValueError("All eight verified LoRA results are required")
    archive = Path(summary_path).parent / "all-interventions.jsonl"
    comparisons = [json.loads(line) for line in archive.read_text().splitlines()]
    indexed = {(r["task"], r["formulation"]): r for r in comparisons}
    if len(comparisons) != 24 or set(indexed) != {
        (task, family) for task in TASKS for family in FAMILIES
    }:
        raise ValueError("Expected all eight tasks and all three interventions")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    plotted, evidence = [], []
    fig, axes = plt.subplots(2, 4, figsize=(13, 7), sharey=True, layout="constrained")
    positions = np.arange(4)
    series = (
        ("base", "Base model", "#a4a9af"),
        ("independent", "Independent\ngates", "#537da7"),
        ("cutoff", "Cutoff\ngates", "#7a9d73"),
        ("lora", "LoRA", "#d07b48"),
    )
    for task, name, ax in zip(TASKS, NAMES, axes.flat, strict=True):
        scores = []
        for family, _, _ in series:
            row = indexed[task, "lora" if family == "base" else family]
            score = row["base" if family == "base" else "selected"]["primary_score"]
            scores.append(100 * score)
            plotted.append({"plot": "assessment", "task": task, "family": family, "score": score})
        bars = ax.bar(positions, scores, width=0.7, color=[item[2] for item in series])
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set(
            xticks=positions,
            xticklabels=[item[1] for item in series],
            ylim=(0, 112),
            yticks=(0, 25, 50, 75, 100),
            title=name,
        )
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Assessment score (%)")
    axes[1, 0].set_ylabel("Assessment score (%)")
    fig.suptitle("Matched assessment: base, selected gates and rank-one LoRA")
    fig.savefig(output / "assessment.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    bios_history = None
    for task, name, ax in zip(TASKS, NAMES, axes.flat, strict=True):
        row = indexed[task, "lora"]
        raw = read(checked(row["report"]))
        history_path = checked(raw["training_history"])
        history = [json.loads(line) for line in history_path.read_text().splitlines()]
        evidence.extend((row["report"], reference(history_path)))
        points = [
            (r["validation/step"], r["validation/primary_score"])
            for r in history
            if "validation/primary_score" in r
        ]
        ax.plot(*zip(*[(step, 100 * score) for step, score in points]), marker=".", lw=1.4)
        ax.axvline(row["selection"]["step"], color="#d07b48", ls="--", lw=1)
        ax.set(title=name, xlabel="Optimizer update", ylabel="Selection score (%)")
        ax.grid(alpha=0.2)
        for step, score in points:
            plotted.append({"plot": "selection", "task": task, "step": step, "score": score})
        if task == "bios_gender":
            bios_history = history
    fig.suptitle("LoRA selection curves · dashed line marks the selected checkpoint")
    fig.savefig(output / "selection.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for prefix, key, label, color, alpha, marker in (
        (
            "train",
            "loss",
            "Training: optimizer window (up to 128 examples)",
            "#456fa2",
            0.6,
            None,
        ),
        (
            "validation",
            "selection_ce",
            "Validation: all 5,945 examples",
            "#cb6334",
            1,
            "o",
        ),
    ):
        points = [
            (r[f"{prefix}/step"], r[f"{prefix}/{key}"])
            for r in bios_history
            if f"{prefix}/{key}" in r
        ]
        ax.plot(*zip(*points), color=color, alpha=alpha, marker=marker, label=label)
        for step, loss in points:
            plotted.append({"plot": "bios-loss", "role": prefix, "step": step, "ce": loss})
    ax.set(
        yscale="log",
        xlabel="Optimizer update",
        ylabel="Answer-token cross-entropy (log scale)",
        title="Bios gender · rank-one LoRA · learning rate 0.001",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
    bios = indexed["bios_gender", "lora"]
    full_fitting_ce = bios["fitting_ce"]["selected"]["ce"]
    assessment_ce = bios["supervised_assessment_ce"]["selected"]
    ax.text(
        0.98,
        0.68,
        f"Selected checkpoint, full-role CE\n"
        f"Fitting: {full_fitting_ce:.5f}\n"
        f"Validation: {bios['selection']['selection_ce']:.5f}\n"
        f"Assessment: {assessment_ce:.5f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#dddddd"},
    )
    for role, ce in (("full_fitting_at_selected", full_fitting_ce), ("assessment", assessment_ce)):
        plotted.append(
            {"plot": "bios-loss", "role": role, "step": bios["selection"]["step"], "ce": ce}
        )
    fig.savefig(output / "bios-gender-loss.png", dpi=170)
    plt.close(fig)
    data_path = output / "plot-data.jsonl"
    data_path.write_text(
        "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in plotted)
    )
    manifest = {
        "summary": reference(summary_path),
        "comparisons": reference(archive),
        "script": reference(__file__),
        "raw_sources": evidence,
        "data": reference(data_path),
        "figures": [reference(p) for p in sorted(output.glob("*.png"))],
        "libraries": {"matplotlib": matplotlib.__version__, "numpy": np.__version__},
        "limits": [
            "One training seed per task/intervention; bars do not represent seed uncertainty.",
            "TruthfulQA uses MC2 probability mass; other primary metrics retain their task definitions.",
            "Training loss uses each optimizer window; validation uses the entire selection role.",
            "Epoch-final optimizer windows can contain fewer than 128 examples.",
            "Line segments join measured events; values between events were not evaluated.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), "plotted_scalars": len(plotted)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.summary, args.output)
