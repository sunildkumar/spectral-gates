"""Archive and plot matched-mass controls for learned independent gate assignments.

Show fitting-loss changes after permuting/sorting learned gate logits or replacing
all gates by their mean. Preserve full gate vectors separately and verify source
identity, finite losses, partition coverage, mean preservation and frozen state.
Interpret control outcomes descriptively; do not treat a negative control result
as a failed implementation check.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    directory = Path(__file__).resolve().parent
    project = directory.parents[2]
    rows = report["measurements"]
    checks = {
        "completed": report["status"] == "completed",
        "executed_driver_unchanged": (
            digest(directory / "control_independent_assignment.py") == report["entry_sha256"]
        ),
        "shared_sources_unchanged": all(
            digest(project / name if (project / name).exists() else directory / name) == value
            for name, value in report["source_sha256"].items()
        ),
        "all_six_conditions_measured": len(rows) == 6,
        "all_fitting_tokens_scored": all(row["answer_tokens"] == 10662 for row in rows),
        "losses_finite": all(math.isfinite(row["fitting_CE"]) for row in rows),
        "gate_means_preserved": all(
            abs(row["gate_mean"] - rows[0]["gate_mean"]) < 1e-6 for row in rows
        ),
        "gate_distribution_preserved_by_reordering": all(
            sorted(row["gates"]) == sorted(rows[0]["gates"])
            for row in rows
            if row["control"] != "uniform_same_mean"
        ),
        "learned_loss_reproduced": report["baseline_loss_parity_error"] <= 1e-5,
        "frozen_unchanged": report["frozen_unchanged"],
        "source_frozen_unchanged": report["source_frozen_unchanged"],
        "original_gate_logits_restored": report["original_gate_logits_restored"],
        "no_optimizer_updates": report["optimization_steps"] == 0,
        "no_held_out_scoring": not report["validation_evaluated"] and not report["test_evaluated"],
    }
    permutations = [row["fitting_CE"] for row in rows if row["seed"] is not None]
    result = {
        "verification_passed": all(checks.values()),
        "checks": checks,
        "learned_fitting_CE": rows[0]["fitting_CE"],
        "permutation_CE_min": min(permutations),
        "permutation_CE_max": max(permutations),
        "permutation_CE_mean": sum(permutations) / len(permutations),
        "learned_beats_all_permutations": rows[0]["fitting_CE"] < min(permutations),
        "measurements": [
            {key: value for key, value in row.items() if key != "gates"} for row in rows
        ],
    }
    if not result["verification_passed"]:
        raise RuntimeError(f"Assignment control verification failed: {checks}")
    args.output.mkdir(parents=True, exist_ok=False)
    report["measurements"] = result["measurements"]
    report["gate_vectors_file"] = "gate-vectors.jsonl"
    for name, content in (("report.json", report), ("assessment.json", result)):
        (args.output / name).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    (args.output / "gate-vectors.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    )
    names = [
        "Learned",
        "Shuffle\nseed 11",
        "Shuffle\nseed 17",
        "Shuffle\nseed 23",
        "Sorted\nlargest first",
        "Uniform\nsame mean",
    ]
    colors = ["#1565c0", "#999999", "#999999", "#999999", "#d55e00", "#009e73"]
    delta = [row["fitting_CE"] - rows[0]["fitting_CE"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    bars = axes[0].bar(names, delta, color=colors)
    axes[0].bar_label(bars, fmt="%.4f", fontsize=8)
    axes[0].axhline(0, color="#555555", linewidth=0.8)
    axes[0].set_ylabel("Extra full-fitting CE relative to learned assignment")
    axes[0].set_title(f"Learned assignment CE = {rows[0]['fitting_CE']:.6f}")
    bars = axes[1].bar(names, [row["gate_mean"] * 1024 for row in rows], color=colors)
    axes[1].bar_label(bars, fmt="%.2f", fontsize=8)
    axes[1].set_ylim(0, 1100)
    axes[1].set_ylabel("Sum of 1,024 effective gates")
    axes[1].set_title("All controls preserve mean gate strength")
    for axis in axes:
        axis.grid(alpha=0.2, axis="y")
        axis.tick_params(axis="x", labelsize=8)
    fig.suptitle(
        "Does the learned component assignment matter?\n"
        "All 10,518 fitting prompts; no training, validation or final-test scoring"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(args.output / f"assignment-controls.{suffix}", dpi=170)
    plt.close(fig)
    print(
        json.dumps({key: value for key, value in result.items() if key != "measurements"}, indent=2)
    )


if __name__ == "__main__":
    main()
