"""Archive completed fitting measurements and compare learned states to references.

Copy the scalar update logs and full fitting report, including gate trajectories,
without raw evaluation rows, model weights or SVD checkpoints. Summarize final
loss/accuracy against initial gates, untouched base and fixed LASER, plus finite
gradients, updates and frozen-state checks. The observed all-open CE discrepancy
is a numerical-effect reference, not a universal error bound for learned gates.
"""

import argparse
import json
import math
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run_dir / "report.json").read_text())
    if report["status"] != "completed":
        raise ValueError("Completed fitting evidence required")
    archive = json.loads(Path(__file__).with_name("gpu-verification.json").read_text())
    if report["data"] != archive["fidelity"]["data"]:
        raise ValueError("Fitting and references must use identical IDs")
    references = archive["references"]["references"]
    summary = {
        "scope": "24 fitting examples only; no held-out evaluation",
        "source_frozen_unchanged": report["source_frozen_unchanged"],
        "original_strict_fidelity_passed": report["original_strict_fidelity_passed"],
        "accepted_numerical_fidelity": report["accepted_numerical_fidelity"],
        "formulations": {},
    }
    logs = {}
    for name, item in report["formulations"].items():
        records = [
            json.loads(line)
            for line in (args.run_dir / name / "metrics.jsonl").read_text().splitlines()
        ]
        train = [row for row in records if "train/step" in row]
        gradients = [row["train/gradient_norm"] for row in train]
        updates = [row["model.layers.26.mlp.down_proj/update_norm"] for row in train]
        first, last = (item["evaluations"][i]["metrics"] for i in (0, -1))
        loss, accuracy = "token_mean_answer_loss", "primary_accuracy"
        noise = archive["summary"]["formulations"][name]["max_abs_token_CE_difference"][
            "factorized"
        ]
        summary["formulations"][name] = {
            "steps": item["steps"],
            "examples_seen": item["examples_seen"],
            "frozen_unchanged": item["frozen_unchanged"],
            "gradient_norm_range": [min(gradients), max(gradients)],
            "update_norm_range": [min(updates), max(updates)],
            "all_gradients_and_updates_finite": all(
                math.isfinite(value) for value in gradients + updates
            ),
            "nonzero_gradient_steps": sum(value > 0 for value in gradients),
            "nonzero_update_steps": sum(value > 0 for value in updates),
            "initial": {key: first[key] for key in (loss, accuracy)},
            "final": {key: last[key] for key in (loss, accuracy)},
            "loss_reductions": {
                "initial_minus_final": first[loss] - last[loss],
                **{
                    f"{label}_minus_final": reference["metrics"][loss] - last[loss]
                    for label, reference in references.items()
                },
            },
            "accuracy_gains": {
                "final_minus_initial": last[accuracy] - first[accuracy],
                **{
                    f"final_minus_{label}": last[accuracy] - reference["metrics"][accuracy]
                    for label, reference in references.items()
                },
            },
            "observed_max_all_open_CE_difference": noise,
            "loss_reduction_over_observed_all_open_CE_difference": (
                (first[loss] - last[loss]) / noise
            ),
            "initial_advantage_counted_as_learning": False,
        }
        logs[name] = args.run_dir / name / "metrics.jsonl"
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, value in (("report.json", report), ("summary.json", summary)):
        (args.output / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    for name, path in logs.items():
        destination = args.output / name
        destination.mkdir()
        shutil.copyfile(path, destination / "metrics.jsonl")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
