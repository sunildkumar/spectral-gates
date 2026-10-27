"""Verify and summarize a completed full-data independent-gate experiment.

Check the measured driver/dependency hashes, complete fitting evaluations,
finite scalar logs, frozen-state integrity and saved best/final/resumable gate
states. Distinguish demonstrated task-loss learning from matching the learned
cutoff reference; neither criterion implies memorization or better accuracy.
Write a compact assessment beside archived plots without modifying checkpoints.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

import gate_evaluation as ge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run_dir / "report.json").read_text())
    directory = Path(__file__).resolve().parent
    project = directory.parents[2]
    checks = {
        "completed": report["status"] == "completed",
        "executed_driver_unchanged": (
            ge.file_digest(directory / "fit_full_independent.py") == report["entry_sha256"]
        ),
        "frozen_unchanged": report.get("frozen_unchanged", False),
        "restored_source_unchanged": report.get("source_frozen_unchanged", False),
        "test_unscored": not report["test_evaluated"],
    }
    checks["shared_sources_unchanged"] = all(
        ge.file_digest(project / name if (project / name).exists() else directory / name) == digest
        for name, digest in report["source_sha256"].items()
    )
    evaluations = report["evaluations"]
    checks["all_fitting_tokens_at_every_evaluation"] = all(
        point["answer_tokens"] == 10662 and len(point["gates"]) == 1024 for point in evaluations
    )
    logs = [json.loads(line) for line in (args.run_dir / "metrics.jsonl").read_text().splitlines()]
    train = [row for row in logs if "train/step" in row]
    checks["every_committed_update_logged"] = [row["train/step"] for row in train] == list(
        range(1, report["steps"] + 1)
    )
    checks["all_scalar_logs_finite"] = all(
        math.isfinite(value)
        for row in train
        for value in row.values()
        if isinstance(value, (float, int))
    )
    prefix = "model.layers.26.mlp.down_proj/"
    nonzero_gradients = sum(row["train/gradient_norm"] > 0 for row in train)
    nonzero_updates = sum(row[prefix + "update_norm"] > 0 for row in train)
    checks["gradients_and_updates_occurred"] = nonzero_gradients > 0 and nonzero_updates > 0
    initial = torch.tensor(evaluations[0]["gates"])
    best_record = min(evaluations, key=lambda point: point["fitting_CE"])
    best = torch.tensor(best_record["gates"])
    for label, name, expected in (
        ("best", "best-fitting-gates.pt", best_record["gate_logits"]),
        ("final", "final-gates.pt", report["final_gate_state"]["gate_logits"]),
    ):
        checkpoint = torch.load(args.run_dir / name, map_location="cpu", weights_only=True)
        targets = checkpoint["targets"]
        checks[f"{label}_checkpoint_matches_report"] = (
            targets["model.layers.26.mlp.down_proj"]["state_dict"]["gate_logits"].tolist()
            == expected
        )
    last_saved = (report["steps"] // 100) * 100
    saved = args.run_dir / f"checkpoint-{last_saved}"
    checks["resumable_checkpoint_present"] = all(
        (saved / name).is_file()
        for name in (
            "gates.pt",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
            "runner.json",
            "trainer_state.json",
            "run.json",
        )
    )
    position = json.loads((saved / "runner.json").read_text())["data_position"]
    checks["training_sampler_covers_entire_fitting_partition"] = (
        sorted(position["order"]) == list(range(10518))
        and position["committed_examples"] >= 10518
        and position["epoch"] * 10518 + position["cursor"] == position["committed_examples"]
    )
    validation = report["best_validation"]
    checks["entire_validation_scored_after_fitting_selection"] = (
        validation["metrics"]["examples"] == 2631
        and not validation["used_for_stopping_or_selection"]
        and report["checkpoint_selection_partition"] == "fitting"
    )
    reduction = evaluations[0]["fitting_CE"] - best_record["fitting_CE"]
    result = {
        "verification_passed": all(checks.values()),
        "checks": checks,
        "steps": report["steps"],
        "examples_seen": report["examples_seen"],
        "fitting_passes": report["examples_seen"] / 10518,
        "nonzero_gradient_updates": nonzero_gradients,
        "nonzero_parameter_updates": nonzero_updates,
        "initial_fitting_CE": evaluations[0]["fitting_CE"],
        "best_fitting_CE": best_record["fitting_CE"],
        "best_step": best_record["step"],
        "loss_reduction": reduction,
        "task_learning_criterion": "fitting CE reduction >=0.001 with verified gate updates",
        "task_learning_demonstrated": reduction >= 0.001 and all(checks.values()),
        "beats_learned_cutoff_fitting_CE": (
            best_record["fitting_CE"] < report["reference_cutoff_CE"]
        ),
        "gate_change_l2": float((best - initial).norm()),
        "gates_changed_above_0.01": int(((best - initial).abs() > 0.01).sum()),
        "validation_correct": validation["correct"],
        "validation_examples": validation["metrics"]["examples"],
        "validation_accuracy": validation["metrics"]["accuracy"],
        "validation_CE": validation["metrics"]["answer_cross_entropy_token_mean"],
        "validation_used_for_hyperparameter_selection": False,
    }
    ge.write_json(args.archive / "assessment.json", result)
    print(json.dumps(result, indent=2))
    if not result["verification_passed"]:
        raise RuntimeError("Independent-gate experiment verification failed")


if __name__ == "__main__":
    main()
