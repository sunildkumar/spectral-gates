"""Continue a completed cosine horizon while full-fitting loss still improves.

Reuse the configurable fitting driver, optimizer, saved RNG and training cursor.
Only the cosine horizon changes, in fixed 500-update increments. Preserve each
completed report and its scoring outputs; retain the existing rolling checkpoint
policy. Decisions use full-fitting CE, never validation or elapsed wall time.
The resumed scheduler keeps its saved step and uses the extended cosine period;
the first optimizer update retains the saved learning rate, then the new horizon
determines subsequent rates. This is an explicit schedule change, not an exact
continuation of the exhausted original cosine.
"""

import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import full_fitting as fitting
from prepare_all_mlp import require_disk, snapshot

import gate_evaluation as ge
import qwen_gates as qg
from gate_training import GateTrainer


def continuation_trainer(accepted_horizons):
    """Permit only the explicitly recorded horizon changes in resume identity."""
    accepted = frozenset(accepted_horizons)

    class HorizonTrainer(GateTrainer):
        def _compatible_identity(self, saved):
            saved = copy.deepcopy(saved)
            if saved["config"]["max_steps"] in accepted:
                saved["config"]["max_steps"] = self.run_config.max_steps
            return super()._compatible_identity(saved)

    return HorizonTrainer


def decision(report, increment=500):
    gain = fitting.plateau_improvement(report["evaluations"], report["steps"])
    extend = (
        report["status"] == "completed"
        and report["stop_reason"] == "update_budget"
        and report["steps"] == report["config"]["max_steps"]
        and gain is not None
        and gain >= 0.001
    )
    return {
        "extend": extend,
        "partition": "fitting",
        "through_step": report["steps"],
        "relative_best_CE_gain_over_200_updates": gain,
        "threshold": 0.001,
        "previous_horizon": report["config"]["max_steps"],
        "new_horizon": report["config"]["max_steps"] + increment if extend else None,
        "increment": increment,
        "schedule": "Same Adam state/base LR; cosine recomputed with extended total horizon",
        "validation_used": False,
    }


def main():
    # Trainer's full-determinism helper changes process environment variables.
    # Each subsequent horizon must start before CUDA initialization with the
    # original launch environment, rather than reentering an altered process.
    startup_environment = dict(os.environ)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--formulation", choices=("independent", "cutoff"), required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    args = parser.parse_args()
    directory = args.root / f"{args.formulation}-v1"
    report_path = directory / "report.json"
    evidence = directory / "continuation-evidence"
    evidence.mkdir(exist_ok=True)
    while True:
        report = json.loads(report_path.read_text())
        if report["status"] != "completed":
            raise RuntimeError("Continuation requires a completed, verified fitting segment")
        if (
            report["config"]["scheduler"] != "cosine"
            or report["plateau_mode"] != "relative_best_fitting_CE"
            or report["checkpoint_selection_partition"] != "fitting"
        ):
            raise RuntimeError("Continuation requires the recorded all-MLP fitting protocol")
        chosen = decision(report)
        fitting.write_json(evidence / f"decision-through-{report['steps']}.json", chosen)
        if not chosen["extend"]:
            print(f"No extension: {args.formulation} {chosen}", flush=True)
            return
        require_disk(args.root)
        checkpoint = directory / f"checkpoint-{report['steps']}"
        if not checkpoint.is_dir():
            raise RuntimeError("The completed horizon has no resumable checkpoint")
        archived = evidence / f"through-step-{report['steps']}-report.json"
        if archived.exists():
            raise RuntimeError("A prior continuation attempt exists; inspect before retrying")
        shutil.copy2(report_path, archived)
        relative = str(Path(__file__).relative_to(Path(qg.__file__).parent))
        source_directory = evidence / f"executed-source-through-{report['steps']}"
        hashes = snapshot(source_directory, [relative])
        chosen["previous_report"] = str(archived.resolve())
        chosen["previous_report_sha256"] = ge.file_digest(archived)
        chosen["executed_source"] = str(source_directory.resolve())
        chosen["driver_sha256"] = hashes[relative]
        chosen["disk_before_continuation"] = require_disk(args.root)
        report.setdefault("continuations", []).append(chosen)
        previous_horizons = {item["previous_horizon"] for item in report["continuations"]} | {
            chosen["new_horizon"]
        }
        report["config"]["max_steps"] = chosen["new_horizon"]
        report["budget_updates"] = chosen["new_horizon"]
        fitting.write_json(report_path, report)

        original_score = fitting.score
        original_tracking = fitting.start_tracking
        horizons_for_log = sorted(previous_horizons)
        decisions_for_log = copy.deepcopy(report["continuations"])

        def score(
            model,
            tokenizer,
            dataset,
            output,
            method,
            *,
            _score=original_score,
            _horizon=chosen["new_horizon"],
            **kwargs,
        ):
            if Path(output).parent == directory and Path(output).name in ("selected", "final"):
                output = directory / "continuation-evaluations" / str(_horizon) / Path(output).name
            return _score(model, tokenizer, dataset, output, method, **kwargs)

        def tracking(
            *positional,
            _start=original_tracking,
            _horizons=horizons_for_log,
            _decisions=decisions_for_log,
            **kwargs,
        ):
            run = _start(*positional, **kwargs)
            run.config.update({"continuation_horizons": _horizons}, allow_val_change=True)
            run.summary["continuation/decisions"] = _decisions
            return run

        command = [
            str(Path(fitting.__file__)),
            "--targets",
            str(args.root / f"{args.formulation}-targets.json"),
            "--formulation",
            args.formulation,
            "--physical-gpu",
            args.physical_gpu,
            "--max-steps",
            str(chosen["new_horizon"]),
            "--microbatch-size",
            str(report["config"]["microbatch_size"]),
            "--save-total-limit",
            str(report["config"]["save_total_limit"]),
            "--monitor-validation",
            "--relative-plateau",
            "--all-mlp",
            "--numerical-acceptance",
            str(args.root / "scientific-numerical-acceptance-v2.json"),
            "--dataset",
            str(args.dataset),
            "--output",
            str(directory),
            "--resume",
            str(checkpoint),
            "--wandb-group",
            "ticket016-all-mlp",
            "--wandb-name",
            f"all-mlp-{args.formulation}",
        ]
        print(f"Continue {args.formulation}: {chosen}", flush=True)
        with (
            patch.object(sys, "argv", command),
            patch.object(fitting, "GateTrainer", continuation_trainer(previous_horizons)),
            patch.object(fitting, "score", score),
            patch.object(fitting, "start_tracking", tracking),
        ):
            fitting.main()
        sys.stdout.flush()
        sys.stderr.flush()
        os.execve(sys.executable, [sys.executable, *sys.argv], startup_environment)


if __name__ == "__main__":
    main()
