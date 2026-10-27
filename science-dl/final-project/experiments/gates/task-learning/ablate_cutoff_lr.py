"""Compare larger Adam learning rates for the single CounterFact cutoff parameter.

Start each trial from the same original FP32 factors and cutoff initialization
as the saved 0.01 run. Hold inputs, seeds, temperature, sampling and update count
fixed, and score all 24 fitting examples every 25 updates. Try rates sequentially
and stop searching after a stable trial doubles the baseline loss reduction.
Write raw scalar logs, fitting scores, gate trajectories and gate checkpoints;
no validation/test examples or independent-gate training are used.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from fit import gate_state
from transformers import TrainerCallback, set_seed

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_partition
from gate_training import GateTrainer, RunConfig
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, build_proposal


class Budget(TrainerCallback):
    def __init__(self, started):
        self.started, self.attempted = started, 0

    def check(self):
        if time.monotonic() - self.started >= 1200:
            raise RuntimeError("1200-second learning-rate diagnostic budget exhausted")

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.check()
        if self.attempted >= 600:
            raise RuntimeError("600-update learning-rate diagnostic budget exhausted")
        self.attempted += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--factor-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("Expose physical GPU 0 only")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    directory = Path(__file__).resolve().parent
    baseline = json.loads((directory / "fitting/report.json").read_text())
    verification = json.loads((directory / "gpu-verification.json").read_text())
    if (
        ge.file_digest(args.factor_checkpoint)
        != verification["precision_diagnostic"]["factor_checkpoint_sha256"]
    ):
        raise ValueError("Expected original FP32 factors")
    if not json.loads((directory / "numerical-acceptance.json").read_text())[
        "accepted_for_task_fitting"
    ]:
        raise ValueError("Documented numerical acceptance required")
    proposal = build_proposal()
    if proposal["data"] != baseline["data"]:
        raise ValueError("Baseline fitting identities mismatch")
    examples = load_partition(MANIFEST, args.dataset, "diagnostics")
    if [row["example_id"] for row in examples] != proposal["data"]["example_ids"]:
        raise ValueError("Fitting IDs/order mismatch")
    previous = baseline["formulations"]["cutoff"]
    loss_key = "token_mean_answer_loss"
    initial_loss = previous["evaluations"][0]["metrics"][loss_key]
    baseline_gain = initial_loss - previous["evaluations"][-1]["metrics"][loss_key]
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    budget = Budget(started)
    report = {
        "status": "running",
        "data": proposal["data"],
        "model": proposal["model"],
        "baseline_report_sha256": ge.file_digest(directory / "fitting/report.json"),
        "entry_sha256": ge.file_digest(__file__),
        "source_sha256": {
            name: ge.file_digest(Path(qg.__file__).with_name(name))
            for name in (
                "gate_training.py",
                "gate_evaluation.py",
                "qwen_gates.py",
                "task_learning.py",
            )
        }
        | {"fit.py": ge.file_digest(directory / "fit.py")},
        "rates_planned": [0.03, 0.1, 0.3],
        "baseline_learning_rate": 0.01,
        "baseline_loss_reduction": baseline_gain,
        "budget_seconds": 1200,
        "budget_updates": 600,
        "automatic_retries": 0,
        "stop_rule": "First completed trial with >=2x baseline loss reduction and final loss no higher than step 150; finite gradients/updates and unchanged frozen state required.",
        "selected_rate": None,
        "test_evaluated": False,
        "trials": {},
    }

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        report["attempted_updates"] = budget.attempted
        ge.write_json(args.output / "report.json", report)

    handle = None
    try:
        set_seed(11)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").eval().requires_grad_(False)
        source_before = frozen_digest(model)
        handle = qg.load_gates(
            model, torch.load(args.factor_checkpoint, weights_only=True, map_location="cpu")
        )
        artifacts = handle.factor_artifacts()
        handle.restore()
        handle = None
        collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
        target = proposal["runs"][1]["targets"][0]
        for rate in report["rates_planned"]:
            budget.check()
            key = f"lr-{rate:g}"
            output = args.output / key
            output.mkdir()
            set_seed(11)
            handle = qg.apply_gates(model, [qg.GateTarget(**target)], factor_artifacts=artifacts)
            before = frozen_digest(model)
            handle.save(output / "initial-gates.pt")
            config = replace(RunConfig(**previous["config"]), learning_rate=rate)
            item = report["trials"][key] = {
                "learning_rate": rate,
                "config": config.__dict__,
                "target_manifest": handle.manifest,
                "evaluations": [],
                "gate_trajectory": [],
                "frozen_sha256_before": before,
            }
            trainer = GateTrainer(
                handle=handle,
                run_config=config,
                train_dataset=examples,
                data_collator=collator,
                output_dir=output,
                callbacks=[budget],
                metadata={
                    "data": proposal["data"],
                    "held_out_selection": False,
                    "baseline_report_sha256": report["baseline_report_sha256"],
                },
            )

            def evaluate(
                live_model, step, *, trainer=trainer, output=output, item=item, before=before
            ):
                budget.check()
                result = ge.evaluate_partition(
                    live_model,
                    tokenizer,
                    manifest_path=MANIFEST,
                    dataset_path=args.dataset,
                    partition="diagnostics",
                    output_dir=output / "fitting" / f"step-{step}",
                    method="learned",
                    handle=trainer.handle,
                    batch_size=1,
                )
                if result["metadata"]["example_ids"] != proposal["data"]["example_ids"]:
                    raise RuntimeError("Scoring changed IDs/order")
                metrics = result["metrics"]
                if step == 0 and abs(metrics[loss_key] - initial_loss) > 1e-7:
                    raise RuntimeError("Trial initial loss differs from baseline")
                item["evaluations"].append({"step": step, "metrics": metrics})
                item["gate_trajectory"].append({"step": step, **gate_state(trainer.handle)})
                if frozen_digest(live_model) != before:
                    raise RuntimeError("Frozen model state changed")
                save()
                print(
                    f"lr={item['learning_rate']} step={step} CE={metrics[loss_key]} "
                    f"accuracy={metrics['primary_accuracy']}",
                    flush=True,
                )
                if metrics[loss_key] > initial_loss + 0.5:
                    raise RuntimeError("Substantial loss divergence; stop diagnostic")
                return {key: metrics[key] for key in ("primary_accuracy", loss_key)}

            trainer.validation_hook = evaluate
            trainer.validate()
            trainer.train()
            handle = trainer.handle
            handle.save(output / "final-gates.pt")
            item["steps"] = trainer.state.global_step
            item["frozen_sha256_after"] = frozen_digest(model)
            item["frozen_unchanged"] = item["frozen_sha256_after"] == before
            item["loss_reduction"] = initial_loss - item["evaluations"][-1]["metrics"][loss_key]
            item["gain_relative_to_baseline"] = item["loss_reduction"] / baseline_gain
            item["stable_last_50_steps"] = (
                item["evaluations"][-1]["metrics"][loss_key]
                <= item["evaluations"][-3]["metrics"][loss_key]
            )
            if item["steps"] != 200 or not item["frozen_unchanged"]:
                raise RuntimeError("Step count or frozen-state verification failed")
            handle.restore()
            handle = None
            if item["gain_relative_to_baseline"] >= 2 and item["stable_last_50_steps"]:
                report["selected_rate"] = rate
                save()
                break
            save()
        report["source_frozen_unchanged"] = frozen_digest(model) == source_before
        if not report["source_frozen_unchanged"]:
            raise RuntimeError("Restored source changed")
        budget.check()
        report["status"] = "completed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if handle is not None:
            handle.restore()
        save()


if __name__ == "__main__":
    main()
