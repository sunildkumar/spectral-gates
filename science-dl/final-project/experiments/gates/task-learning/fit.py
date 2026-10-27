"""Fit two spectral gate families on the fixed 24 CounterFact fitting examples.

Reuse the original FP32 factors whose reconstruction discrepancies have been
measured and accepted under the documented numerical-fidelity policy. Run each
declared 200-step configuration once, evaluating the same fitting examples at
step zero and every 25 steps. Preserve metrics, gate trajectories, resumable
gate-only checkpoints and frozen-state hashes in a new local output directory.
The fitting callback never evaluates validation or test partitions; its scores
are diagnostics, including the runner's selected snapshot, not held-out results.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from transformers import TrainerCallback, set_seed

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_partition
from gate_training import GateTrainer, RunConfig
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, TARGET_PATH, build_proposal


def gate_state(handle):
    module = handle.gated_modules()[TARGET_PATH]
    return {
        "gates": module.gates.detach().cpu().tolist(),
        "gate_logits": module.gate_logits.detach().cpu().tolist(),
        "cutoff": float(module.cutoff.detach()) if module.formulation == "cutoff" else None,
    }


class Budget(TrainerCallback):
    def __init__(self, started):
        self.started, self.attempted = started, 0

    def check(self):
        if time.monotonic() - self.started >= 3400:
            raise RuntimeError("Combined 3400-second task-fitting budget exhausted")

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.check()
        if self.attempted >= 400:
            raise RuntimeError("Combined 400-update task-fitting budget exhausted")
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
    archive = json.loads(Path(__file__).with_name("gpu-verification.json").read_text())
    if (
        ge.file_digest(args.factor_checkpoint)
        != archive["precision_diagnostic"]["factor_checkpoint_sha256"]
    ):
        raise ValueError("Expected the exact original FP32 factor checkpoint")
    acceptance_path = Path(__file__).with_name("numerical-acceptance.json")
    acceptance = json.loads(acceptance_path.read_text())
    if not acceptance["accepted_for_task_fitting"]:
        raise ValueError("Documented numerical acceptance is required")
    proposal = build_proposal()
    if proposal["data"] != archive["fidelity"]["data"]:
        raise ValueError("Fitting must use the measured diagnostic inputs")
    examples = load_partition(MANIFEST, args.dataset, "diagnostics")
    if [row["example_id"] for row in examples] != proposal["data"]["example_ids"]:
        raise ValueError("Diagnostic IDs/order mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    budget = Budget(started)
    report = {
        "status": "running",
        "model": proposal["model"],
        "data": proposal["data"],
        "proposal": proposal,
        "entry_sha256": ge.file_digest(__file__),
        "source_sha256": {
            name: ge.file_digest(Path(qg.__file__).with_name(name))
            for name in (
                "gate_training.py",
                "gate_evaluation.py",
                "qwen_gates.py",
                "task_learning.py",
            )
        },
        "acceptance_sha256": ge.file_digest(acceptance_path),
        "original_strict_fidelity_passed": archive["summary"]["required_fidelity_passed"],
        "accepted_numerical_fidelity": True,
        "physical_gpu": 0,
        "budget_seconds": 3400,
        "budget_updates": 400,
        "automatic_retries": 0,
        "test_evaluated": False,
        "evaluation_partition": "diagnostics",
        "formulations": {},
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
        if handle.module_paths != [TARGET_PATH]:
            raise ValueError("Expected only layer-26 down_proj")
        provenance = artifacts[TARGET_PATH]["provenance"]
        if provenance["spectrum_scale"] != 1 or provenance.get("diagnostic_only", False):
            raise ValueError("Expected original unscaled production FP32 factors")
        handle.restore()
        handle = None
        collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
        for run in proposal["runs"]:
            budget.check()
            name = run["formulation"]
            output = args.output / name
            output.mkdir()
            set_seed(11)
            handle = qg.apply_gates(
                model,
                [qg.GateTarget(**target) for target in run["targets"]],
                factor_artifacts=artifacts,
            )
            before = frozen_digest(model)
            handle.save(output / "initial-gates.pt")
            item = report["formulations"][name] = {
                "config": run["run"],
                "target_manifest": handle.manifest,
                "evaluations": [],
                "gate_trajectory": [],
                "frozen_sha256_before": before,
            }
            trainer = GateTrainer(
                handle=handle,
                run_config=RunConfig(**run["run"]),
                train_dataset=examples,
                data_collator=collator,
                output_dir=output,
                callbacks=[budget],
                metadata={
                    "data": proposal["data"],
                    "tokenization": collator.tokenization_metadata(),
                    "scoring_partition": "diagnostics",
                    "held_out_selection": False,
                    "numerical_acceptance_sha256": report["acceptance_sha256"],
                },
            )

            def evaluate(
                live_model,
                step,
                *,
                output=output,
                trainer=trainer,
                item=item,
                before=before,
                name=name,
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
                    raise RuntimeError("Scoring changed fitting IDs/order")
                item["evaluations"].append({"step": step, "metrics": result["metrics"]})
                item["gate_trajectory"].append({"step": step, **gate_state(trainer.handle)})
                if frozen_digest(live_model) != before:
                    raise RuntimeError("Frozen model state changed")
                save()
                print(f"{name} step {step}: {result['metrics']}", flush=True)
                return {
                    key: result["metrics"][key]
                    for key in ("primary_accuracy", "token_mean_answer_loss")
                }

            trainer.validation_hook = evaluate
            trainer.validate()
            trainer.train()
            handle = trainer.handle
            handle.save(output / "final-gates.pt")
            item["steps"] = trainer.state.global_step
            item["examples_seen"] = trainer.committed_examples
            item["last_record"] = trainer.last_record
            item["frozen_sha256_after"] = frozen_digest(model)
            item["frozen_unchanged"] = item["frozen_sha256_after"] == before
            item["selected_fitting_snapshot"] = trainer.selection
            initial, final = item["gate_trajectory"][0], item["gate_trajectory"][-1]
            item["gate_logit_update_norm"] = float(
                (torch.tensor(final["gate_logits"]) - torch.tensor(initial["gate_logits"])).norm()
            )
            if item["steps"] != 200 or not item["frozen_unchanged"]:
                raise RuntimeError("Step budget or frozen-state verification failed")
            if not item["gate_logit_update_norm"] > 0:
                raise RuntimeError("No gate updates")
            handle.restore()
            handle = None
            save()
        report["source_frozen_unchanged"] = frozen_digest(model) == source_before
        if not report["source_frozen_unchanged"]:
            raise RuntimeError("Restored source state changed")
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
