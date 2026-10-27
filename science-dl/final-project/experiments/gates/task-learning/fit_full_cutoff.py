"""Learn one cutoff on every CounterFact fitting example and assess scan-level loss.

Train only the layer-26 cutoff logit from its original initialization, using
answer-only CE and the saved original FP32 SVD factors. Full-fitting evaluations
compare achieved loss with the previously measured ten-point scan; the reference
cutoff is never an optimization target or initialization. A bounded Adam/cosine
run stops after two successive full-fitting evaluations reach the declared loss
neighborhood. Save gate-only/resumable checkpoints, scalar diagnostics and the
trajectory; score validation only after training, without using it for stopping.
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from fit import gate_state
from scan_cutoff_full import batches_in_order
from transformers import TrainerCallback, set_seed

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, answer_loss, load_partition
from gate_training import GateTrainer, RunConfig
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, TARGET_PATH


class Budget(TrainerCallback):
    def __init__(self, started):
        self.started, self.attempted = started, 0

    def check(self):
        if time.monotonic() - self.started >= 7200:
            raise RuntimeError("7200-second full-fitting training limit exhausted")

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.check()
        if self.attempted >= 1000:
            raise RuntimeError("1000-update full-fitting training limit exhausted")
        self.attempted += 1


def full_loss(model, batches, budget):
    total, count = 0.0, 0
    with torch.inference_mode():
        for batch in batches:
            budget.check()
            live = {
                key: value.to("cuda:0") if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            logits = model(
                input_ids=live["input_ids"], attention_mask=live["attention_mask"], use_cache=False
            ).logits
            losses = answer_loss(logits, live)
            nlls = losses["per_example_sum"].tolist()
            lengths = losses["answer_lengths"].tolist()
            total += sum(nlls)
            count += sum(lengths)
            del logits, losses
    return total / count, count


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
    scan_path = directory / "cutoff-landscape-full/report.json"
    scan = json.loads(scan_path.read_text())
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
    manifest = json.loads(MANIFEST.read_text())
    if ge.file_digest(MANIFEST) != scan["data"]["manifest_sha256"]:
        raise ValueError("Fitting manifest differs from the reference scan")
    examples = load_partition(MANIFEST, args.dataset, "fitting")
    ids = [row["example_id"] for row in examples]
    if ids != manifest["partition_example_ids"]["fitting"] or len(ids) != 10518:
        raise ValueError("Expected all 10,518 fitting examples in manifest order")
    reference = min(scan["measurements"], key=lambda point: point["answer_cross_entropy"])
    config = RunConfig(
        initialization_seed=11,
        training_seed=13,
        shuffle_seed=17,
        learning_rate=0.3,
        scheduler="cosine",
        microbatch_size=8,
        accumulation_steps=16,
        max_steps=1000,
        optimizer="adam",
        warmup_steps=0,
        max_grad_norm=0,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        save_steps=100,
        validation_steps=100,
        logging_steps=1,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    budget = Budget(started)
    report = {
        "status": "running",
        "data": scan["data"],
        "model": scan["model"],
        "config": asdict(config),
        "physical_gpu": 0,
        "budget_seconds": 7200,
        "budget_updates": 1000,
        "automatic_retries": 0,
        "objective": "answer_cross_entropy",
        "singular_value_scale": 1,
        "temperature": 32,
        "initial_cutoff": 922.5,
        "reference_scan_sha256": ge.file_digest(scan_path),
        "best_sampled_cutoff": reference["actual_cutoff"],
        "best_sampled_CE": reference["answer_cross_entropy"],
        "loss_neighborhood_atol": 0.001,
        "target_CE": reference["answer_cross_entropy"] + 0.001,
        "consecutive_evaluations_required": 2,
        "minimum_examples_seen": len(ids),
        "reference_used_in_gradient_objective": False,
        "stopping_partition": "fitting",
        "test_evaluated": False,
        "goal_reached": False,
        "success_streak": 0,
        "evaluations": [],
        "entry_sha256": ge.file_digest(__file__),
        "source_sha256": {
            name: ge.file_digest(Path(qg.__file__).with_name(name))
            for name in (
                "gate_training.py",
                "gate_data.py",
                "qwen_gates.py",
                "spectral_gating.py",
                "gate_evaluation.py",
            )
        }
        | {name: ge.file_digest(directory / name) for name in ("fit.py", "scan_cutoff_full.py")},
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
            model, torch.load(args.factor_checkpoint, map_location="cpu", weights_only=True)
        )
        artifacts = handle.factor_artifacts()
        if handle.module_paths != [TARGET_PATH]:
            raise ValueError("Expected only layer-26 down_proj")
        provenance = artifacts[TARGET_PATH]["provenance"]
        if provenance["spectrum_scale"] != 1 or provenance.get("diagnostic_only", False):
            raise ValueError("Expected original, unscaled production factors")
        handle.restore()
        handle = qg.apply_gates(
            model,
            [qg.GateTarget(26, "down_proj", "cutoff", initial_cutoff=922.5, temperature=32)],
            factor_artifacts=artifacts,
        )
        before = frozen_digest(model)
        report["frozen_sha256_before"] = before
        report["target_manifest"] = handle.manifest
        handle.save(args.output / "initial-gates.pt")
        collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
        batches = batches_in_order(examples, collator)
        trainer = GateTrainer(
            handle=handle,
            run_config=config,
            train_dataset=examples,
            data_collator=collator,
            output_dir=args.output,
            callbacks=[budget],
            metadata={
                "data": scan["data"],
                "tokenization": collator.tokenization_metadata(),
                "evaluation_partition": "fitting",
                "held_out_selection": False,
                "reference_scan_sha256": report["reference_scan_sha256"],
            },
        )

        def evaluate_fitting(live_model, step):
            budget.check()
            ce, tokens = full_loss(live_model, batches, budget)
            if not math.isfinite(ce) or tokens != reference["answer_tokens"]:
                raise RuntimeError("Nonfinite fitting loss or changed answer-token coverage")
            state = gate_state(trainer.handle)
            if frozen_digest(live_model) != before:
                raise RuntimeError("Frozen state changed during fitting")
            if step == 0:
                expected = next(
                    point["answer_cross_entropy"]
                    for point in scan["measurements"]
                    if point["requested_cutoff"] == 922.5
                )
                report["initial_loss_parity_error"] = abs(ce - expected)
                if report["initial_loss_parity_error"] > 1e-5:
                    raise RuntimeError("Initial full-fitting loss differs from scan")
            record = {
                "step": step,
                "fitting_CE": ce,
                "answer_tokens": tokens,
                "examples_seen": trainer.committed_examples,
                **state,
            }
            if not report["evaluations"] or ce < min(
                p["fitting_CE"] for p in report["evaluations"]
            ):
                trainer.handle.save(args.output / "best-fitting-gates.pt")
                report["best_fitting"] = {
                    "step": step,
                    "fitting_CE": ce,
                    "cutoff": state["cutoff"],
                }
            report["evaluations"].append(record)
            if step > 0:
                report["success_streak"] = (
                    report["success_streak"] + 1 if ce <= report["target_CE"] else 0
                )
            if report["success_streak"] >= 2 and trainer.committed_examples >= len(examples):
                report["goal_reached"] = True
                trainer.control.should_training_stop = True
            save()
            print(
                f"FULL FIT step={step} c={state['cutoff']:.6f} CE={ce:.9f} "
                f"target={report['target_CE']:.9f} streak={report['success_streak']}",
                flush=True,
            )
            return {"fitting_cross_entropy": ce}

        trainer.validation_hook = evaluate_fitting
        trainer.validate()
        trainer.train()
        handle = trainer.handle
        if report["evaluations"][-1]["step"] != trainer.state.global_step:
            trainer.validate()
        handle.save(args.output / "final-gates.pt")
        report["steps"] = trainer.state.global_step
        report["examples_seen"] = trainer.committed_examples
        report["final_gate_state"] = gate_state(handle)
        report["last_record"] = trainer.last_record
        report["stop_reason"] = "fitting_loss_goal" if report["goal_reached"] else "update_budget"
        budget.check()
        print("Scoring final validation checkpoint", flush=True)
        validation = ge.evaluate_partition(
            model,
            tokenizer,
            manifest_path=MANIFEST,
            dataset_path=args.dataset,
            partition="validation",
            output_dir=args.output / "final-validation",
            method="learned",
            handle=handle,
            batch_size=16,
        )
        report["final_validation"] = {
            "metrics": validation["metrics"],
            "metadata": validation["metadata"],
            "correct": sum(row["correct"] for row in validation["rows"]),
            "raw_rows_sha256": ge.file_digest(args.output / "final-validation/examples.jsonl"),
            "used_for_stopping": False,
        }
        report["frozen_sha256_after"] = frozen_digest(model)
        report["frozen_unchanged"] = report["frozen_sha256_after"] == before
        handle.restore()
        handle = None
        report["source_frozen_unchanged"] = frozen_digest(model) == source_before
        if not report["frozen_unchanged"] or not report["source_frozen_unchanged"]:
            raise RuntimeError("Final frozen/source state changed")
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
