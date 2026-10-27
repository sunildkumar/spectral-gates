"""Optimize independent spectral gates on the complete CounterFact fitting split.

Train 1,024 gate logits for layer-26 down_proj using answer-only cross entropy,
fixed original FP32 SVD factors and a frozen backbone. Measure full-fitting loss
every 100 updates, retain the best fitting checkpoint, and stop at a declared
fitting-loss plateau or update budget. Score the best checkpoint on validation
only after training. Save source/data provenance, gate trajectories, resumable
checkpoints and exact frozen-state checks; never evaluate the final test split.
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
from fit_full_cutoff import Budget, full_loss
from scan_cutoff_full import batches_in_order
from transformers import set_seed

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_partition
from gate_training import GateTrainer, RunConfig
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, TARGET_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--factor-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--scheduler", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--initial-gates", type=float, default=0.9)
    parser.add_argument("--initialization-checkpoint", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    if not 300 <= args.max_steps <= 1000:
        parser.error("Use between 300 and 1,000 updates per experiment")
    if not 0 < args.initial_gates < 1:
        parser.error("Initial gates must be strictly inside (0, 1)")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("Expose physical GPU 0 only")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    directory = Path(__file__).resolve().parent
    scan_path = directory / "cutoff-landscape-full/report.json"
    scan = json.loads(scan_path.read_text())
    cutoff_path = directory / "full-cutoff-fit/report.json"
    cutoff = json.loads(cutoff_path.read_text())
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
    if cutoff["data"] != scan["data"] or not cutoff["goal_reached"]:
        raise ValueError("Expected the completed cutoff comparison on the same fitting split")
    config = RunConfig(
        initialization_seed=11,
        training_seed=13,
        shuffle_seed=17,
        learning_rate=args.learning_rate,
        scheduler=args.scheduler,
        microbatch_size=8,
        accumulation_steps=16,
        max_steps=args.max_steps,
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
        "formulation": "independent",
        "data": scan["data"],
        "model": scan["model"],
        "config": asdict(config),
        "physical_gpu": 0,
        "budget_seconds": 7200,
        "budget_updates": args.max_steps,
        "automatic_retries": 0,
        "objective": "answer_cross_entropy",
        "singular_value_scale": 1,
        "initial_gates": args.initial_gates if args.initialization_checkpoint is None else None,
        "initialization": (
            {"method": "uniform"}
            if args.initialization_checkpoint is None
            else {
                "method": "checkpoint_gate_values_only_fresh_optimizer",
                "checkpoint_sha256": ge.file_digest(args.initialization_checkpoint),
                "checkpoint_name": args.initialization_checkpoint.name,
            }
        ),
        "trainable_parameters": 1024,
        "reference_scan_sha256": ge.file_digest(scan_path),
        "reference_cutoff_sha256": ge.file_digest(cutoff_path),
        "reference_cutoff_CE": cutoff["best_fitting"]["fitting_CE"],
        "reference_used_in_gradient_objective": False,
        "stopping_partition": "fitting",
        "checkpoint_selection_partition": "fitting",
        "plateau_intervals": 3,
        "plateau_min_delta": 0.0001,
        "plateau_min_steps": 300,
        "test_evaluated": False,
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
        | {
            name: ge.file_digest(directory / name)
            for name in ("fit.py", "fit_full_cutoff.py", "scan_cutoff_full.py")
        },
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
            [qg.GateTarget(26, "down_proj", "independent", initial_gates=args.initial_gates)],
            factor_artifacts=artifacts,
        )
        if args.initialization_checkpoint is not None:
            checkpoint = torch.load(
                args.initialization_checkpoint, map_location="cpu", weights_only=True
            )
            if set(checkpoint["targets"]) != {TARGET_PATH}:
                raise ValueError("Initialization checkpoint must contain only the selected matrix")
            saved = checkpoint["targets"][TARGET_PATH]
            module = handle.gated_modules()[TARGET_PATH]
            state = saved["state_dict"]
            for name in ("U", "s", "Vh"):
                if not torch.equal(state[name], getattr(module, name).detach().cpu()):
                    raise ValueError("Initialization checkpoint must use the original factors")
            if saved["formulation"] == "independent":
                logits = state["gate_logits"]
            elif saved["formulation"] == "cutoff":
                cutoff_value = 1025 * state["gate_logits"].sigmoid()
                gates = torch.sigmoid((cutoff_value - torch.arange(1, 1025)) / state["temperature"])
                logits = torch.logit(gates)
            else:
                raise ValueError("Unsupported initialization formulation")
            if logits.shape != (1024,) or not torch.isfinite(logits).all():
                raise ValueError("Initialization must provide 1,024 finite gate logits")
            with torch.no_grad():
                module.gate_logits.copy_(logits.to(module.gate_logits))
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if trainable != 1024:
            raise RuntimeError(f"Expected exactly 1,024 trainable logits, got {trainable}")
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
            },
        )

        def evaluate_fitting(live_model, step):
            budget.check()
            ce, tokens = full_loss(live_model, batches, budget)
            if not math.isfinite(ce) or tokens != 10662:
                raise RuntimeError("Nonfinite fitting loss or changed answer-token coverage")
            if frozen_digest(live_model) != before:
                raise RuntimeError("Frozen state changed during fitting")
            record = {
                "step": step,
                "fitting_CE": ce,
                "answer_tokens": tokens,
                "examples_seen": trainer.committed_examples,
                **gate_state(trainer.handle),
            }
            if not report["evaluations"] or ce < report["best_fitting"]["fitting_CE"]:
                trainer.handle.save(args.output / "best-fitting-gates.pt")
                report["best_fitting"] = {"step": step, "fitting_CE": ce}
            report["evaluations"].append(record)
            history = report["evaluations"]
            if step >= 300 and len(history) >= 4:
                old_best = min(p["fitting_CE"] for p in history[:-3])
                new_best = report["best_fitting"]["fitting_CE"]
                report["improvement_over_last_three_intervals"] = old_best - new_best
                if old_best - new_best < report["plateau_min_delta"]:
                    report["stop_reason"] = "fitting_loss_plateau"
                    trainer.control.should_training_stop = True
            save()
            print(
                f"INDEPENDENT FIT step={step} CE={ce:.9f} "
                f"best={report['best_fitting']['fitting_CE']:.9f}",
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
        report.setdefault("stop_reason", "update_budget")
        budget.check()
        handle.restore()
        handle = qg.load_gates(
            model,
            torch.load(
                args.output / "best-fitting-gates.pt", map_location="cpu", weights_only=True
            ),
        )
        report["evaluated_checkpoint"] = "best-fitting-gates.pt"
        report["evaluated_gate_state"] = gate_state(handle)
        if frozen_digest(model) != before:
            raise RuntimeError("Best fitting checkpoint changed frozen state")
        print("Scoring fitting-selected checkpoint on validation", flush=True)
        validation = ge.evaluate_partition(
            model,
            tokenizer,
            manifest_path=MANIFEST,
            dataset_path=args.dataset,
            partition="validation",
            output_dir=args.output / "best-validation",
            method="learned",
            handle=handle,
            batch_size=16,
        )
        report["best_validation"] = {
            "metrics": validation["metrics"],
            "metadata": validation["metadata"],
            "correct": sum(row["correct"] for row in validation["rows"]),
            "raw_rows_sha256": ge.file_digest(args.output / "best-validation/examples.jsonl"),
            "used_for_stopping_or_selection": False,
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
