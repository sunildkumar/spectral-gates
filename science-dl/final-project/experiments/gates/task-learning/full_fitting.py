"""Fit either spectral-gate formulation on a complete CounterFact partition.

Configure one MLP target and reuse the shared Trainer, answer-only collator,
ordered full-loss batches and greedy scorer. Select checkpoints by full-fitting
loss before any validation scoring. Original factor checkpoints and a matching
fidelity decision bind every run to its frozen basis; large artifacts live in
the caller's output directory. Historical layer-specific drivers remain intact
to preserve their executed-source identities.
"""

import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from fit_full_cutoff import full_loss
from scan_cutoff_full import batches_in_order
from transformers import set_seed

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_partition
from gate_training import GateTrainer, RunConfig
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, MANIFEST_SHA256


def write_json(path, value):
    """Write readable objects with complete numeric vectors on single lines."""

    def encode(item, depth=0):
        indent = "  " * depth
        if isinstance(item, dict) and item:
            return (
                "{\n"
                + ",\n".join(
                    f"{indent}  {json.dumps(key)}: {encode(val, depth + 1)}"
                    for key, val in item.items()
                )
                + "\n"
                + indent
                + "}"
            )
        if isinstance(item, list) and item and any(isinstance(v, dict) for v in item):
            return (
                "[\n"
                + ",\n".join(f"{indent}  {encode(val, depth + 1)}" for val in item)
                + "\n"
                + indent
                + "]"
            )
        return json.dumps(item, allow_nan=False)

    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encode(value) + "\n")
    temporary.replace(path)


class StepBudget:
    """Supply the full-loss helper's check interface without a wall-clock cap."""

    def check(self):
        pass


def runtime():
    """Enable the established deterministic FP32 execution protocol."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1"):
        raise ValueError("Expose exactly one physical GPU (0 or 1)")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before startup")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA device must be visible")
    set_seed(11)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def source_hashes():
    """Identify all shared code used by fitting, factor loading and scoring."""
    project = Path(qg.__file__).parent
    directory = Path(__file__).parent
    return {
        str(path.relative_to(project)): ge.file_digest(path)
        for path in [
            *(
                project / name
                for name in (
                    "gate_training.py",
                    "gate_data.py",
                    "qwen_gates.py",
                    "spectral_gating.py",
                    "gate_evaluation.py",
                    "qwen_recovery.py",
                    "task_learning.py",
                )
            ),
            *(
                directory / name
                for name in (
                    "full_fitting.py",
                    "fit_full_cutoff.py",
                    "scan_cutoff_full.py",
                )
            ),
        ]
    }


def data_identity(dataset):
    """Validate the immutable manifest and load its entire ordered fitting set."""
    if ge.file_digest(MANIFEST) != MANIFEST_SHA256:
        raise ValueError("The pinned CounterFact manifest changed")
    manifest = json.loads(MANIFEST.read_text())
    examples = load_partition(MANIFEST, dataset, "fitting")
    ids = [row["example_id"] for row in examples]
    if ids != manifest["partition_example_ids"]["fitting"] or len(ids) != 10518:
        raise ValueError("Expected all 10,518 fitting IDs in manifest order")
    return examples, {
        "manifest_sha256": ge.file_digest(MANIFEST),
        "dataset_sha256": ge.file_digest(dataset),
        "ordered_example_ids_sha256": ge.content_digest(ids),
        "examples": len(ids),
        "facts": len({str(row["fact_id"]) for row in examples}),
        "partition": "fitting",
        "answer_tokens": 10662,
    }


def gate_state(handle):
    """Return every selected component in its saved singular-vector order."""
    if len(handle.module_paths) != 1:
        raise ValueError("This fitting experiment requires exactly one target")
    module = next(iter(handle.gated_modules().values()))
    return {
        "gates": module.gates.detach().cpu().tolist(),
        "gate_logits": module.gate_logits.detach().cpu().tolist(),
        "cutoff": float(module.cutoff.detach()) if module.formulation == "cutoff" else None,
    }


def score(model, tokenizer, dataset, output, method, *, handle=None, laser=None):
    """Score fitting and validation with the same scorer and batch settings."""
    results = {}
    for partition in ("fitting", "validation"):
        result = ge.evaluate_partition(
            model,
            tokenizer,
            manifest_path=MANIFEST,
            dataset_path=dataset,
            partition=partition,
            output_dir=output / partition,
            method=method,
            handle=handle,
            laser=laser,
            batch_size=16,
        )
        metadata = dict(result["metadata"])
        metadata.pop("example_ids")
        results[partition] = {
            "metrics": result["metrics"],
            "metadata": metadata,
            "correct": sum(row["correct"] for row in result["rows"]),
            "rows_sha256": ge.file_digest(output / partition / "examples.jsonl"),
            "used_for_selection": False,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--factor-checkpoint", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--projection", choices=qg.PROJECTIONS, required=True)
    parser.add_argument("--formulation", choices=("independent", "cutoff"), required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--max-steps", type=int, default=1000)
    args = parser.parse_args()
    if args.max_steps < 300 or args.max_steps % 100:
        parser.error("--max-steps must be at least 300 and a multiple of 100")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        parser.error("GPU selection differs from CUDA_VISIBLE_DEVICES")
    runtime()
    examples, data = data_identity(args.dataset)
    verification = json.loads(args.verification.read_text())
    target_path = f"model.layers.{args.layer}.mlp.{args.projection}"
    if (
        not verification["accepted_for_task_fitting"]
        or verification["target_path"] != target_path
        or verification["factor_checkpoint_sha256"] != ge.file_digest(args.factor_checkpoint)
        or verification["data"] != data
    ):
        raise ValueError("Fidelity decision, factors, target and data must match")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    config = RunConfig(
        initialization_seed=11,
        training_seed=13,
        shuffle_seed=17,
        learning_rate=0.3,
        scheduler="cosine",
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
    report = {
        "status": "running",
        "target_path": target_path,
        "formulation": args.formulation,
        "model": {"name": qg.MODEL, "revision": qg.REVISION},
        "data": data,
        "config": asdict(config),
        "physical_gpu": int(args.physical_gpu),
        "budget_updates": args.max_steps,
        "wall_clock_cap": None,
        "objective": "answer_cross_entropy",
        "regularization": None,
        "stopping_partition": "fitting",
        "checkpoint_selection_partition": "fitting",
        "plateau_min_steps": 300,
        "plateau_intervals": 3,
        "plateau_min_delta": 0.0001,
        "factor_checkpoint": str(args.factor_checkpoint.resolve()),
        "factor_checkpoint_sha256": ge.file_digest(args.factor_checkpoint),
        "verification_sha256": ge.file_digest(args.verification),
        "source_sha256": source_hashes(),
        "test_evaluated": False,
        "evaluations": [],
        "software": {name: version(name) for name in ("torch", "transformers", "accelerate")}
        | {"python": platform.python_version(), "cuda": torch.version.cuda},
        "artifact_directory": str(args.output.resolve()),
    }

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(args.output / "report.json", report)

    handle = None
    try:
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").eval().requires_grad_(False)
        source_before = frozen_digest(model)
        handle = qg.load_gates(
            model, torch.load(args.factor_checkpoint, map_location="cpu", weights_only=True)
        )
        if handle.module_paths != [target_path]:
            raise ValueError("Factor checkpoint selects an unexpected target")
        artifacts = handle.factor_artifacts()
        provenance = artifacts[target_path]["provenance"]
        if provenance["spectrum_scale"] != 1 or provenance.get("diagnostic_only", False):
            raise ValueError("Only original, unscaled production factors are allowed")
        rank = len(artifacts[target_path]["state_dict"]["s"])
        handle.restore()
        settings = (
            {"initial_gates": 0.9}
            if args.formulation == "independent"
            else {"initial_cutoff": 0.9 * (rank + 1), "temperature": 32}
        )
        handle = qg.apply_gates(
            model,
            [qg.GateTarget(args.layer, args.projection, args.formulation, **settings)],
            factor_artifacts=artifacts,
        )
        report["initialization"] = settings
        report["target_manifest"] = handle.manifest
        report["trainable_parameters"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        expected = rank if args.formulation == "independent" else 1
        if report["trainable_parameters"] != expected:
            raise RuntimeError("Unexpected trainable parameters")
        before = frozen_digest(model)
        report["frozen_sha256_before"] = before
        handle.save(args.output / "initial-gates.pt")
        collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
        batches = batches_in_order(examples, collator)
        trainer = GateTrainer(
            handle=handle,
            run_config=config,
            train_dataset=examples,
            data_collator=collator,
            output_dir=args.output,
            metadata={"data": data, "evaluation_partition": "fitting", "held_out_selection": False},
        )

        def evaluate_fitting(live_model, step):
            ce, tokens = full_loss(live_model, batches, StepBudget())
            if not math.isfinite(ce) or tokens != data["answer_tokens"]:
                raise RuntimeError("Nonfinite loss or incomplete answer-token coverage")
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
                improvement = (
                    min(p["fitting_CE"] for p in history[:-3])
                    - report["best_fitting"]["fitting_CE"]
                )
                report["improvement_over_last_three_intervals"] = improvement
                if improvement < report["plateau_min_delta"]:
                    report["stop_reason"] = "fitting_loss_plateau"
                    trainer.control.should_training_stop = True
            save()
            print(f"{args.formulation} step={step} CE={ce:.9f}", flush=True)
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
        report["unique_fitting_examples_seen"] = len(set(trainer.data_trace))
        report["all_fitting_examples_seen"] = set(trainer.data_trace) == {
            row["example_id"] for row in examples
        }
        report["training_input_tokens"] = trainer.input_tokens
        report["training_answer_tokens"] = trainer.answer_tokens
        report.setdefault("stop_reason", "update_budget")
        report["training_elapsed_seconds"] = time.monotonic() - started
        report["final_gate_state"] = gate_state(handle)
        handle.restore()
        handle = qg.load_gates(
            model,
            torch.load(
                args.output / "best-fitting-gates.pt", map_location="cpu", weights_only=True
            ),
        )
        report["selected_gate_state"] = gate_state(handle)
        report["selected_frozen_unchanged"] = frozen_digest(model) == before
        reproduced, _ = full_loss(model, batches, StepBudget())
        report["selected_reload_fitting_CE"] = reproduced
        report["selected_reload_error"] = abs(reproduced - report["best_fitting"]["fitting_CE"])
        if report["selected_reload_error"] > 1e-6 or not report["selected_frozen_unchanged"]:
            raise RuntimeError("Selected checkpoint does not reproduce its fitting behavior")
        save()
        report["scores"] = score(
            model, tokenizer, args.dataset, args.output / "selected", "learned", handle=handle
        )
        report["frozen_unchanged"] = frozen_digest(model) == before
        handle.restore()
        handle = None
        report["source_frozen_unchanged"] = frozen_digest(model) == source_before
        if not all(
            report[key]
            for key in ("all_fitting_examples_seen", "frozen_unchanged", "source_frozen_unchanged")
        ):
            raise RuntimeError("Required coverage or frozen-state verification failed")
        report["checkpoint_sha256"] = {
            name: ge.file_digest(args.output / name)
            for name in ("initial-gates.pt", "best-fitting-gates.pt", "final-gates.pt")
        }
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
