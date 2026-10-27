"""Fit either spectral-gate formulation on a complete CounterFact partition.

Configure one or several MLP targets and reuse the shared Trainer, answer-only collator,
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
from contextlib import ExitStack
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
from experiment_tracking import log_gate_profiles, start_tracking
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
                    "experiment_tracking.py",
                )
            ),
            *(
                directory / name
                for name in (
                    "full_fitting.py",
                    "fit_full_cutoff.py",
                    "scan_cutoff_full.py",
                    "combine_interventions.py",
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
    states = {path: module_state(module) for path, module in handle.gated_modules().items()}
    return next(iter(states.values())) if len(states) == 1 else {"targets": states}


def module_state(module):
    """Capture one gate tensor without averaging or reordering its components."""
    return {
        "gates": module.gates.detach().cpu().tolist(),
        "gate_logits": module.gate_logits.detach().cpu().tolist(),
        "cutoff": float(module.cutoff.detach()) if module.formulation == "cutoff" else None,
    }


def target_configuration(args):
    """Normalize legacy single-target arguments or a declared list of matrix fits."""
    if args.targets:
        entries = json.loads(args.targets.read_text())
        if not isinstance(entries, list) or not entries:
            raise ValueError("Targets must be a nonempty configuration list")
        targets, sources = [], []
        for entry in entries:
            fields = dict(entry)
            checkpoint = Path(fields.pop("factor_checkpoint"))
            path = fields.pop("module_path")
            parts = path.split(".")
            if len(parts) != 5 or parts[:2] != ["model", "layers"] or parts[3] != "mlp":
                raise ValueError("Expected a canonical Qwen MLP matrix path")
            target = qg.GateTarget(layer=int(parts[2]), projection=parts[4], **fields)
            targets.append(target)
            sources.append((path, checkpoint))
        if len({path for path, _ in sources}) != len(sources):
            raise ValueError("Duplicate matrix targets")
        return targets, sources
    if any(
        value is None
        for value in (args.layer, args.projection, args.factor_checkpoint, args.verification)
    ):
        raise ValueError("Supply --targets or the complete single-target arguments")
    settings = (
        {"initial_gates": 0.9}
        if args.formulation == "independent"
        else {"initial_cutoff": 922.5, "temperature": 32}
    )
    return [qg.GateTarget(args.layer, args.projection, args.formulation, **settings)], [
        (f"model.layers.{args.layer}.mlp.{args.projection}", args.factor_checkpoint)
    ]


def install_configured(model, targets, sources):
    """Reuse saved original factors, discarding every source's learned gate values."""
    artifacts = {}
    for path, checkpoint in sources:
        handle = qg.load_gates(model, torch.load(checkpoint, map_location="cpu", weights_only=True))
        try:
            if handle.module_paths != [path]:
                raise ValueError("Factor source must select exactly its configured target")
            artifact = handle.factor_artifacts()[path]
            provenance = artifact["provenance"]
            if provenance["spectrum_scale"] != 1 or provenance.get("diagnostic_only", False):
                raise ValueError("Only original, unscaled production factors are allowed")
            artifacts[path] = artifact
        finally:
            handle.restore()
    return qg.apply_gates(model, targets, factor_artifacts=artifacts)


def score_conditional(handle, tokenizer, dataset, output):
    """Measure each learned gate alone with open factors and dense restoration.

    Opening the other target retains its SVD numerical floor. Restoring its
    original dense module removes that floor. Neither control refits any gates.
    """
    model = handle.model
    modules = handle.gated_modules()
    results = {}
    for retained in modules:
        results[retained] = {}
        with ExitStack() as stack:
            for path, module in modules.items():
                if path != retained:
                    stack.enter_context(module.all_open())
            results[retained]["other_all_open"] = score(
                model,
                tokenizer,
                dataset,
                output / retained / "other-all-open",
                "learned",
                handle=handle,
            )
        removed = [path for path in modules if path != retained]
        try:
            for path in removed:
                qg._replace_module(model, path, handle.originals[path])
            # Scorer metadata must describe the actual installed intervention.
            remaining = {path: module for path, module in modules.items() if path == retained}
            from types import SimpleNamespace

            single = SimpleNamespace(
                model=model,
                module_paths=[retained],
                manifest=handle.manifest
                | {
                    "module_paths": [retained],
                    "targets": [
                        entry
                        for entry in handle.manifest["targets"]
                        if entry["module_path"] == retained
                    ],
                    "trainable_gate_parameters": remaining[retained].gate_logits.numel(),
                },
                gated_modules=lambda remaining=remaining: remaining,
                gate_parameters=lambda retained=retained, remaining=remaining: [
                    (f"{retained}.gate_logits", remaining[retained].gate_logits)
                ],
            )
            results[retained]["other_original_dense"] = score(
                model,
                tokenizer,
                dataset,
                output / retained / "other-original-dense",
                "learned",
                handle=single,
            )
        finally:
            for path in removed:
                qg._replace_module(model, path, modules[path])
    return results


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
    parser.add_argument("--factor-checkpoint", type=Path)
    parser.add_argument("--verification", type=Path)
    parser.add_argument(
        "--targets", type=Path, help="JSON list of target settings and factor sources"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int)
    parser.add_argument("--projection", choices=qg.PROJECTIONS)
    parser.add_argument("--formulation", choices=("independent", "cutoff"), required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--wandb-project", default="qwen-spectral-gates")
    parser.add_argument("--wandb-group", default="ticket015-joint-two-matrix")
    parser.add_argument("--wandb-name")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    args = parser.parse_args()
    if args.max_steps < 300 or args.max_steps % 100:
        parser.error("--max-steps must be at least 300 and a multiple of 100")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        parser.error("GPU selection differs from CUDA_VISIBLE_DEVICES")
    runtime()
    examples, data = data_identity(args.dataset)
    targets, sources = target_configuration(args)
    if any(target.formulation != args.formulation for target in targets):
        raise ValueError("All configured targets must use the declared formulation")
    target_paths = [path for path, _ in sources]
    target_path = target_paths[0] if len(target_paths) == 1 else None
    if not args.targets:
        verification = json.loads(args.verification.read_text())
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
        "target_paths": target_paths,
        "targets": [asdict(target) for target in targets],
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
        "factor_checkpoint": str(sources[0][1].resolve()) if len(sources) == 1 else None,
        "factor_sources": {
            path: {"path": str(checkpoint.resolve()), "sha256": ge.file_digest(checkpoint)}
            for path, checkpoint in sources
        },
        "factor_checkpoint_sha256": ge.file_digest(sources[0][1]) if len(sources) == 1 else None,
        "verification_sha256": ge.file_digest(args.verification) if args.verification else None,
        "source_sha256": source_hashes(),
        "test_evaluated": False,
        "evaluations": [],
        "software": {
            name: version(name) for name in ("torch", "transformers", "accelerate", "wandb")
        }
        | {"python": platform.python_version(), "cuda": torch.version.cuda},
        "artifact_directory": str(args.output.resolve()),
    }

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(args.output / "report.json", report)

    handle = None
    tracking = None
    try:
        tracking = start_tracking(
            {
                key: report[key]
                for key in (
                    "model",
                    "data",
                    "config",
                    "targets",
                    "factor_sources",
                    "source_sha256",
                    "software",
                    "objective",
                    "regularization",
                    "checkpoint_selection_partition",
                    "plateau_min_steps",
                    "plateau_intervals",
                    "plateau_min_delta",
                )
            },
            args.output,
            project=args.wandb_project,
            name=args.wandb_name or f"joint-{args.formulation}",
            group=args.wandb_group,
            mode=args.wandb_mode,
        )
        report["tracking"] = {"id": tracking.id, "url": tracking.url, "mode": args.wandb_mode}
        save()
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").eval().requires_grad_(False)
        source_before = frozen_digest(model)
        handle = install_configured(model, targets, sources)
        if args.targets:
            from combine_interventions import numerical_controls

            from gate_data import load_manifest

            manifest = load_manifest(MANIFEST)
            by_id = {row["example_id"]: row for row in examples}
            diagnostic = [by_id[key] for key in manifest["diagnostics_example_ids"]]
            numerical = args.output / "numerical-controls"
            numerical.mkdir()
            report["numerical_acceptance"] = numerical_controls(
                handle, tokenizer, diagnostic, numerical
            )
            save()
            if not all(report["numerical_acceptance"]["checks"].values()):
                raise RuntimeError("Joint numerical controls failed; inspect raw evidence")
        report["initialization"] = [asdict(target) for target in targets]
        report["target_manifest"] = handle.manifest
        report["trainable_parameters"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        expected = sum(module.gate_logits.numel() for module in handle.gated_modules().values())
        if report["trainable_parameters"] != expected:
            raise RuntimeError("Unexpected trainable parameters")
        before = frozen_digest(model)
        report["frozen_sha256_before"] = before
        handle.save(args.output / "initial-gates.pt")
        log_gate_profiles(tracking, handle, "initial", 0)
        collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
        batches = batches_in_order(examples, collator)
        trainer = GateTrainer(
            handle=handle,
            run_config=config,
            train_dataset=examples,
            data_collator=collator,
            output_dir=args.output,
            metadata={"data": data, "evaluation_partition": "fitting", "held_out_selection": False},
            metric_sink=tracking.log,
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
        optimized = {
            id(parameter)
            for group in trainer.optimizer.param_groups
            for parameter in group["params"]
        }
        declared = dict(handle.gate_parameters())
        report["optimized_parameter_names"] = [
            name for name, parameter in declared.items() if id(parameter) in optimized
        ]
        report["optimizer_only_declared_gates"] = optimized == {
            id(parameter) for parameter in declared.values()
        }
        if not report["optimizer_only_declared_gates"]:
            raise RuntimeError("Optimizer membership differs from declared gate tensors")
        report.setdefault("stop_reason", "update_budget")
        report["training_elapsed_seconds"] = time.monotonic() - started
        report["final_gate_state"] = gate_state(handle)
        log_gate_profiles(tracking, handle, "final", report["steps"])
        handle.restore()
        handle = qg.load_gates(
            model,
            torch.load(
                args.output / "best-fitting-gates.pt", map_location="cpu", weights_only=True
            ),
        )
        report["selected_gate_state"] = gate_state(handle)
        log_gate_profiles(tracking, handle, "selected", report["best_fitting"]["step"])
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
        if len(targets) > 1:
            report["conditional_scores"] = score_conditional(
                handle, tokenizer, args.dataset, args.output / "conditional"
            )
            tracking.summary.update(
                {
                    f"conditional/{path}/{control}/{partition}/{metric}": value
                    for path, controls in report["conditional_scores"].items()
                    for control, partitions in controls.items()
                    for partition, result in partitions.items()
                    for metric, value in result["metrics"].items()
                    if isinstance(value, (int, float))
                }
            )
        tracking.summary.update(
            {
                "selected_step": report["best_fitting"]["step"],
                "selected_fitting_CE": report["best_fitting"]["fitting_CE"],
                "stop_reason": report["stop_reason"],
                "training_examples_seen": report["examples_seen"],
                "training_input_tokens": report["training_input_tokens"],
                "training_answer_tokens": report["training_answer_tokens"],
                "training_elapsed_seconds": report["training_elapsed_seconds"],
                **{
                    f"selected/{partition}/{key}": value
                    for partition, result in report["scores"].items()
                    for key, value in result["metrics"].items()
                    if isinstance(value, (float, int))
                },
            }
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
        if tracking is not None:
            tracking.summary.update(
                {
                    "status": report["status"],
                    "elapsed_seconds": report["elapsed_seconds"],
                    "peak_allocated_bytes": report["peak_allocated_bytes"],
                    "peak_reserved_bytes": report["peak_reserved_bytes"],
                }
            )
            tracking.finish(exit_code=0 if report["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
