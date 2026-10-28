"""Fit fresh all-MLP gates on generic FineWeb next-token cross-entropy.

The shared Trainer owns optimization, accumulation and resume. Original ticket016
factors remain immutable shared inputs. The frozen ticket018 suite is measured
through ticket019's callback; only document-disjoint LM CE selects checkpoints
or stops training. A diagnostic profile stops early under the declared research
scheduler horizon and must be discarded before a fresh scientific run.
"""

import argparse
import json
import os
import shutil
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import torch
from transformers import TrainerCallback

sys.path.insert(0, str(Path(__file__).parent / "experiments/gates/task-learning"))
from full_fitting import (
    gate_state,
    install_configured,
    runtime,
    target_configuration,
    write_json,
)

import qwen_gates as qg
from experiment_tracking import start_tracking
from fineweb_lm import load_prepared
from gate_training import EpochSampler, GateTrainer, NextTokenCrossEntropy, RunConfig, file_digest
from multidataset_evaluation import SuiteEvaluator
from next_token_training import (
    LMSelectionMonitor,
    PreparedTrainingDataset,
    ReferencedFactors,
    TrainingNextTokenCollator,
)
from qwen_recovery import frozen_digest
from validation_monitor import ValidationMonitor, preserve_evaluation_state

DEPENDENCY_HEAD = "fad2645c3ae81bb2a4ee6eb6af64707c3e14872e"
ARTIFACTS = Path(__file__).parent / "experiments/base-evaluation/artifacts.json"


class ProfileBoundary(TrainerCallback):
    """Stop a diagnostic after a declared number of updates, preserving its horizon."""

    def __init__(self, updates):
        self.updates = updates

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.updates:
            control.should_training_stop = True


class MemoryMonitor(LMSelectionMonitor):
    """Retain process peaks across the LM evaluator's local counter resets."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.peak_allocated = self.peak_reserved = 0

    def observe_memory(self):
        if torch.cuda.is_initialized():
            self.peak_allocated = max(self.peak_allocated, torch.cuda.max_memory_allocated())
            self.peak_reserved = max(self.peak_reserved, torch.cuda.max_memory_reserved())

    def measure(self, **kwargs):
        self.observe_memory()
        try:
            return super().measure(**kwargs)
        finally:
            self.observe_memory()


class ProfileMonitor(MemoryMonitor):
    """Measure full downstream cost initially and LM change after diagnostic updates."""

    def on_train_end(self, args, state, control, **kwargs):
        self.measure(channels=("lm",))


class MatchedFirstPassMonitor(MemoryMonitor):
    """Keep LM selection while consuming exactly one seeded training permutation.

    Patience remains diagnostic: only the data endpoint stops this fit. Each
    optimizer window is checked before its IDs are committed, including the
    target denominator of the partial final window. The scheduler retains its
    independently declared horizon.
    """

    def bind(self, trainer):
        super().bind(trainer)
        effective = trainer.run_config.microbatch_size * trainer.run_config.accumulation_steps
        self.endpoint = (len(trainer.train_dataset) + effective - 1) // effective
        if self.endpoint >= trainer.run_config.max_steps:
            raise ValueError("First-pass endpoint must precede the scheduler horizon")
        self.effective = effective
        return self

    def on_train_begin(self, args, state, control, optimizer=None, **kwargs):
        trainer = self.trainer
        gates = [p for _, p in trainer.handle.gate_parameters()]
        optimized = [p for group in optimizer.param_groups for p in group["params"]]
        if len(gates) != len(optimized) or {id(p) for p in gates} != {id(p) for p in optimized}:
            raise RuntimeError("Optimizer membership differs from the gate parameters")
        if {id(p) for p in trainer.model.parameters() if p.requires_grad} != {id(p) for p in gates}:
            raise RuntimeError("Trainable parameters include frozen backbone or factors")
        if state.global_step == 0 and optimizer.state:
            raise RuntimeError("A fresh run must have fresh optimizer state")
        trainer.control_state["first_pass"] = {
            "endpoint_step": self.endpoint,
            "scheduler_horizon": trainer.run_config.max_steps,
            "plateau_stop_effect": "diagnostic only; train through one complete data pass",
        }
        ValidationMonitor.on_train_begin(self, args, state, control, **kwargs)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        trainer = self.trainer
        start = trainer.committed_examples
        order = trainer.order_sampler.order(0)
        expected = [
            trainer.example_ids[i] for i in order[start : min(start + self.effective, len(order))]
        ]
        if not expected or trainer.pending_ids != expected:
            raise RuntimeError("First-pass data order skipped, repeated or exceeded its endpoint")
        # Prepared rows expose the target counts checked by the causal collator.
        expected_targets = sum(
            trainer.train_dataset[i]["valid_token_count"]
            for i in order[start : start + len(expected)]
        )
        if trainer.window_count != expected_targets:
            raise RuntimeError("Accumulation denominator differs from valid next-token targets")

    def on_step_end(self, args, state, control, **kwargs):
        ValidationMonitor.on_step_end(self, args, state, control, **kwargs)
        if state.global_step >= self.endpoint:
            control.should_training_stop = control.should_save = True


def validate_training_binding(prepared, artifacts):
    """Require training to use the same prepared bytes as the frozen LM baseline."""
    if file_digest(artifacts["suite"]["path"]) != artifacts["suite"]["sha256"]:
        raise ValueError("Frozen suite bytes changed")
    if file_digest(artifacts["baseline_index"]["path"]) != artifacts["baseline_index"]["sha256"]:
        raise ValueError("Baseline bytes changed")
    baseline = json.loads(Path(artifacts["baseline_index"]["path"]).read_text())
    if (
        file_digest(Path(prepared) / "manifest.json")
        != baseline["lm"]["metadata"]["prepared_manifest_sha256"]
    ):
        raise ValueError("FineWeb training must use the frozen baseline prepared manifest")
    return baseline


def source_records():
    project = Path(__file__).parent
    files = [
        "train_fineweb_gates.py",
        "next_token_training.py",
        "gate_training.py",
        "qwen_gates.py",
        "spectral_gating.py",
        "fineweb_lm.py",
        "evaluate_lm.py",
        "multidataset_evaluation.py",
        "validation_monitor.py",
        "suite_scoring.py",
        "base_evaluation.py",
        "gate_data.py",
        "gate_evaluation.py",
        "qwen_recovery.py",
        "experiment_tracking.py",
        "experiments/gates/task-learning/full_fitting.py",
    ]
    return {name: file_digest(project / name) for name in files}


def token_exposure(dataset, config, steps):
    """Compute exact repeated-chunk exposure, including partial epoch windows."""
    sampler = EpochSampler(len(dataset), config.shuffle_seed)
    effective = config.microbatch_size * config.accumulation_steps
    updates_per_epoch = (len(dataset) + effective - 1) // effective
    counts = [int(dataset.chunks[i]["targets"]) for i in dataset.indices]
    total, chunks, epoch = 0, 0, 0
    remaining = steps
    while remaining:
        updates = min(remaining, updates_per_epoch)
        order = sampler.order(epoch)[: min(updates * effective, len(dataset))]
        total += sum(counts[i] for i in order)
        chunks += len(order)
        remaining -= updates
        epoch += 1
    return {
        "optimizer_updates": steps,
        "chunks": chunks,
        "valid_targets": total,
        "chunk_epochs": chunks / len(dataset),
        "target_epochs": total / sum(counts),
        "updates_per_epoch": updates_per_epoch,
    }


def numerical_controls(handle, dataset, collator):
    """Compare source repeat, dense SVD and all-open factorized valid-token outputs."""
    rows = [dataset[0]]
    batch = collator(rows)
    inputs = {k: batch[k].to("cuda:0") for k in ("input_ids", "attention_mask")}
    labels = batch["labels"][:, 1:].to("cuda:0")
    modules = handle.gated_modules()

    def forward():
        return handle.model(**inputs, use_cache=False).logits[:, :-1].float().cpu()

    def compare(actual, expected):
        valid = (labels != -100).cpu()
        actual, expected = actual[valid], expected[valid]
        difference = (actual - expected).abs()
        predictions = actual.argmax(-1)
        base_predictions = expected.argmax(-1)
        ce = lambda logits: float(torch.nn.functional.cross_entropy(logits, labels.cpu()[valid]))
        mismatches = predictions != base_predictions
        return {
            "max_absolute_logit_error": float(difference.max()),
            "relative_l2_error": float((actual - expected).norm() / expected.norm()),
            "strict_allclose": torch.allclose(actual, expected, atol=1e-4, rtol=1e-4),
            "output_atol": 1e-4,
            "output_rtol": 1e-4,
            "ce": ce(actual),
            "reference_ce": ce(expected),
            "absolute_ce_error": abs(ce(actual) - ce(expected)),
            "prediction_changes": int(mismatches.sum()),
            "valid_targets": int(valid.sum()),
            "changed_source_top2_margins": (
                expected.topk(2, -1).values.diff(dim=-1).abs().squeeze(-1)[mismatches].tolist()
            ),
        }

    with preserve_evaluation_state(handle.model):
        try:
            for path, original in handle.originals.items():
                qg._replace_module(handle.model, path, original)
            source = forward()
            repeated = forward()
            repeat = compare(repeated, source)
            del repeated
            for path, module in modules.items():
                dense = torch.nn.Linear(
                    module.Vh.shape[1],
                    module.U.shape[0],
                    bias=module.bias is not None,
                    device="cuda:0",
                    dtype=torch.float32,
                )
                with torch.no_grad():
                    dense.weight.copy_((module.U * module.s) @ module.Vh)
                    if dense.bias is not None:
                        dense.bias.copy_(module.bias)
                dense.requires_grad_(False)
                qg._replace_module(handle.model, path, dense)
            dense_logits = forward()
            dense_result = compare(dense_logits, source)
            del dense_logits
        finally:
            for path, module in modules.items():
                qg._replace_module(handle.model, path, module)
        with ExitStack() as stack:
            for module in modules.values():
                stack.enter_context(module.all_open())
            factorized = forward()
        factorized_result = compare(factorized, source)
        del factorized
        initial = forward()
        initial_result = compare(initial, source)
        del initial, source
    accepted = (
        repeat["max_absolute_logit_error"] == 0
        and dense_result["absolute_ce_error"] <= 1e-5
        and factorized_result["absolute_ce_error"] <= 1e-5
        and dense_result["prediction_changes"] == 0
        and factorized_result["prediction_changes"] == 0
    )
    return {
        "example_ids": batch["example_ids"],
        "source_repeat": repeat,
        "dense_svd_vs_source": dense_result,
        "factorized_vs_source": factorized_result,
        "near_open_vs_source": initial_result,
        "accepted_roundoff": accepted,
        "acceptance": "exact source repeat; reconstructed CE error <=1e-5 and unchanged valid-token argmax",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("/millcreek/home/sunil/nyu-artifacts/science-dl/ticket016"),
    )
    parser.add_argument(
        "--prepared",
        type=Path,
        default=Path("/millcreek/home/sunil/nyu-artifacts/science-dl/ticket017/fineweb/prepared"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--formulation", choices=("independent", "cutoff"), required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--lm-interval", type=int, default=100)
    parser.add_argument("--downstream-interval", type=int, default=250)
    parser.add_argument("--profile-updates", type=int, default=0)
    parser.add_argument("--initial-gate", type=float, default=0.99)
    parser.add_argument(
        "--first-pass", action="store_true", help="Ignore plateau stopping; end at one data pass"
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    args = parser.parse_args()
    if args.microbatch_size < 1 or 64 % args.microbatch_size:
        parser.error("microbatch must divide 64 chunks")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        parser.error("Visible physical GPU must match the declared GPU")
    if args.physical_gpu != ("0" if args.formulation == "independent" else "1"):
        parser.error("Independent uses GPU0; cutoff uses GPU1")
    if args.profile_updates and not 10 <= args.profile_updates <= 20:
        parser.error("The diagnostic profile requires 10–20 updates")
    if not 0 < args.initial_gate < 1:
        parser.error("Initial normalized gates must be strictly inside (0, 1)")
    if args.formulation != "independent" and (args.initial_gate != 0.99 or args.first_pass):
        parser.error("Configurable initialization and first-pass mode require independent gates")
    if args.first_pass and args.profile_updates:
        parser.error("A scientific first-pass run cannot also be a diagnostic profile")
    runtime()
    args.targets = args.input_root / f"{args.formulation}-targets.json"
    targets, sources = target_configuration(args)
    if args.formulation == "independent":
        targets = [replace(target, initial_gates=args.initial_gate) for target in targets]
    expected = [f"model.layers.{i}.mlp.{p}" for i in range(28) for p in qg.PROJECTIONS]
    if [p for p, _ in sources] != expected or any(
        t.formulation != args.formulation for t in targets
    ):
        raise ValueError("Expected exactly all 84 ordered original MLP targets")
    for target in targets:
        if args.formulation == "independent":
            if target.initial_gates != args.initial_gate:
                raise ValueError("Independent initialization differs from the declared value")
        elif (
            target.temperature != 32
            or abs(
                target.initial_cutoff
                - (1024 + 32 * torch.logit(torch.tensor(0.99, dtype=torch.float64)).item())
            )
            > 1e-8
            or abs(
                target.cutoff_bound
                - (1024 + 64 * torch.logit(torch.tensor(0.99, dtype=torch.float64)).item())
            )
            > 1e-8
        ):
            raise ValueError("Cutoff mapping differs from the versioned near-open protocol")
    args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    prior_report = None
    prior_report_reference = None
    if args.resume and (args.output / "report.json").exists():
        previous = args.output / "report.json"
        prior_report = json.loads(previous.read_text())
        archived = args.output / f"report-before-resume-{time.time_ns()}.json"
        shutil.copyfile(previous, archived)
        prior_report_reference = {"path": str(archived.resolve()), "sha256": file_digest(archived)}
    disk = shutil.disk_usage(args.output)
    config = RunConfig(
        initialization_seed=11,
        training_seed=13,
        shuffle_seed=17,
        learning_rate=args.learning_rate,
        scheduler="cosine",
        microbatch_size=args.microbatch_size,
        accumulation_steps=64 // args.microbatch_size,
        max_steps=args.max_steps,
        save_steps=5 if args.profile_updates else 100,
        save_total_limit=2,
    )
    started = time.monotonic()
    report = {
        "status": "running",
        "dependency_head": DEPENDENCY_HEAD,
        "formulation": args.formulation,
        "initial_gate": args.initial_gate if args.formulation == "independent" else None,
        "first_pass": args.first_pass,
        "physical_gpu": args.physical_gpu,
        "diagnostic_only": bool(args.profile_updates),
        "profile_updates": args.profile_updates,
        "profile_disposition": "discard; restart fresh research gates"
        if args.profile_updates
        else None,
        "config": asdict(config),
        "sources": source_records(),
        "disk_free_before": disk.free,
        "output": str(args.output.resolve()),
        "objective": "next_token_cross_entropy",
        "regularization": None,
        "prior_attempt": prior_report_reference,
        "target_configuration": {
            "path": str(args.targets.resolve()),
            "sha256": file_digest(args.targets),
        },
    }
    tracking = None
    trainer = None
    monitor = None
    try:
        baseline = json.loads(ARTIFACTS.read_text())
        baseline_index = validate_training_binding(args.prepared, baseline)
        report["baseline"] = {
            "artifact_id": baseline["artifact_id"],
            "suite": baseline["suite"],
            "index": baseline["baseline_index"],
            "lm_ce": baseline_index["lm"]["metrics"]["token_mean_ce"],
            "macro_task_score": baseline_index["aggregate"]["macro_task_score"],
        }
        data = load_prepared(args.prepared)
        report["data"] = {
            "totals": data.manifest["totals"],
            "manifest_sha256": file_digest(args.prepared / "manifest.json"),
            "tokenization": data.manifest["tokenization"],
        }
        report["declared_horizon_exposure"] = token_exposure(data, config, config.max_steps)
        if args.first_pass:
            effective = config.microbatch_size * config.accumulation_steps
            endpoint = (len(data) + effective - 1) // effective
            report["planned_exposure"] = token_exposure(data, config, endpoint)
        codec = ReferencedFactors(sources)
        report["factor_sources"] = codec.references
        snapshot_dir = args.output / "executed-source"
        snapshot_dir.mkdir(exist_ok=bool(args.resume))
        for name, digest in report["sources"].items():
            destination = snapshot_dir / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and file_digest(destination) != digest:
                raise ValueError("Executed source changed across resume")
            if not destination.exists():
                shutil.copyfile(Path(__file__).parent / name, destination)
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").eval().requires_grad_(False)
        source_before = frozen_digest(model)
        report["source_before"] = source_before
        handle = install_configured(model, targets, sources)
        report["target_manifest"] = handle.manifest
        report["trainable_parameters"] = sum(p.numel() for _, p in handle.gate_parameters())
        if report["trainable_parameters"] != (86016 if args.formulation == "independent" else 84):
            raise RuntimeError("Unexpected trainable gate count")
        collator = TrainingNextTokenCollator(tokenizer.pad_token_id or tokenizer.eos_token_id)
        report["numerical_controls"] = numerical_controls(handle, data, collator)
        if args.formulation == "independent" and args.initial_gate != 0.99:
            report["numerical_controls"]["initialized_vs_source"] = report[
                "numerical_controls"
            ].pop("near_open_vs_source")
            report["initialization_interpretation"] = (
                f"Each targeted matrix is intentionally multiplied by {args.initial_gate:g}; "
                "its difference from the source is an intervention, not reconstruction error. "
                "Only source-repeat, dense-SVD and all-open controls test reconstruction."
            )
        if not report["numerical_controls"]["accepted_roundoff"]:
            write_json(args.output / "report.json", report)
            raise RuntimeError("LM numerical controls require diagnosis")
        frozen_before = frozen_digest(model)
        report["frozen_before"] = frozen_before
        report["setup_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["setup_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        if not args.resume:
            for module in handle.gated_modules().values():
                expected = torch.tensor(args.initial_gate, dtype=torch.float32, device="cuda:0")
                if args.formulation == "independent" and not torch.equal(
                    module.gate_logits.detach(), torch.logit(expected).expand_as(module.gate_logits)
                ):
                    raise RuntimeError(
                        "Fresh independent logits differ from declared initialization"
                    )
            torch.save(codec.snapshot(handle), args.output / "initial-gates.pt")
            write_json(args.output / "initial-profile.json", gate_state(handle))
        metadata = {
            "dependency_head": DEPENDENCY_HEAD,
            "sources": report["sources"],
            "factor_sources": codec.references,
            "data": report["data"],
            "selection": {
                "metric": "LM validation token_mean_ce",
                "tie": "earliest step",
                "step0_eligible": True,
                "minimum_steps": 300,
                "patience": 3,
                "relative_anchor_improvement": 0.001,
                "plateau_stop_effect": "diagnostic only" if args.first_pass else "stop training",
            },
            "cadence": {"lm": args.lm_interval, "downstream": args.downstream_interval},
            "diagnostic_profile_updates": args.profile_updates,
            "initial_gate": report["initial_gate"],
            "first_pass": args.first_pass,
        }
        tracking = start_tracking(
            metadata | {"config": asdict(config)},
            args.output,
            project="qwen-spectral-gates",
            name=f"fineweb-{args.formulation}"
            + (f"-init{args.initial_gate:g}-first-pass" if args.first_pass else "")
            + ("-profile" if args.profile_updates else ""),
            group="ticket020-fineweb",
            mode=args.wandb_mode,
            resume_id=(
                prior_report["tracking"]["id"]
                if prior_report
                and args.wandb_mode == prior_report.get("tracking", {}).get("mode") == "online"
                else None
            ),
        )
        report["tracking"] = {"id": tracking.id, "url": tracking.url, "mode": args.wandb_mode}
        trainer = GateTrainer(
            handle=handle,
            run_config=config,
            train_dataset=PreparedTrainingDataset(data, args.prepared / "manifest.json"),
            data_collator=collator,
            objective=NextTokenCrossEntropy(),
            output_dir=args.output,
            metadata=metadata,
            metric_sink=tracking.log,
            checkpoint_io=codec,
        )
        evaluator = SuiteEvaluator(
            tokenizer,
            suite_path=baseline["suite"]["path"],
            baseline_path=baseline["baseline_index"]["path"],
            baseline_sha256=baseline["baseline_index"]["sha256"],
            artifact_id=baseline["artifact_id"],
            output_dir=args.output / "evaluation",
            batch_size=4,
            lm_batch_size=4,
        )
        monitor_class = (
            ProfileMonitor
            if args.profile_updates
            else MatchedFirstPassMonitor
            if args.first_pass
            else MemoryMonitor
        )
        monitor = monitor_class(
            evaluator,
            history_path=args.output / "evaluation.jsonl",
            lm_interval=args.lm_interval,
            downstream_interval=args.downstream_interval,
        ).bind(trainer)
        # Diagnostics commits the data window before evaluation hashes its position.
        trainer.add_callback(monitor)
        if args.profile_updates:
            trainer.add_callback(ProfileBoundary(args.profile_updates))
        write_json(args.output / "report.json", report)
        trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
        trainer.save_model(args.output / "final")
        report["final_step"] = trainer.state.global_step
        report["actual_exposure"] = token_exposure(data, config, trainer.state.global_step)
        if args.first_pass and (
            trainer.state.global_step != monitor.endpoint
            or trainer.committed_examples != len(data)
            or len(set(trainer.data_trace) | trainer.prior_seen_ids) != len(data)
        ):
            raise RuntimeError(
                "First-pass endpoint did not consume every training chunk exactly once"
            )
        actual_targets = trainer.prior_answer_tokens + trainer.answer_tokens
        if actual_targets != report["actual_exposure"]["valid_targets"]:
            raise RuntimeError("Observed target exposure differs from exact data order")
        report["selection"] = trainer.selection
        report["stopping_state"] = trainer.control_state
        report["frozen_after"] = frozen_digest(trainer.model)
        if report["frozen_after"] != frozen_before:
            raise RuntimeError("Frozen factors/backbone changed")
        write_json(args.output / "final-profile.json", gate_state(trainer.handle))
        final_snapshot = trainer.gate_snapshot()
        trainer.handle.restore()
        trainer.handle = codec.load(model, trainer.selection_gates)
        selected_gates = {name: p.detach().clone() for name, p in trainer.handle.gate_parameters()}
        write_json(args.output / "selected-profile.json", gate_state(trainer.handle))
        # Selected reload is mandatory for research runs; the diagnostic profiles
        # only need LM here, after timing the full initial downstream suite.
        selected = monitor.measure(
            phase="selected_reload",
            step=trainer.selection["step"],
            checkpoint=args.output / "best/gates.pt",
            channels=("lm",) if args.profile_updates else ("lm", "downstream"),
        )
        if (
            abs(
                selected["lm"]["result"]["metrics"]["token_mean_ce"]
                - trainer.selection["token_mean_ce"]
            )
            > 1e-10
        ):
            raise RuntimeError("Selected reload LM CE differs from selected event")
        if any(
            not torch.equal(p, selected_gates[name]) for name, p in trainer.handle.gate_parameters()
        ):
            raise RuntimeError("Selected evaluation changed gates")
        report["selected_reload"] = {
            name: event["result"]["metrics"] for name, event in selected.items()
        }
        trainer.handle.restore()
        trainer.handle = codec.load(model, final_snapshot)
        if frozen_digest(model) != frozen_before:
            raise RuntimeError("Reload changed frozen factors/backbone")
        trainer.handle.restore()
        report["source_after"] = frozen_digest(model)
        if report["source_after"] != source_before:
            raise RuntimeError("Restored original backbone differs")
        report["status"] = "profile_complete" if args.profile_updates else "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["session_elapsed_seconds"] = time.monotonic() - started
        report["elapsed_seconds"] = report["session_elapsed_seconds"] + (
            prior_report.get("elapsed_seconds", 0) if prior_report else 0
        )
        report["peak_allocated_bytes"] = max(
            torch.cuda.max_memory_allocated(),
            report.get("setup_peak_allocated_bytes", 0),
            monitor.peak_allocated if monitor else 0,
            prior_report.get("peak_allocated_bytes", 0) if prior_report else 0,
        )
        report["peak_reserved_bytes"] = max(
            torch.cuda.max_memory_reserved(),
            report.get("setup_peak_reserved_bytes", 0),
            monitor.peak_reserved if monitor else 0,
            prior_report.get("peak_reserved_bytes", 0) if prior_report else 0,
        )
        report["disk_free_after"] = shutil.disk_usage(args.output).free
        write_json(args.output / "report.json", report)
        if tracking:
            tracking.finish(
                exit_code=0 if report["status"] in ("complete", "profile_complete") else 1
            )


if __name__ == "__main__":
    main()
