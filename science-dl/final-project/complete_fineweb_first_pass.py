"""Continue a stopped independent FineWeb fit through its remaining first pass.

The parent checkpoint supplies gates, Adam moments, scheduler, RNG, data cursor,
LM selection and evaluation history. This separate driver suppresses the effect
of plateau stopping for this bounded continuation, retaining the original stop
state and subsequent patience measurements as evidence. The endpoint is computed
from the existing prepared partition; the original scheduler horizon is retained.
Shared training and evaluation implementations are required to match the parent
byte for byte. Parent artifacts are read only and remain separately hash-bound.
"""

import argparse
import json
import math
import os
import random
import shutil
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiment_tracking import start_tracking
from fineweb_lm import load_prepared
from gate_training import (
    EpochSampler,
    GateTrainer,
    NextTokenCrossEntropy,
    RunConfig,
    content_digest,
    file_digest,
)
from multidataset_evaluation import SuiteEvaluator
from next_token_training import (
    PreparedTrainingDataset,
    ReferencedFactors,
    TrainingNextTokenCollator,
)
from qwen_recovery import frozen_digest
from train_fineweb_gates import (
    ARTIFACTS,
    MemoryMonitor,
    gate_state,
    install_configured,
    qg,
    runtime,
    source_records,
    target_configuration,
    token_exposure,
    validate_training_binding,
    write_json,
)
from validation_monitor import ValidationMonitor


def reference(path):
    return {"path": str(Path(path).resolve()), "sha256": file_digest(path)}


def parent_files(parent):
    """Bind every original artifact, including retained failed checks and tracking."""
    return {
        str(path.relative_to(parent)): file_digest(path)
        for path in sorted(parent.rglob("*"))
        if path.is_file()
    }


def first_pass_plan(dataset, config, saved):
    effective = config.microbatch_size * config.accumulation_steps
    position = saved["data_position"]
    order = EpochSampler(len(dataset), config.shuffle_seed).order(0)
    cursor = position["committed_examples"]
    if (
        position["epoch"] != 0
        or position["cursor"] != cursor
        or position["order"] != order
        or cursor != saved["global_step"] * effective
        or not 0 < cursor < len(dataset)
    ):
        raise ValueError("Continuation must start within the original first-pass permutation")
    counts = [int(dataset.chunks[i]["targets"]) for i in dataset.indices]
    consumed = sum(counts[i] for i in order[:cursor])
    if consumed != saved["cumulative_exposure"]["answer_tokens"]:
        raise ValueError("Parent target exposure differs from the exact consumed prefix")
    endpoint = math.ceil(len(dataset) / effective)
    if endpoint >= config.max_steps:
        raise ValueError("First-pass endpoint must precede the existing scheduler horizon")
    last = order[(endpoint - 1) * effective :]
    return {
        "start_step": saved["global_step"],
        "endpoint_step": endpoint,
        "additional_updates": endpoint - saved["global_step"],
        "consumed_chunks": cursor,
        "remaining_chunks": len(dataset) - cursor,
        "consumed_targets": consumed,
        "remaining_targets": sum(counts[i] for i in order[cursor:]),
        "total_chunks": len(dataset),
        "total_targets": sum(counts),
        "final_window_chunks": len(last),
        "final_window_targets": sum(counts[i] for i in last),
    }


class ContinuationTrainer(GateTrainer):
    """Accept only the exact validated parent identity or this continuation identity."""

    def __init__(self, *, parent_identity, continuation, **kwargs):
        self.parent_identity = parent_identity
        self.continuation = continuation
        self.resume_verification = {}
        super().__init__(**kwargs)
        if super().identity() != parent_identity:
            raise ValueError("Continuation changed the parent's training identity")

    def identity(self):
        return super().identity() | {"bounded_continuation": self.continuation}

    def _compatible_identity(self, saved):
        return saved == self.identity() or (
            saved == self.parent_identity and super().identity() == self.parent_identity
        )

    def _load_rng_state(self, checkpoint):
        super()._load_rng_state(checkpoint)
        saved = torch.load(Path(checkpoint) / "rng_state.pth", weights_only=False)
        actual_numpy = np.random.get_state()
        expected_numpy = saved["numpy"]
        checks = {
            "python": random.getstate() == saved["python"],
            "numpy": actual_numpy[0] == expected_numpy[0]
            and np.array_equal(actual_numpy[1], expected_numpy[1])
            and actual_numpy[2:] == expected_numpy[2:],
            "cpu": torch.equal(torch.random.get_rng_state(), saved["cpu"]),
        }
        if "cuda" in saved:
            checks["cuda"] = torch.equal(torch.cuda.random.get_rng_state(), saved["cuda"])
        if not all(checks.values()):
            raise RuntimeError("RNG restoration differs from the parent checkpoint")
        self.resume_verification["rng_restoration"] = checks


class FirstPassMonitor(MemoryMonitor):
    """Retain LM-only selection and diagnostic patience, ignoring its stop signal."""

    def __init__(self, *args, checkpoint, saved, plan, **kwargs):
        super().__init__(*args, **kwargs)
        self.checkpoint, self.saved, self.plan = checkpoint, saved, plan

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        trainer = self.trainer
        checks = {
            "global_step": state.global_step == self.saved["global_step"],
            "data_position": trainer.data_position() == self.saved["data_position"],
            "selection": trainer.selection == self.saved["selection"],
            "stopping_state": trainer.control_state == self.saved["control_state"],
            "gates": content_digest(trainer.gate_snapshot())
            == content_digest(
                torch.load(self.checkpoint / "gates.pt", map_location="cpu", weights_only=True)
            ),
            "optimizer": content_digest(optimizer.state_dict())
            == content_digest(
                torch.load(self.checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
            ),
            "scheduler": lr_scheduler.state_dict()
            == torch.load(self.checkpoint / "scheduler.pt", weights_only=True),
        }
        if not all(checks.values()):
            raise RuntimeError(f"Parent state restoration failed: {checks}")
        trainer.resume_verification["before_training"] = checks
        trainer.control_state["bounded_first_pass"] = {
            "original_stopping_state": deepcopy(self.saved["control_state"]),
            "plateau_stop_effect": "ignored for this continuation only",
            "plan": self.plan,
        }
        # Exact step-400 gate/model/evaluator identities and raw artifact hashes
        # must reuse both prior completed events instead of running an initial suite.
        before = self.journal.read()
        self.measure()
        if self.journal.read() != before:
            raise RuntimeError("The parent step-400 evaluations were not reusable")
        trainer.resume_verification["initial_events_reused"] = True
        write_json(Path(args.output_dir) / "resume-verification.json", trainer.resume_verification)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        trainer = self.trainer
        start = trainer.committed_examples
        order = trainer.order_sampler.order(0)
        expected = [
            trainer.example_ids[i]
            for i in order[start : min(start + 64, self.plan["total_chunks"])]
        ]
        if trainer.pending_ids != expected or set(expected) & trainer.prior_seen_ids:
            raise RuntimeError("Continuation replayed or skipped first-pass training chunks")
        if start == self.plan["consumed_chunks"]:
            if "rng_restoration" not in trainer.resume_verification:
                raise RuntimeError("Training started without verified RNG restoration")
            trainer.resume_verification["first_window_exact_unseen_ids"] = True
            write_json(
                Path(args.output_dir) / "resume-verification.json", trainer.resume_verification
            )
        if state.global_step + 1 == self.plan["endpoint_step"]:
            if trainer.window_count != self.plan["final_window_targets"]:
                raise RuntimeError("Partial final accumulation has the wrong denominator")
            trainer.resume_verification["final_window_targets"] = trainer.window_count
            trainer.resume_verification["final_window_chunks"] = len(trainer.pending_ids)

    def on_step_end(self, args, state, control, **kwargs):
        # ValidationMonitor dispatches through LMSelectionMonitor.measure, keeping
        # exact selection and patience accounting without applying plateau stopping.
        ValidationMonitor.on_step_end(self, args, state, control, **kwargs)
        if state.global_step >= self.plan["endpoint_step"]:
            control.should_training_stop = control.should_save = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("The independent continuation requires only physical GPU 0")
    runtime()
    parent = args.parent.resolve()
    prior = json.loads((parent / "report.json").read_text())
    checkpoint = parent / "checkpoint-400"
    saved = json.loads((checkpoint / "runner.json").read_text())
    identity = json.loads((checkpoint / "run.json").read_text())
    if (
        prior["status"] != "complete"
        or prior["formulation"] != "independent"
        or prior["final_step"] != 400
        or saved["global_step"] != 400
        or not saved["control_state"]["lm_selection"]["stopped"]
        or prior["sources"] != source_records()
    ):
        raise ValueError("Expected the original stopped independent step-400 run and exact sources")
    for name, digest in prior["sources"].items():
        if file_digest(parent / "executed-source" / name) != digest:
            raise ValueError("Parent executed-source snapshot changed")
    config = RunConfig(**prior["config"])
    if (
        config.learning_rate != 0.03
        or config.scheduler != "cosine"
        or config.max_steps != 1000
        or config.microbatch_size != 4
        or config.accumulation_steps != 16
    ):
        raise ValueError("Unexpected parent optimizer/scheduler/batch configuration")
    binding = json.loads(ARTIFACTS.read_text())
    baseline = json.loads(Path(binding["baseline_index"]["path"]).read_text())
    prepared = Path(baseline["lm"]["metadata"]["prepared_manifest"]).parent
    validate_training_binding(prepared, binding)
    data = load_prepared(prepared)
    plan = first_pass_plan(data, config, saved)
    original_hashes = parent_files(parent)
    args.output.mkdir(parents=True, exist_ok=False)
    continuation = {
        "driver": reference(__file__),
        "parent_report": reference(parent / "report.json"),
        "parent_checkpoint": {
            path.name: reference(path) for path in sorted(checkpoint.iterdir()) if path.is_file()
        },
        "plan": plan,
        "control_change": "ignore plateau stop; retain diagnostic state; stop at this first-pass endpoint",
    }
    write_json(args.output / "lineage.json", continuation | {"parent_files": original_hashes})
    for name in ("metrics.jsonl", "evaluation.jsonl", "initial-profile.json"):
        shutil.copyfile(parent / name, args.output / name)
    shutil.copyfile(__file__, args.output / "executed-continuation.py")
    report = {
        **{
            key: prior[key]
            for key in (
                "dependency_head",
                "formulation",
                "config",
                "data",
                "baseline",
                "factor_sources",
                "sources",
                "target_configuration",
                "trainable_parameters",
            )
        },
        "status": "running",
        "output": str(args.output.resolve()),
        "continuation": continuation,
        "physical_gpu": "0",
    }
    write_json(args.output / "report.json", report)
    print(json.dumps({"status": "prepared", "plan": plan}, allow_nan=False), flush=True)
    started = time.monotonic()
    tracking = trainer = monitor = None
    try:
        targets, sources = target_configuration(
            argparse.Namespace(targets=Path(prior["target_configuration"]["path"]))
        )
        codec = ReferencedFactors(sources)
        if codec.references != prior["factor_sources"]:
            raise ValueError("Original factor references changed")
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").eval().requires_grad_(False)
        report["source_before"] = frozen_digest(model)
        if report["source_before"] != prior["source_before"]:
            raise ValueError("Original backbone differs from the parent")
        handle = install_configured(model, targets, sources)
        report["frozen_before"] = frozen_digest(model)
        if report["frozen_before"] != prior["frozen_before"]:
            raise ValueError("Frozen factors/backbone differ from the parent")
        tracking = start_tracking(
            identity["metadata"]
            | {"config": prior["config"], "bounded_continuation": continuation},
            args.output,
            project="qwen-spectral-gates",
            name="fineweb-independent-first-pass-continuation",
            group="ticket020-fineweb",
            mode=args.wandb_mode,
        )
        report["tracking"] = {"id": tracking.id, "url": tracking.url, "mode": args.wandb_mode}
        trainer = ContinuationTrainer(
            parent_identity=identity,
            continuation=continuation,
            handle=handle,
            run_config=config,
            train_dataset=PreparedTrainingDataset(data, prepared / "manifest.json"),
            data_collator=TrainingNextTokenCollator(
                tokenizer.pad_token_id or tokenizer.eos_token_id
            ),
            objective=NextTokenCrossEntropy(),
            output_dir=args.output,
            metadata=identity["metadata"],
            metric_sink=tracking.log,
            checkpoint_io=codec,
        )
        evaluator = SuiteEvaluator(
            tokenizer,
            suite_path=binding["suite"]["path"],
            baseline_path=binding["baseline_index"]["path"],
            baseline_sha256=binding["baseline_index"]["sha256"],
            artifact_id=binding["artifact_id"],
            output_dir=args.output / "evaluation",
            batch_size=4,
            lm_batch_size=4,
        )
        monitor = FirstPassMonitor(
            evaluator,
            history_path=args.output / "evaluation.jsonl",
            lm_interval=100,
            downstream_interval=250,
            checkpoint=checkpoint,
            saved=saved,
            plan=plan,
        ).bind(trainer)
        trainer.add_callback(monitor)
        write_json(args.output / "report.json", report)
        trainer.train(resume_from_checkpoint=str(checkpoint))
        trainer.save_model(args.output / "final")
        report["final_step"] = trainer.state.global_step
        report["actual_exposure"] = token_exposure(data, config, trainer.state.global_step)
        if (
            trainer.state.global_step != plan["endpoint_step"]
            or trainer.committed_examples != len(data)
            or len(set(trainer.data_trace)) != plan["remaining_chunks"]
            or set(trainer.data_trace) & trainer.prior_seen_ids
            or trainer.prior_answer_tokens + trainer.answer_tokens != plan["total_targets"]
        ):
            raise RuntimeError("Continuation did not complete exactly one unique first pass")
        report["resume_verification"] = trainer.resume_verification
        report["selection"] = trainer.selection
        report["stopping_state"] = trainer.control_state
        report["frozen_after"] = frozen_digest(trainer.model)
        if report["frozen_after"] != report["frozen_before"]:
            raise RuntimeError("Frozen factors/backbone changed")
        write_json(args.output / "final-profile.json", gate_state(trainer.handle))
        final = trainer.gate_snapshot()
        trainer.handle.restore()
        trainer.handle = codec.load(model, trainer.selection_gates)
        write_json(args.output / "selected-profile.json", gate_state(trainer.handle))
        selected = monitor.measure(
            phase="selected_reload",
            step=trainer.selection["step"],
            checkpoint=args.output / "best/gates.pt",
        )
        report["selected_reload"] = {
            name: event["result"]["metrics"] for name, event in selected.items()
        }
        if report["selected_reload"]["lm"]["token_mean_ce"] != trainer.selection["token_mean_ce"]:
            raise RuntimeError("Selected reload differs from the minimum LM CE")
        trainer.handle.restore()
        trainer.handle = codec.load(model, final)
        if frozen_digest(model) != report["frozen_before"]:
            raise RuntimeError("Selected reload changed frozen state")
        trainer.handle.restore()
        report["source_after"] = frozen_digest(model)
        if report["source_after"] != report["source_before"]:
            raise RuntimeError("Original backbone restoration changed")
        if parent_files(parent) != original_hashes:
            raise RuntimeError("Original parent artifacts changed")
        report["parent_artifacts_unchanged"] = True
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["peak_allocated_bytes"] = max(
            torch.cuda.max_memory_allocated(), monitor.peak_allocated if monitor else 0
        )
        report["peak_reserved_bytes"] = max(
            torch.cuda.max_memory_reserved(), monitor.peak_reserved if monitor else 0
        )
        write_json(args.output / "report.json", report)
        if tracking:
            tracking.finish(exit_code=0 if report["status"] == "complete" else 1)


if __name__ == "__main__":
    main()
