"""Profile equal-objective microbatches and audit validation-selected gate fits.

Reuse original all-MLP factors, the shared Trainer and CounterFact's frozen
007 fitting/validation groups. Time updates separately from greedy validation,
loss diagnostics, checkpoint writes and hashes. Each formulation gets a bounded
procedure pilot plus one resumed-update comparison; outputs are durable local
evidence, not a new untouched-test claim. No assessment or transfer suite runs.
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from fit_full_cutoff import full_loss
from full_fitting import (
    StepBudget,
    data_identity,
    install_configured,
    runtime,
    source_hashes,
    target_configuration,
    write_json,
)
from scan_cutoff_full import batches_in_order
from transformers import TrainerCallback

import gate_evaluation as ge
import qwen_gates as qg
from experiment_tracking import start_tracking
from gate_data import AnswerOnlyCollator, load_partition
from gate_training import GateTrainer, RunConfig
from qwen_recovery import frozen_digest
from supervised_training import ExposurePolicy, PreparedAnswerCollator, SupervisedTask
from task_learning import MANIFEST
from validation_monitor import preserve_evaluation_state


def sync():
    torch.cuda.synchronize()


def vector(handle):
    return torch.cat([p.detach().cpu().flatten() for _, p in handle.gate_parameters()])


class Utilization:
    """Sample only the assigned physical GPU, retaining phase labels."""

    def __init__(self):
        self.phase, self.rows, self.done = "setup", [], threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.done.is_set():
            phase = self.phase
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    "1",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                util, memory = map(int, result.stdout.strip().split(","))
                self.rows.append(
                    {
                        "phase": phase,
                        "utilization_percent": util,
                        "device_memory_mib": memory,
                        "time": time.time(),
                    }
                )
            self.done.wait(0.25)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join(timeout=15)


class TimedTrainer(GateTrainer):
    """Time existing persistence paths without changing update semantics."""

    def __init__(self, *args, timings, sampler, write_checkpoints=True, **kwargs):
        self.timings, self.sampler = timings, sampler
        self.write_checkpoints = write_checkpoints
        super().__init__(*args, **kwargs)

    def _save_checkpoint(self, *args, **kwargs):
        if not self.write_checkpoints:
            return
        sync()
        previous, self.sampler.phase = self.sampler.phase, "checkpoint"
        started = time.perf_counter()
        try:
            return super()._save_checkpoint(*args, **kwargs)
        finally:
            sync()
            self.timings.append(
                {
                    "kind": "resumable_checkpoint",
                    "step": self.state.global_step,
                    "seconds": time.perf_counter() - started,
                }
            )
            self.sampler.phase = previous

    def _save_selection(self):
        sync()
        previous, self.sampler.phase = self.sampler.phase, "selected_checkpoint"
        started = time.perf_counter()
        try:
            return super()._save_selection()
        finally:
            sync()
            self.timings.append(
                {
                    "kind": "selected_checkpoint",
                    "step": self.state.global_step,
                    "seconds": time.perf_counter() - started,
                }
            )
            self.sampler.phase = previous


class UpdateTimes(TrainerCallback):
    def __init__(self, sampler):
        self.sampler, self.rows = sampler, []

    def on_step_begin(self, args, state, control, **kwargs):
        self.sampler.phase = "optimizer"
        sync()
        self.started = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        sync()
        self.rows.append({"step": state.global_step, "seconds": time.perf_counter() - self.started})
        self.sampler.phase = "diagnostics"


class RecoveryEvidence(TrainerCallback):
    """Keep one mid-run checkpoint and its following update for an exact replay."""

    def __init__(self, output, boundary, *, replay=False):
        self.output, self.boundary, self.replay = output, boundary, replay

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        if state.global_step == self.boundary and not self.replay:
            control.should_save = True
        if state.global_step == self.boundary + 1:
            trainer = self.trainer
            self.reference = {
                "gates": vector(trainer.handle),
                "optimizer": optimizer.state_dict(),
                "position": trainer.data_position(),
            }
            # Detach optimizer tensors so later updates cannot mutate evidence.
            torch.save(self.reference, self.output / ("replayed.pt" if self.replay else "next.pt"))
            if self.replay:
                control.should_training_stop = True

    def on_save(self, args, state, control, **kwargs):
        if state.global_step == self.boundary and not self.replay:
            shutil.copytree(
                Path(args.output_dir) / f"checkpoint-{self.boundary}", self.output / "resume-input"
            )


def timed(report, sampler, kind, fn):
    previous, sampler.phase = sampler.phase, kind
    sync()
    started = time.perf_counter()
    try:
        return fn()
    finally:
        sync()
        report["timings"].append({"kind": kind, "seconds": time.perf_counter() - started})
        sampler.phase = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formulation", choices=("independent", "cutoff"), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="offline"
    )
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        parser.error("Expose physical GPU 1 only")
    args.output.mkdir(parents=True, exist_ok=False)
    runtime()
    started = time.perf_counter()
    report = {
        "status": "running",
        "formulation": args.formulation,
        "timings": [],
        "procedure_development": True,
        "test_evaluated": False,
        "profile_updates_per_shape": 8,
        "profile_warmup_updates": 2,
        "physical_gpu": 1,
        "evaluations": [],
    }
    handle = tracking = None
    with Utilization() as sampler:

        def save():
            report["elapsed_seconds"] = time.perf_counter() - started
            write_json(args.output / "report.json", report)
            with (args.output / "utilization.jsonl").open("w") as stream:
                for row in sampler.rows:
                    stream.write(json.dumps(row) + "\n")

        try:
            report["source_sha256"] = (
                source_hashes()
                | {
                    name: ge.file_digest(Path(__file__).parents[3] / name)
                    for name in ("supervised_training.py",)
                }
                | {"audit_supervised.py": ge.file_digest(__file__)}
            )
            rows, identity = data_identity(args.dataset)
            validation_rows = load_partition(MANIFEST, args.dataset, "validation")
            assert not ({r["fact_id"] for r in rows} & {r["fact_id"] for r in validation_rows})
            report["data"] = identity | {"validation_examples": len(validation_rows)}
            args.targets = args.inputs / f"{args.formulation}-targets.json"
            targets, sources = target_configuration(args)
            acceptance_path = args.inputs / "scientific-numerical-acceptance-v2.json"
            acceptance = json.loads(acceptance_path.read_text())
            factor_sources = timed(
                report,
                sampler,
                "factor_hashes",
                lambda: {
                    path: {"path": str(source.resolve()), "sha256": ge.file_digest(source)}
                    for path, source in sources
                },
            )
            if (
                not acceptance["accepted_roundoff"]
                or acceptance["factor_sources"] != factor_sources
            ):
                raise RuntimeError("Numerical acceptance does not match original factor identities")
            report["factor_sources"] = factor_sources
            report["numerical_acceptance_sha256"] = ge.file_digest(acceptance_path)
            model, tokenizer = timed(report, sampler, "load_model", qg.load_pretrained)
            model.to("cuda:0").eval().requires_grad_(False)
            source_before = timed(report, sampler, "source_hash", lambda: frozen_digest(model))
            handle = timed(
                report,
                sampler,
                "install_factors",
                lambda: install_configured(model, targets, sources),
            )
            expected_paths = [
                f"model.layers.{layer}.mlp.{projection}"
                for layer in range(28)
                for projection in qg.PROJECTIONS
            ]
            if handle.module_paths != expected_paths:
                raise RuntimeError("Expected all 84 ordered MLP projections")
            report["trainable_parameters"] = sum(p.numel() for _, p in handle.gate_parameters())
            assert report["trainable_parameters"] == (
                86016 if args.formulation == "independent" else 84
            )
            before = timed(report, sampler, "frozen_hash", lambda: frozen_digest(model))
            collator = AnswerOnlyCollator(tokenizer)
            prepared = timed(
                report,
                sampler,
                "fitting_tokenization",
                lambda: PreparedAnswerCollator(collator, rows),
            )
            batches = timed(
                report,
                sampler,
                "full_fitting_batch_preparation",
                lambda: batches_in_order(rows, prepared),
            )
            assert (
                sum(sum(batch["answer_lengths"]) for batch in batches) == identity["answer_tokens"]
            )
            initial = [p.detach().clone() for _, p in handle.gate_parameters()]

            def reset():
                with torch.no_grad():
                    for (_, parameter), value in zip(
                        handle.gate_parameters(), initial, strict=True
                    ):
                        parameter.copy_(value)
                model.zero_grad(set_to_none=True)

            base = RunConfig(
                11, 13, 17, 0.3, "cosine", 8, 16, 8, save_steps=100, validation_steps=0
            )
            profiles = []
            for micro in (8, 16):
                reset()
                clock = UpdateTimes(sampler)
                trainer = TimedTrainer(
                    handle=handle,
                    run_config=replace(
                        base, microbatch_size=micro, accumulation_steps=128 // micro
                    ),
                    train_dataset=rows,
                    data_collator=prepared,
                    output_dir=args.output / f"profile-{micro}",
                    callbacks=[clock],
                    timings=report["timings"],
                    sampler=sampler,
                    write_checkpoints=False,
                )
                trainer.train()
                profile = {
                    "microbatch": micro,
                    "effective_batch": 128,
                    "steady_update_seconds": [r["seconds"] for r in clock.rows[2:]],
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "examples": trainer.committed_examples,
                    "answer_tokens": trainer.answer_tokens,
                    "final_gates": vector(handle).tolist(),
                }
                profile["median_update_seconds"] = statistics.median(
                    profile["steady_update_seconds"]
                )
                profiles.append(profile)
                del trainer
                save()
            comparison = torch.tensor(profiles[0].pop("final_gates")) - torch.tensor(
                profiles[1].pop("final_gates")
            )
            report["profile_gate_max_abs_difference"] = float(comparison.abs().max())
            report["profiles"] = profiles
            # Prefer the measured faster feasible shape; preserve objective and batch.
            chosen = min(profiles, key=lambda row: row["median_update_seconds"])["microbatch"]
            report["chosen_microbatch"] = chosen
            reset()
            policy = ExposurePolicy(budget_epochs=2)
            resolved = policy.resolve(len(rows), chosen, 128 // chosen)
            config = replace(
                base,
                microbatch_size=chosen,
                accumulation_steps=128 // chosen,
                max_steps=resolved["max_steps"],
                validation_steps=resolved["validation_steps"],
                save_steps=resolved["updates_per_epoch"],
                save_total_limit=2,
            )
            report["policy"], report["resolved"], report["config"] = (
                asdict(policy),
                resolved,
                asdict(config),
            )
            report["frozen_after_profile"] = (
                timed(report, sampler, "frozen_hash", lambda: frozen_digest(model)) == before
            )
            if not report["frozen_after_profile"]:
                raise RuntimeError("Profiling changed frozen state")
            tracking = start_tracking(
                {
                    "formulation": args.formulation,
                    "config": asdict(config),
                    "policy": asdict(policy),
                    "data": report["data"],
                    "source_sha256": report["source_sha256"],
                },
                args.output,
                project="qwen-spectral-gates",
                name=f"supervised-audit-{args.formulation}",
                group="ticket021-supervised-audit",
                mode=args.wandb_mode,
            )
            report["tracking"] = {"id": tracking.id, "url": tracking.url, "mode": args.wandb_mode}
            trainer = None
            evaluator = ge.ValidationEvaluator(
                tokenizer,
                handle=lambda: trainer.handle,
                manifest_path=MANIFEST,
                dataset_path=args.dataset,
                output_dir=args.output / "validation",
                batch_size=16,
            )

            def validation(live_model, step):
                # The scorer remains unchanged; wrappers only time generation and
                # non-generation forward calls, with explicit synchronization.
                split = {"generation_seconds": 0.0, "loss_forward_seconds": 0.0}
                in_generation = False
                original_generate = live_model.generate

                def generate(*a, **kw):
                    nonlocal in_generation
                    sync()
                    begin = time.perf_counter()
                    in_generation = True
                    try:
                        return original_generate(*a, **kw)
                    finally:
                        sync()
                        split["generation_seconds"] += time.perf_counter() - begin
                        in_generation = False

                forward_start = []

                def pre(module, inputs):
                    if not in_generation:
                        sync()
                        forward_start.append(time.perf_counter())

                def post(module, inputs, output):
                    if not in_generation:
                        sync()
                        split["loss_forward_seconds"] += time.perf_counter() - forward_start.pop()

                live_model.generate = generate
                hooks = [
                    live_model.register_forward_pre_hook(pre),
                    live_model.register_forward_hook(post),
                ]
                try:
                    metrics = timed(
                        report, sampler, "validation_total", lambda: evaluator(live_model, step)
                    )
                finally:
                    live_model.generate = original_generate
                    for hook in hooks:
                        hook.remove()
                report["evaluations"].append(
                    {
                        "step": step,
                        "examples_seen": trainer.committed_examples,
                        **split,
                        "metrics": metrics,
                        "result_path": str(evaluator.last_result_path),
                    }
                )
                save()
                print(
                    f"{args.formulation} step={step} validation={metrics['primary_accuracy']:.6f}"
                    f" CE={metrics['token_mean_answer_loss']:.6f}",
                    flush=True,
                )
                return metrics

            task = SupervisedTask(
                "counterfact-procedure",
                rows,
                prepared,
                validation,
                report["data"]
                | {
                    "response": "007 original factual answer",
                    "scorer": ge.file_digest(ge.EVALUATOR_SOURCE),
                },
                primary_score_name="primary_accuracy",
                selection_loss_name="token_mean_answer_loss",
            )
            recovery = RecoveryEvidence(args.output, config.validation_steps)
            clock = UpdateTimes(sampler)
            trainer = TimedTrainer(
                handle=handle,
                run_config=config,
                output_dir=args.output / "pilot",
                **task.trainer_kwargs(),
                selection_policy=policy,
                metric_sink=tracking.log,
                callbacks=[clock, recovery],
                timings=report["timings"],
                sampler=sampler,
            )
            recovery.trainer = trainer
            with preserve_evaluation_state(model):
                report["initial_fitting_CE"], count = timed(
                    report,
                    sampler,
                    "full_fitting_loss",
                    lambda: full_loss(model, batches, StepBudget()),
                )
            if count != identity["answer_tokens"]:
                raise RuntimeError("Full fitting objective count mismatch")
            train_started = time.perf_counter()
            trainer.train()
            report["pilot_seconds"] = time.perf_counter() - train_started
            report["update_times"] = clock.rows
            handle = trainer.handle
            report["selection"] = trainer.selection
            report["control"] = trainer.score_progress.state.copy()
            report["steps"], report["examples_seen"] = (
                trainer.state.global_step,
                trainer.committed_examples,
            )
            epochs, within = divmod(report["steps"], resolved["updates_per_epoch"])
            report["expected_examples_seen"] = epochs * len(rows) + min(within * 128, len(rows))
            report["answer_tokens_seen"] = trainer.answer_tokens
            report["input_tokens_seen"] = trainer.input_tokens
            report["unique_examples_seen"] = len(set(trainer.data_trace))
            optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
            report["optimizer_only_gates"] = optimized == {
                id(p) for _, p in handle.gate_parameters()
            }
            with preserve_evaluation_state(model):
                report["final_fitting_CE"], _ = timed(
                    report,
                    sampler,
                    "full_fitting_loss",
                    lambda: full_loss(model, batches, StepBudget()),
                )
            report["final_frozen_unchanged"] = (
                timed(report, sampler, "frozen_hash", lambda: frozen_digest(model)) == before
            )
            handle.save(args.output / "final-gates.pt")
            handle.restore()
            handle = timed(
                report,
                sampler,
                "selected_load",
                lambda: qg.load_gates(
                    model,
                    torch.load(
                        args.output / "pilot/best/gates.pt", map_location="cpu", weights_only=True
                    ),
                ),
            )
            trainer.handle = handle
            with preserve_evaluation_state(model):
                selected = validation(model, report["selection"]["step"])
                report["selected_fitting_CE"], _ = timed(
                    report,
                    sampler,
                    "full_fitting_loss",
                    lambda: full_loss(model, batches, StepBudget()),
                )
            report["selected_reload"] = selected
            report["reload_score_error"] = abs(
                selected["primary_accuracy"] - report["selection"]["primary_accuracy"]
            )
            report["reload_CE_error"] = abs(
                selected["token_mean_answer_loss"] - report["selection"]["token_mean_answer_loss"]
            )
            # Replaying one update uses the same run identity and complete
            # optimizer/scheduler/RNG/data state, without extending the horizon.
            replay = RecoveryEvidence(args.output, config.validation_steps, replay=True)
            trainer = TimedTrainer(
                handle=handle,
                run_config=config,
                output_dir=args.output / "recovery",
                **task.trainer_kwargs(),
                selection_policy=policy,
                callbacks=[replay],
                timings=report["timings"],
                sampler=sampler,
            )
            replay.trainer = trainer
            trainer.train(resume_from_checkpoint=str(args.output / "resume-input"))
            handle = trainer.handle
            reference = torch.load(args.output / "next.pt", map_location="cpu", weights_only=True)
            actual = torch.load(args.output / "replayed.pt", map_location="cpu", weights_only=True)
            report["resume_gate_max_abs_error"] = float(
                (reference["gates"] - actual["gates"]).abs().max()
            )
            report["resume_position_matches"] = actual["position"] == reference["position"]
            errors = []
            for key, state in reference["optimizer"]["state"].items():
                for name, value in state.items():
                    errors.append(
                        float((value - actual["optimizer"]["state"][key][name]).abs().max())
                    )
            report["resume_optimizer_max_abs_error"] = max(errors)
            report["resume_frozen_unchanged"] = (
                timed(report, sampler, "frozen_hash", lambda: frozen_digest(model)) == before
            )
            handle.restore()
            handle = None
            report["source_restored"] = (
                timed(report, sampler, "source_hash", lambda: frozen_digest(model)) == source_before
            )
            report["checks"] = {
                "frozen_profile": report["frozen_after_profile"],
                "frozen_training": report["final_frozen_unchanged"],
                "frozen_resume": report["resume_frozen_unchanged"],
                "source_restored": report["source_restored"],
                "gate_only_optimizer": report["optimizer_only_gates"],
                "selected_reload": report["reload_score_error"] == 0
                and report["reload_CE_error"] <= 1e-6,
                "resume_update": report["resume_gate_max_abs_error"] <= 1e-6,
                "resume_optimizer": report["resume_optimizer_max_abs_error"] <= 1e-6,
                "resume_data_position": report["resume_position_matches"],
                "exact_fitting_exposure": (
                    report["examples_seen"] == report["expected_examples_seen"]
                    and report["unique_examples_seen"] == min(report["examples_seen"], len(rows))
                ),
            }
            if not all(report["checks"].values()):
                raise RuntimeError("Required procedure verification failed")
            report["status"] = "completed"
        except BaseException as error:
            report.update(status="failed", error=f"{type(error).__name__}: {error}")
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
                        "selected_step": report.get("selection", {}).get("step"),
                    }
                )
                tracking.finish(exit_code=0 if report["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
