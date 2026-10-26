"""Extend completed constant-rate recovery runs while preserving training state.

Copy gate-only checkpoints and change only their finite optimizer-step horizon.
This migration is limited to constant schedules with zero warmup, whose learning
rates do not depend on that horizon. The shared Trainer still validates data,
targets, optimizer settings, software, RNG and data position when resuming.
The original checkpoints remain untouched. Three full-logit cases continue from
200 to at most 400 updates using their existing teacher caches. Absolute error
against the known gates determines parameter recovery; output matching remains
a separate diagnostic. Earlier attempts count against one cumulative
3,600-second GPU setup/run limit.
"""

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch

from fineweb_recovery import CacheCollator, digest, json_digest, measure, write_json
from gate_training import FullModelOutputMSE, GateTrainer, RunConfig, load_pretrained
from qwen_gates import load_gates
from qwen_recovery import MODULE_PATH, Budget, acceptance, frozen_digest, recovery_diagnostics

CASES = ("cutoff-full-0.3", "independent-full-0.2", "independent-full-0.8")
PARAMETER_CRITERIA = {
    "cutoff_absolute_error_max": 1.0,
    "independent_gate_max_abs_error_max": 0.01,
    "selection": "final budgeted state, no check-data selection or loss-ratio requirement",
}


class ContinuationBudget(Budget):
    """Limit added updates and reserve time for a final measurement/checkpoint."""

    def on_step_begin(self, args, state, control, **kwargs):
        if self.attempted >= 600:
            raise RuntimeError("Continuation 600-update budget exhausted")
        super().on_step_begin(args, state, control, **kwargs)

    def on_step_end(self, args, state, control, **kwargs):
        if self.seconds - (time.monotonic() - self.started) < 60:
            control.should_training_stop = True
            control.should_save = True


def parameter_recovery(module, teacher_gates):
    """Measure errors against the known parameters, independent of output loss."""
    result = recovery_diagnostics(module, teacher_gates)
    difference = module.gates.detach() - teacher_gates.to(module.gates.device)
    result["gate_rmse"] = float(difference.square().mean().sqrt())
    if module.formulation == "cutoff":
        result["target_cutoff"] = 0.6 * (len(teacher_gates) + 1)
        result["tolerance"] = PARAMETER_CRITERIA["cutoff_absolute_error_max"]
        result["passed"] = result["cutoff_absolute_error"] <= result["tolerance"]
    else:
        result["target_gate"] = 0.5
        result["tolerance"] = PARAMETER_CRITERIA["independent_gate_max_abs_error_max"]
        result["passed"] = result["gate_max_abs_error"] <= result["tolerance"]
    return result


def extend_constant_checkpoint(source, destination, max_steps):
    """Copy a complete checkpoint, recording a horizon-only identity migration."""
    source, destination = Path(source), Path(destination)
    identity = json.loads((source / "run.json").read_text())
    saved = json.loads((source / "runner.json").read_text())
    config = identity["config"]
    if config["scheduler"] != "constant" or config["warmup_steps"] != 0:
        raise ValueError("Only constant schedules with zero warmup can extend their horizon")
    if (
        saved["global_step"] != config["max_steps"]
        or not config["max_steps"] < max_steps <= 400
        or saved["global_step"]
        != json.loads((source / "trainer_state.json").read_text())["global_step"]
    ):
        raise ValueError("Expected a completed run and an extended horizon of at most 400")
    hashes = {p.name: digest(p.read_bytes()) for p in source.iterdir() if p.is_file()}
    updated = RunConfig(**(config | {"max_steps": max_steps}))
    # Refuse an existing destination rather than modifying an earlier migration.
    shutil.copytree(source, destination)
    identity["config"] = dict(vars(updated))
    write_json(destination / "run.json", identity)
    migration = {
        "source_checkpoint": str(source.resolve()),
        "source_file_sha256": hashes,
        "old_max_steps": config["max_steps"],
        "new_max_steps": max_steps,
        "changed_identity_fields": ["config.max_steps"],
        "schedule": "constant, zero warmup; horizon independent",
    }
    write_json(destination / "horizon-migration.json", migration)
    return updated, identity, migration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-seconds", type=int, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise SystemExit("Expose only the assigned physical GPU 1")
    original = json.loads((args.original_run / "report.json").read_text())
    if original["status"] != "completed" or original["attempted_updates"] != 2400:
        raise ValueError("Finish the original fixed experiment before extending its budget")
    earlier = sum(
        json.loads(
            (Path(__file__).parent / "experiments/gates/recovery-ticket010" / name).read_text()
        )["elapsed_seconds"]
        for name in ("attempt1-loader-error.json", "attempt2-fidelity-failure.json")
    )
    prior_seconds = earlier + original["elapsed_seconds"]
    if not 0 < args.gpu_seconds <= math.floor(3600 - prior_seconds):
        raise ValueError("Continuation would exceed the cumulative GPU time cap")
    output = args.output.resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Keep large checkpoints outside the repository")
    output.mkdir(parents=True, exist_ok=False)
    budget = ContinuationBudget(output, args.gpu_seconds)
    report = {
        "status": "started",
        "prior_gpu_seconds": prior_seconds,
        "prior_updates": 2400,
        "maximum_additional_updates": 600,
        "cases": list(CASES),
        "parameter_criteria": PARAMETER_CRITERIA,
        "gpu_seconds_limit": args.gpu_seconds,
        "original_report_sha256": digest((args.original_run / "report.json").read_bytes()),
        "source_sha256": {
            name: digest((Path(__file__).parent / name).read_bytes())
            for name in (
                "continue_qwen_recovery.py",
                "qwen_recovery.py",
                "gate_training.py",
                "qwen_gates.py",
                "fineweb_recovery.py",
                "spectral_gating.py",
            )
        },
        "recoveries": {},
    }
    write_json(output / "report.json", report)
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, _ = load_pretrained()
        model.to("cuda:0").eval()
        hook = model.register_forward_pre_hook(budget.check)
        try:
            objective, collator = FullModelOutputMSE(), CacheCollator("full")
            for key in CASES:
                budget.check()
                if budget.seconds - (time.monotonic() - budget.started) < 75:
                    break
                formulation = key.split("-")[0]
                index = json.loads(
                    (args.original_run / f"{formulation}-teacher/index.json").read_text()
                )
                descriptors = index["documents"]
                teacher_gates = torch.tensor(
                    index["identity"]["teacher_gates"], dtype=torch.float32
                )
                parts = {
                    part: [row for row in descriptors if row["partition"] == part]
                    for part in ("fitting", "check")
                }
                config, identity, migration = extend_constant_checkpoint(
                    args.original_run / key / "checkpoint-200", output / key / "resume", 400
                )
                if identity["metadata"]["target_cache"] != json_digest(descriptors) or identity[
                    "metadata"
                ]["known_target_gates_sha256"] != digest(teacher_gates.numpy().tobytes()):
                    raise ValueError("Continuation teacher identity disagrees with checkpoint")
                handle = load_gates(
                    model,
                    torch.load(
                        output / key / "resume/gates.pt", map_location="cpu", weights_only=True
                    ),
                )
                before = frozen_digest(model)
                before_parameters = parameter_recovery(
                    handle.gated_modules()[MODULE_PATH], teacher_gates
                )
                torch.cuda.reset_peak_memory_stats(0)

                def fitting_curve(
                    current_model, step, fitting=parts["fitting"], known_gates=teacher_gates
                ):
                    values = measure(current_model, fitting, objective, collator)
                    parameters = parameter_recovery(
                        current_model.get_submodule(MODULE_PATH), known_gates
                    )
                    return {
                        **{f"recovery/fitting_{name}": value for name, value in values.items()},
                        **{
                            f"parameters/{name}": value
                            for name, value in parameters.items()
                            if isinstance(value, (int, float))
                        },
                    }

                trainer = GateTrainer(
                    handle=handle,
                    run_config=config,
                    train_dataset=parts["fitting"],
                    data_collator=collator,
                    output_dir=output / key,
                    objective=objective,
                    metadata=identity["metadata"],
                    validation_hook=fitting_curve,
                    callbacks=[budget],
                )
                try:
                    trainer.train(resume_from_checkpoint=str(output / key / "resume"))
                    budget.check()
                    final = {
                        part: measure(model, data, objective, collator)
                        for part, data in parts.items()
                    }
                    after = frozen_digest(model)
                    if before != after:
                        raise RuntimeError("Frozen state changed during continuation")
                    trainer.save_model(output / key / "final")
                    source_result = original["recoveries"][key]
                    result = {
                        "migration": migration,
                        "initial": source_result["initial"],
                        "before_continuation": source_result["final"],
                        "final": final,
                        "original_protocol_acceptance": acceptance(
                            source_result["initial"],
                            final,
                            "full",
                            protocol_version=original["protocol"]["version"],
                        ),
                        "before_parameters": before_parameters,
                        "final_parameters": parameter_recovery(
                            trainer.handle.gated_modules()[MODULE_PATH], teacher_gates
                        ),
                        "frozen_sha256_before": before,
                        "frozen_sha256_after": after,
                        "steps": trainer.state.global_step,
                        "additional_steps": trainer.state.global_step - 200,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
                    }
                    report["recoveries"][key] = result
                    write_json(output / key / "recovery.json", result)
                    write_json(output / "report.json", report)
                finally:
                    trainer.handle.restore()
        finally:
            hook.remove()
        report["status"] = (
            "completed"
            if len(report["recoveries"]) == len(CASES)
            and all(result["steps"] == 400 for result in report["recoveries"].values())
            else "budget_limited"
        )
        report["passed"] = len(report["recoveries"]) == len(CASES) and all(
            result["final_parameters"]["passed"] for result in report["recoveries"].values()
        )
        budget.check()
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - budget.started
        report["cumulative_gpu_seconds"] = prior_seconds + report["elapsed_seconds"]
        report["additional_updates"] = budget.attempted
        report["cumulative_updates"] = 2400 + budget.attempted
        write_json(output / "report.json", report)


if __name__ == "__main__":
    main()
