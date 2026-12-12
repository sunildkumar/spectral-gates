"""Fit all Qwen3-0.6B Base parameters on the locked Ticket 039 FEVER split.

Rank three short LR pilots using validation only, then restart one fixed-horizon
fit. Share the answer objective, example order and product-FLOP estimator with
the original FEVER methods and measure assessment only after reloading the
validation winner.
"""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from transformers import set_seed
from transformers.trainer_utils import IntervalStrategy

import qwen_gates as qg
from fever_compute import (
    CountedTrainer,
    ForwardCosts,
    Measurements,
    data_for,
    initial_metrics,
    publish,
    read,
    score,
    split_manifest,
    validation_steps,
)
from gate_training import RunConfig, TrainingDiagnostics, content_digest, file_digest
from qwen_recovery import frozen_digest
from supervised_campaign import build_task, expected_exposure, hardware, lease

METHOD = "full-finetune"
TRAINABLE_PARAMETERS = 596_049_920
PILOT_LRS = (3e-6, 1e-5, 3e-5)
PILOT_STEPS = 20
FIT_STEPS = 200
SPLIT_SHA256 = "b180948b8595c3296330b75e80f928ecb850b44c015c035bcfe4fdeb3f9f3bde"
SPLIT_IDENTITY_SHA256 = "620a31868903a69452d37d8b1222e875dd42374aba273a433ef28dc91384b635"


class FullParameterHandle:
    """Declare every unique trainable parameter, including the tied vocabulary weight."""

    def __init__(self, model, base_digest):
        self.model = model.requires_grad_(True)
        self.parameters = tuple(model.named_parameters())
        self.manifest = {
            "targets": [
                {"module_path": name, "shape": list(p.shape), "target": "full_parameter"}
                for name, p in self.parameters
            ],
            "adaptation_identity": {
                "method": METHOD,
                "base_weights_sha256": base_digest,
                "model": qg.MODEL,
                "revision": qg.REVISION,
            },
        }
        if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
            raise ValueError("Expected the pinned tied embedding/output weight")
        if sum(parameter.numel() for _, parameter in self.parameters) != TRAINABLE_PARAMETERS:
            raise ValueError("Full fine-tuning parameter count changed")

    def gate_parameters(self):
        return self.parameters

    def training_diagnostics(self, before, norms):
        # The full-weight run checks gradients and final updates without a second GPU model.
        return {}


class FullDiagnostics(TrainingDiagnostics):
    """Verify full gradient and optimizer coverage without per-step weight clones."""

    def on_train_begin(self, args, state, control, **kwargs):
        super().on_train_begin(args, state, control, **kwargs)
        optimizer = self.trainer.optimizer
        declared = {id(p) for _, p in self.trainer.handle.gate_parameters()}
        actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
        if set(actual) != declared or len(actual) != len(declared):
            raise ValueError("Adam must update each unique model parameter exactly once")

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.learning_rate = self.trainer.optimizer.param_groups[0]["lr"]
        grads = [p.grad for _, p in self.trainer.handle.gate_parameters()]
        if any(grad is None for grad in grads):
            raise RuntimeError("Missing full-model gradient")
        self.gradient_norm = float(torch.stack([grad.norm() for grad in grads]).norm())
        if not math.isfinite(self.gradient_norm):
            raise RuntimeError("Nonfinite full-model gradient")


class FullCheckpointIO:
    """Supply a model-wide state dict to validation's checkpoint write."""

    def snapshot(self, handle):
        # No mutation occurs while validate() synchronously writes this state.
        return handle.model.state_dict()


class FullTrainer(CountedTrainer):
    """Use the shared training objective and save the selected full model atomically."""

    def __init__(self, **kwargs):
        super().__init__(checkpoint_io=FullCheckpointIO(), **kwargs)
        self.remove_callback(TrainingDiagnostics)
        self.add_callback(FullDiagnostics(self))
        self.args.save_strategy = IntervalStrategy.NO

    def identity(self):
        return super().identity() | {
            "cosine_horizon": FIT_STEPS,
            "checkpoint_policy": "selected weights only, updated at validation improvements",
        }

    def create_scheduler(self, num_training_steps, optimizer=None):
        # The pilot steps use the prefix of the production schedule.
        return super().create_scheduler(FIT_STEPS, optimizer=optimizer)

    def _save_selection(self):
        path = Path(self.args.output_dir) / "best"
        path.mkdir(parents=True, exist_ok=True)
        temporary = path / "model.pt.tmp"
        torch.save(self.selection_gates, temporary)
        os.replace(temporary, path / "model.pt")
        self.selection_gates = None
        temporary = path / "selection.json.tmp"
        temporary.write_text(json.dumps(self.selection, allow_nan=False) + "\n")
        os.replace(temporary, path / "selection.json")


def checkpoint_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configuration(learning_rate, steps):
    return RunConfig(
        initialization_seed=11,
        training_seed=13,
        shuffle_seed=17,
        learning_rate=learning_rate,
        scheduler="cosine",
        microbatch_size=8,
        accumulation_steps=16,
        max_steps=steps,
        validation_steps=0,
    )


def choose_pilot(root, split):
    reports = [read(root / f"pilot-{i}" / "result.json") for i in range(len(PILOT_LRS))]
    for report, rate in zip(reports, PILOT_LRS, strict=True):
        if (
            report["split_identity_sha256"] != split
            or report["config"] != vars(configuration(rate, PILOT_STEPS))
            or report["cosine_horizon"] != FIT_STEPS
            or report["test"] is not None
        ):
            raise ValueError("Pilot results do not match the validation-only plan")
    if (
        len(
            {
                (r["ordered_ids_sha256"], r["ordered_input_tokens"], r["base_weights_sha256"])
                for r in reports
            }
        )
        != 1
    ):
        raise ValueError("Pilots disagree on fitting exposure or initial weights")
    winner = min(
        reports,
        key=lambda r: (
            -r["selection"]["primary_score"],
            r["selection"]["selection_ce"],
            r["config"]["learning_rate"],
        ),
    )
    return winner["config"]["learning_rate"], {
        "pilot_total_flops": sum(r["training_flops"] for r in reports),
        "pilot_total_seconds": sum(r["seconds"] for r in reports),
        "selected_learning_rate": winner["config"]["learning_rate"],
        "selection_rule": "best validation accuracy, then answer CE, then smaller learning rate",
        "reports": [
            {"learning_rate": rate, "sha256": file_digest(root / f"pilot-{i}" / "result.json")}
            for i, rate in enumerate(PILOT_LRS)
        ],
    }


def train(model, tokenizer, fit, validation, test, args, config, pilot):
    base = frozen_digest(model)
    handle = FullParameterHandle(model, base)
    task = build_task(fit, validation, tokenizer, args.output / "validation.jsonl", batch_size=4)
    trainer = FullTrainer(
        handle=handle,
        run_config=config,
        train_dataset=task.fitting,
        data_collator=task.collator,
        output_dir=args.output / "fit",
        validation_hook=task.validation,
        selection_metric="primary_score",
        selection_loss_metric="selection_ce",
        metadata=task.identity,
    )
    trainer.costs = ForwardCosts(model)
    schedule = validation_steps(config.max_steps)
    measurements = Measurements(trainer, args.output, schedule, TRAINABLE_PARAMETERS)
    trainer.add_callback(measurements)
    start = time.perf_counter()
    try:
        trainer.train()
    finally:
        trainer.costs.close()
    if trainer.state.global_step != config.max_steps or frozen_digest(model) == base:
        raise RuntimeError("Fitting failed the update budget or the backbone did not change")
    if [0, *(row["step"] for row in measurements.observed)] != schedule:
        raise RuntimeError("Observed validation schedule differs from the frozen cadence")
    replay = expected_exposure(task.fitting, task.collator, config, config.max_steps)
    if replay["ids"] != trainer.data_trace or replay["input_tokens"] != trainer.input_tokens:
        raise RuntimeError("Committed train order or input token coverage differs from replay")
    initial = initial_metrics(args.output)
    baseline = read(args.reference / "laser-compose" / "baseline.json")
    if initial["primary_score"] != baseline["primary_score"]:
        raise RuntimeError("Dense initialization validation accuracy differs from Ticket 039")
    ordered_ids = content_digest(trainer.data_trace)
    if not pilot:
        reference = read(args.reference / "lora-r1" / "result.json")
        if (
            ordered_ids != reference["ordered_ids_sha256"]
            or trainer.input_tokens != reference["ordered_input_tokens"]
        ):
            raise RuntimeError("Full fitting exposure does not match Ticket 039")

    checkpoint = args.output / "fit" / "best" / "model.pt"
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    model.load_state_dict(saved, strict=True)
    for name, tensor in model.state_dict().items():
        if not torch.equal(tensor.detach().cpu(), saved[name]) or not torch.isfinite(tensor).all():
            raise RuntimeError(f"Selected checkpoint reload is nonfinite or changed {name}")
    del saved
    metrics = score(model, tokenizer, validation, 4)
    for key in ("primary_score", "selection_ce"):
        if not math.isclose(metrics[key], trainer.selection[key], rel_tol=1e-6, abs_tol=1e-6):
            raise RuntimeError("Reload changed the selected validation result")
    test_metrics = score(model, tokenizer, test, 4) if test else None
    return {
        "method": METHOD,
        "trainable_parameters": TRAINABLE_PARAMETERS,
        "config": vars(config),
        "cosine_horizon": FIT_STEPS,
        "initial": initial,
        "curve": measurements.observed,
        "selection": trainer.selection,
        "test": test_metrics,
        "training_flops": measurements.total,
        "mean_flops_per_step": measurements.total / config.max_steps,
        "examples_seen": len(trainer.data_trace),
        "ordered_ids_sha256": ordered_ids,
        "ordered_input_tokens": trainer.input_tokens,
        "seconds": time.perf_counter() - start,
        "checkpoint_sha256": checkpoint_sha256(checkpoint),
        "selected_reload": "all state tensors bit-identical; validation score and loss verified",
        "base_weights_sha256": base,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "manifest", "reference", "pilot-root", "output", "lease-root"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--host", required=True, choices=("bumbershoot1", "bumbershoot2"))
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--pilot-index", type=int, choices=range(len(PILOT_LRS)))
    args = parser.parse_args()

    manifest, pool, rows = split_manifest(args.source)
    identity = manifest["identity_sha256"]
    if (
        file_digest(args.manifest) != SPLIT_SHA256
        or identity != SPLIT_IDENTITY_SHA256
        or manifest != read(args.manifest)
    ):
        raise ValueError("Frozen FEVER split does not reproduce")
    pilot = args.pilot_index is not None
    if pilot:
        rate, tuning = PILOT_LRS[args.pilot_index], None
    else:
        rate, tuning = choose_pilot(args.pilot_root, identity)
    config = configuration(rate, PILOT_STEPS if pilot else FIT_STEPS)
    args.output.mkdir(parents=True, exist_ok=False)
    device = {"host": args.host, "uuid": args.uuid}
    with lease(args.lease_root, device, f"039/full-finetune/{args.output.name}"):
        try:
            publish(args.output / "hardware.json", hardware(device))
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            set_seed(config.initialization_seed)
            model, tokenizer = qg.load_pretrained()
            model.to("cuda:0").eval()
            fit = data_for(manifest, pool, rows, "fitting")
            validation = data_for(manifest, pool, rows, "selection_validation")
            test = None if pilot else data_for(manifest, pool, rows, "assessment")
            result = train(model, tokenizer, fit, validation, test, args, config, pilot)
            publish(
                args.output / "result.json",
                result | {"split_identity_sha256": identity, "tuning": tuning},
            )
        except BaseException as error:
            publish(
                args.output / "failure.json", {"type": type(error).__name__, "message": str(error)}
            )
            raise


if __name__ == "__main__":
    main()
