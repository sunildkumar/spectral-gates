"""Check pretrained Qwen spectral reconstruction and gate-training reproducibility.

Load a pinned Qwen checkpoint and CounterFact fitting/validation examples, compare
original and all-open factorized projections/logits, then compare uninterrupted
training, checkpoint reload/resume and equivalent accumulated/unsplit updates for
both gate families. Write numerical discrepancies, data order, memory, timing
and failure status as JSON and log metrics to W&B. Stop at the first failure,
20 update attempts or 1,800 seconds from GPU setup. Requires physical GPU 1 alone;
no test partition, generation scoring or LASER search is used. See GATE_TRAINING.md
for invocation and the numerical acceptance definitions.
"""

import argparse
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

# CUDA visibility must be constrained before importing torch.
if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
    raise SystemExit("Set CUDA_VISIBLE_DEVICES=1 (physical GPU 1 only)")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import wandb
from transformers import TrainerCallback, set_seed

from gate_data import AnswerOnlyCollator, answer_loss, load_manifest, load_partition
from gate_training import GateTrainer, RunConfig, file_digest, load_pretrained, write_json
from qwen_gates import MODEL, REVISION, GateTarget, apply_gates, verify_all_open


class Budget(TrainerCallback):
    def __init__(self, output, started, seconds):
        self.output, self.started = output, started
        self.seconds = seconds
        self.attempted = 0

    def check(self):
        if time.monotonic() - self.started >= self.seconds:
            raise RuntimeError(f"{self.seconds}-second GPU verification budget exhausted")

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.check()
        if self.attempted >= 20:
            raise RuntimeError("20-update verification budget exhausted")
        self.attempted += 1
        write_json(
            self.output / "budget.json",
            {
                "attempted_updates": self.attempted,
                "elapsed_seconds": time.monotonic() - self.started,
            },
        )


class Capture(TrainerCallback):
    def __init__(self, stop=None):
        self.stop, self.gradients = stop, []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        self.gradients.append(
            torch.cat(
                [
                    p.grad.detach().cpu().flatten().clone()
                    for p in model.parameters()
                    if p.requires_grad
                ]
            )
        )

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.stop:
            control.should_training_stop = True


def compare(actual, reference):
    difference = (actual - reference).abs()
    result = {
        "max_abs": float(difference.max()),
        "relative_l2": float(difference.norm() / reference.norm().clamp_min(1e-30)),
        "passed": bool(
            torch.isfinite(actual).all()
            and torch.isfinite(reference).all()
            and (difference <= 1e-5 + 1e-4 * reference.abs()).all()
        ),
    }
    if not result["passed"]:
        raise RuntimeError(f"Declared rtol=1e-4, atol=1e-5 failed: {result}")
    return result


def gates(handle):
    return torch.cat([p.detach().cpu().flatten().clone() for _, p in handle.gate_parameters()])


def frozen_state(model):
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.endswith("gate_logits")
    }


def assert_frozen(model, before):
    for key, value in model.state_dict().items():
        if key in before and not torch.equal(value.detach().cpu(), before[key]):
            raise RuntimeError(f"Frozen state changed: {key}")


def run(args):
    if args.output.exists():
        raise ValueError("Use a new output directory; an existing budget cannot be reset")
    args.output.mkdir(parents=True)
    # Model/data acquisition occurs before the GPU-time clock. All CUDA setup,
    # factorization, comparisons, training, checkpoint and evaluation time count.
    examples = load_partition(args.manifest, args.dataset, "diagnostics")
    if len(examples) != 24:
        raise ValueError("Expected ticket 007's fixed 24-example diagnostics")
    validation = load_partition(args.manifest, args.dataset, "validation")[:4]
    manifest = load_manifest(args.manifest)
    if manifest["model"] != {"name": MODEL, "revision": REVISION, "tokenizer_revision": REVISION}:
        raise ValueError("Manifest model/tokenizer revision mismatch")
    model, tokenizer = load_pretrained(allow_download=args.allow_download)
    wandb_dir = args.output / "wandb"
    wandb_dir.mkdir()
    wandb_run = wandb.init(
        project="qwen-gate-training",
        group="ticket-008",
        job_type="bounded-verification",
        name="ticket-008-bounded",
        mode=args.wandb_mode,
        dir=str(wandb_dir),
        config={
            "model": MODEL,
            "revision": REVISION,
            "physical_gpu": 1,
            "max_updates": 20,
            "gpu_seconds": args.gpu_seconds,
            "layer": args.layer,
        },
        settings=wandb.Settings(disable_code=True),
    )
    started = time.monotonic()
    budget = Budget(args.output, started, args.gpu_seconds)
    set_seed(11)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = model.to("cuda:0")
    model.config.use_cache = False
    collator = AnswerOnlyCollator(tokenizer, revision=REVISION, max_length=2048)
    report = {
        "status": "running",
        "physical_gpu": 1,
        "gpu_name": torch.cuda.get_device_name(0),
        "revision": REVISION,
        "dependency_commit": "70bd5a7543049a185d1f9e75e24a9f46c029cd9b",
        "fixture": {"layer": args.layer, "projection": "gate_proj"},
        "gpu_seconds_limit": args.gpu_seconds,
        "software": {
            name: version(name) for name in ("torch", "transformers", "accelerate", "wandb")
        },
        "source_sha256": {
            "verification": file_digest(__file__),
            "runner": file_digest(Path(__file__).resolve().parents[2] / "gate_training.py"),
            "integration": file_digest(Path(__file__).resolve().parents[2] / "qwen_gates.py"),
        },
        "wandb_url": wandb_run.url,
        "manifest_sha256": file_digest(args.manifest),
        "fitting_example_ids": [x["example_id"] for x in examples[:16]],
        "validation_example_ids": [x["example_id"] for x in validation],
        "comparison_tolerances": {"rtol": 1e-4, "atol": 1e-5},
        "formulations": {},
        "stages": {},
    }
    write_json(args.output / "report.json", report)
    factor_artifacts = None
    validation_passes = 0

    def validation_hook(live_model, step):
        nonlocal validation_passes
        budget.check()
        if validation_passes + len(validation) > 32:
            raise RuntimeError("Validation-example budget exhausted")
        validation_passes += len(validation)
        batch = collator(validation)
        batch = {k: v.to("cuda:0") if torch.is_tensor(v) else v for k, v in batch.items()}
        inputs = {k: v for k, v in collator.model_inputs(batch).items() if k != "labels"}
        losses = answer_loss(live_model(**inputs, use_cache=False).logits, batch)
        # Hook compatibility only; ticket 009 owns generation/accuracy scoring.
        return {
            "token_mean_answer_loss": float(
                losses["per_example_sum"].sum() / losses["answer_lengths"].sum()
            )
        }

    def execute(name, target, *, micro=1, accum=4, steps=4, stop=None, resume=None):
        budget.check()
        set_seed(11)
        handle = apply_gates(model, [target], factor_artifacts=factor_artifacts)
        before = frozen_state(model)
        initial = gates(handle)
        c = RunConfig(
            initialization_seed=11,
            training_seed=13,
            shuffle_seed=17,
            learning_rate=0.001,
            scheduler="constant",
            microbatch_size=micro,
            accumulation_steps=accum,
            max_steps=steps,
            validation_steps=4 if steps == 4 else 0,
        )
        capture = Capture(stop)
        wandb_run.define_metric(f"{name}/train/step", hidden=True)
        wandb_run.define_metric(f"{name}/*", step_metric=f"{name}/train/step")

        def log_metrics(metrics):
            wandb_run.log({f"{name}/{key}": value for key, value in metrics.items()})

        trainer = GateTrainer(
            handle=handle,
            run_config=c,
            train_dataset=examples[:16],
            data_collator=collator,
            output_dir=args.output / name,
            callbacks=[budget, capture],
            metric_sink=log_metrics,
            validation_hook=validation_hook,
            metadata={
                "manifest_sha256": report["manifest_sha256"],
                "tokenization": collator.tokenization_metadata(),
            },
        )
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        budget.check()
        assert_frozen(model, before)
        result = gates(trainer.handle)
        if not torch.isfinite(result).all() or torch.equal(initial, result):
            raise RuntimeError("No finite gate update")
        batch = collator(examples[:2])
        inputs = {
            k: v.to("cuda:0") for k, v in collator.model_inputs(batch).items() if k != "labels"
        }
        model.eval()
        with torch.no_grad():
            logits = model(**inputs, use_cache=False).logits.cpu()
        checkpoint = args.output / name / f"checkpoint-{trainer.state.global_step}"
        summary = {
            "steps": trainer.state.global_step,
            "last_metrics": trainer.last_record,
            "data_position": trainer.data_position(),
            "data_trace": trainer.data_trace,
            "frozen_unchanged": True,
            "checkpoint_files": sorted(p.name for p in checkpoint.iterdir()),
        }
        if any(p.name in ("model.safetensors", "pytorch_model.bin") for p in checkpoint.iterdir()):
            raise RuntimeError("Frozen backbone serialized")
        envelope = torch.load(checkpoint / "gates.pt", weights_only=True, map_location="cpu")
        trainer.handle.restore()
        from qwen_gates import load_gates

        reloaded = load_gates(model, envelope)
        with torch.no_grad():
            summary["reload_logits"] = compare(
                model(**inputs, use_cache=False).logits.cpu(), logits
            )
        reloaded.restore()
        report["stages"][f"{name}:{'resume' if resume else 'initial'}"] = summary
        write_json(args.output / "report.json", report)
        return result, capture.gradients, summary

    try:
        for formulation in ("independent", "cutoff"):
            target = (
                GateTarget(args.layer, "gate_proj", formulation, initial_gates=0.8)
                if formulation == "independent"
                else GateTarget(
                    args.layer,
                    "gate_proj",
                    formulation,
                    initial_cutoff=0.6
                    * (min(model.config.hidden_size, model.config.intermediate_size) + 1),
                    temperature=2,
                )
            )
            budget.check()
            handle = apply_gates(model, [target], factor_artifacts=factor_artifacts)
            report.setdefault("target_manifests", {})[formulation] = handle.manifest
            factor_artifacts = handle.factor_artifacts()
            batch = collator(examples[:2])
            ids, mask = batch["input_ids"].cuda(), batch["attention_mask"].cuda()
            cases = {"right": verify_all_open(handle, ids, mask)}
            left_ids, left_mask = torch.zeros_like(ids), torch.zeros_like(mask)
            for row in range(2):
                length = int(mask[row].sum())
                left_ids[row, -length:] = ids[row, :length]
                left_mask[row, -length:] = 1
            cases["left"] = verify_all_open(handle, left_ids, left_mask)
            length = int(mask[0].sum())
            cases["ordinary"] = verify_all_open(handle, ids[:1, :length], mask[:1, :length])
            # 006's owner-reviewed decision in dc15f08 keeps all original
            # thresholds and raw strict reports, but excludes padding-query
            # logits from acceptance for these masked objectives.
            for case in cases.values():
                case["accepted_for_masked_objectives"] = case["valid_logits"]["passed"] and all(
                    entry["weight_passed"] and entry["layer_output"]["passed"]
                    for entry in case["per_target"].values()
                )
            report["formulations"][formulation] = {"faithful_integration": cases}
            write_json(args.output / "report.json", report)
            if not all(case["accepted_for_masked_objectives"] for case in cases.values()):
                raise RuntimeError("Ticket 006 faithful integration tolerance failed")
            handle.restore()
            prefix = formulation
            whole, gradients, whole_report = execute(f"{prefix}-continuous", target)
            _, _, stopped_report = execute(f"{prefix}-restart", target, stop=2)
            resumed, resumed_gradients, resumed_report = execute(
                f"{prefix}-restart", target, resume=args.output / f"{prefix}-restart/checkpoint-2"
            )
            resumed_report["gate_comparison"] = compare(resumed, whole)
            resumed_report["gradient_comparisons"] = [
                compare(a, b) for a, b in zip(resumed_gradients, gradients[2:], strict=True)
            ]
            if (
                stopped_report["data_trace"] + resumed_report["data_trace"]
                != whole_report["data_trace"]
            ):
                raise RuntimeError("Resumed data order mismatch")
            split, split_grads, _ = execute(f"{prefix}-split", target, steps=1)
            unsplit, unsplit_grads, _ = execute(
                f"{prefix}-unsplit", target, micro=4, accum=1, steps=1
            )
            report["formulations"][formulation] = {
                "faithful_integration": cases,
                "continuous_stage": f"{prefix}-continuous:initial",
                "resumed_stage": f"{prefix}-restart:resume",
                "split_stage": f"{prefix}-split:initial",
                "unsplit_stage": f"{prefix}-unsplit:initial",
                "accumulation_gate_comparison": compare(split, unsplit),
                "accumulation_gradient_comparison": compare(split_grads[0], unsplit_grads[0]),
            }
            write_json(args.output / "report.json", report)
        report.update(
            status="passed",
            attempted_updates=budget.attempted,
            validation_example_passes=validation_passes,
            elapsed_seconds=time.monotonic() - started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
        )
        write_json(args.output / "report.json", report)
    except BaseException as error:
        report.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            attempted_updates=budget.attempted,
            elapsed_seconds=time.monotonic() - started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
        )
        write_json(args.output / "report.json", report)
        raise
    finally:
        wandb_run.summary["verification_status"] = report["status"]
        wandb_run.summary["attempted_updates"] = budget.attempted
        wandb_run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--layer", type=int, choices=(0, 27), required=True)
    parser.add_argument("--gpu-seconds", type=int, default=1800)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    arguments = parser.parse_args()
    if not 1 <= arguments.gpu_seconds <= 1800:
        parser.error("--gpu-seconds must be between 1 and 1800")
    run(arguments)
