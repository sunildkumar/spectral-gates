"""Compare a larger microbatch with a completed ten-update FineWeb profile.

Fresh gates repeat the same 64-chunk update windows, LR and cosine horizon using
the shared Trainer. Per-window CE, every target's gradients and final gates are
compared with the original microbatch-one reference. No validation or downstream
suite is repeated: this measures batching equivalence, throughput and memory,
not a new hyperparameter search or scientific training result.
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent / "experiments/gates/task-learning"))
from full_fitting import install_configured, runtime, target_configuration, write_json

import qwen_gates as qg
from experiment_tracking import start_tracking
from fineweb_lm import load_prepared
from gate_training import GateTrainer, NextTokenCrossEntropy, RunConfig, file_digest
from next_token_training import (
    PreparedTrainingDataset,
    ReferencedFactors,
    TrainingNextTokenCollator,
)
from qwen_recovery import frozen_digest
from train_fineweb_gates import ProfileBoundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--wandb-mode", choices=("online", "offline"), default="online")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        parser.error("Expose only the declared physical GPU")
    if args.microbatch_size not in (2, 4):
        parser.error("This bounded comparison supports microbatch 2 or 4")
    runtime()
    report = json.loads((args.profile / "report.json").read_text())
    if report["status"] != "profile_complete" or report["physical_gpu"] != args.physical_gpu:
        raise ValueError("Expected a completed profile on this GPU")
    for name, digest in report["sources"].items():
        if file_digest(Path(__file__).parent / name) != digest:
            raise ValueError(f"Reference runtime source changed: {name}")
    config = replace(
        RunConfig(**report["config"]),
        microbatch_size=args.microbatch_size,
        accumulation_steps=64 // args.microbatch_size,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "executed-verifier.py").write_bytes(Path(__file__).read_bytes())
    result = {
        "status": "running",
        "diagnostic_only": True,
        "profile": str(args.profile.resolve()),
        "config": asdict(config),
        "optimizer_updates": 10,
        "source_sha256": file_digest(__file__),
        "acceptance": {
            "training_ce_atol": 1e-5,
            "gradient_rtol": 1e-4,
            "gradient_atol": 1e-7,
            "gate_logits_rtol": 1e-4,
            "gate_logits_atol": 1e-5,
        },
        "disposition": "discard; research restarts from original near-open gates",
        "validation_evaluations": 0,
        "downstream_evaluations": 0,
    }
    started = time.monotonic()
    tracking = None
    try:
        binding = json.loads(
            (Path(__file__).parent / "experiments/base-evaluation/artifacts.json").read_text()
        )
        baseline = json.loads(Path(binding["baseline_index"]["path"]).read_text())
        prepared = Path(baseline["lm"]["metadata"]["prepared_manifest"]).parent
        data = load_prepared(prepared)
        target_args = argparse.Namespace(
            targets=Path(next(iter(report["factor_sources"].values()))["path"]).parent.parent
            / f"{report['formulation']}-targets.json"
        )
        targets, sources = target_configuration(target_args)
        codec = ReferencedFactors(sources)
        if codec.references != report["factor_sources"]:
            raise ValueError("Original factor references changed")
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").requires_grad_(False)
        handle = install_configured(model, targets, sources)
        frozen_before = frozen_digest(model)
        tracking = start_tracking(
            {
                "config": asdict(config),
                "reference": str(args.profile.resolve()),
                "purpose": "microbatch equivalence and throughput only",
                "formulation": report["formulation"],
            },
            args.output,
            project="qwen-spectral-gates",
            name=f"fineweb-{report['formulation']}-batch4",
            group="ticket020-fineweb",
            mode=args.wandb_mode,
        )
        result["tracking"] = {"id": tracking.id, "url": tracking.url, "mode": args.wandb_mode}
        trainer = GateTrainer(
            handle=handle,
            run_config=config,
            train_dataset=PreparedTrainingDataset(data, prepared / "manifest.json"),
            data_collator=TrainingNextTokenCollator(
                tokenizer.pad_token_id or tokenizer.eos_token_id
            ),
            objective=NextTokenCrossEntropy(),
            output_dir=args.output,
            metadata={
                "diagnostic_batch_comparison": str(args.profile.resolve()),
                "factor_sources": codec.references,
                "reference_sources": report["sources"],
            },
            checkpoint_io=codec,
            metric_sink=tracking.log,
        )
        trainer.add_callback(ProfileBoundary(10))
        training_started = time.monotonic()
        trainer.train()
        result["training_seconds_including_checkpoints"] = time.monotonic() - training_started
        trainer.save_model(args.output / "final")
        if trainer.state.global_step != 10:
            raise RuntimeError("Expected exactly ten diagnostic updates")
        original_rows = [
            json.loads(line) for line in (args.profile / "metrics.jsonl").read_text().splitlines()
        ]
        reference = {r["train/step"]: r for r in original_rows if "train/window_valid_targets" in r}
        actual_rows = [
            json.loads(line) for line in (args.output / "metrics.jsonl").read_text().splitlines()
        ]
        actual = {r["train/step"]: r for r in actual_rows if "train/window_valid_targets" in r}
        if set(actual) != set(reference):
            raise RuntimeError("Update coverage differs")
        ce_errors, gradient_errors, failures = {}, {}, []
        for step, row in actual.items():
            source = reference[step]
            if row["train/window_valid_targets"] != source["train/window_valid_targets"]:
                failures.append(f"target_count_step{step}")
            ce_errors[step] = abs(row["train/loss"] - source["train/loss"])
            if ce_errors[step] > 1e-5:
                failures.append(f"ce_step{step}")
            for path in handle.module_paths:
                key = f"{path}/gradient_norm"
                gradient_errors[f"{step}:{path}"] = abs(row[key] - source[key])
                if not math.isclose(row[key], source[key], rel_tol=1e-4, abs_tol=1e-7):
                    failures.append(f"gradient_step{step}:{path}")
        final = json.loads((args.profile / "final-profile.json").read_text())["targets"]
        gate_errors = {}
        for path, module in handle.gated_modules().items():
            expected = torch.tensor(final[path]["gate_logits"], dtype=torch.float32)
            observed = module.gate_logits.detach().cpu()
            gate_errors[path] = float((observed - expected).abs().max())
            if not torch.allclose(observed, expected, rtol=1e-4, atol=1e-5):
                failures.append(f"gate_logits:{path}")
        unchanged = frozen_digest(model) == frozen_before
        if not unchanged:
            failures.append("frozen_state")
        result.update(
            status="failed" if failures else "passed",
            failures=failures,
            ce_errors={str(step): error for step, error in ce_errors.items()},
            maximum_ce_error=max(ce_errors.values()),
            maximum_gradient_norm_error=max(gradient_errors.values()),
            gate_logit_max_errors=gate_errors,
            maximum_gate_logit_error=max(gate_errors.values()),
            frozen_unchanged=unchanged,
            valid_targets=trainer.answer_tokens,
            valid_targets_per_second=trainer.answer_tokens
            / result["training_seconds_including_checkpoints"],
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        if failures:
            raise RuntimeError("Batch comparison failed; inspect retained raw diagnostics")
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        write_json(args.output / "verification.json", result)
        if tracking:
            tracking.finish(exit_code=0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
