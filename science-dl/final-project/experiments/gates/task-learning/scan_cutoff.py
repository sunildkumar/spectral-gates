"""Measure full-fitting answer loss at ten explicit smooth-cutoff settings.

Reuse the original FP32 layer-26 factors, temperature 32 and the same 24
CounterFact fitting examples as the learned gates. Each setting receives one
teacher-forced pass over the complete subset, using the maintained answer-only
collator/loss. No optimizer, generation scoring, validation/test examples or
adaptive refinement is used. Save requested/realized cutoffs, per-example NLL,
aggregate CE, data/source identities and frozen-state checks in a new directory.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, answer_loss, load_partition
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, TARGET_PATH, build_proposal

CUTOFFS = (0.001, 128, 256, 384, 512, 640, 768, 820, 922.5, 1024.999)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--factor-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("Expose physical GPU 0 only")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    directory = Path(__file__).resolve().parent
    verification = json.loads((directory / "gpu-verification.json").read_text())
    if (
        ge.file_digest(args.factor_checkpoint)
        != verification["precision_diagnostic"]["factor_checkpoint_sha256"]
    ):
        raise ValueError("Expected the original FP32 factor artifact")
    if not json.loads((directory / "numerical-acceptance.json").read_text())[
        "accepted_for_task_fitting"
    ]:
        raise ValueError("Numerical acceptance required")
    proposal = build_proposal()
    examples = load_partition(MANIFEST, args.dataset, "diagnostics")
    if [row["example_id"] for row in examples] != proposal["data"]["example_ids"]:
        raise ValueError("Fitting IDs/order mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {
        "status": "running",
        "model": proposal["model"],
        "data": proposal["data"],
        "cutoffs_requested": CUTOFFS,
        "measurement_limit": 10,
        "examples_per_measurement": 24,
        "temperature": 32,
        "boundary_note": "Finite interior cutoffs near 0 and 1025; neither is the all-open control.",
        "optimization_steps": 0,
        "generation_scored": False,
        "test_evaluated": False,
        "entry_sha256": ge.file_digest(__file__),
        "source_sha256": {
            name: ge.file_digest(Path(qg.__file__).with_name(name))
            for name in ("qwen_gates.py", "spectral_gating.py", "gate_data.py", "task_learning.py")
        },
        "measurements": [],
    }

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        ge.write_json(args.output / "report.json", report)

    handle = None
    try:
        torch.manual_seed(11)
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
        handle.restore()
        handle = None
        handle = qg.apply_gates(
            model,
            [qg.GateTarget(26, "down_proj", "cutoff", initial_cutoff=922.5, temperature=32)],
            factor_artifacts=artifacts,
        )
        module = handle.gated_modules()[TARGET_PATH]
        before = frozen_digest(model)
        report["target_manifest"] = handle.manifest
        report["frozen_sha256_before"] = before
        collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
        batches = [
            {
                key: value.to("cuda:0") if torch.is_tensor(value) else value
                for key, value in collator([example]).items()
            }
            for example in examples
        ]
        report["tokenization"] = collator.tokenization_metadata()
        model.eval()
        with torch.inference_mode():
            for cutoff in CUTOFFS:
                if len(report["measurements"]) >= 10:
                    raise RuntimeError("Ten-measurement limit exhausted")
                if time.monotonic() - started >= 600:
                    raise RuntimeError("600-second scan limit exhausted")
                module.gate_logits.copy_(
                    torch.logit(module.s.new_tensor(cutoff / (module.s.numel() + 1)))
                )
                values = []
                for batch in batches:
                    logits = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        use_cache=False,
                    ).logits
                    if not torch.isfinite(logits).all():
                        raise RuntimeError("Nonfinite model output")
                    measured = answer_loss(logits, batch)
                    values.append(
                        {
                            "example_id": batch["example_ids"][0],
                            "answer_nll": float(measured["per_example_sum"][0]),
                            "answer_tokens": int(measured["answer_lengths"][0]),
                        }
                    )
                    del logits
                ce = sum(row["answer_nll"] for row in values) / sum(
                    row["answer_tokens"] for row in values
                )
                if not math.isfinite(ce):
                    raise RuntimeError("Nonfinite full-fitting CE")
                report["measurements"].append(
                    {
                        "requested_cutoff": cutoff,
                        "actual_cutoff": float(module.cutoff),
                        "answer_cross_entropy": ce,
                        "examples": len(values),
                        "per_example": values,
                    }
                )
                save()
                print(
                    f"{len(report['measurements'])}/10: c={float(module.cutoff):.6f} CE={ce:.9f}",
                    flush=True,
                )
        report["frozen_sha256_after"] = frozen_digest(model)
        report["frozen_unchanged"] = report["frozen_sha256_after"] == before
        handle.restore()
        handle = None
        report["source_frozen_unchanged"] = frozen_digest(model) == source_before
        if not report["frozen_unchanged"] or not report["source_frozen_unchanged"]:
            raise RuntimeError("Frozen state changed")
        baseline = json.loads((directory / "fitting/report.json").read_text())
        expected = baseline["formulations"]["cutoff"]["evaluations"][0]["metrics"][
            "token_mean_answer_loss"
        ]
        actual = next(
            p["answer_cross_entropy"]
            for p in report["measurements"]
            if p["requested_cutoff"] == 922.5
        )
        report["initial_loss_parity_error"] = abs(actual - expected)
        if report["initial_loss_parity_error"] > 1e-7:
            raise RuntimeError("Teacher-forced loss differs from original evaluator")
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
