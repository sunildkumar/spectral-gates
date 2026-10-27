"""Test whether learned independent gates depend on their component assignments.

Evaluate a fitting-selected independent checkpoint and five controls on all
CounterFact fitting examples: three seeded gate permutations, descending-sorted
gates, and uniform gates with the same mean. Permutations and sorting preserve
the gate distribution while changing its alignment with singular components.
Use the original FP32 factors, perform no optimizer updates, and leave validation
and test unscored. Record exact frozen-state checks and baseline loss parity.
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
from fit_full_cutoff import Budget, full_loss
from scan_cutoff_full import batches_in_order
from transformers import set_seed

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_partition
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, TARGET_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("Expose physical GPU 0 only")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    training = json.loads(args.training_report.read_text())
    if training["status"] != "completed" or training["formulation"] != "independent":
        raise ValueError("Expected a completed independent training report")
    if ge.file_digest(MANIFEST) != training["data"]["manifest_sha256"]:
        raise ValueError("Expected identical fitting data")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if set(checkpoint["targets"]) != {TARGET_PATH}:
        raise ValueError("Expected exactly the selected down_proj matrix")
    saved = checkpoint["targets"][TARGET_PATH]
    best = min(training["evaluations"], key=lambda point: point["fitting_CE"])
    if (
        saved["formulation"] != "independent"
        or saved["state_dict"]["gate_logits"].tolist() != best["gate_logits"]
    ):
        raise ValueError("Expected the fitting-selected independent checkpoint")
    examples = load_partition(MANIFEST, args.dataset, "fitting")
    if len(examples) != 10518:
        raise ValueError("Expected all 10,518 fitting examples")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    budget = Budget(started)
    report = {
        "status": "running",
        "data": training["data"],
        "model": training["model"],
        "checkpoint_sha256": ge.file_digest(args.checkpoint),
        "training_report_sha256": ge.file_digest(args.training_report),
        "entry_sha256": ge.file_digest(__file__),
        "source_sha256": {
            name: ge.file_digest(Path(qg.__file__).with_name(name))
            for name in (
                "gate_data.py",
                "qwen_gates.py",
                "spectral_gating.py",
                "gate_evaluation.py",
                "qwen_recovery.py",
            )
        }
        | {
            name: ge.file_digest(Path(__file__).with_name(name))
            for name in ("fit_full_cutoff.py", "scan_cutoff_full.py")
        },
        "optimization_steps": 0,
        "validation_evaluated": False,
        "test_evaluated": False,
        "selection_partition": "fitting",
        "physical_gpu": 0,
        "measurements": [],
    }

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        ge.write_json(args.output / "report.json", report)

    handle = None
    try:
        set_seed(11)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").eval().requires_grad_(False)
        source_before = frozen_digest(model)
        handle = qg.load_gates(model, checkpoint)
        module = handle.gated_modules()[TARGET_PATH]
        original = module.gate_logits.detach().clone()
        before = frozen_digest(model)
        report["frozen_sha256_before"] = before
        if before != training["frozen_sha256_before"]:
            raise ValueError("Expected the training run's original frozen state")
        batches = batches_in_order(
            examples, AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
        )
        controls = [("learned", original, None)]
        for seed in (11, 17, 23):
            permutation = torch.randperm(1024, generator=torch.Generator().manual_seed(seed))
            controls.append(
                (f"permutation_seed_{seed}", original[permutation.to(original.device)], seed)
            )
        controls.append(("sorted_descending", original.sort(descending=True).values, None))
        mean = original.sigmoid().mean()
        controls.append(("uniform_same_mean", torch.logit(mean).expand_as(original).clone(), None))
        for label, logits, seed in controls:
            budget.check()
            with torch.no_grad():
                module.gate_logits.copy_(logits)
            ce, tokens = full_loss(model, batches, budget)
            if not math.isfinite(ce) or tokens != 10662 or frozen_digest(model) != before:
                raise RuntimeError("Control loss, partition coverage or frozen-state check failed")
            gates = module.gates.detach().cpu()
            if label == "learned":
                report["baseline_loss_parity_error"] = abs(ce - best["fitting_CE"])
                if report["baseline_loss_parity_error"] > 1e-5:
                    raise RuntimeError("Selected checkpoint does not reproduce its fitting loss")
            report["measurements"].append(
                {
                    "control": label,
                    "seed": seed,
                    "fitting_CE": ce,
                    "answer_tokens": tokens,
                    "gate_mean": float(gates.mean()),
                    "gate_min": float(gates.min()),
                    "gate_max": float(gates.max()),
                    "gates": gates.tolist(),
                }
            )
            save()
            print(f"ASSIGNMENT CONTROL {label} CE={ce:.9f}", flush=True)
        with torch.no_grad():
            module.gate_logits.copy_(original)
        report["original_gate_logits_restored"] = torch.equal(module.gate_logits, original)
        report["frozen_unchanged"] = frozen_digest(model) == before
        handle.restore()
        handle = None
        report["source_frozen_unchanged"] = frozen_digest(model) == source_before
        if not all(
            report[name]
            for name in (
                "original_gate_logits_restored",
                "frozen_unchanged",
                "source_frozen_unchanged",
            )
        ):
            raise RuntimeError("Control restoration or frozen-state check failed")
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
