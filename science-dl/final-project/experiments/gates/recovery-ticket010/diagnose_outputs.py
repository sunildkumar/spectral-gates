"""Separate common logit shifts from distribution error in saved recovery gates.

On the fixed check documents, compare each student's logits with its known-gate
teacher. Decompose raw MSE into per-token common-shift and centered error, and
measure teacher-to-student KL and top-1 agreement. These are read-only diagnostics;
the training objective is unchanged. One frozen Qwen backbone is reused across
saved gate checkpoints, with teacher targets generated one document at a time.
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from fineweb_recovery import digest, write_json
from gate_training import load_pretrained
from qwen_gates import load_gates
from qwen_recovery import MODULE_PATH, frozen_digest
from scaled_recovery import OnlineTeacherCollator, load_scaled_rows


@torch.no_grad()
def comparison_sums(student, teacher, mask):
    """Sum shift-invariant and raw errors, excluding padding before arithmetic."""
    actual, target = student[mask.bool()].double(), teacher[mask.bool()].double()
    if actual.shape != target.shape or not (
        torch.isfinite(actual).all() and torch.isfinite(target).all()
    ):
        raise ValueError("Diagnostic requires matching finite valid logits")
    difference = actual - target
    shift = difference.mean(dim=-1, keepdim=True)
    actual_logp, target_logp = actual.log_softmax(-1), target.log_softmax(-1)
    return {
        "squared_error": float(difference.square().sum()),
        "centered_squared_error": float((difference - shift).square().sum()),
        "shift_squared_error": float(shift.square().sum()) * actual.shape[-1],
        "teacher_energy": float(target.square().sum()),
        "teacher_to_student_kl_sum": float((target_logp.exp() * (target_logp - actual_logp)).sum()),
        "top1_matches": int((actual.argmax(-1) == target.argmax(-1)).sum()),
        "valid_tokens": len(actual),
        "elements": actual.numel(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise ValueError("Expose physical GPU 1 only")
    if args.output.exists():
        raise ValueError("Use a new diagnostic report path")
    _, payload = load_scaled_rows(args.data_dir)
    check = [row for row in payload["rows"] if row["partition"] == "check"]
    if len(check) != 8:
        raise ValueError("Expected the original eight check documents")
    started = time.monotonic()
    report = {
        "status": "started",
        "tokens_sha256": payload["rows_sha256"],
        "check_document_ids": [row["example_id"] for row in check],
        "source_sha256": {
            "diagnose_outputs.py": digest(Path(__file__).read_bytes()),
            **{
                name: digest((Path(__file__).resolve().parents[3] / name).read_bytes())
                for name in (
                    "scaled_recovery.py",
                    "qwen_gates.py",
                    "fineweb_recovery.py",
                    "gate_training.py",
                    "qwen_recovery.py",
                )
            },
        },
        "checkpoints": [],
    }
    write_json(args.output, report)
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, _ = load_pretrained()
        model.to("cuda:0").eval()
        for path in args.checkpoint:
            handle = load_gates(model, torch.load(path, map_location="cpu", weights_only=True))
            before = frozen_digest(model)
            try:
                collator = OnlineTeacherCollator(model)
                total = None
                for row in check:
                    batch = {
                        key: value.to("cuda:0") if torch.is_tensor(value) else value
                        for key, value in collator([row]).items()
                    }
                    with torch.no_grad():
                        actual = model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            use_cache=False,
                        ).logits
                        values = comparison_sums(
                            actual, batch["target_logits"], batch["attention_mask"]
                        )
                    total = (
                        values
                        if total is None
                        else {name: total[name] + value for name, value in values.items()}
                    )
                after = frozen_digest(model)
                if before != after:
                    raise RuntimeError("Frozen state changed during diagnosis")
                module = handle.gated_modules()[MODULE_PATH]
                teacher_definition = (
                    {"gates": 0.5}
                    if module.formulation == "independent"
                    else {
                        "cutoff": 0.6 * (len(module.gates) + 1),
                        "temperature": float(module.temperature),
                    }
                )
                report["checkpoints"].append(
                    {
                        "formulation": module.formulation,
                        "teacher": teacher_definition,
                        "checkpoint": str(path.resolve()),
                        "checkpoint_sha256": digest(path.read_bytes()),
                        "sums": total,
                        "raw_mse": total["squared_error"] / total["elements"],
                        "centered_mse": total["centered_squared_error"] / total["elements"],
                        "common_shift_mse": total["shift_squared_error"] / total["elements"],
                        "nmse": total["squared_error"] / total["teacher_energy"],
                        "teacher_to_student_kl_per_token": total["teacher_to_student_kl_sum"]
                        / total["valid_tokens"],
                        "top1_agreement": total["top1_matches"] / total["valid_tokens"],
                        "frozen_sha256_before": before,
                        "frozen_sha256_after": after,
                    }
                )
                write_json(args.output, report)
            finally:
                handle.restore()
        report["status"] = "completed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(args.output, report)


if __name__ == "__main__":
    main()
