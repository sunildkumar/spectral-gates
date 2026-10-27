"""Measure cutoff loss on every example in the saved CounterFact fitting split.

Partition the ten declared cutoffs between two GPU processes, five per process.
Each point scores all 10,518 fitting examples with token-weighted answer CE,
the saved original FP32 factors and temperature 32. Batch limits bound vocabulary
logit memory without filtering examples. The original 24-example losses are
recomputed from the same pass as a batching/protocol control, without additional
model evaluations. Preserve per-example NLL locally; no optimization, generation,
validation/test scoring or adaptive cutoff search is performed.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from scan_cutoff import CUTOFFS

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, answer_loss, load_partition
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, TARGET_PATH, build_proposal


def batches_in_order(examples, collator):
    """Preserve example order, with at most 16 rows and 2048 padded tokens."""
    batches, pending, width = [], [], 0
    for example in examples:
        prompt, target, _ = collator.encode(example)
        length = len(prompt) + len(target)
        if pending and (len(pending) >= 16 or max(width, length) * (len(pending) + 1) > 2048):
            batches.append(collator(pending))
            pending, width = [], 0
        pending.append(example)
        width = max(width, length)
    if pending:
        batches.append(collator(pending))
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--factor-checkpoint", type=Path, required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        parser.error("Expose only the selected physical GPU")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    directory = Path(__file__).resolve().parent
    verification = json.loads((directory / "gpu-verification.json").read_text())
    if (
        ge.file_digest(args.factor_checkpoint)
        != verification["precision_diagnostic"]["factor_checkpoint_sha256"]
    ):
        raise ValueError("Expected original FP32 factors")
    proposal = build_proposal()
    examples = load_partition(MANIFEST, args.dataset, "fitting")
    manifest = json.loads(MANIFEST.read_text())
    ids = [row["example_id"] for row in examples]
    if ids != manifest["partition_example_ids"]["fitting"] or len(ids) != 10518:
        raise ValueError("Expected the entire saved 10,518-example fitting partition")
    tiny = json.loads((directory / "cutoff-landscape-ten/report.json").read_text())
    if tiny["status"] != "completed":
        raise ValueError("Completed diagnostic scan required for subset controls")
    if not json.loads((directory / "numerical-acceptance.json").read_text())[
        "accepted_for_task_fitting"
    ]:
        raise ValueError("Documented numerical acceptance required")
    cutoffs = CUTOFFS[int(args.physical_gpu) :: 2]
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {
        "status": "running",
        "model": proposal["model"],
        "data": {
            **proposal["data"],
            "partition": "fitting",
            "example_ids": ids,
            "examples": len(ids),
            "facts": len({str(row["fact_id"]) for row in examples}),
            "ordered_example_ids_sha256": hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest(),
        },
        "physical_gpu": args.physical_gpu,
        "cutoffs_requested": cutoffs,
        "all_cutoffs_requested": CUTOFFS,
        "global_measurement_limit": 10,
        "local_measurement_limit": 5,
        "examples_per_measurement": len(ids),
        "temperature": 32,
        "batch_limit": 16,
        "padded_token_limit": 2048,
        "budget_seconds": 3600,
        "optimization_steps": 0,
        "test_evaluated": False,
        "generation_scored": False,
        "subset_loss_parity_atol": 1e-4,
        "entry_sha256": ge.file_digest(__file__),
        "source_sha256": {
            name: ge.file_digest(Path(qg.__file__).with_name(name))
            for name in ("qwen_gates.py", "spectral_gating.py", "gate_data.py", "task_learning.py")
        }
        | {"scan_cutoff.py": ge.file_digest(directory / "scan_cutoff.py")},
        "measurements": [],
    }

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        if torch.cuda.is_initialized():
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        ge.write_json(args.output / "report.json", report)

    def check_budget():
        if time.monotonic() - started >= 3600:
            raise RuntimeError("3600-second full-fitting scan limit exhausted")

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
        batches = batches_in_order(examples, collator)
        report["batches_per_measurement"] = len(batches)
        report["tokenization"] = collator.tokenization_metadata()
        report["answer_tokens_per_measurement"] = sum(
            sum(batch["answer_lengths"]) for batch in batches
        )
        model.eval()
        with torch.inference_mode():
            for cutoff in cutoffs:
                check_budget()
                if len(report["measurements"]) >= 5:
                    raise RuntimeError("Five-point process limit exhausted")
                module.gate_logits.copy_(
                    torch.logit(module.s.new_tensor(cutoff / (module.s.numel() + 1)))
                )
                point_started = time.monotonic()
                values = []
                for index, batch in enumerate(batches):
                    check_budget()
                    batch = {
                        key: value.to("cuda:0") if torch.is_tensor(value) else value
                        for key, value in batch.items()
                    }
                    logits = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        use_cache=False,
                    ).logits
                    if not torch.isfinite(logits).all():
                        raise RuntimeError("Nonfinite model output")
                    measured = answer_loss(logits, batch)
                    nll = measured["per_example_sum"].tolist()
                    lengths = measured["answer_lengths"].tolist()
                    values.extend(
                        {"example_id": eid, "answer_nll": loss, "answer_tokens": length}
                        for eid, loss, length in zip(
                            batch["example_ids"], nll, lengths, strict=True
                        )
                    )
                    del logits, measured
                    if (index + 1) % 100 == 0:
                        print(
                            f"GPU {args.physical_gpu} c={cutoff}: batch {index + 1}/{len(batches)}",
                            flush=True,
                        )
                if [row["example_id"] for row in values] != ids:
                    raise RuntimeError("Scoring changed fitting IDs/order")
                token_count = sum(row["answer_tokens"] for row in values)
                ce = sum(row["answer_nll"] for row in values) / token_count
                tiny_ids = set(proposal["data"]["example_ids"])
                subset = [row for row in values if row["example_id"] in tiny_ids]
                subset_ce = sum(row["answer_nll"] for row in subset) / sum(
                    row["answer_tokens"] for row in subset
                )
                expected = next(
                    p["answer_cross_entropy"]
                    for p in tiny["measurements"]
                    if p["requested_cutoff"] == cutoff
                )
                error = abs(subset_ce - expected)
                if not math.isfinite(ce) or error > report["subset_loss_parity_atol"]:
                    raise RuntimeError(f"Nonfinite loss or diagnostic subset drift: {error}")
                point = {
                    "requested_cutoff": cutoff,
                    "actual_cutoff": float(module.cutoff),
                    "answer_cross_entropy": ce,
                    "example_mean_answer_cross_entropy": sum(
                        row["answer_nll"] / row["answer_tokens"] for row in values
                    )
                    / len(values),
                    "examples": len(values),
                    "answer_tokens": token_count,
                    "diagnostic_subset_CE": subset_ce,
                    "diagnostic_subset_parity_error": error,
                    "seconds": time.monotonic() - point_started,
                    "per_example": values,
                }
                report["measurements"].append(point)
                save()
                print(
                    f"GPU {args.physical_gpu}: c={float(module.cutoff):.6f} CE={ce:.9f} "
                    f"subset_error={error:.3g}",
                    flush=True,
                )
        report["frozen_sha256_after"] = frozen_digest(model)
        report["frozen_unchanged"] = report["frozen_sha256_after"] == before
        handle.restore()
        handle = None
        report["source_frozen_unchanged"] = frozen_digest(model) == source_before
        if not report["frozen_unchanged"] or not report["source_frozen_unchanged"]:
            raise RuntimeError("Frozen state changed")
        check_budget()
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
