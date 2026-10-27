"""Score completion accuracy for ten fixed cutoffs on CounterFact validation.

Evaluate every saved validation example at the same smooth cutoffs as the
training-loss scans, using the shared original generation/answer-CE scorer.
Two GPU processes take five disjoint cutoffs each. Validation facts are disjoint
from gate-fitting facts, but were included in the historical calibration pool
used to select this matrix. Final test data is never evaluated. Keep raw
prompts/completions local; aggregate reports retain counts, losses, provenance,
row hashes and frozen-state checks. No optimizer updates or cutoff refinement
are performed.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from scan_cutoff import CUTOFFS

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_partition
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, TARGET_PATH, build_proposal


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
    if not json.loads((directory / "numerical-acceptance.json").read_text())[
        "accepted_for_task_fitting"
    ]:
        raise ValueError("Documented numerical acceptance required")
    proposal = build_proposal()
    manifest = json.loads(MANIFEST.read_text())
    examples = load_partition(MANIFEST, args.dataset, "validation")
    ids = [row["example_id"] for row in examples]
    if ids != manifest["partition_example_ids"]["validation"] or len(ids) != 2631:
        raise ValueError("Expected every saved validation example")
    if any(manifest["assignments"][str(row["fact_id"])] != "validation" for row in examples):
        raise ValueError("Validation must exclude fitting facts")
    cutoffs = CUTOFFS[int(args.physical_gpu) :: 2]
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {
        "status": "running",
        "model": proposal["model"],
        "data": {
            "partition": "validation",
            "examples": len(ids),
            "facts": len({str(row["fact_id"]) for row in examples}),
            "manifest_sha256": ge.file_digest(MANIFEST),
            "dataset_sha256": manifest["dataset"]["sha256"],
            "example_ids": ids,
            "example_ids_sha256": ge.content_digest(ids),
        },
        "held_out_from_gate_fitting": True,
        "held_out_from_historical_matrix_selection": False,
        "selection_caveat": "Matrix chosen using the historical full calibration pool, including these validation facts.",
        "physical_gpu": args.physical_gpu,
        "all_cutoffs_requested": CUTOFFS,
        "cutoffs_requested": cutoffs,
        "global_measurement_limit": 10,
        "temperature": 32,
        "budget_seconds": 1800,
        "optimization_steps": 0,
        "test_evaluated": False,
        "entry_sha256": ge.file_digest(__file__),
        "source_sha256": {
            name: ge.file_digest(Path(qg.__file__).with_name(name))
            for name in (
                "qwen_gates.py",
                "spectral_gating.py",
                "gate_data.py",
                "gate_evaluation.py",
            )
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
        if time.monotonic() - started >= 1800:
            raise RuntimeError("1800-second validation scoring limit exhausted")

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
        maximum = max(sum(map(len, collator.encode(row)[:2])) for row in examples)
        batch_size = min(16, max(1, 2048 // maximum))
        report["batch_size"] = batch_size
        for cutoff in cutoffs:
            check_budget()
            if len(report["measurements"]) >= 5:
                raise RuntimeError("Five-point process limit exhausted")
            with torch.no_grad():
                module.gate_logits.copy_(
                    torch.logit(module.s.new_tensor(cutoff / (module.s.numel() + 1)))
                )
            result = ge.evaluate_partition(
                model,
                tokenizer,
                manifest_path=MANIFEST,
                dataset_path=args.dataset,
                partition="validation",
                output_dir=args.output / f"cutoff-{cutoff:g}",
                method="learned",
                handle=handle,
                batch_size=batch_size,
            )
            if result["metadata"]["example_ids"] != ids or result["metadata"]["test_evaluated"]:
                raise RuntimeError("Evaluation changed validation scope")
            correct = sum(row["correct"] for row in result["rows"])
            report["measurements"].append(
                {
                    "requested_cutoff": cutoff,
                    "actual_cutoff": float(module.cutoff.detach()),
                    "metrics": result["metrics"],
                    "correct": correct,
                    "examples": len(ids),
                    "raw_rows_sha256": ge.file_digest(
                        args.output / f"cutoff-{cutoff:g}" / "examples.jsonl"
                    ),
                    "metadata": result["metadata"],
                }
            )
            save()
            print(
                f"GPU {args.physical_gpu}: c={float(module.cutoff.detach()):.6f} "
                f"accuracy={correct}/{len(ids)} CE={result['metrics']['token_mean_answer_loss']:.9f}",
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
