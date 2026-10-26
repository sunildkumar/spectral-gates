"""Bounded evaluation parity check, without optimization or test examples.

Run from the project root; see GATE_EVALUATION.md. Uses 24 saved diagnostic IDs
and the first 24 validation IDs for every method. Exit nonzero on any parity or
valid-token reconstruction failure, preserving the report and original thresholds.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

import gate_evaluation as ge
from gate_data import AnswerOnlyCollator, load_partition
from qwen_gates import GateTarget, apply_gates, verify_all_open


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        parser.error("Expose only physical GPU 0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    model, tokenizer = ge.load_pretrained()
    model.to("cuda:0").eval().requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    report = {
        "partitions": {},
        "all_open": {},
        "test_evaluated": False,
        "optimization_steps": 0,
        "physical_gpu": 0,
        "parity_rule": "every row including NLL exactly equal; aggregate metrics except seconds exact",
    }
    passed = True

    def save():
        report["seconds"] = time.monotonic() - started
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        ge.write_json(args.output / "verification.json", report)

    def evaluate(label, partition, **settings):
        if time.monotonic() - started > 1700:
            raise RuntimeError("Bounded verification time budget exhausted")
        return ge.evaluate_partition(
            model,
            tokenizer,
            manifest_path=args.manifest,
            dataset_path=args.dataset,
            partition=partition,
            output_dir=args.output / partition / label,
            batch_size=4,
            limit=24,
            **settings,
        )

    def compare_original(shared, partition, label):
        # Independent call to the unchanged original entry point, identical IDs/batches.
        model.eval()
        metrics = ge.laser_evaluate(
            model, tokenizer, shared["rows"], args.output / partition / f"{label}-original.jsonl", 4
        )
        rows = [
            json.loads(line)
            for line in (args.output / partition / f"{label}-original.jsonl")
            .read_text()
            .splitlines()
        ]
        return rows == shared["rows"] and all(
            shared["metrics"][key] == value for key, value in metrics.items() if key != "seconds"
        )

    try:
        for partition in ("diagnostics", "validation"):
            part = report["partitions"][partition] = {}
            base = evaluate("base", partition, method="base")
            part["example_ids"] = base["metadata"]["example_ids"]
            part["base"] = base["metrics"]
            part["base_original_exact"] = compare_original(base, partition, "base")
            passed &= part["base_original_exact"]
            # Ticket-011 reference dispatch only; no selection on these examples.
            laser = {"layer": 26, "projection": "down_proj", "fraction": 0.6}
            fixed = evaluate("laser", partition, method="laser", laser=laser)
            part["laser"] = fixed["metrics"]
            adapter = ge.Qwen3SVD(model, 26, "down_proj")
            with adapter.candidate(0.6):
                part["laser_original_exact"] = compare_original(fixed, partition, "laser")
            del adapter
            passed &= part["laser_original_exact"]
            artifacts = None
            for formulation in ("independent", "cutoff"):
                settings = (
                    {"initial_gates": 0.9}
                    if formulation == "independent"
                    else {"initial_cutoff": 614.4, "temperature": 8.0}
                )
                target = GateTarget(0, "gate_proj", formulation, **settings)
                handle = apply_gates(model, [target], factor_artifacts=artifacts)
                artifacts = handle.factor_artifacts()
                checkpoint = args.output / partition / f"{formulation}.pt"
                try:
                    if partition == "diagnostics":
                        examples = load_partition(args.manifest, args.dataset, partition)[:3]
                        batch = AnswerOnlyCollator(tokenizer)(examples)
                        reconstruction = verify_all_open(
                            handle,
                            batch["input_ids"].to("cuda:0"),
                            batch["attention_mask"].to("cuda:0"),
                        )
                        report["all_open"][formulation] = reconstruction
                        valid = reconstruction["valid_logits"]["passed"] and all(
                            item["weight_passed"] and item["valid_layer_output"]["passed"]
                            for item in reconstruction["per_target"].values()
                        )
                        passed &= valid
                        save()
                        if not valid:
                            raise RuntimeError(
                                "Valid-token all-open failure; review unchanged report"
                            )
                    memory = evaluate(formulation, partition, method="learned", handle=handle)
                    handle.save(checkpoint)
                finally:
                    handle.restore()
                loaded = evaluate(
                    f"{formulation}-reloaded", partition, method="learned", checkpoint=checkpoint
                )
                part[formulation] = memory["metrics"]
                part[f"{formulation}_reload_exact"] = loaded["rows"] == memory["rows"]
                part[f"{formulation}_ids_match"] = (
                    loaded["metadata"]["example_ids"] == part["example_ids"]
                )
                passed &= part[f"{formulation}_reload_exact"] and part[f"{formulation}_ids_match"]
                save()
            del artifacts
        report["passed"] = bool(passed)
    finally:
        save()
    print(json.dumps(report, allow_nan=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
