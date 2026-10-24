"""Bounded batch-size tuning on calibration data, reusing the unchanged evaluator."""

import argparse
from contextlib import nullcontext
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_smoke import ABS_NLL_TOL, REL_NLL_TOL

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "vendor/laser/src"))
from intervention_qwen3_counterfact import (  # noqa: E402
    MODEL, evaluate, fingerprints, load_data, write_json,
)
from laser.qwen3_laser import Qwen3SVD  # noqa: E402


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compare_rows(reference, actual):
    if len(reference) != len(actual):
        raise ValueError("Reference and actual example counts differ")
    changed = []
    loss_failures = []
    maximum = 0.
    for before, after in zip(reference, actual):
        if before.keys() != after.keys():
            raise ValueError("Per-example fields changed")
        for key in before:
            if key in ("answer_nll", "answer_mean_nll"):
                maximum = max(maximum, abs(before[key] - after[key]))
                if not math.isclose(before[key], after[key], abs_tol=ABS_NLL_TOL, rel_tol=REL_NLL_TOL):
                    loss_failures.append({"example_id": before["example_id"], "field": key})
            elif before[key] != after[key]:
                changed.append({"example_id": before["example_id"], "field": key})
    return {"discrete_field_differences": changed, "loss_tolerance_failures": loss_failures,
            "max_loss_absolute_difference": maximum,
            "passed": not changed and not loss_failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        parser.error("Expose only physical GPU 0 with CUDA_VISIBLE_DEVICES=0")
    if args.examples < 512 or args.repeats < 2:
        parser.error("Use at least 512 examples and two repeats")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(0)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    reference_dir = Path(__file__).resolve().parent / "smoke-batch32"
    reference_config = json.loads((reference_dir / "config.json").read_text())
    examples, split = load_data(args.data)
    if split["sha256"] != reference_config["data_sha256"]:
        raise ValueError("Dataset changed from the original smoke")
    if args.examples > split["calibration_range"][1]:
        raise ValueError("Tuning must remain within calibration data")
    sample = examples[:args.examples]
    versions = {p: importlib.metadata.version(p) for p in reference_config["software"]}
    if versions != reference_config["software"]:
        raise ValueError("Runtime versions changed")
    config = dict(reference_config, mode="batch_tuning", examples=args.examples,
                  repeats=args.repeats, batch_sizes=[32, 64, 128, 256, 512],
                  absolute_nll_tolerance=ABS_NLL_TOL, relative_nll_tolerance=REL_NLL_TOL,
                  memory_headroom_gib=4, dataset_indices=[0, args.examples], test_evaluated=False)
    config.pop("batch_size")
    config.pop("smoke_examples")
    write_json(args.output / "config.json", config)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=config["revision"], use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=config["revision"], dtype=torch.float32,
        attn_implementation="eager").to("cuda:0").eval().requires_grad_(False)
    original_hashes = fingerprints(model)
    adapter = Qwen3SVD(model, model.config.num_hidden_layers - 1, "gate_proj")
    evaluate(model, tokenizer, sample[:32], args.output / "warmup.jsonl", 32)
    torch.cuda.empty_cache()
    base_allocation = torch.cuda.memory_allocated()
    memory_limit = torch.cuda.get_device_properties(0).total_memory - 4 * 2**30
    reference_rows = {}
    records, skipped = [], []
    for size in config["batch_sizes"]:
        if records:
            previous_peak = records[-1]["peak_allocated_bytes"]
            projected_peak = base_allocation + 2 * (previous_peak - base_allocation)
            if projected_peak > memory_limit:
                skipped.append({"batch_size": size, "reason": "projected allocation exceeds 4 GiB headroom limit",
                                "projected_peak_bytes": projected_peak})
                break
        record = {"batch_size": size, "runs": [], "integrity_seconds": 0., "edit_seconds": 0.}
        try:
            for name in ("baseline", "intervention"):
                started = time.perf_counter()
                context = adapter.candidate(0.01) if name == "intervention" else nullcontext()
                with context:
                    torch.cuda.synchronize()
                    if name == "intervention":
                        record["edit_seconds"] = time.perf_counter() - started
                        started = time.perf_counter()
                        changed = [n for n, h in fingerprints(model).items() if h != original_hashes[n]]
                        if changed != [adapter.name]:
                            raise RuntimeError("Unexpected changed matrices")
                        record["integrity_seconds"] += time.perf_counter() - started
                    for repeat in range(args.repeats):
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        path = args.output / f"batch{size}-{name}-repeat{repeat}.jsonl"
                        metrics = evaluate(model, tokenizer, sample, path, size)
                        rows = read_rows(path)
                        if name not in reference_rows:
                            reference_rows[name] = rows
                            golden_name = "baseline" if name == "baseline" else "layer27-gate_proj-rho0.01"
                            original = read_rows(reference_dir / f"{golden_name}.jsonl")
                            if not compare_rows(original, rows[:len(original)])["passed"]:
                                raise RuntimeError("The batch-32 reference differs from the prior smoke")
                        comparison = compare_rows(reference_rows[name], rows)
                        run = {"configuration": name, "repeat": repeat, "metrics": metrics,
                               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                               "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                               "comparison": comparison}
                        record["runs"].append(run)
                        print(json.dumps({"batch_size": size, **run}), flush=True)
            started = time.perf_counter()
            if fingerprints(model) != original_hashes:
                raise RuntimeError("Original weights not restored")
            record["integrity_seconds"] += time.perf_counter() - started
            record["peak_allocated_bytes"] = max(r["peak_allocated_bytes"] for r in record["runs"])
            record["peak_reserved_bytes"] = max(r["peak_reserved_bytes"] for r in record["runs"])
            times = {name: statistics.median(r["metrics"]["seconds"] for r in record["runs"]
                                             if r["configuration"] == name)
                     for name in ("baseline", "intervention")}
            record["median_seconds"] = times
            record["qualified"] = (all(r["comparison"]["passed"] for r in record["runs"])
                                    and record["peak_allocated_bytes"] <= memory_limit
                                    and record["peak_reserved_bytes"] <= memory_limit)
            record["estimated_calibration_sweep_hours"] = (
                (times["baseline"] + 392 * times["intervention"]) * split["calibration_range"][1]
                / len(sample) + 56 * adapter.seconds
                + 392 * (record["integrity_seconds"] + record["edit_seconds"])) / 3600
            record["estimated_final_test_hours"] = (
                (times["baseline"] + times["intervention"]) *
                (split["test_range"][1] - split["test_range"][0]) / len(sample) / 3600)
            records.append(record)
            write_json(args.output / "results.json", records)
            if record["peak_reserved_bytes"] > memory_limit:
                skipped.append({"reason": "measured memory use exceeds headroom limit; no larger batches attempted"})
                break
        except torch.cuda.OutOfMemoryError as error:
            skipped.append({"batch_size": size, "reason": "CUDA out of memory", "error": str(error)})
            torch.cuda.empty_cache()
            break
    if fingerprints(model) != original_hashes:
        raise RuntimeError("Original weights not restored at end of tuning")
    qualified = [r for r in records if r["qualified"]]
    if not qualified:
        raise RuntimeError("No batch size passed output and memory checks")
    best = min(qualified, key=lambda r: r["estimated_calibration_sweep_hours"])
    summary = {"examples": len(sample), "repeats": args.repeats, "results": records,
               "skipped": skipped, "recommended_batch_size": best["batch_size"],
               "estimated_calibration_sweep_hours": best["estimated_calibration_sweep_hours"],
               "estimated_final_test_hours": best["estimated_final_test_hours"],
               "svd_seconds": adapter.seconds, "svd_relative_error": adapter.relative_error,
               "restoration_exact": True, "all_parameters_frozen": all(not p.requires_grad for p in model.parameters()),
               "test_evaluated": False,
               "estimate_caveat": "Two runs on the first 512 calibration prompts; ordering/padding/lengths may differ elsewhere. Excludes startup and summary IO."}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
