"""Validate batch-128 memory on calibration data and estimate the full LASER grid."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from parallel_search import PROJECT, PROJECTIONS, RANKS, REVISION, SOURCE, partition, matrix_jobs

sys.path.insert(0, str(SOURCE))
import intervention_qwen3_counterfact as current
from laser.qwen3_laser import Qwen3SVD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-revision", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        parser.error("Expose only authorized physical GPU 0")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    reference_revision = subprocess.check_output(
        ["git", "rev-parse", args.reference_revision + "^{commit}"], cwd=PROJECT.parents[1],
        text=True).strip()
    relative = str((SOURCE / "intervention_qwen3_counterfact.py").relative_to(PROJECT.parents[1]))
    old_source = subprocess.check_output(
        ["git", "show", reference_revision + ":" + relative], cwd=PROJECT.parents[1])
    reference = types.ModuleType("reference_evaluator")
    reference.__file__ = str(SOURCE / "intervention_qwen3_counterfact.py")
    exec(compile(old_source, reference.__file__, "exec"), reference.__dict__)
    examples, split = current.load_data(args.data)
    calibration = examples[:split["calibration_range"][1]]
    cache = snapshot_download(current.MODEL, revision=REVISION, local_files_only=True)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(cache, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        cache, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).to("cuda:0").eval().requires_grad_(False)
    with torch.inference_mode():
        model(torch.tensor([[tokenizer.eos_token_id]], device="cuda:0"))
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    original = current.fingerprints(model)
    initial_integrity_seconds = time.perf_counter() - started
    encoded = [current.answer_tokens(tokenizer, e["question"], e["answer"]) for e in calibration]
    widths = [max(len(p) + len(t) for p, t, _ in encoded[i:i + args.batch_size])
              for i in range(0, len(calibration), args.batch_size)]
    longest = max(range(len(widths)), key=widths.__getitem__)
    start = max(0, (longest - 1) * args.batch_size)
    stop = min(len(calibration), (longest + 1) * args.batch_size)
    stress = calibration[start:stop]
    config = {"model": current.MODEL, "revision": REVISION, "reference_revision": reference_revision,
              "source_sha256": hashlib.sha256(Path(current.__file__).read_bytes()).hexdigest(),
              "data_sha256": split["sha256"], "calibration_examples": len(calibration),
              "batch_size": args.batch_size, "stress_indices": [start, stop],
              "max_joint_tokens": max(widths), "batch_joint_widths": widths,
              "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
              "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
              "software": {p: importlib.metadata.version(p) for p in
                           ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")},
              "dtype": "float32", "tf32": False, "attention": "eager", "test_evaluated": False}
    current.write_json(args.output / "config.json", config)
    records = []

    def run(label, evaluator, sample):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        path = args.output / (label + ".jsonl")
        metrics = evaluator.evaluate(model, tokenizer, sample, path, args.batch_size)
        record = {"label": label, "metrics": metrics,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                  "rows_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        records.append(record)
        current.write_json(args.output / "runs.json", records)
        print(json.dumps(record), flush=True)
        return record

    def assert_restored():
        started = time.perf_counter()
        if current.fingerprints(model) != original or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("Frozen original weights were not restored")
        return time.perf_counter() - started

    # Compare both paths at the same batch size, including a partial final batch.
    parity_examples = min(len(calibration), 4 * args.batch_size + 1)
    before = run("baseline-reference-parity", reference, calibration[:parity_examples])
    after = run("baseline-current-parity", current, calibration[:parity_examples])
    compare = lambda r: {k: v for k, v in r["metrics"].items() if k != "seconds"}
    if before["rows_sha256"] != after["rows_sha256"] or compare(before) != compare(after):
        raise RuntimeError("Unchanged-model outputs/losses changed")
    assert_restored()

    # Reproduce the old allocation failure; record it without retaining traceback tensors.
    try:
        result = run("reference-longest-batches", reference, stress)
        reference_memory = {"status": "passed", "record": result}
    except torch.cuda.OutOfMemoryError as error:
        reference_memory = {"status": "CUDA_OUT_OF_MEMORY", "error": str(error)}
    gc.collect()
    torch.cuda.empty_cache()
    current.write_json(args.output / "reference-memory.json", reference_memory)
    print(json.dumps({"reference_memory": reference_memory}), flush=True)
    assert_restored()

    baseline = run("baseline-full-calibration", current, calibration)
    baseline_integrity_seconds = assert_restored()
    interventions = []
    for projection in PROJECTIONS:
        adapter = Qwen3SVD(model, 27, projection)
        # Rank 0.9 stresses reconstruction work; full scoring still computes all logits.
        for fraction in ((0.9, 0.01) if projection == "gate_proj" else (0.9,)):
            started = time.perf_counter()
            with adapter.candidate(fraction):
                torch.cuda.synchronize()
                edit_seconds = time.perf_counter() - started
                started = time.perf_counter()
                changed = [n for n, h in current.fingerprints(model).items() if h != original[n]]
                if changed != [adapter.name]:
                    raise RuntimeError(f"Unexpected changed parameters: {changed}")
                integrity_seconds = time.perf_counter() - started
                label = f"{projection}-{fraction}"
                if fraction == 0.01:
                    before = run(label + "-reference-parity", reference, calibration[:parity_examples])
                    after = run(label + "-current-parity", current, calibration[:parity_examples])
                    if before["rows_sha256"] != after["rows_sha256"] or compare(before) != compare(after):
                        raise RuntimeError("Intervention outputs/losses changed")
                    record = run(label + "-full-calibration", current, calibration)
                else:
                    record = run(label + "-longest-batches", current, stress)
            integrity_seconds += assert_restored()
            interventions.append({"projection": projection, "fraction": fraction,
                                  "svd_seconds": adapter.seconds, "svd_driver": adapter.driver,
                                  "reconstruction_relative_error": adapter.relative_error,
                                  "edit_seconds": edit_seconds, "integrity_seconds": integrity_seconds,
                                  "evaluation": record})
        del adapter
    fixed = next(r for r in interventions if r["fraction"] == 0.01)
    candidate_seconds = (fixed["evaluation"]["metrics"]["seconds"] +
                         fixed["edit_seconds"] + fixed["integrity_seconds"])
    svd_seconds = max(r["svd_seconds"] for r in interventions)
    startup_seconds = (load_seconds + initial_integrity_seconds + baseline["metrics"]["seconds"]
                       + baseline_integrity_seconds)
    jobs = matrix_jobs(list(range(28)), PROJECTIONS, RANKS)
    estimates = []
    for count in (1, 2, 5):
        plans = partition(jobs, [str(i) for i in range(count)])
        workers = [startup_seconds + len(p["jobs"]) *
                   (svd_seconds + len(RANKS) * candidate_seconds) for p in plans]
        estimates.append({"gpus": count, "matrices_per_worker": [len(p["jobs"]) for p in plans],
                          "wall_hours": max(workers) / 3600,
                          "allocated_gpu_hours": count * max(workers) / 3600,
                          "worker_busy_gpu_hours": sum(workers) / 3600})
    peak = max(r["peak_allocated_bytes"] for r in records if "reference" not in r["label"])
    current.write_json(args.output / "summary.json", {
        "config": config, "reference_memory": reference_memory,
        "parity_examples_per_configuration": parity_examples,
        "all_parity_rows_and_metrics_exact": True, "restoration_exact": True,
        "all_parameters_frozen": True, "baseline": baseline, "interventions": interventions,
        "model_load_seconds": load_seconds, "initial_integrity_seconds": initial_integrity_seconds,
        "baseline_integrity_seconds": baseline_integrity_seconds,
        "candidate_seconds_including_integrity": candidate_seconds,
        "svd_seconds_per_matrix_estimate": svd_seconds, "estimated_candidates": len(jobs) * len(RANKS),
        "estimates": estimates, "peak_current_allocated_bytes": peak, "test_evaluated": False,
        "caveat": "Full ordered calibration passes for baseline and one late gate intervention; other matrices/ranks may differ. Multi-GPU wall times assume independent identical-speed workers with no contention. Excludes final test, parent download/data preparation, and unmeasured parallel-startup/collection overhead."})
    print(json.dumps({"estimates": estimates}), flush=True)


if __name__ == "__main__":
    main()
