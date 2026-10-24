"""Measure full-calibration tokenization and compare loss collection to a Git revision."""

import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import types

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT = Path(__file__).resolve().parents[2]
REPOSITORY = PROJECT.parents[1]
SOURCE = PROJECT / "vendor/laser/src"
sys.path.insert(0, str(SOURCE))
import intervention_qwen3_counterfact as current
from laser.qwen3_laser import Qwen3SVD
from parallel_search import REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-revision", required=True)
    parser.add_argument("--examples", type=int, default=513)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        parser.error("Expose only the authorized physical GPU 0")
    if args.examples < 1 or args.batch_size < 1 or args.repeats < 2:
        parser.error("Use positive example/batch counts and at least two timing repeats")
    args.output.mkdir(parents=True, exist_ok=False)
    reference_revision = subprocess.check_output(
        ["git", "rev-parse", args.reference_revision + "^{commit}"], cwd=REPOSITORY, text=True).strip()
    reference_source = subprocess.check_output(
        ["git", "show", reference_revision + ":" +
         str((SOURCE / "intervention_qwen3_counterfact.py").relative_to(REPOSITORY))],
        cwd=REPOSITORY)
    reference = types.ModuleType("reference_evaluator")
    reference.__file__ = str(SOURCE / "intervention_qwen3_counterfact.py")
    exec(compile(reference_source, reference.__file__, "exec"), reference.__dict__)
    random.seed(0)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    examples, split = current.load_data(args.data)
    calibration = examples[:split["calibration_range"][1]]
    if args.examples > len(calibration):
        parser.error("Benchmark must remain within calibration data")
    tokenizer = AutoTokenizer.from_pretrained(current.MODEL, revision=REVISION, local_files_only=True)
    # Use exactly the current per-example routine, including its round-trip check.
    for example in calibration[:32]:
        current.answer_tokens(tokenizer, example["question"], example["answer"])
    tokenization_times, tokenization_hashes = [], []
    for _ in range(3):
        started = time.perf_counter()
        encoded = [current.answer_tokens(tokenizer, x["question"], x["answer"]) for x in calibration]
        tokenization_times.append(time.perf_counter() - started)
        tokenization_hashes.append(hashlib.sha256(json.dumps(encoded).encode()).hexdigest())
    assert len(set(tokenization_hashes)) == 1
    tokenization = {"examples": len(calibration), "repeats": 3,
                    "seconds": tokenization_times, "median_seconds": statistics.median(tokenization_times),
                    "encoded_sha256": tokenization_hashes[0],
                    "prompt_tokens": sum(len(x[0]) for x in encoded),
                    "answer_tokens": sum(len(x[1]) for x in encoded),
                    "boundary_fallbacks": sum(x[2] != "joint-prefix" for x in encoded),
                    "hypothetical_588_candidate_retokenization_seconds":
                        588 * statistics.median(tokenization_times),
                    "scope": "First 20% calibration only; exact per-example encode and round-trip routine; excludes loading, padding, GPU work and hashing."}
    current.write_json(args.output / "tokenization.json", tokenization)
    print(json.dumps({"tokenization": tokenization}), flush=True)
    del encoded
    config = {"model": current.MODEL, "revision": REVISION, "reference_revision": reference_revision,
              "reference_source_sha256": hashlib.sha256(reference_source).hexdigest(),
              "candidate_source_sha256": hashlib.sha256(Path(current.__file__).read_bytes()).hexdigest(),
              "data_sha256": split["sha256"], "calibration_indices": [0, args.examples],
              "examples": args.examples, "batch_size": args.batch_size, "repeats": args.repeats,
              "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
              "software": {p: importlib.metadata.version(p) for p in
                           ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")},
              "dtype": "float32", "tf32": False, "attention": "eager", "seed": 0,
              "test_evaluated": False}
    current.write_json(args.output / "config.json", config)
    model = AutoModelForCausalLM.from_pretrained(
        current.MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="eager",
        local_files_only=True).to("cuda:0").eval().requires_grad_(False)
    sample = calibration[:args.examples]
    original = current.fingerprints(model)
    adapter = Qwen3SVD(model, 27, "gate_proj")
    runs = []
    for name in ("baseline", "intervention"):
        with adapter.candidate(0.01) if name == "intervention" else nullcontext():
            if name == "intervention":
                changed = [n for n, h in current.fingerprints(model).items() if h != original[n]]
                assert changed == [adapter.name]
            # Warm both paths using the same first batch, outside measured runs.
            for label, evaluator in (("reference", reference), ("candidate", current)):
                evaluator.evaluate(model, tokenizer, sample[:args.batch_size],
                                   args.output / f"warmup-{name}-{label}.jsonl", args.batch_size)
            expected_rows, expected_metrics = None, None
            for repeat in range(args.repeats):
                pair = [("reference", reference), ("candidate", current)]
                if repeat % 2:
                    pair.reverse()
                for label, evaluator in pair:
                    path = args.output / f"{name}-{label}-{repeat}.jsonl"
                    metrics = evaluator.evaluate(model, tokenizer, sample, path, args.batch_size)
                    rows = path.read_bytes()
                    comparable = {k: v for k, v in metrics.items() if k != "seconds"}
                    if expected_rows is None:
                        expected_rows, expected_metrics = rows, comparable
                    if rows != expected_rows or comparable != expected_metrics:
                        raise RuntimeError(f"Outputs or losses changed: {name}/{label}/{repeat}")
                    run = {"configuration": name, "evaluator": label, "repeat": repeat,
                           "metrics": metrics, "rows_sha256": hashlib.sha256(rows).hexdigest(),
                           "all_rows_and_metrics_exact": True}
                    runs.append(run)
                    current.write_json(args.output / "runs.json", runs)
                    print(json.dumps(run), flush=True)
        if current.fingerprints(model) != original:
            raise RuntimeError("Weights were not exactly restored")
    timings = {}
    for name in ("baseline", "intervention"):
        timings[name] = {
            label: statistics.median(r["metrics"]["seconds"] for r in runs
                                    if r["configuration"] == name and r["evaluator"] == label)
            for label in ("reference", "candidate")}
        timings[name]["speedup"] = timings[name]["reference"] / timings[name]["candidate"]
    current.write_json(args.output / "summary.json", {
        "config": config, "tokenization": tokenization, "median_seconds": timings,
        "compared_rows": args.examples * 2 * args.repeats,
        "all_rows_and_metrics_exact": True, "restoration_exact": True,
        "all_parameters_frozen": all(not p.requires_grad for p in model.parameters()),
        "test_evaluated": False})


if __name__ == "__main__":
    main()
