"""Measure full-fitting effects of accumulating FP32 reconstruction across 84 matrices.

Retain the original strict diagnostic flags while evaluating untouched weights,
dense SVD reconstruction and all-open factorization with the shared scorer.
These fitting-only controls expose prediction and answer-loss consequences before
learning; no optimizer, validation selection or replacement basis is involved.
"""

import argparse
import json
import shutil
import sys
import time
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from full_fitting import install_configured, runtime, source_hashes, write_json
from prepare_all_mlp import initialization_diagnostics, require_disk, snapshot

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import load_partition
from qwen_recovery import frozen_digest
from task_learning import MANIFEST


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=("source", "dense", "factorized"))
    parser.add_argument("--initialization", action="store_true")
    args = parser.parse_args()
    runtime()
    require_disk(args.root)
    report = read(args.root / "preflight-v1/report.json")
    root = args.root / "roundoff-v1"
    root.mkdir(exist_ok=True)
    destination = root / ("-".join(args.methods) + "-source")
    snapshot(destination, [str(Path(__file__).relative_to(Path(qg.__file__).parent))])
    model, tokenizer = qg.load_pretrained()
    model.to("cuda:0").eval().requires_grad_(False)
    source_before = frozen_digest(model)
    targets = [qg.GateTarget(**entry["target"]) for entry in report["target_manifest"]["targets"]]
    sources = [
        (path, Path(settings["path"])) for path, settings in report["factor_sources"].items()
    ]
    handle = install_configured(model, targets, sources)
    modules = handle.gated_modules()
    started = time.perf_counter()
    for name in args.methods:
        destination = root / name
        destination.mkdir(exist_ok=False)
        dense = {}
        if name == "dense":
            for path, module in modules.items():
                dense[path] = deepcopy(handle.originals[path])
                with torch.no_grad():
                    dense[path].weight.copy_((module.U * module.s) @ module.Vh)
        replacements = (
            handle.originals if name == "source" else dense if name == "dense" else modules
        )
        try:
            with ExitStack() as stack:
                if name == "factorized":
                    for module in modules.values():
                        stack.enter_context(module.all_open())
                for path, module in replacements.items():
                    qg._replace_module(model, path, module)
                examples = load_partition(MANIFEST, args.dataset, "fitting")
                metrics = ge.laser_evaluate(
                    model,
                    tokenizer,
                    examples,
                    destination / "examples.jsonl",
                    16,
                )
        finally:
            for path, module in modules.items():
                qg._replace_module(model, path, module)
        del dense
        write_json(
            destination / "result.json",
            {
                "metrics": metrics,
                "factor_sources": report["factor_sources"],
                "source_sha256": source_hashes(),
                "method": name,
                "rows_sha256": ge.file_digest(destination / "examples.jsonl"),
                "elapsed_seconds": time.perf_counter() - started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            },
        )
        print(f"Full-fitting roundoff control completed: {name}", flush=True)
    if args.initialization:
        destination = root / "initialization"
        destination.mkdir(exist_ok=False)
        shutil.copy2(
            args.root / "preflight-v1/open-source.jsonl",
            destination / "open-source.jsonl",
        )
        examples = load_partition(MANIFEST, args.dataset, "diagnostics")
        decision = initialization_diagnostics(handle, tokenizer, examples, destination)
        write_json(destination / "result.json", decision)
    handle.restore()
    if frozen_digest(model) != source_before:
        raise RuntimeError("Frozen source changed during roundoff controls")
    write_json(
        root / ("-".join(args.methods) + "-integrity.json"),
        {
            "source_frozen_unchanged": True,
            "source_sha256": source_hashes(),
            "elapsed_seconds": time.perf_counter() - started,
        },
    )


if __name__ == "__main__":
    main()
