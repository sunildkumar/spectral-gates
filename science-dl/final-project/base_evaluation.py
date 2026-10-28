"""Freeze and measure the untouched model against immutable task manifests.

The suite file binds the eight primary scores and two secondary variants before
scoring. Workers consume that file, retain per-example outputs, verify unchanged
model state, and record elapsed time and CUDA memory. Aggregate reporting requires
every primary task, never a reduced denominator. See BASE_EVALUATION.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from gate_evaluation import content_digest, file_digest, load_pretrained, write_json
from suite_scoring import evaluate_manifest, load_pool, score_records

DEPENDENCY_HEAD = "25c0459217e9a8e3327e72c2c32b331212e401f9"
PRIMARY = (
    "counterfact",
    "hotpotqa",
    "fever",
    "bios_gender",
    "bios_profession",
    "epistemic",
    "wikidataqa",
    "truthfulqa_mc2",
)
SECONDARY = ("truthfulqa_mc1", "truthfulqa_laser_pointwise")


def state_digest(model):
    """Hash all named parameters and buffers without altering their device."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def freeze_suite(prepared_index, output):
    """Bind prepared identities and declared weights, refusing existing outputs."""
    output = Path(output)
    prepared = json.loads(Path(prepared_index).read_text())["prepared_suite"]
    if prepared["primary_tasks"] != list(PRIMARY):
        raise ValueError("Unexpected primary suite membership")
    tasks = {}
    for task in PRIMARY + SECONDARY:
        entry = prepared["tasks"][task]
        path = Path(entry["manifest"])
        if file_digest(path) != entry["manifest_sha256"]:
            raise ValueError(f"Prepared manifest changed: {task}")
        manifest, rows = load_pool(path)
        tasks[task] = {
            "manifest": str(path.resolve()),
            "manifest_sha256": file_digest(path),
            "protocol_sha256": manifest["protocol_sha256"],
            "primary_metric": manifest["protocol"]["primary_metric"],
            "rows": len(rows),
            "groups": len({row["group_id"] for row in rows}),
            "ordered_ids_sha256": content_digest([r["example_id"] for r in rows]),
            "weight": 1 / 8 if task in PRIMARY else 0,
        }
    suite = {
        "schema_version": 1,
        "dependency_head": DEPENDENCY_HEAD,
        "prepared_index_sha256": file_digest(prepared_index),
        "model": prepared["model"],
        "primary_tasks": list(PRIMARY),
        "secondary_variants": list(SECONDARY),
        "aggregation": "100 * sum(1/8 * primary_score); unavailable if any primary fails",
        "subset": "monitoring",
        "numerics": {"dtype": "float32", "attention": "eager", "tf32": False},
        "tasks": tasks,
        "fineweb": prepared["fineweb"],
    }
    suite["identity_sha256"] = content_digest(suite)
    with output.open("x") as stream:
        stream.write(json.dumps(suite, indent=2, allow_nan=False) + "\n")
    return suite


def read_suite(path):
    suite = json.loads(Path(path).read_text())
    identity = suite.pop("identity_sha256")
    if content_digest(suite) != identity:
        raise ValueError("Frozen suite identity changed")
    suite["identity_sha256"] = identity
    return suite


def initialize_model():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(17)
    model, tokenizer = load_pretrained()
    model.requires_grad_(False)
    return model.to("cuda"), tokenizer


def task_worker(suite_path, output, tasks, *, batch_size=4):
    """Run disjoint fixed tasks on the one GPU visible to this process."""
    suite = read_suite(suite_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model, tokenizer = initialize_model()
    original = state_digest(model)
    write_json(
        output / "started.json",
        {
            "suite_sha256": file_digest(suite_path),
            "tasks": tasks,
            "batch_size": batch_size,
            "model_state_sha256": original,
            "implementation_sha256": file_digest(__file__),
        },
    )
    costs = {}
    for task in tasks:
        entry = suite["tasks"][task]
        if file_digest(entry["manifest"]) != entry["manifest_sha256"]:
            raise ValueError(f"Frozen manifest changed: {task}")
        print(f"Starting {task}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        result = evaluate_manifest(
            model,
            tokenizer,
            manifest_path=entry["manifest"],
            output_dir=output / task,
            method="base",
            subset="monitoring",
            batch_size=batch_size,
        )
        torch.cuda.synchronize()
        costs[task] = {
            "elapsed_seconds": time.monotonic() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        if (
            result["metrics"]["examples"] != entry["rows"]
            or result["metadata"]["example_ids_sha256"] != entry["ordered_ids_sha256"]
        ):
            raise ValueError(f"Frozen coverage changed: {task}")
        # Repeat fixed first two rows at the production batch size; this also
        # exercises the shared scorer against CounterFact's historical route.
        manifest, records = load_pool(entry["manifest"])
        fixed = records[:2]
        repeat_a = score_records(
            model, tokenizer, fixed, manifest["protocol"], batch_size=batch_size
        )
        repeat_b = score_records(
            model, tokenizer, fixed, manifest["protocol"], batch_size=batch_size
        )
        if repeat_a != repeat_b:
            raise ValueError(f"Deterministic repeat failed: {task}")
        write_json(
            output / task / "repeat.json",
            {
                "example_ids": [r["example_id"] for r in fixed],
                "exact_repeat": True,
                "first": repeat_a,
                "second": repeat_b,
            },
        )
        print(f"Completed {task}: {result['metrics']}", flush=True)
    final = state_digest(model)
    if final != original:
        raise ValueError("Base model parameters or buffers changed")
    write_json(
        output / "completed.json",
        {
            "suite_sha256": file_digest(suite_path),
            "costs": costs,
            "original_model_state_sha256": original,
            "final_model_state_sha256": final,
            "model_unchanged": True,
        },
    )


def aggregate_tasks(suite, results):
    """Require every primary result and compute a macro task score in percent."""
    missing = [task for task in PRIMARY if task not in results]
    if missing:
        return {"macro_task_score": None, "missing_primary_tasks": missing}
    for task in PRIMARY:
        result = results[task]
        entry = suite["tasks"][task]
        score = result["metrics"]["primary_score"]
        if (
            not math.isfinite(score)
            or not 0 <= score <= 1
            or result["metrics"]["examples"] != entry["rows"]
            or result["metadata"]["manifest_sha256"] != entry["manifest_sha256"]
            or result["metadata"]["protocol_sha256"] != entry["protocol_sha256"]
            or result["metadata"]["example_ids_sha256"] != entry["ordered_ids_sha256"]
        ):
            raise ValueError(f"Invalid/incomplete result: {task}")
    return {
        "macro_task_score": 100
        * math.fsum(results[task]["metrics"]["primary_score"] / 8 for task in PRIMARY),
        "missing_primary_tasks": [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--prepared-index", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    worker = sub.add_parser("tasks")
    worker.add_argument("--suite", type=Path, required=True)
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--tasks", nargs="+", choices=PRIMARY + SECONDARY, required=True)
    worker.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_suite(args.prepared_index, args.output)
    else:
        task_worker(args.suite, args.output, args.tasks, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
