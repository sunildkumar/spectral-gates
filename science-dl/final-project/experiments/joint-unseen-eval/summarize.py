"""Audit completed unseen-evaluation shards and summarize paired differences."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from evaluate import BENCHMARKS, SPECIALISTS, SPECS, WORKERS, digest, read

DEFAULT_SIZES = ("0.6B", "1.7B")


def load_examples(path, metric, expected):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != expected or {row["doc_id"] for row in rows} != set(range(expected)):
        raise ValueError(f"Invalid row coverage: {path}")
    rows.sort(key=lambda row: row["doc_id"])
    keys = ("doc_id", "doc_hash", "prompt_hash", "target_hash")
    values = [row[metric] for row in rows]
    if any(value not in (0, 1) for value in values):
        raise ValueError(f"Unexpected accuracy value: {path}")
    return [tuple(row[key] for key in keys) for row in rows], values


def summarize(root, sizes=DEFAULT_SIZES):
    result = defaultdict(dict)
    arm_dirs = defaultdict(dict)
    trials = {}
    shard_digests = {}
    for index, (size, names) in enumerate(WORKERS):
        if size not in sizes:
            continue
        directory = root / f"shard{index}"
        path = directory / "result.json"
        shard = read(path)
        if shard["size"] != size or set(shard["arms"]) != set(names):
            raise ValueError(f"Unexpected shard identity: {path}")
        if size in trials and any(
            trials[size][key] != shard[key]
            for key in ("model", "dense_restoration_sha256", "runtime")
        ):
            raise ValueError(f"Different dense identity or runtime across {size} shards")
        trials[size] = {key: shard[key] for key in ("model", "dense_restoration_sha256", "runtime")}
        shard_digests[path.parent.name] = digest(path)
        for arm, report in shard["arms"].items():
            arm_dirs[size][arm] = directory / arm
            result[size][arm] = report

    metrics = {}
    for size, arms in result.items():
        metrics[size] = {}
        for benchmark, (_, _, metric, total, _) in BENCHMARKS.items():
            values = {}
            baseline_keys = None
            for arm, report in arms.items():
                path = arm_dirs[size][arm] / f"{benchmark}.jsonl"
                keys, rows = load_examples(path, metric, total)
                if baseline_keys is None:
                    baseline_keys = keys
                if keys != baseline_keys:
                    raise ValueError(f"Unpaired sample, prompt, or target: {path}")
                if not math.isclose(mean(rows), report["accuracy"][benchmark], abs_tol=1e-14):
                    raise ValueError(f"Sample accuracy differs from harness aggregate: {path}")
                values[arm] = rows
            dense_diffs = [
                joint - dense for joint, dense in zip(values["joint"], values["dense"], strict=True)
            ]
            specialist_scores = {name: mean(values[name]) for name in SPECIALISTS}
            specialist_diffs = [
                joint - mean(specialists)
                for joint, *specialists in zip(
                    values["joint"], *(values[name] for name in SPECIALISTS), strict=True
                )
            ]
            metrics[size][benchmark] = {
                "questions": total,
                "metric": metric,
                "dense": mean(values["dense"]),
                "joint": mean(values["joint"]),
                "specialist_mean": mean(specialist_scores.values()),
                "specialist_min": min(specialist_scores.values()),
                "specialist_max": max(specialist_scores.values()),
                "specialists": specialist_scores,
                "joint_minus_dense": mean(dense_diffs),
                "joint_minus_specialist_mean": mean(specialist_diffs),
                "joint_improved_only": sum(delta == 1 for delta in dense_diffs),
                "dense_improved_only": sum(delta == -1 for delta in dense_diffs),
            }
    return {"shard_sha256": shard_digests, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--size", choices=SPECS, action="append")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.size or DEFAULT_SIZES), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
