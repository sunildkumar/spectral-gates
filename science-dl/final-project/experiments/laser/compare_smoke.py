"""Check a batched smoke against the saved batch-size-1 reference, without a GPU."""

import argparse
import json
import math
from pathlib import Path


ABS_NLL_TOL = 2e-5
REL_NLL_TOL = 1e-5


def read_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("batched", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref_config = read_json(args.reference / "config.json")
    actual_config = read_json(args.batched / "config.json")
    for key in ("model", "revision", "tokenizer_revision", "upstream_commit", "seed", "dtype",
                "svd_dtype", "svd", "cuda_svd_driver", "tf32", "deterministic_algorithms",
                "physical_gpu", "device", "driver_version", "python", "cuda_runtime", "software",
                "ranks", "projections", "generation", "selection_rule", "data_sha256",
                "smoke_examples", "test_evaluated", "num_hidden_layers", "hidden_size", "intermediate_size"):
        if ref_config[key] != actual_config[key]:
            raise ValueError(f"Configuration changed beyond batching: {key}")
    if read_json(args.reference / "split.json") != read_json(args.batched / "split.json"):
        raise ValueError("Split changed")
    reference = read_json(args.reference / "summary.json")
    actual = read_json(args.batched / "summary.json")
    names = ["baseline"] + [f"layer{c['layer']}-{c['projection']}-rho{c['fraction']}"
                            for c in reference["candidates"]]
    comparisons = []
    for name in names:
        old = list(map(json.loads, (args.reference / f"{name}.jsonl").read_text().splitlines()))
        new = list(map(json.loads, (args.batched / f"{name}.jsonl").read_text().splitlines()))
        if len(old) != len(new):
            raise ValueError(f"Example count changed: {name}")
        max_error = 0.
        for before, after in zip(old, new):
            if before.keys() != after.keys():
                raise ValueError("Per-example schema changed")
            for key in before:
                if key in ("answer_nll", "answer_mean_nll"):
                    max_error = max(max_error, abs(before[key] - after[key]))
                    if not math.isclose(before[key], after[key], abs_tol=ABS_NLL_TOL, rel_tol=REL_NLL_TOL):
                        raise ValueError(f"Loss mismatch: {name} {before['example_id']} {key}")
                elif before[key] != after[key]:
                    raise ValueError(f"Output mismatch: {name} {before['example_id']} {key}")
        metrics = actual["baseline"] if name == "baseline" else actual["candidates"][names.index(name) - 1]["metrics"]
        if (sum(row["correct"] for row in new) / len(new) != metrics["accuracy"]
                or not math.isclose(sum(row["answer_nll"] for row in new) /
                                    sum(row["answer_tokens"] for row in new),
                                    metrics["answer_cross_entropy_token_mean"], abs_tol=1e-12)):
            raise ValueError("Archived summary disagrees with rows")
        comparisons.append({"configuration": name, "examples": len(new),
                            "all_completions_and_discrete_fields_equal": True,
                            "max_answer_loss_absolute_difference": max_error})
    for key in ("restoration_exact", "all_parameters_frozen"):
        if not actual[key]:
            raise ValueError(f"Integrity check failed: {key}")
    if actual["test_evaluated"]:
        raise ValueError("Smoke must not evaluate test data")
    estimate_keys = ("evaluation_hours", "svd_hours", "editing_and_integrity_hours")
    old_hours = sum(reference["sweep_estimate"][key] for key in estimate_keys)
    new_hours = sum(actual["sweep_estimate"][key] for key in estimate_keys)
    result = {"reference_batch_size": ref_config.get("batch_size", 1),
              "batch_size": actual_config["batch_size"],
              "absolute_nll_tolerance": ABS_NLL_TOL, "relative_nll_tolerance": REL_NLL_TOL,
              "comparisons": comparisons, "configuration_and_split_unchanged": True,
              "baseline_evaluation_speedup": reference["baseline"]["seconds"] / actual["baseline"]["seconds"],
              "intervention_evaluation_speedup": reference["candidates"][0]["metrics"]["seconds"] /
                                                   actual["candidates"][0]["metrics"]["seconds"],
              "reference_sweep_hours": old_hours, "batched_sweep_hours": new_hours,
              "estimated_sweep_speedup": old_hours / new_hours,
              "peak_cuda_allocated_gib": actual["peak_cuda_allocated_bytes"] / 2**30}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
