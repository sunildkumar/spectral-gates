"""Replay the FEVER comparison from method reports and raw cost records.

Check all optimizer updates against the scheduled observations and replay all
LASER matrix decisions from the stored candidate sequence. The executed GPU
runner emits a result only after frozen-state or recomposition checks and
selected validation rescoring. This audit checks those reports against the
complete trace and records evidence byte hashes.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

LEARNED = {"independent": 86_016, "lora-r1": 344_064, "lora-r8": 2_752_512}
STEPS = [*range(10, 101, 10), 125, 150, 175, 200]
FRACTIONS = (0.01, 0.05, 0.1, 0.2, 0.6, 0.8, 0.9)
MATRICES = tuple(
    f"model.layers.{layer}.mlp.{projection}"
    for layer in range(27, -1, -1)
    for projection in ("gate_proj", "up_proj", "down_proj")
)


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_accuracy(metrics, expected_tokens):
    score = metrics["primary_score"]
    count = score * expected_tokens
    require(
        metrics["answer_tokens"] == expected_tokens
        and 0 <= score <= 1
        and math.isclose(count, round(count), abs_tol=1e-8),
        "Accuracy must score the complete FEVER role with one gold token per claim",
    )


def verify_learned(root, method, count):
    folder = root / method
    path = folder / "result.json"
    report = read(path)
    require(report["method"] == method and report["trainable_parameters"] == count, method)
    verify_accuracy(report["initial"], 2_617)
    verify_accuracy(report["test"], 1_964)
    steps = sorted((folder / "step-costs").glob("*.json"))
    require(len(steps) == 200, f"Incomplete fitting trace for {method}")
    observed = report["curve"]
    require([row["step"] for row in observed] == STEPS, f"Different cadence for {method}")
    costs = 0
    for step, record in enumerate(steps, 1):
        logged = read(record)
        flops = logged["flops"]
        require(
            logged["step"] == step
            and flops["forward"] > 0
            and flops["backward"] > 0
            and flops["adam_estimate"] == 16 * count,
            f"Invalid optimizer record for {method}, step {step}",
        )
        costs += sum(flops.values())
        require(costs == logged["cumulative_flops"], f"Cost mismatch for {method}, step {step}")
        if step in STEPS:
            current = observed[STEPS.index(step)]
            require(
                all(current[key] == value for key, value in logged.items()),
                f"Scored observation differs from {method}'s step ledger",
            )
    initial = {
        "step": 0,
        "accuracy": report["initial"]["primary_score"],
        "ce": report["initial"]["selection_ce"],
    }
    best = max([initial, *observed], key=lambda row: (row["accuracy"], -row["ce"], -row["step"]))
    require(
        report["selection"]
        == {"step": best["step"], "primary_score": best["accuracy"], "selection_ce": best["ce"]},
        f"Selection replay differs for {method}",
    )
    require(costs == report["training_flops"], f"Training compute total differs for {method}")
    require(
        report["mean_flops_per_step"] == costs / len(steps),
        f"Mean optimizer-step cost differs for {method}",
    )
    require(
        logged["input_tokens"] == report["ordered_input_tokens"],
        f"Input count differs for {method}",
    )
    return report, {"result_sha256": sha256(path), "optimizer_steps": len(steps)}


def verify_laser(folder):
    path = folder / "result.json"
    report = read(path)
    baseline, dense_test = read(folder / "baseline.json"), read(folder / "base-test.json")
    for score, size in (
        (baseline, 2_617),
        (dense_test, 1_964),
        (report["selected_validation"], 2_617),
        (report["test"], 1_964),
    ):
        verify_accuracy(score, size)
    require(report["initial"] == baseline, "LASER baseline differs from its archived score")
    rounds = sorted((folder / "search").iterdir())
    require(len(rounds) == len(MATRICES), "Incomplete set of LASER matrix rounds")
    acc = baseline["primary_score"]
    edits, curve = [], []
    costs, score_cost, construction_cost = 0, 0, 0
    audit_hash = hashlib.sha256()
    for index, (round_path, matrix) in enumerate(zip(rounds, MATRICES, strict=True)):
        require(round_path.name == f"{index:02d}", "LASER matrix order changed")
        incumbent_hash = hashlib.sha256(
            json.dumps(edits, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        candidates = sorted(round_path.glob("candidate-*.json"))
        require(len(candidates) == len(FRACTIONS), f"Missing trial in {matrix}")
        rows = []
        for rank, (candidate, fraction) in enumerate(zip(candidates, FRACTIONS, strict=True)):
            audit_hash.update(candidate.read_bytes())
            row = read(candidate)
            require(
                (row["index"], row["matrix"], row["fraction"], row["incumbent_sha256"])
                == (rank, matrix, fraction, incumbent_hash),
                f"The candidate for {matrix} did not use the agreed incumbent and rank order",
            )
            require(
                0 <= row["accuracy"] <= 1
                and row["construction_flops"] > 0
                and row["scoring_flops"] > 0,
                f"Invalid LASER metrics for {matrix}",
            )
            construction_cost += row["construction_flops"]
            score_cost += row["scoring_flops"]
            costs += row["construction_flops"] + row["scoring_flops"]
            rows.append(row)
            curve.append(row | {"cumulative_flops": costs})
        best = max(rows, key=lambda row: (row["accuracy"], -row["index"]))
        if best["accuracy"] > acc:
            acc = best["accuracy"]
            edits.append({"matrix": matrix, "fraction": best["fraction"], "accuracy": acc})
        accepted = round_path / "accepted.json"
        require(
            read(accepted) == {"edits": edits, "accuracy": acc}, "LASER decision replay differs"
        )
        audit_hash.update(accepted.read_bytes())
    require(curve == report["curve"], "Reported LASER cost trajectory differs")
    require(edits == report["selection"], "Reported LASER composition differs")
    require(acc == report["selected_validation"]["primary_score"], "Rescored LASER differs")
    require(costs == score_cost + construction_cost, "LASER cost subtotals differ")
    require(costs / len(curve) == report["mean_flops_per_candidate"], "Mean LASER cost differs")
    return {
        "result_sha256": sha256(path),
        "baseline_sha256": sha256(folder / "baseline.json"),
        "base_test_sha256": sha256(folder / "base-test.json"),
        "ordered_raw_trace_sha256": audit_hash.hexdigest(),
        "matrices": len(rounds),
        "candidates": len(curve),
        "edits": len(edits),
        "first_reached_final_validation_candidate": next(
            index for index, row in enumerate(curve, 1) if row["accuracy"] == acc
        ),
        "search_flops": costs,
        "scoring_flops": score_cost,
        "construction_flops": construction_cost,
    }


def verify(root):
    require(not list(root.glob("*/failure-*.json")), "A final-run failure was recorded")
    exposure_digests = set()
    evidence = {}
    for method, count in LEARNED.items():
        report, evidence[method] = verify_learned(root, method, count)
        exposure_digests.add(
            (report["ordered_ids_sha256"], report["ordered_input_tokens"], report["examples_seen"])
        )
    require(len(exposure_digests) == 1, "Learned methods used different ordered fitting data")
    digest, tokens, examples = next(iter(exposure_digests))
    return {
        "methods": evidence | {"laser-compose": verify_laser(root / "laser-compose")},
        "fitting_exposure": {
            "ordered_ids_sha256": digest,
            "input_tokens": tokens,
            "examples": examples,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run), indent=2, allow_nan=False))
