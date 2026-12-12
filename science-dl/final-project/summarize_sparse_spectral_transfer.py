"""Verify complete sparse-gate scores and report paired assessment contrasts."""

import argparse
import json
from pathlib import Path

import numpy as np

from gate_evaluation import content_digest, file_digest
from sparse_spectral_transfer import FAMILIES
from summarize_held_out_spectral_transfer import contrast, group_scores, read


def read_completed(root):
    plan = read(root / "plan.json")
    identity = plan.pop("identity")
    complete = read(root / "scores/COMPLETE.json")
    if (
        content_digest(plan) != identity
        or complete["plan"] != identity
        or not complete["original_restored"]
        or not complete["repeat_fixture"]["exact"]
    ):
        raise ValueError(f"Invalid plan or completion evidence in {root}")
    return plan, identity


def paired_score(path, expected, members):
    result = read(path)
    pairs = [(row["example_id"], row["group_id"]) for row in result["rows"]]
    if (
        result["identity"] != expected["identity"]
        or len(pairs) != expected["rows"]
        or len({i for i, _ in pairs}) != len(pairs)
        or len({g for _, g in pairs}) != expected["groups"]
        or (members is not None and members != pairs)
    ):
        raise ValueError(f"Mismatched assessment coverage or membership in {path}")
    return group_scores(result), pairs


def summarize(root):
    plan, identity = read_completed(root)
    reference = Path(plan["reference_034"]["path"])
    if file_digest(reference) != plan["reference_034"]["sha256"]:
        raise ValueError("Ticket 034 plan changed")
    median, median_identity = read_completed(reference.parent)
    if plan["audit"] != median["audit"]:
        raise ValueError("Median and sparse assessments use different protocols")
    output = {"plan": identity, "median_plan": median_identity, "tasks": {}}
    total = 0
    for fold in plan["folds"]:
        task = fold["task"]
        expected = plan["audit"]["columns"][fold["variant"]]
        task_root = root / "scores" / task
        result = {}
        members = None
        for name in ["base", *fold["interventions"]]:
            result[name], members = paired_score(task_root / f"{name}.json", expected, members)
            total += 1
        (median_groups, median_weights), _ = paired_score(
            reference.parent / "scores" / task / "median.json", expected, members
        )
        base, weights = result["base"]
        if not all(np.array_equal(w, weights) for _, w in result.values()) or not np.array_equal(
            weights, median_weights
        ):
            raise ValueError("Paired group weights differ")
        norms = fold["weighted_perturbation_norms"]
        contrasts = {}
        for method in FAMILIES:
            controls = [f"{method}-random-{seed}" for seed in plan["random_seeds"]]
            candidate = result[method][0]
            shuffled = np.mean([result[k][0] for k in controls], axis=0)
            matched_norm = norms[method]
            contrasts[method] = {
                "active_components": fold["active_components"][method],
                "score": float(np.average(candidate, weights=weights)),
                "minus_base": contrast(candidate, base, weights),
                "minus_shuffle_mean": contrast(candidate, shuffled, weights),
                "perturbation_norm": matched_norm,
                "random_norms": {name: norms[name] for name in controls},
                "random_norms_within_tolerance": all(
                    abs(norms[name] - matched_norm) <= matched_norm * plan["norm_mismatch_fraction"]
                    for name in controls
                ),
            }
            if method != "union-all":
                contrasts[method]["minus_held_out_median"] = contrast(
                    candidate, median_groups, weights
                )
        output["tasks"][task] = contrasts
    if total != 136:
        raise ValueError("Expected all 136 original sparse-gate assessments")
    output["verified_scores"] = total
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
