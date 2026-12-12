"""Summarize a complete frozen median-transfer run using paired groups."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from gate_evaluation import content_digest


def read(path):
    return json.loads(Path(path).read_text())


def group_scores(result):
    scores = defaultdict(list)
    for row in result["rows"]:
        scores[row["group_id"]].append(row["primary_score"])
    means = np.array([np.mean(group) for group in scores.values()])
    weights = np.array([len(group) for group in scores.values()])
    if result["metrics"]["primary_metric"] == "truthfulqa_tf_correct_label_probability":
        weights = np.ones_like(weights)
    if not np.isclose(np.average(means, weights=weights), result["metrics"]["primary_score"]):
        raise ValueError("Recorded score disagrees with paired group arithmetic")
    return means, weights


def contrast(selected, reference, weights):
    delta = selected - reference
    rng = np.random.default_rng(34025)
    sampled = rng.integers(len(delta), size=(2000, len(delta)))
    resampled = (delta[sampled] * weights[sampled]).sum(axis=1) / weights[sampled].sum(axis=1)
    return {
        "delta": float(np.average(delta, weights=weights)),
        "ci95": np.quantile(resampled, [0.025, 0.975]).tolist(),
    }


def summarize(output):
    plan = read(output / "plan.json")
    identity = plan.pop("identity")
    complete = read(output / "scores/COMPLETE.json")
    if (
        content_digest(plan) != identity
        or complete["plan"] != identity
        or not complete["original_restored"]
    ):
        raise ValueError("Missing or inconsistent verified run")
    folds = []
    for fold in plan["folds"]:
        task = fold["task"]
        results = {
            name: read(output / "scores" / task / f"{name}.json")
            for name in ["base", *fold["interventions"]]
        }
        scores, means = {}, {}
        expected = plan["audit"]["columns"][fold["variant"]]["identity"]
        base_pairs = [(r["example_id"], r["group_id"]) for r in results["base"]["rows"]]
        for name, result in results.items():
            if (
                result["identity"] != expected
                or [(r["example_id"], r["group_id"]) for r in result["rows"]] != base_pairs
            ):
                raise ValueError("Assessment pairs changed")
            means[name], weights = group_scores(result)
            scores[name] = result["metrics"]["primary_score"]
        randomized = [f"random-{seed}" for seed in plan["random_seeds"]]
        norms = fold["weighted_perturbation_norms"]
        norm_control = norms["median"]
        mismatch = (
            {name: abs(norms[name] - norm_control) / norm_control for name in randomized}
            if norm_control
            else {name: 0.0 for name in randomized}
        )
        folds.append(
            {
                "task": task,
                "scores": scores,
                "groups": len(weights),
                "weighted_perturbation_norms": norms,
                "random_norm_relative_mismatch": mismatch,
                "any_random_norm_mismatch_over_tolerance": max(mismatch.values())
                > plan["norm_mismatch_fraction"],
                "median_vs_base": contrast(means["median"], means["base"], weights),
                "median_vs_mean_random": contrast(
                    means["median"], np.mean([means[name] for name in randomized], axis=0), weights
                ),
            }
        )
    return {
        "plan": identity,
        "bootstrap": {"draws": 2000, "seed": 34025, "unit": "destination assessment group"},
        "folds": folds,
        "equal_task_mean_deltas": {
            key: float(np.mean([f[key]["delta"] for f in folds]))
            for key in ("median_vs_base", "median_vs_mean_random")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(args.run)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
