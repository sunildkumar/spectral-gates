"""Reproduce FEVER reference assessments and pair them with matched LoRA draws."""

import argparse
import math
from pathlib import Path

import numpy as np

from fever_compute import FULL_FEVER_SPLIT_SHA256, file_digest, placement, publish, read

METHODS = ("independent", "lora-r1")
SEEDS = (4101, 4102, 4103)
ASSESSMENT_EXAMPLES = 1964


def verify_reference_pins(pins):
    if set(pins) != set(METHODS):
        raise ValueError("Expected the two finalized 039 reference runs")
    for method, refs in pins.items():
        for ref in refs.values():
            if file_digest(ref["path"]) != ref["sha256"]:
                raise ValueError(f"039 {method} reference hash changed: {ref['path']}")
        result = read(refs["result"]["path"])
        if (
            result["method"] != method
            or result["config"]["max_steps"] != 200
            or result["test"] is None
            or result["selection"] != read(refs["selection"]["path"])
        ):
            raise ValueError(f"039 {method} reference has no matching final selection")


def replay_references(args):
    import torch
    from transformers import set_seed

    import qwen_gates as qg
    from fever_compute import data_for, paired_assessment, split_manifest
    from lora_adapters import LoRACheckpoints
    from referenced_factors import ReferencedFactors
    from supervised_campaign import hardware, install_factors, lease

    if file_digest(args.manifest) != FULL_FEVER_SPLIT_SHA256:
        raise ValueError("Replay needs the byte-exact 039 split")
    pins = read(args.pins)
    verify_reference_pins(pins)
    manifest, pool, rows = split_manifest(args.source)
    if manifest != read(args.manifest):
        raise ValueError("Frozen FEVER split does not reproduce")
    assessment = data_for(manifest, pool, rows, "assessment")
    device = {"host": args.host, "uuid": args.uuid}
    with lease(args.lease_root, device, "041/reference-replay"):
        info = hardware(device)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        for method, refs in pins.items():
            set_seed(11)
            model, tokenizer = qg.load_pretrained()
            model.to("cuda:0").eval().requires_grad_(False)
            if method == "independent":
                handle, factors = install_factors(model, args.factors, method)
                codec = ReferencedFactors(
                    [(path, ref["path"]) for path, ref in factors["sources"].items()],
                    expected_manifest=handle.manifest,
                )
                handle.restore()
            else:
                codec = LoRACheckpoints(rank=1)
            snapshot = torch.load(refs["checkpoint"]["path"], map_location="cpu", weights_only=True)
            handle = codec.load(model, snapshot)
            actual = paired_assessment(model, tokenizer, assessment, 4)
            handle.restore()
            expected = read(refs["result"]["path"])["test"]
            if actual["metrics"]["primary_score"] != expected["primary_score"] or not math.isclose(
                actual["metrics"]["selection_ce"],
                expected["selection_ce"],
                rel_tol=2e-6,
                abs_tol=2e-6,
            ):
                publish(args.output / f"{method}-score-mismatch.json", actual)
                raise RuntimeError(f"{method} selected checkpoint did not reproduce the 039 score")
            publish(
                args.output / f"{method}.json",
                actual | {"reference": refs, "hardware": info},
            )


def paired_difference(assessment, reference, *, repetitions=2000):
    if assessment["identity"] != reference["identity"]:
        raise ValueError("Assessment membership identities differ")
    left, right = assessment["rows"], reference["rows"]
    if len(left) != ASSESSMENT_EXAMPLES or len(right) != ASSESSMENT_EXAMPLES:
        raise ValueError("Incomplete FEVER assessment")
    groups = {}
    for a, b in zip(left, right, strict=True):
        if (a["example_id"], a["group_id"]) != (b["example_id"], b["group_id"]):
            raise ValueError("FEVER assessment rows are not exactly aligned")
        groups.setdefault(a["group_id"], []).append(a["primary_score"] - b["primary_score"])
    for data in (assessment, reference):
        rows = data["rows"]
        if (
            math.fsum(r["primary_score"] for r in rows) / len(rows)
            != data["metrics"]["primary_score"]
        ):
            raise ValueError("FEVER row scores disagree with reported accuracy")
    sums = np.array([sum(values) for values in groups.values()])
    sizes = np.array([len(values) for values in groups.values()])
    rng = np.random.default_rng(41041)
    picks = rng.integers(0, len(groups), size=(repetitions, len(groups)))
    replicates = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return {
        "difference": float(sums.sum() / sizes.sum()),
        "interval_95": np.quantile(replicates, [0.025, 0.975]).tolist(),
        "groups": len(groups),
        "repetitions": repetitions,
        "seed": 41041,
    }


def summarize(args):
    refs = {method: read(args.references / f"{method}.json") for method in METHODS}
    verify_reference_pins({method: ref["reference"] for method, ref in refs.items()})
    reports, exposure = {}, None
    upstream = read(refs["lora-r1"]["reference"]["result"]["path"])
    for seed in SEEDS:
        path = args.fits / f"placement-{seed}" / "result.json"
        outcome = read(path)
        if (
            outcome["placement"] != placement(seed)
            or outcome["trainable_parameters"] != 86016
            or outcome["split_sha256"] != FULL_FEVER_SPLIT_SHA256
            or not all(outcome["checks"].values())
            or outcome["config"] != upstream["config"]
        ):
            raise ValueError(f"041 outcome {seed} failed frozen input or execution checks")
        paired_exposure = tuple(
            outcome[key] for key in ("examples_seen", "ordered_ids_sha256", "ordered_input_tokens")
        )
        expected_exposure = tuple(
            upstream[key] for key in ("examples_seen", "ordered_ids_sha256", "ordered_input_tokens")
        )
        if paired_exposure != expected_exposure or (
            exposure is not None and exposure != paired_exposure
        ):
            raise ValueError("041 and 039 fitting workloads differ")
        exposure = paired_exposure
        assessment = outcome["assessment"]
        if file_digest(assessment["path"]) != assessment["sha256"]:
            raise ValueError("041 assessment hash changed")
        selected = path.parent / "fit/best/gates.pt"
        if file_digest(selected) != outcome["selected_checkpoint_sha256"]:
            raise ValueError("041 selected checkpoint hash changed")
        actual = read(assessment["path"])
        reports[seed] = {
            "run": {"path": str(path.resolve()), "sha256": file_digest(path)},
            "placement": outcome["placement"]["paths"],
            "accuracy": actual["metrics"]["primary_score"],
            "test_ce": actual["metrics"]["selection_ce"],
            "parameters": outcome["trainable_parameters"],
            "selected_step": outcome["selection_step"],
            "validation_accuracy": outcome["selection"]["primary_score"],
            "training_flops": outcome["training_flops"],
            "mean_flops_per_step": outcome["mean_flops_per_step"],
            "seconds": outcome["seconds"],
            "paired": {method: paired_difference(actual, ref) for method, ref in refs.items()},
        }
    accuracies = [row["accuracy"] for row in reports.values()]
    publish(
        args.output,
        {
            "split_sha256": FULL_FEVER_SPLIT_SHA256,
            "runs": reports,
            "accuracy_mean": math.fsum(accuracies) / len(accuracies),
            "accuracy_range": [min(accuracies), max(accuracies)],
            "references": {
                method: {
                    "accuracy": ref["metrics"]["primary_score"],
                    "pins": ref["reference"],
                    "score_file_sha256": file_digest(args.references / f"{method}.json"),
                }
                for method, ref in refs.items()
            },
            "paired_interval_scope": "FEVER assessment groups, conditional on each fixed placement and training seed",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    replay = modes.add_parser("replay")
    for name in ("source", "manifest", "pins", "factors", "lease-root", "output"):
        replay.add_argument(f"--{name}", type=Path, required=True)
    replay.add_argument("--host", choices=("bumbershoot2",), required=True)
    replay.add_argument("--uuid", required=True)
    replay.set_defaults(action=replay_references)
    summary = modes.add_parser("summarize")
    for name in ("fits", "references", "output"):
        summary.add_argument(f"--{name}", type=Path, required=True)
    summary.set_defaults(action=summarize)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
