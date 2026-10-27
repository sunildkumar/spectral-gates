"""Archive GPU verification measurements without raw prompts, tokens, or factors.

Read the fidelity and reference reports written by verify.py, replace exact token
arrays with content hashes, and summarize failed checks and maximum errors.
Retain the original verdicts, tolerances, per-example comparisons, model/data
identities, runtime and source hashes. The destination must be a new JSON file.
"""

import argparse
import hashlib
import json
from pathlib import Path


def summarize_formulation(item):
    cases = item["cases"]
    comparisons = {}
    for name in cases[0]["comparisons"]:
        logits = [case["comparisons"][name]["logits"]["valid_tokens"] for case in cases]
        layers = [
            entry["valid_tokens"]
            for case in cases
            for entry in case["comparisons"][name]["layers"].values()
        ]
        comparisons[name] = {
            "failed_logit_examples": sum(not value["passed"] for value in logits),
            "max_abs_logit_difference": max(value["max_abs_diff"] for value in logits),
            "max_relative_logit_error": max(value["relative_error"] for value in logits),
            "failed_projection_examples": sum(not value["passed"] for value in layers),
            "max_abs_projection_difference": max(value["max_abs_diff"] for value in layers),
        }
    return {
        "examples": len(cases),
        "failed_examples": sum(not case["passed"] for case in cases),
        "weights": item["weights"],
        "frozen_unchanged": item["frozen_unchanged"],
        "comparisons": comparisons,
        "max_abs_token_CE_difference": {
            name: max(
                abs(
                    case["answer_loss"][name]["token_mean"]
                    - case["answer_loss"]["source"]["token_mean"]
                )
                for case in cases
            )
            for name in ("dense", "factorized")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fidelity", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--precision", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fidelity = json.loads(args.fidelity.read_text())
    references = json.loads(args.references.read_text())
    if fidelity["data"] != references["data"] or fidelity["model"] != references["model"]:
        raise ValueError("Verification modes must use identical data/model identities")
    if fidelity["status"] == "running" or references["status"] == "running":
        raise ValueError("Cannot archive incomplete verification")
    summary = {
        "required_fidelity_passed": fidelity["passed"],
        "reference_parity_passed": references["passed"],
        "optimization_steps": fidelity["optimization_steps"] + references["optimization_steps"],
        "test_evaluated": fidelity["test_evaluated"] or references["test_evaluated"],
        "formulations": {
            name: summarize_formulation(item) for name, item in fidelity["formulations"].items()
        },
    }
    for item in fidelity["formulations"].values():
        for case in item["cases"]:
            inputs = {name: case.pop(name) for name in ("input_ids", "attention_mask")}
            encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()
            case["input_content_sha256"] = hashlib.sha256(encoded).hexdigest()
    archive = {"summary": summary, "fidelity": fidelity, "references": references}
    if args.precision is not None:
        precision = json.loads(args.precision.read_text())
        if precision["status"] == "running":
            raise ValueError("Cannot archive incomplete precision diagnostic")
        if precision["data"] != fidelity["data"] or precision["model"] != fidelity["model"]:
            raise ValueError("Precision diagnostic must use identical data/model identities")
        for case in precision["cases"]:
            inputs = {name: case.pop(name) for name in ("input_ids", "attention_mask")}
            encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()
            case["input_content_sha256"] = hashlib.sha256(encoded).hexdigest()
        archive["precision_diagnostic"] = precision
    with args.output.open("x") as stream:
        stream.write(json.dumps(archive, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
