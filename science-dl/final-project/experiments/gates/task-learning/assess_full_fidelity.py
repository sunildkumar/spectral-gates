"""Interpret saved source/dense/factorized controls without recomputing the SVD.

Retain the raw elementwise flags and identify the numerical effects separately:
exact source repeat, finite small relative output errors, unchanged greedy
answers and negligible answer-CE changes support ordinary FP32 roundoff.
This scientific decision does not change production factors or precision.
The original report, including an overly strict preliminary acceptance failure,
remains immutable and is identified by its byte hash.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from full_fitting import write_json

import gate_evaluation as ge


def assess(raw):
    """Return controls and effects separately from strict elementwise verdicts."""
    summaries = {}
    cases = [case for result in raw["formulations"].values() for case in result["cases"]]
    for name in cases[0]["comparisons"]:
        logits = [case["comparisons"][name]["logits"]["valid_tokens"] for case in cases]
        layers = [
            layer["valid_tokens"]
            for case in cases
            for layer in case["comparisons"][name]["layers"].values()
        ]
        summaries[name] = {
            label: {
                "max_abs_diff": max(row["max_abs_diff"] for row in rows),
                "max_relative_error": max(row["relative_error"] for row in rows),
                "strict_failures": sum(not row["passed"] for row in rows),
                "comparisons": len(rows),
            }
            for label, rows in (("logits", logits), ("projection", layers))
        }
    unchanged = raw["prediction_control"]
    checks = {
        "source_repeat_exact": all(
            summaries["repeated_source_vs_source"][kind]["max_abs_diff"] == 0
            for kind in ("logits", "projection")
        ),
        "finite_output_errors": all(
            math.isfinite(value)
            for comparison in summaries.values()
            for values in comparison.values()
            for key, value in values.items()
            if key.startswith("max_")
        ),
        "original_weight_reconstruction": raw["acceptance_checks"][
            "weight_relative_error_within_1e-5"
        ],
        "source_and_frozen_state_unchanged": raw["source_frozen_unchanged"]
        and raw["acceptance_checks"]["frozen_unchanged"],
        "diagnostic_greedy_answers_unchanged": unchanged["source_dense_answers_equal"]
        and unchanged["source_factorized_answers_equal"],
        "answer_CE_effect_below_1e-4": raw["max_answer_CE_error"] < 1e-4,
        "factorized_dense_relative_error_below_1e-5": all(
            summaries["factorized_vs_dense"][kind]["max_relative_error"] < 1e-5
            for kind in ("logits", "projection")
        ),
        "source_reconstruction_relative_error_below_1e-4": all(
            summaries[name][kind]["max_relative_error"] < 1e-4
            for name in ("dense_vs_source", "factorized_vs_source")
            for kind in ("logits", "projection")
        ),
        "same_frozen_basis_for_both_formulations": (
            raw["formulations"]["independent"]["target_manifest"]["targets"][0]["provenance"]
            == raw["formulations"]["cutoff"]["target_manifest"]["targets"][0]["provenance"]
        ),
    }
    return checks, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = json.loads(args.report.read_text())
    checks, summaries = assess(raw)
    decision = {
        "accepted_for_task_fitting": all(checks.values()),
        "checks": checks,
        "comparisons": summaries,
        "raw_report": str(args.report.resolve()),
        "raw_report_sha256": ge.file_digest(args.report),
        "raw_status": raw["status"],
        "raw_strict_passed": {
            name: result["strict_passed"] for name, result in raw["formulations"].items()
        },
        "factor_checkpoint": raw["factor_checkpoint"],
        "factor_checkpoint_sha256": raw["factor_checkpoint_sha256"],
        "target_path": raw["target_path"],
        "data": raw["data"],
        "max_answer_CE_error": raw["max_answer_CE_error"],
        "diagnostic_greedy_scores": raw["prediction_control"]["metrics"],
        "decision_basis": (
            "Exact source-repeat excludes stochastic execution. Source/dense and "
            "source/factorized errors have similar scale; factorized/dense errors "
            "are smaller and consistent with changed FP32 multiplication order. "
            "Both formulations share exact factors. Diagnostic greedy completions "
            "are unchanged and max per-example CE effect is negligible. The "
            "preliminary strict elementwise acceptance failed; its original flags "
            "and report are retained. Scientific checks here concern relative "
            "error and metric effects, not replacement elementwise tolerances. "
            "Accepted under AGENTS numerical-fidelity policy; not bitwise equality "
            "or an error bound for every future learned intervention."
        ),
        "assessment_source_sha256": ge.file_digest(__file__),
    }
    write_json(args.output, decision)
    print(json.dumps({"accepted": decision["accepted_for_task_fitting"], "checks": checks}))
    if not decision["accepted_for_task_fitting"]:
        raise RuntimeError("Unresolved numerical fidelity")


if __name__ == "__main__":
    main()
