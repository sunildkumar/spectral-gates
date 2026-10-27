"""Reassess recorded recovery measurements under an explicit learnability scope.

Use the latest complete fitting/check evaluations for each initialization, leaving
historical reports untouched. Require at least one successful initialization for
each gate family and objective, plus reconstruction and frozen-state checks.
Partial training curves do not supply acceptance measurements.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from fineweb_recovery import digest, write_json
from qwen_recovery import PROTOCOL, assess_learnability


def reassess(root):
    sources = {}

    def read(relative):
        data = (root / relative).read_bytes()
        sources[relative] = digest(data)
        return json.loads(data)

    original = read("calibrated/report.json")
    selected = {
        key: (value, "calibrated/report.json") for key, value in original["recoveries"].items()
    }
    # The overall continuation was budget-limited, but this case finished its
    # 400-step horizon and includes final fitting/check and frozen-state checks.
    continuation = read("extended/report.json")
    cutoff = continuation["recoveries"]["cutoff-full-0.3"]
    if cutoff["steps"] != 400:
        raise ValueError("Expected the completed 400-step cutoff result")
    selected["cutoff-full-0.3"] = (cutoff, "extended/report.json")
    expanded = read("scaled-10x/full-fitting-assessment.json")
    for key, value in expanded["cases"].items():
        selected[key] = (value, "scaled-10x/full-fitting-assessment.json")
    latest = read("scaled-100x/report.json")
    if latest["status"] != "completed":
        raise ValueError("Expected the completed 100x stage")
    for key, value in latest["recoveries"].items():
        selected[key] = (value, "scaled-100x/report.json")
    cases = {
        key: {
            "source_report": source,
            "final": value.get("final", {part: value.get(part) for part in ("fitting", "check")}),
            "frozen_sha256_before": value["frozen_sha256_before"],
            "frozen_sha256_after": value["frozen_sha256_after"],
        }
        for key, (value, source) in selected.items()
    }
    frozen = all(
        isinstance(case["frozen_sha256_before"], str)
        and len(case["frozen_sha256_before"]) == 64
        and case["frozen_sha256_before"] == case["frozen_sha256_after"]
        for case in cases.values()
    )
    assessment = assess_learnability(cases)
    reconstruction = original["all_open"]["passed"]
    return {
        "criteria_revision": "post-experiment learnability assessment, protocol version 3",
        "protocol_version": PROTOCOL["version"],
        "historical_verdicts_modified": False,
        "partial_training_curves_used_for_acceptance": False,
        "source_sha256": sources,
        "assessment_code_sha256": {
            "assess_results.py": digest(Path(__file__).read_bytes()),
            "qwen_recovery.py": digest(
                (Path(__file__).resolve().parents[3] / "qwen_recovery.py").read_bytes()
            ),
        },
        "cases": cases,
        "learnability": assessment,
        "reconstruction_passed": reconstruction,
        "frozen_state_unchanged": frozen,
        "passed": assessment["passed"] and reconstruction and frozen,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, reassess(args.results_dir))


if __name__ == "__main__":
    main()
