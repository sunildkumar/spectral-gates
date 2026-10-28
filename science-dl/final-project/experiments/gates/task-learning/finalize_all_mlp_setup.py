"""Record an evidence-based FP32 decision and explicit all-target configurations.

The inherited two-matrix threshold flags remain unchanged. Full-fitting controls,
source integrity and same-prefix token margins distinguish harmless accumulated
roundoff from a loading/scaling defect before generating either training config.
"""

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from combine_interventions import compare_rows
from full_fitting import write_json

import gate_evaluation as ge
import qwen_gates as qg


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    root = args.root
    raw_path = root / "preflight-v1/numerical-acceptance.json"
    raw = read(raw_path)
    rows = {
        name: [
            json.loads(line)
            for line in (root / f"roundoff-v1/{name}/examples.jsonl").read_text().splitlines()
        ]
        for name in ("source", "dense", "factorized")
    }
    metrics = {name: read(root / f"roundoff-v1/{name}/result.json")["metrics"] for name in rows}
    comparisons = {
        name: {
            **compare_rows(values, rows["source"]),
            "changed_completions": sum(
                a["completion"] != b["completion"]
                for a, b in zip(values, rows["source"], strict=True)
            ),
            "mean_CE_change": metrics[name]["answer_cross_entropy_token_mean"]
            - metrics["source"]["answer_cross_entropy_token_mean"],
        }
        for name, values in rows.items()
        if name != "source"
    }
    token_directory = "token-margins" if args.attempt == 1 else f"token-margins-v{args.attempt}"
    margins = read(root / f"roundoff-v1/{token_directory}/result.json")
    changed_ids = {
        a["example_id"]
        for name in ("dense", "factorized")
        for a, b in zip(rows["source"], rows[name], strict=True)
        if a["completion"] != b["completion"]
    }
    checks = {
        "source_repeat_exact": raw["checks"]["source_repeat_exact"],
        "all_weights_reconstruct": raw["checks"]["weight_reconstruction"],
        "all_10518_fitting_examples": all(len(values) == 10518 for values in rows.values()),
        "full_fitting_correctness_unchanged": all(
            comparison["correct_equal"] for comparison in comparisons.values()
        ),
        "aggregate_answer_CE_effect_below_1e-4": all(
            abs(comparison["mean_CE_change"]) < 1e-4 for comparison in comparisons.values()
        ),
        "all_changed_cases_diagnosed": {case["example_id"] for case in margins["cases"]}
        == changed_ids,
        "changed_cases_are_incorrect_near_ties": all(
            case["both_incorrect"]
            and set(case["generations"]["source"]["top_token_ids"][:2])
            == set(
                case["generations"][case.get("compared_variant", "factorized")]["top_token_ids"][:2]
            )
            and case["generations"]["source"]["top_two_margin"]
            < 2 * case["max_same_prefix_score_difference"]
            for case in margins["cases"]
        ),
        "all_source_integrity_checks": margins["source_frozen_unchanged"]
        and all(
            read(root / f"roundoff-v1/{name}-integrity.json")["source_frozen_unchanged"]
            for name in ("source-dense", "factorized")
        ),
    }
    decision = {
        "accepted_roundoff": all(checks.values()),
        "checks": checks,
        "factor_sources": raw["factor_sources"],
        "raw_diagnostic_file": str(raw_path),
        "raw_diagnostic_sha256": ge.file_digest(raw_path),
        "raw_diagnostic_checks": raw["checks"],
        "raw_diagnostic_accepted": raw["accepted_roundoff"],
        "full_fitting_metrics": metrics,
        "full_fitting_comparisons": comparisons,
        "token_margin_evidence": margins,
        "policy": "AGENTS.md: preserve strict flags; accept explained harmless ordinary FP32 roundoff",
        "basis": (
            "All 84 weight reconstructions pass and source repeats are exact. Full-fitting "
            "correctness is unchanged, aggregate CE differences are tiny, and the changed "
            "incorrect completions are same-prefix near-tie swaps. No factor, precision "
            "or original flag is changed."
        ),
    }
    acceptance_name = (
        "scientific-numerical-acceptance.json"
        if args.attempt == 1
        else f"scientific-numerical-acceptance-v{args.attempt}.json"
    )
    write_json(root / acceptance_name, decision)
    if not decision["accepted_roundoff"]:
        raise RuntimeError("Required numerical investigation remains unresolved; DO NOT MERGE")
    initial = read(root / "roundoff-v1/initialization/result.json")
    manifest = read(root / "preflight-v1/report.json")["target_manifest"]
    for formulation in ("independent", "cutoff"):
        entries = []
        for entry in manifest["targets"]:
            target = entry["target"]
            rank = min(entry["shape"])
            settings = (
                {"initial_gates": initial["chosen"]}
                if formulation == "independent"
                else {
                    "initial_cutoff": rank + 32 * math.log(99),
                    "temperature": 32,
                    "cutoff_bound": rank + 64 * math.log(99),
                }
            )
            configuration = asdict(
                qg.GateTarget(target["layer"], target["projection"], formulation, **settings)
            )
            configuration.pop("layer")
            configuration.pop("projection")
            path = entry["module_path"]
            entries.append(
                {
                    "module_path": path,
                    "factor_checkpoint": raw["factor_sources"][path]["path"],
                    **configuration,
                }
            )
        destination = root / f"{formulation}-targets.json"
        if destination.exists():
            if read(destination) != entries:
                raise FileExistsError("Never overwrite a different fitting configuration")
        else:
            write_json(destination, entries)


if __name__ == "__main__":
    main()
