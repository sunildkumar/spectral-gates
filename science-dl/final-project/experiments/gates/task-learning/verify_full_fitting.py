"""Prepare one frozen SVD basis and check its effect on CounterFact predictions.

Fidelity mode saves original FP32 reduced CUDA gesvd factors for a configurable
MLP matrix. Both formulations reuse those factors for source-repeat, dense-SVD
and all-open factorized checks on the saved fitting diagnostic examples.
Separate strict tolerance flags from the documented numerical acceptance based
on controls, answer-loss effects, greedy predictions and frozen-state integrity.
References mode scores base and same-matrix LASER on fitting and validation.
Reload mode replays a fitting-selected checkpoint on validation, comparing
ordered predictions and answer loss with the saved selected evaluation. It
supports all targets in the checkpoint without computing another SVD.
"""

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from full_fitting import data_identity, runtime, score, source_hashes, write_json

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_partition
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, measure_fidelity


def prediction_control(model, tokenizer, examples, handle, output):
    """Compare exact greedy answers across source, dense and all-open factors."""
    path = handle.module_paths[0]
    module = handle.gated_modules()[path]
    source = handle.originals[path]
    dense = deepcopy(source)
    with torch.no_grad():
        dense.weight.copy_((module.U * module.s) @ module.Vh)
    predictions = {}
    metrics = {}
    try:
        with module.all_open():
            for name, replacement in (("source", source), ("dense", dense), ("factorized", module)):
                qg._replace_module(model, path, replacement)
                destination = output / f"{name}-diagnostic-predictions.jsonl"
                metrics[name] = ge.laser_evaluate(model, tokenizer, examples, destination, 1)
                predictions[name] = [
                    json.loads(line) for line in destination.read_text().splitlines()
                ]
    finally:
        qg._replace_module(model, path, module)

    # Rows also include answer NLL; compare generated text and correctness alone.
    def answers(rows):
        return [{key: row[key] for key in ("example_id", "completion", "correct")} for row in rows]

    return {
        "metrics": metrics,
        "row_keys": list(predictions["source"][0]),
        "source_dense_answers_equal": answers(predictions["source"])
        == answers(predictions["dense"]),
        "source_factorized_answers_equal": answers(predictions["source"])
        == answers(predictions["factorized"]),
        "rows_sha256": {
            name: ge.file_digest(output / f"{name}-diagnostic-predictions.jsonl")
            for name in predictions
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("fidelity", "references", "reload"), required=True)
    parser.add_argument("--layer", type=int)
    parser.add_argument("--projection", choices=qg.PROJECTIONS)
    parser.add_argument("--run-report", type=Path, help="Completed fitting report for reload mode")
    parser.add_argument("--laser-fraction", type=float, default=0.8)
    args = parser.parse_args()
    if args.mode == "reload" and args.run_report is None:
        parser.error("--run-report is required for reload")
    if args.mode != "reload" and (args.layer is None or args.projection is None):
        parser.error("--layer and --projection are required for fidelity/references")
    runtime()
    _, data = data_identity(args.dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    path = None if args.mode == "reload" else f"model.layers.{args.layer}.mlp.{args.projection}"
    report = {
        "status": "running",
        "mode": args.mode,
        "target_path": path,
        "data": data,
        "source_sha256": source_hashes()
        | {str(Path(__file__).relative_to(Path(qg.__file__).parent)): ge.file_digest(__file__)},
        "model": {"name": qg.MODEL, "revision": qg.REVISION},
        "test_evaluated": False,
        "optimization_steps": 0,
    }

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        write_json(args.output / "report.json", report)

    handle = None
    try:
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").eval().requires_grad_(False)
        source_before = frozen_digest(model)
        if args.mode == "references":
            report["scores"] = {}
            for name in ("base", "laser"):
                report["scores"][name] = score(
                    model,
                    tokenizer,
                    args.dataset,
                    args.output / name,
                    name,
                    laser={
                        "layer": args.layer,
                        "projection": args.projection,
                        "fraction": args.laser_fraction,
                    }
                    if name == "laser"
                    else None,
                )
                save()
        elif args.mode == "reload":
            from combine_interventions import compare_rows
            from report_full_fitting import normalized_metadata

            expected = json.loads(args.run_report.read_text())
            if expected["status"] != "completed" or expected["data"] != data:
                raise ValueError("Reload requires the completed report with identical fitting data")
            directory = Path(expected["artifact_directory"])
            checkpoint = directory / "best-fitting-gates.pt"
            if ge.file_digest(checkpoint) != expected["checkpoint_sha256"]["best-fitting-gates.pt"]:
                raise ValueError("Selected checkpoint hash differs")
            handle = qg.load_gates(
                model, torch.load(checkpoint, map_location="cpu", weights_only=True)
            )
            frozen_before = frozen_digest(model)
            result = ge.evaluate_partition(
                model,
                tokenizer,
                manifest_path=MANIFEST,
                dataset_path=args.dataset,
                partition="validation",
                output_dir=args.output / "validation",
                method="learned",
                handle=handle,
                batch_size=16,
            )
            original_rows = directory / "selected/validation/examples.jsonl"
            if "selected_validation_monitor" in expected:
                original_rows = (
                    Path(expected["selected_validation_monitor"]["result_path"]).parent
                    / "examples.jsonl"
                )
            original = [json.loads(line) for line in original_rows.read_text().splitlines()]
            comparison = compare_rows(result["rows"], original)
            report["checks"] = {
                "targets_preserved": handle.module_paths == expected["target_paths"],
                "frozen_unchanged": frozen_digest(model) == frozen_before,
                "scoring_settings_identical": normalized_metadata(result)
                == normalized_metadata(expected["scores"]["validation"]),
                "greedy_completions_identical": comparison["completions_equal"]
                and comparison["correct_equal"],
                "answer_loss_reproduced": comparison["max_answer_CE_error"] <= 1e-6,
                "all_validation_examples": len(result["rows"]) == 2631,
            }
            report["target_manifest"] = handle.manifest
            report["target_paths"] = handle.module_paths
            report["comparison"] = comparison
            report["metrics"] = result["metrics"]
            report["checkpoint_sha256"] = ge.file_digest(checkpoint)
            report["expected_report_sha256"] = ge.file_digest(args.run_report)
            report["rows_sha256"] = ge.file_digest(args.output / "validation/examples.jsonl")
            report["original_rows_sha256"] = expected["scores"]["validation"]["rows_sha256"]
            handle.restore()
            handle = None
            if not all(report["checks"].values()):
                raise RuntimeError("Selected validation checkpoint replay failed")
        else:
            rank = min(model.get_submodule(path).weight.shape)
            examples = load_partition(MANIFEST, args.dataset, "diagnostics")
            collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
            report["formulations"] = {}
            artifacts = None
            for formulation in ("independent", "cutoff"):
                settings = (
                    {"initial_gates": 0.9}
                    if formulation == "independent"
                    else {"initial_cutoff": 0.9 * (rank + 1), "temperature": 32}
                )
                handle = qg.apply_gates(
                    model,
                    [qg.GateTarget(args.layer, args.projection, formulation, **settings)],
                    factor_artifacts=artifacts,
                )
                artifacts = handle.factor_artifacts()
                handle.save(args.output / f"{formulation}-initial-gates.pt")
                result = {"target_manifest": handle.manifest, "cases": []}
                frozen_before = frozen_digest(model)
                for example in examples:
                    batch = {
                        key: value.to("cuda:0") if torch.is_tensor(value) else value
                        for key, value in collator([example]).items()
                    }
                    measured = measure_fidelity(handle, [batch])
                    result["weights"] = measured["weights"]
                    result["tolerances"] = measured["tolerances"]
                    result["cases"].extend(measured["cases"])
                result["frozen_unchanged"] = frozen_before == frozen_digest(model)
                result["strict_passed"] = all(
                    item["passed"] for item in result["weights"].values()
                ) and all(
                    comp["logits"]["valid_tokens"]["passed"]
                    and all(layer["valid_tokens"]["passed"] for layer in comp["layers"].values())
                    for case in result["cases"]
                    for comp in case["comparisons"].values()
                )
                if formulation == "independent":
                    report["prediction_control"] = prediction_control(
                        model, tokenizer, examples, handle, args.output
                    )
                report["formulations"][formulation] = result
                handle.restore()
                handle = None
                save()
            checks = {
                "weight_relative_error_within_1e-5": all(
                    value["passed"]
                    for result in report["formulations"].values()
                    for value in result["weights"].values()
                ),
                "source_repeat_exact": all(
                    case["comparisons"]["repeated_source_vs_source"]["logits"]["valid_tokens"][
                        "max_abs_diff"
                    ]
                    == 0
                    for result in report["formulations"].values()
                    for case in result["cases"]
                ),
                "factorized_matches_dense": all(
                    case["comparisons"]["factorized_vs_dense"]["logits"]["valid_tokens"]["passed"]
                    and all(
                        layer["valid_tokens"]["passed"]
                        for layer in case["comparisons"]["factorized_vs_dense"]["layers"].values()
                    )
                    for result in report["formulations"].values()
                    for case in result["cases"]
                ),
                "frozen_unchanged": all(
                    result["frozen_unchanged"] for result in report["formulations"].values()
                ),
                "diagnostic_greedy_answers_unchanged": (
                    report["prediction_control"]["source_dense_answers_equal"]
                    and report["prediction_control"]["source_factorized_answers_equal"]
                ),
            }
            report["max_answer_CE_error"] = max(
                abs(
                    case["answer_loss"][kind]["token_mean"]
                    - case["answer_loss"]["source"]["token_mean"]
                )
                for result in report["formulations"].values()
                for case in result["cases"]
                for kind in ("dense", "factorized")
            )
            checks["answer_CE_effect_below_1e-4"] = report["max_answer_CE_error"] < 1e-4
            report["acceptance_checks"] = checks
            report["accepted_for_task_fitting"] = all(checks.values())
            report["acceptance_basis"] = (
                "Source-repeat, source/dense/factorized comparisons, unchanged diagnostic "
                "greedy answers, answer CE effect below 1e-4, original factor precision "
                "and frozen-state integrity. Raw strict flags are preserved."
            )
            factor = args.output / "independent-initial-gates.pt"
            report["factor_checkpoint"] = str(factor.resolve())
            report["factor_checkpoint_sha256"] = ge.file_digest(factor)
            report["rank"] = rank
        report["source_frozen_unchanged"] = frozen_digest(model) == source_before
        if not report["source_frozen_unchanged"]:
            raise RuntimeError("Source weights changed")
        if args.mode == "fidelity" and not report["accepted_for_task_fitting"]:
            raise RuntimeError("Numerical acceptance requires investigation; retain raw evidence")
        report["status"] = "completed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if handle is not None:
            handle.restore()
        save()


if __name__ == "__main__":
    main()
