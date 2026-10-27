"""Measure composition of two separately fitted spectral interventions.

Merge the fixed layer-26 down-projection and layer-27 up-projection checkpoint
envelopes, then install them atomically through the shared multi-target loader.
Evaluate fitting/validation without optimization, verify full-partition reload,
and compare actual target removal with separately loaded single interventions.
Saved factors are reused verbatim; all-open source/dense/factorized controls
distinguish FP32 reconstruction effects from checkpoint assembly defects.
"""

import argparse
import json
import sys
import time
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from full_fitting import data_identity, runtime, score, source_hashes, write_json

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_partition
from qwen_recovery import frozen_digest
from spectral_gating import SpectralLinear
from task_learning import MANIFEST, measure_fidelity

PATHS = ("model.layers.26.mlp.down_proj", "model.layers.27.mlp.up_proj")


def combine_checkpoints(checkpoints, formulation, paths=PATHS):
    """Combine exact single-target envelopes, rejecting identity/scope mismatches."""
    if formulation not in ("independent", "cutoff") or len(checkpoints) != 2:
        raise ValueError("Exactly two checkpoints of one declared formulation are required")
    combined = deepcopy(checkpoints[0])
    manifest = combined["manifest"]
    entries, envelopes = [], {}
    for checkpoint, path in zip(checkpoints, paths, strict=True):
        saved = checkpoint["manifest"]
        for field in (
            "format_version",
            "model",
            "model_revision",
            "tokenizer",
            "tokenizer_revision",
            "dtype",
        ):
            if saved[field] != manifest[field]:
                raise ValueError(f"Checkpoint identity mismatch: {field}")
        if (
            checkpoint["version"] != qg.CHECKPOINT_VERSION
            or saved["model_revision"] != qg.REVISION
            or saved["module_paths"] != [path]
            or set(checkpoint["targets"]) != {path}
            or len(saved["targets"]) != 1
        ):
            raise ValueError("Expected the fixed single-target checkpoint and revision")
        entry = saved["targets"][0]
        if (
            entry["module_path"] != path
            or entry["formulation"] != formulation
            or checkpoint["targets"][path]["formulation"] != formulation
            or entry["provenance"]["spectrum_scale"] != 1
        ):
            raise ValueError("Target, formulation or original spectrum mismatch")
        entries.append(deepcopy(entry))
        envelopes[path] = deepcopy(checkpoint["targets"][path])
    manifest["module_paths"] = list(paths)
    manifest["targets"] = entries
    manifest["trainable_gate_parameters"] = sum(e["trainable_gate_parameters"] for e in entries)
    combined["targets"] = envelopes
    return combined


def same_state(left, right):
    """Compare complete checkpoint structures, including exact tensor bits."""
    if isinstance(left, torch.Tensor):
        return (
            isinstance(right, torch.Tensor)
            and left.dtype == right.dtype
            and left.shape == right.shape
            and torch.equal(left.cpu(), right.cpu())
        )
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(same_state(left[k], right[k]) for k in left)
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(same_state(a, b) for a, b in zip(left, right, strict=True))
        )
    return left == right


def compare_rows(left, right):
    """Measure actual answer/completion effects, retaining strict equality flags."""
    if [r["example_id"] for r in left] != [r["example_id"] for r in right]:
        raise ValueError("Compared evaluations have different coverage/order")
    return {
        "examples": len(left),
        "completions_equal": all(a["completion"] == b["completion"] for a, b in zip(left, right)),
        "correct_equal": all(a["correct"] == b["correct"] for a, b in zip(left, right)),
        "answer_nll_exact": all(a["answer_nll"] == b["answer_nll"] for a, b in zip(left, right)),
        "max_answer_CE_error": max(
            abs(a["answer_nll"] - b["answer_nll"]) / a["answer_tokens"] for a, b in zip(left, right)
        ),
    }


def diagnostic_score(model, tokenizer, examples, output, name):
    """Use the existing greedy/answer-loss scorer for explicit diagnostic inputs."""
    path = output / f"{name}.jsonl"
    metrics = ge.laser_evaluate(model, tokenizer, examples, path, 1)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {"metrics": metrics, "rows_sha256": ge.file_digest(path)}, rows


def numerical_controls(handle, tokenizer, examples, output):
    """Retain raw fidelity flags and source/dense/open-factor prediction effects."""
    model = handle.model
    collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
    cases = []
    for example in examples:
        batch = {
            key: value.to("cuda:0") if torch.is_tensor(value) else value
            for key, value in collator([example]).items()
        }
        measured = measure_fidelity(handle, [batch])
        cases.extend(measured["cases"])
    raw = {"weights": measured["weights"], "tolerances": measured["tolerances"], "cases": cases}
    write_json(output / "fidelity.json", raw)
    modules = handle.gated_modules()
    dense = {}
    for path, module in modules.items():
        dense[path] = deepcopy(handle.originals[path])
        with torch.no_grad():
            dense[path].weight.copy_((module.U * module.s) @ module.Vh)
    predictions, scores = {}, {}
    try:
        with ExitStack() as stack:
            for module in modules.values():
                stack.enter_context(module.all_open())
            for name, replacements in (
                ("source", handle.originals),
                ("dense", dense),
                ("factorized", modules),
            ):
                for path, module in replacements.items():
                    qg._replace_module(model, path, module)
                scores[name], predictions[name] = diagnostic_score(
                    model, tokenizer, examples, output, f"open-{name}"
                )
    finally:
        for path, module in modules.items():
            qg._replace_module(model, path, module)
    summaries = {}
    for name in cases[0]["comparisons"]:
        values = [
            value["valid_tokens"]
            for case in cases
            for value in (
                case["comparisons"][name]["logits"],
                *case["comparisons"][name]["layers"].values(),
            )
        ]
        summaries[name] = {
            "max_abs_diff": max(v["max_abs_diff"] for v in values),
            "max_relative_error": max(v["relative_error"] for v in values),
            "strict_failures": sum(not v["passed"] for v in values),
            "comparisons": len(values),
        }
    effects = {
        name: compare_rows(predictions[name], predictions["source"])
        for name in ("dense", "factorized")
    }
    max_ce = max(
        abs(case["answer_loss"][name]["token_mean"] - case["answer_loss"]["source"]["token_mean"])
        for case in cases
        for name in ("dense", "factorized")
    )
    checks = {
        "source_repeat_exact": summaries["repeated_source_vs_source"]["max_abs_diff"] == 0,
        "weight_reconstruction": all(v["passed"] for v in raw["weights"].values()),
        "CE_effect_below_1e-4": max_ce < 1e-4,
        "source_relative_error_below_1e-4": all(
            summaries[name]["max_relative_error"] < 1e-4
            for name in ("dense_vs_source", "factorized_vs_source")
        ),
        "factorized_dense_relative_error_below_1e-5": (
            summaries["factorized_vs_dense"]["max_relative_error"] < 1e-5
        ),
        "diagnostic_completions_unchanged": all(
            v["completions_equal"] and v["correct_equal"] for v in effects.values()
        ),
    }
    return {
        "raw_sha256": ge.file_digest(output / "fidelity.json"),
        "summaries": summaries,
        "max_answer_CE_error": max_ce,
        "prediction_effects": effects,
        "scores": scores,
        "checks": checks,
        "accepted_roundoff": all(checks.values()),
        "policy": "AGENTS.md: ordinary FP32 reconstruction error; raw thresholds unchanged",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-index", type=Path, required=True)
    parser.add_argument("--formulation", choices=("independent", "cutoff"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime()
    index = json.loads(args.artifact_index.read_text())
    upstream = index["layer26_ticket011"]
    filename = (
        "layer26-independent-selected.pt"
        if args.formulation == "independent"
        else "layer26-cutoff-best-fitting.pt"
    )
    second = index["layer27_up_proj"][args.formulation]
    paths = [Path(upstream["directory"]) / filename, Path(second["checkpoint"])]
    hashes = [upstream["checkpoint_hashes"][filename], second["sha256"]]
    checkpoints = []
    for path, digest in zip(paths, hashes, strict=True):
        if ge.file_digest(path) != digest:
            raise ValueError(f"Checkpoint hash mismatch: {path}")
        checkpoints.append(torch.load(path, map_location="cpu", weights_only=True))
    combined = combine_checkpoints(checkpoints, args.formulation)
    dataset = Path(index["persistent_inputs"]["dataset"])
    _, identity = data_identity(dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {
        "status": "running",
        "formulation": args.formulation,
        "data": identity,
        "model": {"name": qg.MODEL, "revision": qg.REVISION},
        "optimization_steps": 0,
        "test_evaluated": False,
        "evaluation_list": {
            "combined": ["fitting", "validation"],
            "combined_reload": ["fitting", "validation"],
            "layer26_single": ["fitting", "validation"],
            "diagnostics": "24 saved fitting examples; removal and source/dense/open-factor controls",
            "reuse": "compatible ticket013 base, layer27 single and layer27 up_proj 80% LASER",
        },
        "checkpoint_lineage": [
            {"path": str(path), "sha256": digest} for path, digest in zip(paths, hashes)
        ],
        "artifact_index_sha256": ge.file_digest(args.artifact_index),
        "source_sha256": source_hashes()
        | {str(Path(__file__).relative_to(Path(qg.__file__).parent)): ge.file_digest(__file__)},
        "checks": {},
        "scores": {},
    }

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(args.output / "report.json", report)

    handle = None
    try:
        save()
        model, tokenizer = ge.load_pretrained()
        model.to("cuda:0").eval().requires_grad_(False)
        source_digest = frozen_digest(model)
        examples = load_partition(MANIFEST, dataset, "diagnostics")
        handle = qg.load_gates(model, combined)
        frozen_before = frozen_digest(model)
        report["checks"]["exactly_two_targets"] = (
            handle.module_paths == list(PATHS)
            and sum(isinstance(m, SpectralLinear) for m in model.modules()) == 2
        )
        report["checks"]["only_gate_parameters_trainable"] = {
            name for name, p in model.named_parameters() if p.requires_grad
        } == {f"{path}.gate_logits" for path in PATHS}
        report["checks"]["exact_input_envelopes"] = same_state(handle.checkpoint(), combined)
        report["target_manifest"] = handle.manifest
        report["selected_gate_states"] = {
            path: {
                "gates": module.gates.detach().cpu().tolist(),
                "gate_logits": module.gate_logits.detach().cpu().tolist(),
                "temperature": float(module.temperature)
                if module.formulation == "cutoff"
                else None,
                "cutoff": float(module.cutoff.detach()) if module.formulation == "cutoff" else None,
            }
            for path, module in handle.gated_modules().items()
        }
        handle.save(args.output / "combined-gates.pt")
        report["combined_checkpoint"] = {
            "path": str((args.output / "combined-gates.pt").resolve()),
            "sha256": ge.file_digest(args.output / "combined-gates.pt"),
        }
        report["numerical_controls"] = numerical_controls(handle, tokenizer, examples, args.output)
        report["checks"]["roundoff_accepted"] = report["numerical_controls"]["accepted_roundoff"]
        save()
        if not all(report["checks"].values()):
            raise RuntimeError("Assembly or numerical verification failed")

        # Remove a real installed target, then restore that same module object.
        removal_rows = {}
        modules = handle.gated_modules()
        report["removal"] = {}
        for removed, remaining in ((PATHS[1], PATHS[0]), (PATHS[0], PATHS[1])):
            qg._replace_module(model, removed, handle.originals[removed])
            try:
                record, rows = diagnostic_score(
                    model, tokenizer, examples, args.output, f"removed-{removed}"
                )
                removal_rows[remaining] = rows
                report["removal"][remaining] = record
            finally:
                qg._replace_module(model, removed, modules[removed])
        _, paired_diagnostic = diagnostic_score(
            model, tokenizer, examples, args.output, "pair-after-restoration"
        )
        report["scores"]["combined"] = score(
            model, tokenizer, dataset, args.output / "combined", "learned", handle=handle
        )
        report["checks"]["combined_frozen_unchanged"] = frozen_digest(model) == frozen_before
        report["checks"]["learned_values_and_factors_unchanged"] = same_state(
            handle.checkpoint(), combined
        )
        handle.restore()
        report["checks"]["source_restored_after_combined"] = frozen_digest(model) == source_digest
        save()

        handle = qg.load_gates(
            model,
            torch.load(args.output / "combined-gates.pt", weights_only=True, map_location="cpu"),
        )
        report["checks"]["reload_exact_state"] = same_state(handle.checkpoint(), combined)
        _, reloaded_diagnostic = diagnostic_score(
            model, tokenizer, examples, args.output, "pair-reloaded"
        )
        report["pair_restoration"] = compare_rows(paired_diagnostic, reloaded_diagnostic)
        report["checks"]["restored_pair_matches_reload"] = all(
            report["pair_restoration"][key]
            for key in ("completions_equal", "correct_equal", "answer_nll_exact")
        )
        report["scores"]["combined_reload"] = score(
            model, tokenizer, dataset, args.output / "combined-reload", "learned", handle=handle
        )
        report["reload"] = {}
        for partition in ("fitting", "validation"):
            rows = []
            for directory in ("combined", "combined-reload"):
                rows.append(
                    [
                        json.loads(line)
                        for line in (args.output / directory / partition / "examples.jsonl")
                        .read_text()
                        .splitlines()
                    ]
                )
            report["reload"][partition] = compare_rows(*rows)
        report["checks"]["reload_reproduces_full_metrics"] = all(
            value["answer_nll_exact"] and value["completions_equal"] and value["correct_equal"]
            for value in report["reload"].values()
        )
        report["checks"]["reload_frozen_unchanged"] = frozen_digest(model) == frozen_before
        handle.restore()
        save()
        for path, checkpoint in zip(PATHS, checkpoints, strict=True):
            handle = qg.load_gates(model, checkpoint)
            single_frozen = frozen_digest(model)
            _, rows = diagnostic_score(model, tokenizer, examples, args.output, f"single-{path}")
            comparison = compare_rows(rows, removal_rows[path])
            report["removal"][path]["comparison_to_single"] = comparison
            report["checks"][f"removal_recovers_{path}"] = (
                comparison["completions_equal"]
                and comparison["correct_equal"]
                and comparison["answer_nll_exact"]
            )
            if path == PATHS[0]:
                report["scores"]["layer26_single"] = score(
                    model,
                    tokenizer,
                    dataset,
                    args.output / "layer26-single",
                    "learned",
                    handle=handle,
                )
            report["checks"][f"single_frozen_unchanged_{path}"] = (
                frozen_digest(model) == single_frozen
            )
            handle.restore()
            report["checks"][f"source_restored_after_{path}"] = (
                frozen_digest(model) == source_digest
                and not any(p.requires_grad for p in model.parameters())
                and not any(isinstance(m, SpectralLinear) for m in model.modules())
            )
            save()
        report["status"] = "completed" if all(report["checks"].values()) else "verification_failed"
        save()
        if report["status"] != "completed":
            raise RuntimeError("Required composition verification failed")
    except Exception as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        save()
        raise
    finally:
        if handle is not None:
            handle.restore()


if __name__ == "__main__":
    main()
