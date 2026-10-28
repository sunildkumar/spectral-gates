"""Audit all-MLP gate fits and export compact evidence and scientific figures.

Read immutable inputs, training/monitor histories, selected replay and resume
probes. Verify fitting-only selection, exact target coverage and factor identity
before comparing freshly rescored validation references. Large per-example
outputs and full checkpoints remain in the persistent artifact index; complete
ordered gate vectors are exported as readable JSONL with parsed-data digests.
"""

import argparse
import ast
import hashlib
import json
import math
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from full_fitting import plateau_improvement, source_hashes, write_json
from report_full_fitting import export_figure, normalized_metadata

import gate_evaluation as ge
import qwen_gates as qg

PATHS = [
    f"model.layers.{layer}.mlp.{projection}" for layer in range(28) for projection in qg.PROJECTIONS
]
FORMULATIONS = ("independent", "cutoff")


def read(path):
    return json.loads(Path(path).read_text())


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def canonical_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def archive_json(source, destination):
    """Record separate byte identities for a lossless parsed JSON copy."""
    original = read(source)
    write_json(destination, original)
    if read(destination) != original:
        raise RuntimeError("JSON archive changed parsed scientific values")
    return {
        "original_path": str(source.resolve()),
        "original_sha256": ge.file_digest(source),
        "archive_path": destination.name,
        "archive_sha256": ge.file_digest(destination),
        "parsed_sha256": canonical_digest(original),
        "parsed_equal": True,
        "digest_method": "SHA256 sorted-key compact JSON, allow_nan=False",
    }


def persistent_evidence(root, runs):
    """Index existing evidence without rewriting raw flags or historical sources."""
    paths = {
        root / "closure.json",
        root / "closure-environment-probe.json",
        root / "preflight-v1/report.json",
        root / "scientific-numerical-acceptance.json",
        root / "scientific-numerical-acceptance-v2.json",
        *root.glob("roundoff-v1/*/result.json"),
        *root.glob("**/source-manifest.json"),
        *root.glob("*-v1/continuation-evidence/*.json"),
        *root.glob("*-v1/continuation-evidence/*.jsonl"),
        *root.glob("*-console.txt"),
    }
    for name in FORMULATIONS:
        directory = root / f"{name}-v1"
        paths.update(
            directory / filename
            for filename in (
                "report.json",
                "metrics.jsonl",
                "validation-history.jsonl",
                "profile-evaluation.jsonl",
            )
        )
        paths.update(root / f"{name}-{suffix}-v1/report.json" for suffix in ("reload", "resume"))
        paths.add(root / f"references/{name}/report.json")
    factors = runs["independent"]["factor_sources"]
    paths.update(Path(row["path"]) for row in factors.values())
    files = {
        str(path.resolve()): {"sha256": ge.file_digest(path), "bytes": path.stat().st_size}
        for path in sorted(paths)
    }
    return {
        "files": files,
        "factor_sources": factors,
        "factor_source_files_match": all(
            files[str(Path(row["path"]).resolve())]["sha256"] == row["sha256"]
            for row in factors.values()
        ),
        "raw_preflight_status": read(root / "preflight-v1/report.json")["status"],
        "raw_preflight_status_explanation": (
            "The first preflight exited on inherited strict thresholds before updating its "
            "running status. The raw report remains unchanged. Expanded controls and the "
            "separate v2 scientific decision authorize fitting; v1 was superseded."
        ),
    }


def continuation_evidence(report):
    """Verify schedule changes against archived fitting-only boundary evidence."""
    from continue_all_mlp import decision

    rows = []
    previous_config = None
    for entry in report.get("continuations", []):
        archived = Path(entry["previous_report"])
        previous = read(archived)
        expected = decision(previous)
        source = Path(entry["executed_source"])
        manifest = read(source / "source-manifest.json")
        relative = "experiments/gates/task-learning/continue_all_mlp.py"
        checks = {
            "fitting_only_decision": all(entry[key] == value for key, value in expected.items()),
            "completed_report_bytes": ge.file_digest(archived) == entry["previous_report_sha256"],
            "executed_sources_preserved": all(
                ge.file_digest(source / name) == digest for name, digest in manifest.items()
            ),
            "fitting_core_unchanged": all(
                manifest[name] == digest for name, digest in report["source_sha256"].items()
            ),
            "driver_bytes": manifest[relative] == entry["driver_sha256"],
            "segment_completed": previous["status"] == "completed",
            "frozen_state": all(
                previous[key]
                for key in (
                    "frozen_unchanged",
                    "source_frozen_unchanged",
                    "selected_frozen_unchanged",
                )
            ),
        }
        config = {key: value for key, value in previous["config"].items() if key != "max_steps"}
        if previous_config is not None:
            checks["only_horizon_changes"] = config == previous_config
        previous_config = config
        rows.append(
            {
                "decision": entry,
                "checks": checks,
                "passed": all(checks.values()),
                "executed_driver_sha256": manifest[relative],
                "current_driver_sha256": ge.file_digest(Path(qg.__file__).parent / relative),
                "driver_revision_note": (
                    "Executed sources retain their original identities. The current driver "
                    "starts later horizons in fresh processes to avoid Trainer's environment "
                    "mutation; that correction was not used for these fitted states."
                ),
            }
        )
    if previous_config is not None:
        current = {key: value for key, value in report["config"].items() if key != "max_steps"}
        rows[-1]["checks"]["final_configuration"] = current == previous_config
        rows[-1]["passed"] &= rows[-1]["checks"]["final_configuration"]
    return {"passed": all(row["passed"] for row in rows), "segments": rows}


def prediction_turnover(history, later_step):
    """Describe correctness turnover and reference-answer loss after step 100."""
    by_step = {row["key"]["step"]: row for row in history}
    paths = [
        Path(by_step[step]["result_path"]).parent / "examples.jsonl" for step in (100, later_step)
    ]
    before, after = (records(path) for path in paths)
    if [row["example_id"] for row in before] != [row["example_id"] for row in after]:
        raise RuntimeError("Turnover requires identical ordered validation coverage")
    if any(a["answer_tokens"] != b["answer_tokens"] for a, b in zip(before, after, strict=True)):
        raise RuntimeError("Turnover requires identical reference-answer tokenization")
    total_tokens = sum(row["answer_tokens"] for row in before)
    groups = {}
    for old, new in ((True, True), (False, True), (True, False), (False, False)):
        pairs = [
            (a, b)
            for a, b in zip(before, after, strict=True)
            if (bool(a["correct"]), bool(b["correct"])) == (old, new)
        ]
        tokens = sum(a["answer_tokens"] for a, _ in pairs)
        loss_before = sum(a["answer_nll"] for a, _ in pairs)
        loss_after = sum(b["answer_nll"] for _, b in pairs)
        groups[f"{'correct' if old else 'wrong'}_to_{'correct' if new else 'wrong'}"] = {
            "examples": len(pairs),
            "answer_tokens": tokens,
            "CE_before": loss_before / tokens if tokens else None,
            "CE_after": loss_after / tokens if tokens else None,
            "contribution_to_global_CE_change": (loss_after - loss_before) / total_tokens,
        }
    return {
        "steps": [100, later_step],
        "groups": groups,
        "examples": len(before),
        "answer_tokens": total_tokens,
        "source_rows": [{"path": str(path), "sha256": ge.file_digest(path)} for path in paths],
        "used_for_selection": False,
        "interpretation": "Exploratory comparison of saved predictions after observing flat aggregate accuracy; CE measures teacher-forced reference-answer probability, not confidence assigned to the generated completion",
    }


def archive_records(path, rows):
    """Keep vector precision/order intact, recording byte and parsed-data hashes."""
    path.write_text(
        "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows)
    )
    if records(path) != rows:
        raise RuntimeError("Scientific vector archive changed parsed values")
    return {
        "path": path.name,
        "sha256": ge.file_digest(path),
        "bytes": path.stat().st_size,
        "parsed_sha256": canonical_digest(rows),
        "records": len(rows),
        "digest_method": "SHA256 sorted-key compact JSON, allow_nan=False",
    }


def archive_trajectories(output, formulation, rows, chunk_records=500):
    """Keep complete vectors in ordered JSONL chunks below Git's file-size limit."""
    directory = output / f"{formulation}-trajectories"
    directory.mkdir(exist_ok=True)
    shards, restored = [], []
    stream = hashlib.sha256()
    for index, start in enumerate(range(0, len(rows), chunk_records)):
        path = directory / f"part-{index:03d}.jsonl"
        metadata = archive_records(path, rows[start : start + chunk_records])
        metadata["path"] = str(path.relative_to(output))
        shards.append(metadata)
        restored.extend(records(path))
        stream.update(path.read_bytes())
    if restored != rows:
        raise RuntimeError("Trajectory chunks changed record order or scientific values")
    manifest = output / f"{formulation}-trajectories.json"
    metadata = {
        "path": manifest.name,
        "records": len(rows),
        "parsed_sha256": canonical_digest(rows),
        "jsonl_stream_sha256": stream.hexdigest(),
        "order": "Concatenate shards in listed order; original time/target/component order is unchanged",
        "digest_method": "Parsed SHA256 uses sorted-key compact JSON allow_nan=False; stream SHA256 concatenates exact JSONL shard bytes",
        "shards": shards,
    }
    write_json(manifest, metadata)
    return metadata | {"manifest_sha256": ge.file_digest(manifest)}


def execution_sources(root, expected):
    """Check exact executed bytes and permit separately recorded docstring edits."""

    class StripDocumentation(ast.NodeTransformer):
        def visit(self, node):
            node = super().visit(node)
            if (
                isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.body
                and isinstance(node.body[0], ast.Expr)
            ):
                value = node.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    node.body = node.body[1:]
            return node

    current = source_hashes()
    project = Path(qg.__file__).parent
    details = {}
    for relative, digest in expected.items():
        executed = root / "fitting-executed-source" / relative
        actual = project / relative
        executed_ast = ast.dump(StripDocumentation().visit(ast.parse(executed.read_text())))
        current_ast = ast.dump(StripDocumentation().visit(ast.parse(actual.read_text())))
        details[relative] = {
            "executed_sha256": digest,
            "current_sha256": current[relative],
            "snapshot_bytes_match": ge.file_digest(executed) == digest,
            "program_ast_excluding_docstrings_equal": executed_ast == current_ast,
        }
    return {
        "passed": all(
            row["snapshot_bytes_match"] and row["program_ast_excluding_docstrings_equal"]
            for row in details.values()
        ),
        "method": "Compare exact snapshot hashes and Python AST without docstrings/locations; documentation hashes retain distinct identities",
        "files": details,
    }


def assess(root, formulation, output):
    directory = root / f"{formulation}-v1"
    report = read(directory / "report.json")
    raw_updates = [row for row in records(directory / "metrics.jsonl") if "train/step" in row]
    active_updates = {
        row["train/step"]: row for row in raw_updates if row["train/step"] <= report["steps"]
    }
    updates = [active_updates[step] for step in sorted(active_updates)]
    raw_history = [
        row
        for row in records(directory / "validation-history.jsonl")
        if row["status"] == "completed" and row["key"]["phase"] == "training"
    ]
    active_history = {
        row["key"]["step"]: row for row in raw_history if row["key"]["step"] <= report["steps"]
    }
    history = [active_history[step] for step in sorted(active_history)]
    points = report["evaluations"]
    best = min(points, key=lambda row: (row["fitting_CE"], row["step"]))
    replay = read(root / f"{formulation}-reload-v1/report.json")
    resume = read(root / f"{formulation}-resume-v1/report.json")
    source_compatibility = execution_sources(root, report["source_sha256"])
    continuations = continuation_evidence(report)
    checks = {
        "completed": report["status"] == "completed",
        "exact_84_targets": report["target_paths"] == PATHS,
        "all_shapes_and_ranks": len(report["resolved_targets"]) == 84
        and all(
            row["components"] == 1024
            and row["shape"]
            == ([1024, 3072] if row["module_path"].endswith("down_proj") else [3072, 1024])
            for row in report["resolved_targets"]
        ),
        "homogeneous_formulation": all(
            target["formulation"] == formulation for target in report["targets"]
        ),
        "parameter_count": report["trainable_parameters"]
        == (86016 if formulation == "independent" else 84),
        "gate_only_optimizer": report["optimizer_only_declared_gates"]
        and report["optimized_parameter_names"] == [f"{path}.gate_logits" for path in PATHS],
        "frozen_state": all(
            report[key]
            for key in (
                "frozen_unchanged",
                "source_frozen_unchanged",
                "selected_frozen_unchanged",
            )
        ),
        "full_fitting_coverage": report["all_fitting_examples_seen"]
        and report["unique_fitting_examples_seen"] == 10518
        and all(point["answer_tokens"] == 10662 for point in points),
        "all_updates": [row["train/step"] for row in updates]
        == list(range(1, report["steps"] + 1)),
        "finite_update_metrics": all(
            math.isfinite(value)
            for row in updates
            for value in row.values()
            if isinstance(value, (int, float))
        ),
        "fitting_only_selection": report["best_fitting"]
        == {
            "step": best["step"],
            "fitting_CE": best["fitting_CE"],
        }
        and report["stopping_partition"] == report["checkpoint_selection_partition"] == "fitting",
        "selected_fitting_reload": report["selected_reload_error"] <= 1e-6,
        "selected_scorer_matches_fitting": abs(
            report["scores"]["fitting"]["metrics"]["token_mean_answer_loss"] - best["fitting_CE"]
        )
        <= 1e-6,
        "monitor_cadence": [row["key"]["step"] for row in history]
        == sorted({0, *range(100, report["steps"] + 1, 100), report["steps"]}),
        "monitor_complete": all(
            row["metrics"]["examples"] == 2631
            and row["metrics"]["answer_tokens"] == 2640
            and row["metrics"]["coverage"] == 1
            for row in history
        ),
        "selected_monitor": report["selected_validation_monitor"]["key"]["phase"]
        == "selected_reload"
        and report["selected_validation_monitor"]["key"]["step"] == best["step"],
        "numerical_acceptance": report["numerical_acceptance"]["accepted_roundoff"],
        "fresh_reload": replay["status"] == "completed" and all(replay["checks"].values()),
        "fresh_resume": resume["passed"] and all(resume["checks"].values()),
        "test_unscored": not report["test_evaluated"],
        "rolling_checkpoint_limit": len(list(directory.glob("checkpoint-*"))) <= 2,
        "source_snapshot": report["source_sha256"]
        == read(root / "fitting-executed-source/source-manifest.json"),
        "executed_sources_preserved_and_current_program_matches": source_compatibility["passed"],
        "continuations": continuations["passed"],
    }
    if report["stop_reason"] == "fitting_loss_plateau":
        checks["revised_plateau"] = (
            report["steps"] >= 300
            and report["plateau_intervals"] == 2
            and report["plateau_mode"] == "relative_best_fitting_CE"
            and plateau_improvement(points, report["steps"]) < 0.001
        )
    activity = {}
    for path in PATHS:
        gradients = [row[f"{path}/gradient_norm"] for row in updates]
        moves = [row[f"{path}/update_norm"] for row in updates]
        activity[path] = {
            "nonzero_gradient_updates": sum(value > 0 for value in gradients),
            "nonzero_parameter_updates": sum(value > 0 for value in moves),
            "maximum_gradient_norm": max(gradients),
            "maximum_update_norm": max(moves),
        }
    checks["learning_at_every_target"] = all(
        row["nonzero_gradient_updates"] > 0 and row["nonzero_parameter_updates"] > 0
        for row in activity.values()
    )
    for name in ("initial-gates.pt", "best-fitting-gates.pt", "final-gates.pt"):
        checkpoint = torch.load(directory / name, weights_only=True, map_location="cpu")
        checks[f"{name}/target_coverage"] = list(checkpoint["targets"]) == PATHS
        checks[f"{name}/bytes"] = (
            ge.file_digest(directory / name) == report["checkpoint_sha256"][name]
        )
        checks[f"{name}/factors"] = all(
            qg._factor_digests(checkpoint["targets"][entry["module_path"]]["state_dict"])
            == entry["provenance"]["factor_sha256"]
            for entry in checkpoint["manifest"]["targets"]
        )
        checks[f"{name}/original_provenance"] = [
            entry["provenance"] for entry in checkpoint["manifest"]["targets"]
        ] == [entry["provenance"] for entry in report["target_manifest"]["targets"]]
        if name == "initial-gates.pt":
            checks["initial_parameterization"] = all(
                envelope["version"] == (1 if formulation == "independent" else 2)
                and (
                    torch.allclose(
                        envelope["state_dict"]["gate_logits"].sigmoid(),
                        torch.tensor(
                            read(root / "roundoff-v1/initialization/result.json")["chosen"]
                        ),
                        atol=1e-7,
                        rtol=0,
                    )
                    if formulation == "independent"
                    else abs(
                        float(
                            torch.sigmoid(
                                (
                                    envelope["state_dict"]["cutoff_bound"]
                                    * envelope["state_dict"]["gate_logits"].sigmoid()
                                    - 1024
                                )
                                / 32
                            )
                        )
                        - 0.99
                    )
                    < 1e-7
                )
                for envelope in checkpoint["targets"].values()
            )
        del checkpoint
    trajectories = [
        {"step": point["step"], "module_path": path, **point["targets"][path]}
        for point in points
        for path in PATHS
    ]
    profiles = [
        {"phase": phase, "module_path": path, **states["targets"][path]}
        for phase, states in (
            ("initial", points[0]),
            ("selected", report["selected_gate_state"]),
            ("final", report["final_gate_state"]),
        )
        for path in PATHS
    ]
    archives = {
        "trajectories": archive_trajectories(output, formulation, trajectories),
        "profiles": archive_records(output / f"{formulation}-profiles.jsonl", profiles),
    }
    evaluation = [
        {"step": row["key"]["step"], **row["metrics"], "duration_seconds": row["duration_seconds"]}
        for row in history
    ]
    write_json(
        output / f"{formulation}-fitting.json",
        [
            {key: point[key] for key in ("step", "fitting_CE", "answer_tokens", "examples_seen")}
            for point in points
        ],
    )
    write_json(output / f"{formulation}-validation.json", evaluation)
    write_json(
        output / f"{formulation}-assessment.json",
        {
            "passed": all(checks.values()),
            "checks": checks,
            "activity": activity,
            "archives": archives,
            "source_compatibility": source_compatibility,
            "continuations": continuations,
            "original_report": str(directory / "report.json"),
            "original_report_sha256": ge.file_digest(directory / "report.json"),
            "raw_update_records": len(raw_updates),
            "active_update_records": len(updates),
            "raw_completed_monitor_records": len(raw_history),
            "active_monitor_records": len(history),
            "resume_history_interpretation": "Last completed record per step through the active final step; raw attempts remain in persistent logs",
        },
    )
    return report, history, checks, archives


def state_summary(report, history):
    """Keep initial/selected/final behavior distinct from the validation maximum."""
    by_step = {row["key"]["step"]: row["metrics"] for row in history}
    selected_step = report["best_fitting"]["step"]
    states = {}
    for phase, step, fitting in (
        ("initial", 0, report["initial_scores"]["fitting"]),
        ("selected", selected_step, report["scores"]["fitting"]),
        ("final", report["steps"], report["final_scores"]["fitting"]),
    ):
        validation = (
            by_step[step] if phase != "selected" else report["scores"]["validation"]["metrics"]
        )
        states[phase] = {
            "step": step,
            "fitting_CE": fitting["metrics"]["token_mean_answer_loss"],
            "fitting_accuracy": fitting["metrics"]["primary_accuracy"],
            "fitting_correct": fitting["correct"],
            "validation_CE": validation["token_mean_answer_loss"],
            "validation_accuracy": validation["primary_accuracy"],
            "validation_correct": validation["correct_count"],
        }
    maximum = min(
        history,
        key=lambda row: (
            -row["metrics"]["primary_accuracy"],
            row["metrics"]["token_mean_answer_loss"],
            row["key"]["step"],
        ),
    )
    return {
        "states": states,
        "stop_reason": report["stop_reason"],
        "final_relative_gain_over_200_updates": plateau_improvement(
            report["evaluations"], report["steps"]
        ),
        "maximum_observed_validation": {
            "step": maximum["key"]["step"],
            "accuracy": maximum["metrics"]["primary_accuracy"],
            "correct": maximum["metrics"]["correct_count"],
            "used_for_selection": False,
        },
        "minimum_observed_validation_CE": {
            "step": min(
                history,
                key=lambda row: (
                    row["metrics"]["token_mean_answer_loss"],
                    row["key"]["step"],
                ),
            )["key"]["step"],
            "CE": min(row["metrics"]["token_mean_answer_loss"] for row in history),
            "used_for_selection": False,
        },
    }


def costs(root, runs, histories):
    """Count optimizer, measurement and generation exposure without conflating them."""
    result = {"formulations": {}}
    for name, report in runs.items():
        segments = [
            read(Path(entry["previous_report"])) for entry in report.get("continuations", [])
        ] + [report]
        scores = [report["initial_scores"]["fitting"]] + [
            segment[key]["fitting"] for segment in segments for key in ("final_scores", "scores")
        ]
        completed_monitors = [
            row
            for row in records(root / f"{name}-v1/validation-history.jsonl")
            if row["status"] == "completed"
        ]
        validation_passes = len(completed_monitors) + 1
        references = read(root / "references" / name / "report.json")
        result["formulations"][name] = {
            "training": {
                "updates": report["steps"],
                "examples": report["examples_seen"],
                "input_tokens": report["training_input_tokens"],
                "answer_tokens": report["training_answer_tokens"],
            },
            "full_fitting_answer_CE": {
                "passes": len(report["evaluations"]) + len(segments),
                "examples": (len(report["evaluations"]) + len(segments)) * 10518,
                "answer_tokens": (len(report["evaluations"]) + len(segments)) * 10662,
                "scope": "step 0/every 100/final if needed, plus selected full-loss reload per completed segment",
            },
            "initial_selected_final_fitting_generation": {
                "passes": len(scores),
                "examples": len(scores) * 10518,
                "answer_tokens": len(scores) * 10662,
                "generated_tokens": sum(score["metrics"]["generated_tokens"] for score in scores),
                "scorer_seconds": sum(score["metrics"]["seconds"] for score in scores),
            },
            "validation": {
                "training_monitor_passes": sum(
                    row["key"]["phase"] == "training" for row in completed_monitors
                ),
                "selected_reload_passes": sum(
                    row["key"]["phase"] == "selected_reload" for row in completed_monitors
                ),
                "fresh_process_replay_passes": 1,
                "total_examples": validation_passes * 2631,
                "total_answer_tokens": validation_passes * 2640,
                "monitor_seconds": sum(row["duration_seconds"] for row in completed_monitors),
            },
            "fixed_reference_validation": {
                "passes": len(references["scores"]),
                "examples": len(references["scores"]) * 2631,
                "scorer_seconds": sum(
                    score["metrics"]["seconds"] for score in references["scores"].values()
                ),
            },
            "resume_probe": {
                key: read(root / f"{name}-resume-v1/report.json")[key]
                for key in ("updates", "examples", "input_tokens", "answer_tokens")
            },
            "driver_elapsed_seconds": report["elapsed_seconds"],
            "through_training_measurements_seconds": sum(
                segment["training_elapsed_seconds"] for segment in segments
            ),
            "completed_segments": len(segments),
            "profiles_per_segment": [segment["profile"] for segment in segments],
            "peak_allocated_bytes": report["peak_allocated_bytes"],
            "peak_reserved_bytes": report["peak_reserved_bytes"],
            "profile": report["profile"],
        }
    result["shared_setup"] = {
        "new_original_SVDs": 82,
        "reused_original_factor_artifacts": 2,
        "factor_bytes": read(root / "preflight-v1/report.json")["profile"]["factor_bytes"],
        "factor_generation_driver_seconds": read(root / "preflight-v1/report.json")[
            "factor_generation_seconds"
        ],
        "full_fitting_roundoff_control_passes": 3,
        "full_fitting_roundoff_control_examples": 3 * 10518,
        "full_fitting_roundoff_scorer_seconds": sum(
            read(root / f"roundoff-v1/{name}/result.json")["metrics"]["seconds"]
            for name in ("source", "dense", "factorized")
        ),
        "initialization_generation_examples": 48,
        "initialization_backward_examples": 48,
        "additional_controls": "24-prompt source-repeat/dense/factorized forward and generation controls; same-batch token probes; worst-length profiles. Raw paths remain in artifacts.",
    }
    result["timing_scope"] = (
        "Driver times include their recorded setup and evaluation, excluding import/startup "
        "before the timer and final W&B sync. Scorer times are measured separately and are "
        "already included in their drivers; do not add both. Concurrent jobs overlap. No "
        "pure-CUDA-kernel or equal-compute claim is made."
    )
    return result


def comparisons(root, runs):
    references = {name: read(root / "references" / name / "report.json") for name in FORMULATIONS}
    result, compatibility = {}, {}
    for formulation, report in runs.items():
        reference = references[formulation]
        compatibility[f"{formulation}/reference_integrity"] = (
            reference["status"] == "completed"
            and reference["source_frozen_unchanged"]
            and all(
                ge.file_digest(Path(row["path"])) == row["sha256"]
                for row in reference["sources"].values()
            )
        )
        fixed = {**references[formulation]["scores"]}
        for common in ("base", "laser"):
            fixed[common] = references["independent"]["scores"][common]
        fixed["all_mlp"] = report["scores"]["validation"]
        result[formulation] = {}
        for name, score in fixed.items():
            compatibility[f"{formulation}/{name}"] = normalized_metadata(
                score
            ) == normalized_metadata(report["scores"]["validation"])
            result[formulation][name] = {
                "CE": score["metrics"]["token_mean_answer_loss"],
                "accuracy": score["metrics"]["primary_accuracy"],
                "correct": score["correct"],
                "examples": 2631,
            }
    return {
        "scores": result,
        "compatibility": compatibility,
        "compatible": all(compatibility.values()),
    }


def figures(runs, histories, comparison, output):
    plt.rcParams.update({"font.size": 10})
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for row, formulation in enumerate(FORMULATIONS):
        report = runs[formulation]
        points = report["evaluations"]
        axes[row, 0].plot(
            [p["step"] for p in points], [p["fitting_CE"] for p in points], "o-", label="Fitting CE"
        )
        history = histories[formulation]
        axes[row, 0].plot(
            [r["key"]["step"] for r in history],
            [r["metrics"]["token_mean_answer_loss"] for r in history],
            "s-",
            label="Validation CE (monitor)",
        )
        axes[row, 0].axvline(
            report["best_fitting"]["step"], color="black", linestyle=":", label="Fitting-selected"
        )
        for index, entry in enumerate(report.get("continuations", [])):
            for axis in axes[row]:
                axis.axvline(
                    entry["through_step"],
                    color="grey",
                    alpha=0.5,
                    linestyle="--",
                    label="Cosine horizon extended" if index == 0 else "_nolegend_",
                )
        axes[row, 0].set(
            title=formulation.capitalize(), xlabel="Optimizer updates", ylabel="Answer CE"
        )
        axes[row, 0].legend(fontsize=8)
        axes[row, 1].plot(
            [r["key"]["step"] for r in history],
            [100 * r["metrics"]["primary_accuracy"] for r in history],
            "o-",
        )
        axes[row, 1].set(
            title=f"{formulation.capitalize()}: validation monitoring",
            xlabel="Optimizer updates",
            ylabel="Accuracy (%)",
        )
    export_figure(figure, output, "learning")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    names = ["base", "laser", "layer26", "layer27", "separate_pair", "joint_pair", "all_mlp"]
    labels = [
        "Base",
        "LASER\nL27 up, 80%",
        "Single\nL26 down",
        "Single\nL27 up",
        "Composition",
        "Joint pair",
        "All MLP",
    ]
    for column, metric in enumerate(("CE", "accuracy")):
        for offset, formulation in enumerate(FORMULATIONS):
            values = [comparison["scores"][formulation][name][metric] for name in names]
            if metric == "accuracy":
                values = [100 * value for value in values]
            axes[column].bar(
                [i + (offset - 0.5) * 0.36 for i in range(len(names))],
                values,
                width=0.36,
                label=formulation,
            )
        axes[column].set_xticks(range(len(names)), labels, fontsize=8)
        axes[column].set_ylabel("Answer CE" if metric == "CE" else "Accuracy (%)")
        axes[column].legend()
    export_figure(figure, output, "comparison")
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for row, formulation in enumerate(FORMULATIONS):
        for column, projection in enumerate(qg.PROJECTIONS):
            profiles = runs[formulation]["selected_gate_state"]["targets"]
            image = [
                profiles[f"model.layers.{layer}.mlp.{projection}"]["gates"] for layer in range(28)
            ]
            artist = axes[row, column].imshow(image, aspect="auto", vmin=0, vmax=1, cmap="viridis")
            axes[row, column].set(
                title=f"{formulation}: {projection}",
                xlabel="Singular component (zero-based)",
                ylabel="Layer",
            )
    figure.colorbar(artist, ax=axes, label="Selected gate value", shrink=0.8)
    export_figure(figure, output, "gate-maps")
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for row, formulation in enumerate(FORMULATIONS):
        points = runs[formulation]["evaluations"]
        for column, projection in enumerate(qg.PROJECTIONS):
            image = [
                [
                    (
                        sum(state["gates"]) / len(state["gates"])
                        if formulation == "independent"
                        else state["cutoff"]
                    )
                    for point in points
                    for state in [point["targets"][f"model.layers.{layer}.mlp.{projection}"]]
                ]
                for layer in range(28)
            ]
            artist = axes[row, column].imshow(
                image,
                aspect="auto",
                vmin=0,
                vmax=1 if formulation == "independent" else 1024 + 64 * math.log(99),
                cmap="viridis",
            )
            ticks = sorted({*range(0, len(points), max(1, len(points) // 8)), len(points) - 1})
            axes[row, column].set_xticks(ticks, [points[i]["step"] for i in ticks], rotation=45)
            axes[row, column].set(
                title=f"{formulation}: {projection}", xlabel="Optimizer updates", ylabel="Layer"
            )
        figure.colorbar(
            artist,
            ax=axes[row],
            label="Mean of 1024 gate values" if row == 0 else "Continuous cutoff position",
            shrink=0.8,
        )
    export_figure(figure, output, "target-trajectories")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for axis, formulation in zip(axes, FORMULATIONS, strict=True):
        points = runs[formulation]["evaluations"]
        improvements = [
            plateau_improvement(points[: i + 1], point["step"]) for i, point in enumerate(points)
        ]
        axis.plot(
            [point["step"] for point, gain in zip(points, improvements) if gain is not None],
            [gain for gain in improvements if gain is not None],
            "o-",
        )
        axis.axhline(0.001, color="red", linestyle="--", label="0.1% stop threshold")
        axis.set(
            title=formulation.capitalize(),
            xlabel="Optimizer updates",
            ylabel="Best fitting CE: relative gain over 200 updates",
        )
        axis.legend()
    export_figure(figure, output, "stopping")


def tracking(runs, histories):
    import wandb

    api = wandb.Api(timeout=60)
    result = {}
    for name, report in runs.items():
        parts = urlparse(report["tracking"]["url"]).path.strip("/").split("/")
        index = parts.index("runs")
        remote = api.run("/".join([*parts[index - 2 : index], parts[index + 1]]))

        def history(keys, remote=remote):
            return [
                row
                for row in remote.scan_history(keys=keys, page_size=1000)
                if all(row.get(key) is not None for key in keys)
            ]

        updates = history(["train/step", "train/loss"])
        fitting = history(["fitting/step", "fitting/answer_CE"])
        validation = history(
            ["validation/step", "validation/token_mean_answer_loss", "validation/primary_accuracy"]
        )
        checks = {
            "finished": remote.state == "finished",
            "updates": [row["train/step"] for row in updates]
            == list(range(1, report["steps"] + 1)),
            "fitting_curve": [(row["fitting/step"], row["fitting/answer_CE"]) for row in fitting]
            == [(row["step"], row["fitting_CE"]) for row in report["evaluations"]],
            "validation_curve": [
                (
                    row["validation/step"],
                    row["validation/token_mean_answer_loss"],
                    row["validation/primary_accuracy"],
                )
                for row in validation
            ]
            == [
                (
                    row["key"]["step"],
                    row["metrics"]["token_mean_answer_loss"],
                    row["metrics"]["primary_accuracy"],
                )
                for row in histories[name]
            ],
            "all_gate_profiles": all(
                remote.summary.get(f"profiles/{phase}/{path}", {}).get("nrows") == 1024
                for phase in ("initial", "selected", "final")
                for path in PATHS
            ),
        }
        result[name] = {
            "url": report["tracking"]["url"],
            "checks": checks,
            "passed": all(checks.values()),
        }
    return result


def write_report(output, runs, histories, comparison, verification, closure):
    summaries = {name: state_summary(runs[name], histories[name]) for name in FORMULATIONS}
    lines = [
        "# Spectral gates across the complete MLP stack",
        "",
        *(
            []
            if verification["passed"]
            else ["**DO NOT MERGE — required verification failed.**", ""]
        ),
        (
            "Joint interventions across all 84 MLP matrices test whether coordinated attenuation "
            "throughout the stack improves on the fixed single-matrix, composed and jointly fitted "
            "two-matrix references. Only spectral gate logits are trained."
        ),
        "",
    ]
    for name in FORMULATIONS:
        score = comparison["scores"][name]["all_mlp"]
        prior = comparison["scores"][name]["joint_pair"]
        lines.append(
            f"Fitting-selected **{name}** gates give **{score['correct']}/2631 "
            f"({100 * score['accuracy']:.2f}%)**, answer CE **{score['CE']:.6f}**. "
            f"Against the jointly fitted pair, accuracy changes by "
            f"{100 * (score['accuracy'] - prior['accuracy']):+.2f} percentage points "
            f"and CE by {score['CE'] - prior['CE']:+.6f}."
        )
    lines += [
        "",
        (
            f"Independent fitting ends at **{closure['last_completed_step']} updates by owner "
            "request**, while fitting CE is still improving; it has not met the plateau "
            "criterion. The next 2,000-update horizon had already failed its environment "
            "startup check before executing any updates. The exact completed 1,500-step "
            "report was restored from its immutable archive; attempted configuration, "
            "decision and failure log remain preserved. A subsequent driver correction "
            "uses a fresh process and the original launch environment for each horizon. "
            "It was not used to extend these results. "
            "[Stop, failure and restoration evidence](closure.json)."
        ),
        "",
        (
            "Validation is monitoring on a repeatedly observed partition that also belonged "
            "to historical LASER calibration selection. It is not an untouched test. The final "
            "test remains unscored."
        ),
        "",
        (
            "Independent gates fit the training prompts closely, but continued fitting does "
            "not produce sustained validation gains: validation CE rises after its early low "
            "while accuracy changes comparatively little. This is consistent with overfitting "
            "in reference-answer probabilities and hidden turnover in correct answers. These "
            "runs do not establish that more data would resolve it. The cutoff formulation "
            "instead reaches its fitting plateau with substantially higher training loss."
        ),
        "",
        "## Fixed validation comparison",
        "",
        (
            "All references are rescored with the current evaluator entry-point metadata and "
            "the same original greedy scorer, numerical settings, 2,631 prompts and 2,640 answer tokens. "
            "The original LASER accuracy winner is **zero-based layer 27 `up_proj`, retaining "
            "80% of singular components (hard rank 819 of 1024)**."
        ),
        "",
        "| Intervention | Independent CE | Independent correct (accuracy) | Cutoff CE | Cutoff correct (accuracy) |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "base": "Base",
        "laser": "Original LASER winner",
        "layer26": "Separately fitted layer 26 down",
        "layer27": "Separately fitted layer 27 up",
        "separate_pair": "Unchanged composition",
        "joint_pair": "Jointly fitted pair",
        "all_mlp": "All 84 MLP matrices",
    }
    for key, label in labels.items():
        a, b = (comparison["scores"][name][key] for name in FORMULATIONS)
        lines.append(
            f"| {label} | {a['CE']:.6f} | {a['correct']} ({100 * a['accuracy']:.2f}%) "
            f"| {b['CE']:.6f} | {b['correct']} ({100 * b['accuracy']:.2f}%) |"
        )
    lines += [
        "",
        "![Matched validation comparison](comparison.png)",
        "",
        "[Exact scores and metadata compatibility checks](comparison.json)",
        "",
        "## Initial, selected and final behavior",
        "",
        "| Formulation / state | Step | Fitting CE | Fitting correct / 10518 | Validation CE | Validation correct / 2631 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, summary in summaries.items():
        for phase, state in summary["states"].items():
            lines.append(
                f"| {name} / {phase} | {state['step']} | {state['fitting_CE']:.6f} "
                f"| {state['fitting_correct']} ({100 * state['fitting_accuracy']:.2f}%) "
                f"| {state['validation_CE']:.6f} | {state['validation_correct']} "
                f"({100 * state['validation_accuracy']:.2f}%) |"
            )
    lines += [
        "",
        (
            "Minimum measured full-fitting CE selects the checkpoint, with the earliest exact tie. "
            "Starting at step 300, the practical stop rule is less than 0.1% improvement in the "
            "best full-fitting CE across 200 updates. Validation controls no optimizer, checkpoint, "
            "learning-rate or extension decision."
        ),
        "",
    ]
    for name in FORMULATIONS:
        continuations = runs[name].get("continuations", [])
        if continuations:
            lines.append(
                f"{name.capitalize()} uses {len(continuations)} fitting-only horizon "
                f"extension(s), from 1,000 to {runs[name]['config']['max_steps']} updates. "
                "Each extends the cosine period by 500 while restoring Adam moments, RNG "
                "and data position. The first resumed update keeps the saved rate; subsequent "
                "rates use the new period. This explicit schedule change was recorded after "
                "the initial fits launched. Archived completed reports, scorer outputs, exact "
                "driver sources and boundary decisions remain available in "
                "[continuation evidence](continuations.json)."
            )
    for name, summary in summaries.items():
        maximum = summary["maximum_observed_validation"]
        minimum = summary["minimum_observed_validation_CE"]
        gain = summary["final_relative_gain_over_200_updates"]
        lines.append(
            f"{name.capitalize()} completes its last segment at step {runs[name]['steps']} "
            f"(`{summary['stop_reason']}`), with a final 200-update relative gain "
            f"of {gain:.8f}. Its fitting-selected step is "
            f"{runs[name]['best_fitting']['step']}; maximum observed validation accuracy "
            f"is {100 * maximum['accuracy']:.2f}% at step {maximum['step']}, reported only as monitoring."
        )
        if summary["states"]["selected"]["validation_CE"] > minimum["CE"] + 1e-6:
            lines.append(
                f"Its lowest monitored validation CE is {minimum['CE']:.6f} at step "
                f"{minimum['step']}, below the fitting-selected "
                f"{summary['states']['selected']['validation_CE']:.6f}. Accuracy and CE "
                "therefore remain distinct outcomes; this monitored minimum does not select a checkpoint."
            )
    lines += [
        "",
        "![Fitting and validation histories](learning.png)",
        "",
        "![Relative fitting improvement and stopping threshold](stopping.png)",
        "",
        (
            "[Exact initial/selected/final states](summary.json) · "
            "[Independent fitting](independent-fitting.json) · [Cutoff fitting](cutoff-fitting.json) · "
            "[Independent validation](independent-validation.json) · [Cutoff validation](cutoff-validation.json)"
        ),
        "",
        (
            "Nearly flat aggregate accuracy can hide correctness turnover and worsening "
            "reference-answer probabilities. The [prediction turnover diagnostic](prediction-turnover.json) "
            "compares step 100 with the fitting-selected state and, when available, step 600. "
            "This is exploratory analysis of saved predictions, performed after observing the "
            "flat curve; it makes no fitting or selection decision."
        ),
        "",
        "## Coverage, initialization and gates",
        "",
        (
            "All 28 blocks contain `gate_proj`, `up_proj` and `down_proj` interventions: "
            "84 targets, each with 1,024 reduced-SVD components. Independent runs train "
            "86,016 logits; cutoff runs train 84. Backbone weights, original biases, "
            "singular values and singular vectors remain frozen. No attention, embedding, "
            "normalization or output-head intervention occurs. "
            "[Resolved targets, shapes, counts and exact factor identities](targets.jsonl)."
        ),
        "",
        (
            "Independent gates start at 0.99, chosen by the fitting-only 0.99/0.999 diagnostic. "
            "The diagnostic source CE is 5.816841; 0.99 gives 5.858714 and 0.999 gives 5.820674. "
            "Both starts give 8/24 correct; their gradient norms are 0.046302 and 0.004506. "
            "The pre-recorded rule prefers 0.99 unless its CE exceeds source by more than 0.1 nat "
            "and 0.999 is better."
        ),
        "",
        (
            "Cutoffs use `T=32`, initial `c=r+32*log(99)` and fixed bound "
            "`C=r+64*log(99)`, with `c=C*sigmoid(b)`. The last initial gate is 0.99. "
            "The new bound is explicitly serialized/versioned; legacy checkpoints retain `C=r+1`. "
            "Earlier single/two-matrix fits used independent initialization 0.9 and the old cutoff "
            "range. Coverage, initialization, cutoff range, schedule, stopping and compute differ, so "
            "this comparison does not isolate placement."
        ),
        "",
        "![Selected gates for every component and target](gate-maps.png)",
        "",
        "![Per-target mean gates and continuous cutoffs through fitting](target-trajectories.png)",
        "",
        (
            "The trajectory figure averages all 1,024 independent gate values per matrix; "
            "the selected gate maps above retain each component separately. Cutoff trajectories "
            "show continuous positions, including the allowed region beyond component 1,024."
        ),
        "",
        (
            "Complete ordered vectors and logits are retained in "
            "[independent trajectories](independent-trajectories.json), "
            "[cutoff trajectories](cutoff-trajectories.json), "
            "[independent initial/selected/final profiles](independent-profiles.jsonl) and "
            "[cutoff profiles](cutoff-profiles.jsonl). Component order and full numeric precision "
            "are preserved and checked after parsing. Soft gate mass is not hard rank; these "
            "patterns do not identify semantic knowledge stores."
        ),
        "",
        (
            "Trajectory manifests list ordered JSONL chunks of at most 500 complete records, "
            "keeping individual files small as the run grows. Concatenation reproduces every "
            "original record in order; separate byte, stream and canonical parsed-data digests "
            "identify the archives without relabeling historical report hashes."
        ),
        "",
        "## Numerical fidelity and verification",
        "",
        (
            "All 84 weight reconstructions pass and source repeats are exact. Two inherited "
            "two-matrix thresholds fail narrowly: maximum 24-prompt answer-CE effect "
            "0.000110149 versus 0.0001, and maximum factorized/dense relative error "
            "0.000011154 versus 0.00001. Their original flags are retained."
        ),
        "",
        (
            "The expanded fitting-only controls score all 10,518 prompts. Source, dense SVD "
            "and all-open factorization each give 2,135 correct; mean CE changes by at most "
            "0.000014462 nats. Dense reconstruction changes two incorrect completions and "
            "factorization changes one. Original-batch token probes identify near-tie margins "
            "of 0.000009537 and 0.000030518, smaller than the observed FP32 score perturbations. "
            "The basis and precision are unchanged. This supports acceptance under the repository's "
            "documented roundoff policy, separately from raw strict flags. The first decision "
            "covered only the factorized changed case; a retained second decision covers the "
            "union of dense/factorized cases and is the one used for fitting."
        ),
        "",
        (
            "[Numerical decision and original flags](numerical-acceptance.json) · "
            "[Initialization evidence](initialization.json) · "
            "[Independent checks](independent-assessment.json) · "
            "[Cutoff checks](cutoff-assessment.json) · [Overall verification](verification.json)"
        ),
        "",
        (
            "CPU checks cover answer masking, extended/legacy cutoff reload, monitor cadence, "
            "partial attempts, unchanged RNG/modes/state, all-projection frozen-state training "
            "and interrupted resume. Fresh pretrained-process replays verify selected validation "
            "and one real resumed update for each formulation."
        ),
        "",
        "## Exposure, storage and reproduction",
        "",
        "| Formulation | Updates | Training examples | Input / answer tokens | Peak allocated GiB | Driver seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, report in runs.items():
        lines.append(
            f"| {name} | {report['steps']} | {report['examples_seen']} | "
            f"{report['training_input_tokens']} / {report['training_answer_tokens']} | "
            f"{report['peak_allocated_bytes'] / 2**30:.2f} | {report['elapsed_seconds']:.2f} |"
        )
    lines += [
        "",
        (
            "Adam LR 0.3, cosine over an initial 1,000 updates, seed roles 11/13/17, "
            "microbatch 8 and accumulation 16 follow the [protocol](PROTOCOL.md). There is one "
            "run per formulation, not three seed replications. Epoch-final partial accumulation "
            "windows explain why examples are fewer than updates times 128. Full-fitting "
            "measurement, validation/generation, numerical controls, reload/resume and fixed-reference "
            "replays add exposure and compute outside optimizer updates. Driver times include "
            "their recorded setup/evaluation and overlap across GPUs; they are not CUDA kernel "
            "time or concurrent elapsed wall time."
        ),
        "",
        (
            "Two known original factor artifacts are reused and 82 missing FP32 CUDA `gesvd` "
            "decompositions are computed once and shared. Only the newest two resumable checkpoints "
            "plus initial, selected and final states are retained per formulation. Validation "
            "does not independently save checkpoints. No prior experiment is deleted."
        ),
        "",
        (
            "Large inputs, checkpoints, complete per-example outputs, partial attempts and exact "
            "executed-source snapshots remain under "
            "`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket016`. "
            "Historical source identities retain their original meaning. "
            "[Artifact paths, hashes and archive digests](artifacts.json) · "
            "[Exposure and compute accounting](costs.json) · "
            "[Reproduction commands](REPRODUCE.md)"
        ),
        "",
    ]
    for name, report in runs.items():
        lines.append(f"[{name.capitalize()} W&B run]({report['tracking']['url']})")
    (output / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-tracking", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    closure = read(args.root / "closure.json")
    runs, histories, checks, archives = {}, {}, {}, {}
    for name in FORMULATIONS:
        runs[name], histories[name], checks[name], archives[name] = assess(
            args.root, name, args.output
        )
    target_archive = archive_records(
        args.output / "targets.jsonl",
        [
            {
                "module_path": path,
                "shape": runs["independent"]["resolved_targets"][index]["shape"],
                "components": runs["independent"]["resolved_targets"][index]["components"],
                "trainable_parameters": {
                    name: report["resolved_targets"][index]["gate_parameters"]
                    for name, report in runs.items()
                },
                "factor_source": runs["independent"]["factor_sources"][path],
                "factor_tensor_sha256": runs["independent"]["target_manifest"]["targets"][index][
                    "provenance"
                ]["factor_sha256"],
            }
            for index, path in enumerate(PATHS)
        ],
    )
    write_json(
        args.output / "summary.json",
        {
            name: state_summary(runs[name], histories[name])
            | {
                "study_stop_reason": (
                    closure["study_stop_reason"]
                    if name == "independent"
                    else runs[name]["stop_reason"]
                ),
                "fitting_plateau_reached": runs[name]["stop_reason"] == "fitting_loss_plateau",
            }
            for name in FORMULATIONS
        },
    )
    write_json(
        args.output / "continuations.json",
        {name: continuation_evidence(report) for name, report in runs.items()},
    )
    write_json(
        args.output / "prediction-turnover.json",
        {
            name: {
                str(step): prediction_turnover(histories[name], step)
                for step in sorted(
                    {report["best_fitting"]["step"]} | ({600} if report["steps"] >= 600 else set())
                )
            }
            for name, report in runs.items()
        },
    )
    copied_evidence = {}
    for source, filename in (
        (args.root / "closure.json", "closure.json"),
        (args.root / "closure-environment-probe.json", "closure-environment-probe.json"),
        (args.root / "scientific-numerical-acceptance-v2.json", "numerical-acceptance.json"),
        (args.root / "roundoff-v1/initialization/result.json", "initialization.json"),
    ):
        copied_evidence[filename] = archive_json(source, args.output / filename)
    comparison = comparisons(args.root, runs)
    write_json(args.output / "comparison.json", comparison)
    figures(runs, histories, comparison, args.output)
    write_json(args.output / "costs.json", costs(args.root, runs, histories))
    verification = {
        "passed": all(all(row.values()) for row in checks.values()) and comparison["compatible"],
        "formulations": {name: all(row.values()) for name, row in checks.items()},
        "references_compatible": comparison["compatible"],
        "shared_factor_sources": runs["independent"]["factor_sources"]
        == runs["cutoff"]["factor_sources"],
    }
    verification["passed"] &= verification["shared_factor_sources"]
    failed_start = closure["failed_startup"]
    correction = closure["continuation_correction"]
    environment_probe = read(correction["environment_probe"])
    attempted = read(failed_start["attempted_report"])
    closure_checks = {
        "owner_stop_recorded": closure["owner_requested_stop"]
        and not closure["further_fitting_authorized"]
        and not closure["training_converged"],
        "completed_segment_restored_exactly": ge.file_digest(
            args.root / "independent-v1/report.json"
        )
        == closure["restored_completed_report_sha256"]
        == ge.file_digest(closure["restored_completed_report"]),
        "failed_attempt_preserved": ge.file_digest(failed_start["attempted_report"])
        == failed_start["attempted_report_sha256"],
        "failure_console_preserved": ge.file_digest(failed_start["console"])
        == failed_start["console_sha256"],
        "no_next_horizon_updates": closure["next_horizon_updates_executed"] == 0
        and attempted["steps"] == runs["independent"]["steps"] == closure["last_completed_step"]
        and attempted["config"]["max_steps"] == closure["attempted_next_horizon"] == 2000,
        "environment_cause_reproduced_and_fresh_launch_checked": all(
            environment_probe["checks"].values()
        )
        and ge.file_digest(correction["environment_probe"])
        == correction["environment_probe_sha256"]
        and ge.file_digest(Path(__file__).with_name("continue_all_mlp.py"))
        == correction["current_driver_sha256"]
        and not correction["applied_to_reported_fit"],
    }
    verification["closure_checks"] = closure_checks
    verification["passed"] &= all(closure_checks.values())
    evidence = persistent_evidence(args.root, runs)
    verification["factor_source_files_match"] = evidence["factor_source_files_match"]
    verification["passed"] &= verification["factor_source_files_match"]
    if args.verify_tracking:
        remote = tracking(runs, histories)
        write_json(args.output / "tracking.json", remote)
        verification["tracking"] = all(row["passed"] for row in remote.values())
        verification["passed"] &= verification["tracking"]
    write_json(args.output / "verification.json", verification)
    write_report(args.output, runs, histories, comparison, verification, closure)
    artifacts = {
        "root": str(args.root.resolve()),
        "archives": archives,
        "target_coverage_archive": target_archive,
        "copied_evidence": copied_evidence,
        "persistent_evidence": evidence,
        "report_files": {
            str(path.relative_to(args.output)): {
                "sha256": ge.file_digest(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(args.output.rglob("*"))
            if path.is_file() and path.name != "artifacts.json"
        },
        "runs": {
            name: {
                "directory": report["artifact_directory"],
                "tracking": report["tracking"],
                "report_sha256": ge.file_digest(Path(report["artifact_directory"]) / "report.json"),
                "checkpoint_sha256": report["checkpoint_sha256"],
                "updates": report["steps"],
                "examples": report["examples_seen"],
                "input_tokens": report["training_input_tokens"],
                "answer_tokens": report["training_answer_tokens"],
                "elapsed_seconds": report["elapsed_seconds"],
                "peak_allocated_bytes": report["peak_allocated_bytes"],
                "peak_reserved_bytes": report["peak_reserved_bytes"],
            }
            for name, report in runs.items()
        },
    }
    write_json(args.output / "artifacts.json", artifacts)
    if not verification["passed"]:
        raise RuntimeError("All-MLP verification failed; DO NOT MERGE")


if __name__ == "__main__":
    main()
