"""Verify and report simultaneous spectral-gate fitting against saved singles.

Read persistent joint runs, check exact factors, optimizer membership, coverage,
fitting-only selection and reload evidence, then compare compatible historical
scores. Export compact lossless archives, complete gate profiles, learning and
behavioral figures, data exposure and explicitly scoped cost accounting.
This reporting process does not load a pretrained model or run an experiment.
"""

import argparse
import base64
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from full_fitting import source_hashes, write_json
from report_full_fitting import (
    archive_json,
    export_figure,
    factors_equal,
    normalized_metadata,
)

import gate_evaluation as ge
from spectral_gating import SpectralLinear

HERE = Path(__file__).parent
PATHS = ["model.layers.26.mlp.down_proj", "model.layers.27.mlp.up_proj"]
FORMULATIONS = ("independent", "cutoff")


def read(path):
    return json.loads(Path(path).read_text())


def compact_run_archive(source, destination):
    """Inline repeated scoring metadata without changing any archived value."""
    record = archive_json(source, destination)
    original = read(source)

    def encode(value, depth=0, key=None):
        if key in ("metadata", "target_manifest"):
            return json.dumps(value, allow_nan=False)
        if isinstance(value, dict) and value:
            entries = [
                f"{'  ' * (depth + 1)}{json.dumps(name)}: {encode(item, depth + 1, name)}"
                for name, item in value.items()
            ]
            return "{\n" + ",\n".join(entries) + "\n" + "  " * depth + "}"
        if isinstance(value, list) and value and any(isinstance(item, dict) for item in value):
            entries = ["  " * (depth + 1) + encode(item, depth + 1) for item in value]
            return "[\n" + ",\n".join(entries) + "\n" + "  " * depth + "]"
        return json.dumps(value, allow_nan=False)

    destination.write_text(encode(original) + "\n")
    if read(destination) != original:
        raise RuntimeError("Archive compaction changed a parsed scientific value")
    record.update(
        {
            "archive_sha256": ge.file_digest(destination),
            "archive_lines": len(destination.read_text().splitlines()),
            "whitespace_only": True,
            "canonical_digest_method": "SHA256 of sorted-key compact JSON, allow_nan=False",
        }
    )
    record["line_reduction"] = record["raw_lines"] - record["archive_lines"]
    return record


def snapshot_sources(root):
    """Preserve exact fitting sources in a new persistent root before execution."""
    project = HERE.parents[2]
    root.mkdir(parents=True, exist_ok=False)
    destination = root / "executed-source"
    destination.mkdir()
    hashes = source_hashes()
    for relative in [
        *hashes,
        "pyproject.toml",
        "uv.lock",
        *[
            f"experiments/gates/task-learning/joint/{name}"
            for name in ("PROTOCOL.md", "independent-targets.json", "cutoff-targets.json")
        ],
    ]:
        source = project / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if relative in hashes and ge.file_digest(target) != hashes[relative]:
            raise RuntimeError("Executed-source snapshot differs from source")
    write_json(destination / "manifest.json", hashes)
    relative = "experiments/gates/task-learning/verify_full_fitting.py"
    replay_destination = root / "reload-executed-source"
    target = replay_destination / relative
    target.parent.mkdir(parents=True)
    shutil.copy2(project / relative, target)
    write_json(
        replay_destination / "manifest.json",
        {
            "base_source_manifest": "../executed-source/manifest.json",
            "additional_sources": {relative: ge.file_digest(target)},
        },
    )


def longest_zero_streak(values):
    """Report sustained inactivity without rejecting legitimate converged steps."""
    longest = current = 0
    for value in values:
        current = current + 1 if value == 0 else 0
        longest = max(longest, current)
    return longest


def assess(root, formulation):
    """Check scientific implementation independently of the performance outcome."""
    directory = root / f"{formulation}-v1"
    report = read(directory / "report.json")
    evaluations = report["evaluations"]
    best = min(evaluations, key=lambda point: point["fitting_CE"])
    records = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
    updates = [row for row in records if "train/step" in row]
    checks = {
        "completed": report["status"] == "completed",
        "declared_two_targets": report["target_paths"] == PATHS,
        "homogeneous_formulation": all(t["formulation"] == formulation for t in report["targets"]),
        "source_identity": report["source_sha256"] == source_hashes(),
        "source_snapshot": report["source_sha256"] == read(root / "executed-source/manifest.json"),
        "gate_only_optimizer": report["optimizer_only_declared_gates"]
        and report["optimized_parameter_names"] == [f"{path}.gate_logits" for path in PATHS],
        "frozen_unchanged": all(
            report[key]
            for key in (
                "frozen_unchanged",
                "source_frozen_unchanged",
                "selected_frozen_unchanged",
            )
        ),
        "all_fitting_examples_seen": report["all_fitting_examples_seen"]
        and report["unique_fitting_examples_seen"] == 10518,
        "all_fitting_tokens_measured": all(row["answer_tokens"] == 10662 for row in evaluations),
        "all_updates_logged": [row["train/step"] for row in updates]
        == list(range(1, report["steps"] + 1)),
        "finite_training_metrics": all(
            math.isfinite(value)
            for row in updates
            for value in row.values()
            if isinstance(value, (int, float))
        ),
        "fitting_only_selection": report["best_fitting"]
        == {"step": best["step"], "fitting_CE": best["fitting_CE"]}
        and report["stopping_partition"] == report["checkpoint_selection_partition"] == "fitting",
        "selected_reload_reproducible": report["selected_reload_error"] <= 1e-6,
        "shared_scorer_reproduces_fitting": abs(
            report["scores"]["fitting"]["metrics"]["answer_cross_entropy_token_mean"]
            - best["fitting_CE"]
        )
        <= 1e-6,
        "numerical_controls_accepted": report["numerical_acceptance"]["accepted_roundoff"],
        "test_unscored": not report["test_evaluated"],
        "tracking_online": report["tracking"]["mode"] == "online"
        and bool(report["tracking"]["url"]),
        "conditional_coverage": list(report["conditional_scores"]) == PATHS
        and all(
            set(controls) == {"other_all_open", "other_original_dense"}
            and all(
                set(partitions) == {"fitting", "validation"} for partitions in controls.values()
            )
            for controls in report["conditional_scores"].values()
        )
        and all(
            result["metadata"]["partition_examples"] == (10518 if partition == "fitting" else 2631)
            and not result["used_for_selection"]
            for controls in report["conditional_scores"].values()
            for partitions in controls.values()
            for partition, result in partitions.items()
        ),
    }
    activity = {}
    for path in PATHS:
        gradients = [row[f"{path}/gradient_norm"] for row in updates]
        changes = [row[f"{path}/update_norm"] for row in updates]
        checks[f"{path}/gradient_and_update_observed"] = any(v > 0 for v in gradients) and any(
            v > 0 for v in changes
        )
        activity[path] = {
            "nonzero_gradient_updates": sum(v > 0 for v in gradients),
            "nonzero_parameter_updates": sum(v > 0 for v in changes),
            "longest_zero_gradient_streak": longest_zero_streak(gradients),
            "longest_zero_update_streak": longest_zero_streak(changes),
            "zero_on_individual_steps_is_allowed": True,
        }
    for label, filename, state in (
        ("initial", "initial-gates.pt", evaluations[0]),
        ("selected", "best-fitting-gates.pt", best),
        ("final", "final-gates.pt", report["final_gate_state"]),
    ):
        checkpoint = torch.load(directory / filename, map_location="cpu", weights_only=True)
        checks[f"{label}/targets"] = list(checkpoint["targets"]) == PATHS
        checks[f"{label}/checkpoint_hash"] = (
            ge.file_digest(directory / filename) == report["checkpoint_sha256"][filename]
        )
        for path in PATHS:
            source = report["factor_sources"][path]
            checks[f"{path}/source_hash"] = ge.file_digest(source["path"]) == source["sha256"]
            original = torch.load(source["path"], map_location="cpu", weights_only=True)
            saved = checkpoint["targets"][path]["state_dict"]
            checks[f"{label}/{path}/factors_exact"] = factors_equal(
                saved, original["targets"][path]["state_dict"]
            )
            checks[f"{label}/{path}/logits_exact"] = (
                saved["gate_logits"].tolist() == state["targets"][path]["gate_logits"]
            )
            if label == "initial":
                values = state["targets"][path]
                checks[f"{label}/{path}/standard_initialization"] = (
                    max(abs(v - 0.9) for v in values["gates"]) < 1e-6
                    if formulation == "independent"
                    else abs(values["cutoff"] - 922.5) < 1e-5
                )
    checkpoint_dir = directory / f"checkpoint-{report['steps']}"
    checks["resume_files_complete"] = all(
        (checkpoint_dir / filename).is_file()
        for filename in (
            "gates.pt",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
            "runner.json",
            "trainer_state.json",
            "run.json",
        )
    )
    resumed = torch.load(checkpoint_dir / "gates.pt", map_location="cpu", weights_only=True)
    checks["resume_preserves_both_final_targets"] = list(resumed["targets"]) == PATHS and all(
        resumed["targets"][path]["state_dict"]["gate_logits"].tolist()
        == report["final_gate_state"]["targets"][path]["gate_logits"]
        for path in PATHS
    )
    replay = read(root / f"{formulation}-reload-v1/report.json")
    reload_sources = read(root / "reload-executed-source/manifest.json")["additional_sources"]
    checks["reload_source_provenance"] = replay["source_sha256"] == report[
        "source_sha256"
    ] | reload_sources and all(
        ge.file_digest(root / "reload-executed-source" / path) == digest
        for path, digest in reload_sources.items()
    )
    checks["fresh_process_validation_replay"] = (
        replay["status"] == "completed"
        and all(replay["checks"].values())
        and replay["target_paths"] == PATHS
        and replay["expected_report_sha256"] == ge.file_digest(directory / "report.json")
        and replay["checkpoint_sha256"] == report["checkpoint_sha256"]["best-fitting-gates.pt"]
        and replay["source_frozen_unchanged"]
    )
    return report, {
        "verification_passed": all(checks.values()),
        "checks": checks,
        "target_activity": activity,
        "learning_is_required_for_completion": False,
        "initial_fitting_CE": evaluations[0]["fitting_CE"],
        "selected_fitting_CE": best["fitting_CE"],
        "final_fitting_CE": evaluations[-1]["fitting_CE"],
        "selected_step": best["step"],
    }


def compact_score(scores):
    return {
        partition: {
            "CE": result["metrics"]["answer_cross_entropy_token_mean"],
            "accuracy": result["metrics"]["primary_accuracy"],
            "correct": result["correct"],
            "examples": result["metadata"]["partition_examples"],
            "answer_tokens": result["metrics"]["answer_tokens"],
        }
        for partition, result in scores.items()
    }


def comparisons(runs):
    """Require exact scoring metadata compatibility before reusing prior scores."""
    references = read(HERE / "second-matrix/references.json")
    results, checks, deltas, conditional = {}, {}, {}, {}
    for formulation, report in runs.items():
        composition = read(HERE / f"composition/{formulation}.json")
        layer27 = read(HERE / f"second-matrix/{formulation}/report.json")
        sources = {
            "base": references["scores"]["base"],
            "laser": references["scores"]["laser"],
            "layer26": composition["scores"]["layer26_single"],
            "layer27": layer27["scores"],
            "separate_pair": composition["scores"]["combined"],
            "joint": report["scores"],
        }
        results[formulation] = {}
        for name, scores in sources.items():
            for partition in ("fitting", "validation"):
                checks[f"{formulation}/{name}/{partition}/compatible"] = normalized_metadata(
                    scores[partition]
                ) == normalized_metadata(report["scores"][partition])
            results[formulation][name] = compact_score(scores)
        deltas[formulation] = {
            partition: {
                name: {
                    "CE": results[formulation]["joint"][partition]["CE"] - values[partition]["CE"],
                    "accuracy_percentage_points": 100
                    * (
                        results[formulation]["joint"][partition]["accuracy"]
                        - values[partition]["accuracy"]
                    ),
                    "correct": results[formulation]["joint"][partition]["correct"]
                    - values[partition]["correct"],
                }
                for name, values in results[formulation].items()
                if name != "joint"
            }
            for partition in ("fitting", "validation")
        }
        conditional[formulation] = {
            path: {control: compact_score(scores) for control, scores in controls.items()}
            for path, controls in report["conditional_scores"].items()
        }
        for path, controls in report["conditional_scores"].items():
            for control, scores in controls.items():
                for partition, score in scores.items():
                    checks[f"{formulation}/{path}/{control}/{partition}/compatible"] = (
                        normalized_metadata(score)
                        == normalized_metadata(report["scores"][partition])
                    )
    return {
        "scores": results,
        "joint_minus_reference": deltas,
        "conditional": conditional,
        "reuse_checks": checks,
        "all_references_compatible": all(checks.values()),
    }


def historical_exposure(report):
    """Recover integer token counts from rates sharing the same elapsed denominator."""
    record = report["last_record"]
    examples = report["examples_seen"]
    tokens = {}
    for name in ("input", "answer"):
        value = (
            examples
            * record[f"train/{name}_tokens_per_second"]
            / record["train/examples_per_second"]
        )
        if abs(value - round(value)) > 1e-6:
            raise ValueError("Historical throughput ratios do not identify integer token counts")
        tokens[f"training_{name}_tokens"] = round(value)
    return {
        "steps": report["steps"],
        "examples_seen": examples,
        **tokens,
        "driver_elapsed_seconds": report["elapsed_seconds"],
        "through_last_optimizer_update_seconds": (examples / record["train/examples_per_second"]),
        "elapsed_scope": "historical driver including its recorded measurements/evaluation",
        "token_count_method": "integer recovery from shared-denominator final throughput ratios",
    }


def cost_accounting(runs):
    result = {}
    for formulation, report in runs.items():
        file26 = (
            "independent-full/run03-lr03/report.json"
            if formulation == "independent"
            else "full-cutoff-fit/report.json"
        )
        layer26 = historical_exposure(read(HERE / file26))
        layer27_report = read(HERE / f"second-matrix/{formulation}/report.json")
        layer27 = {
            key: layer27_report[key]
            for key in (
                "steps",
                "examples_seen",
                "training_input_tokens",
                "training_answer_tokens",
                "training_elapsed_seconds",
                "elapsed_seconds",
            )
        }
        last27 = [
            json.loads(line)
            for line in (HERE / f"second-matrix/{formulation}/metrics.jsonl")
            .read_text()
            .splitlines()
            if '"train/step"' in line
        ][-1]
        last_joint = [
            json.loads(line)
            for line in (Path(report["artifact_directory"]) / "metrics.jsonl")
            .read_text()
            .splitlines()
            if '"train/step"' in line
        ][-1]
        layer27["through_last_optimizer_update_seconds"] = (
            layer27["examples_seen"] / last27["train/examples_per_second"]
        )
        joint = {
            key: report[key]
            for key in (
                "steps",
                "examples_seen",
                "training_input_tokens",
                "training_answer_tokens",
                "training_elapsed_seconds",
                "elapsed_seconds",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
            )
        }
        joint["through_last_optimizer_update_seconds"] = (
            joint["examples_seen"] / last_joint["train/examples_per_second"]
        )
        result[formulation] = {
            "layer26_selected_fit": layer26,
            "layer27_selected_fit": layer27,
            "joint_incremental_fit": joint,
            "separate_single_drivers_elapsed_seconds": (
                layer26["driver_elapsed_seconds"] + layer27["elapsed_seconds"]
            ),
            "separate_pair_through_last_optimizer_update_seconds": (
                layer26["through_last_optimizer_update_seconds"]
                + layer27["through_last_optimizer_update_seconds"]
            ),
            "optimizer_phase_timing_scope": (
                "Shared Trainer timer through its final optimizer callback; includes initial "
                "and periodic fitting measurements before that callback, excludes final "
                "measurement/reload/scoring and model/numerical-control setup. Not CUDA kernel time."
            ),
            "selected_path_drivers_including_joint_elapsed_seconds": (
                layer26["driver_elapsed_seconds"]
                + layer27["elapsed_seconds"]
                + joint["elapsed_seconds"]
            ),
            "prior_composition_evaluation_elapsed_seconds": read(
                HERE / f"composition/{formulation}.json"
            )["elapsed_seconds"],
            "separately_learned_pair_training": {
                key: layer26[key] + layer27[key]
                for key in (
                    "steps",
                    "examples_seen",
                    "training_input_tokens",
                    "training_answer_tokens",
                )
            },
            "selected_path_total_with_joint": {
                key: layer26[key] + layer27[key] + joint[key]
                for key in (
                    "steps",
                    "examples_seen",
                    "training_input_tokens",
                    "training_answer_tokens",
                )
            },
            "joint_full_fitting_measurement_exposure": {
                "measurements": len(report["evaluations"]),
                "examples": len(report["evaluations"]) * 10518,
                "answer_tokens": len(report["evaluations"]) * 10662,
                "selected_reload_examples": 10518,
                "selected_reload_answer_tokens": 10662,
            },
            "post_selection_scoring": {
                "fitting_validation_pairs": 5,
                "examples": 5 * (10518 + 2631),
                "answer_tokens": 5 * (10662 + 2640),
                "includes": "joint pair and each target with other open or original dense",
            },
            "fresh_process_validation_replay": {
                "examples": 2631,
                "answer_tokens": 2640,
                "elapsed_seconds": read(
                    Path(report["artifact_directory"]).parent
                    / f"{formulation}-reload-v1/report.json"
                )["elapsed_seconds"],
            },
            "scope": (
                "Selected single fits plus joint; excludes earlier exploratory fits, scans and "
                "LASER selection. Driver times have different evaluation scope; no pure-kernel "
                "or equal-compute claim. GPU-process elapsed sums are not elapsed concurrent wall time."
            ),
        }
    return result


def gate_rmse(runs):
    """Compare effective joint/single gate values in exactly the same frozen basis."""
    lineage = read(HERE / "composition/artifacts.json")
    comparisons = {}
    for name, report in runs.items():
        joint_path = Path(report["artifact_directory"]) / "best-fitting-gates.pt"
        joint_digest = ge.file_digest(joint_path)
        if joint_digest != report["checkpoint_sha256"]["best-fitting-gates.pt"]:
            raise ValueError("Joint selected checkpoint changed before gate RMSE")
        joint = torch.load(joint_path, map_location="cpu", weights_only=True)
        comparisons[name] = {}
        for path, source in zip(PATHS, lineage["formulations"][name]["sources"], strict=True):
            if ge.file_digest(source["path"]) != source["sha256"]:
                raise ValueError("Previously fixed single checkpoint changed before gate RMSE")
            single = torch.load(source["path"], map_location="cpu", weights_only=True)
            if single["manifest"]["module_paths"] != [path]:
                raise ValueError("Single-matrix RMSE source selects the wrong matrix")
            if not factors_equal(
                joint["targets"][path]["state_dict"], single["targets"][path]["state_dict"]
            ):
                raise ValueError(
                    "Gate RMSE requires identical original factors and component order"
                )
            joint_module = SpectralLinear.from_checkpoint(joint["targets"][path])
            single_module = SpectralLinear.from_checkpoint(single["targets"][path])
            if (
                joint_module.formulation != single_module.formulation
                or joint_module.formulation != name
            ):
                raise ValueError("Gate RMSE formulation mismatch")
            joint_values = joint_module.gates.detach().double()
            single_values = single_module.gates.detach().double()
            comparisons[name][path] = {
                "gate_RMSE": float((joint_values - single_values).square().mean().sqrt()),
                "components": joint_values.numel(),
                "basis_and_order_exact": True,
                "joint_checkpoint": {"path": str(joint_path), "sha256": joint_digest},
                "single_checkpoint": source,
                "factor_sha256": next(
                    entry["provenance"]["factor_sha256"]
                    for entry in joint["manifest"]["targets"]
                    if entry["module_path"] == path
                ),
            }
    return {
        "definition": "sqrt(mean_i((g_joint[i] - g_separate[i])^2))",
        "representation": "effective sigmoid gate values, not logits; float64 RMSE accumulation",
        "selection": "fitting-selected joint versus previously fixed fitting-selected single",
        "comparisons": comparisons,
        "interpretation_limit": "Gate displacement in one saved basis does not establish semantic roles.",
    }


def archive_fidelity(root, output):
    """Keep scalar case evidence locally, with hashes in place of prompt tokens."""
    summaries = {}
    shared_cases = {}
    for name in FORMULATIONS:
        source = root / f"{name}-v1/numerical-controls/fidelity.json"
        raw = read(source)
        records = []
        for original in raw["cases"]:
            case = dict(original)
            tokens = {key: case.pop(key) for key in ("input_ids", "attention_mask")}
            encoded = json.dumps(tokens, sort_keys=True, separators=(",", ":"), allow_nan=False)
            case["input_tokens_sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
            records.append(case)
        digest = ge.file_digest(source)
        if digest in shared_cases:
            destination = shared_cases[digest]
        else:
            destination = output / (
                "fidelity-cases.jsonl" if not shared_cases else f"{name}-fidelity-cases.jsonl"
            )
            destination.write_text(
                "".join(
                    json.dumps(case, separators=(",", ":"), allow_nan=False) + "\n"
                    for case in records
                )
            )
            shared_cases[digest] = destination
        assert [json.loads(line) for line in destination.read_text().splitlines()] == records
        summaries[name] = {
            "raw": str(source),
            "raw_sha256": digest,
            "weights": raw["weights"],
            "tolerances": raw["tolerances"],
            "cases_file": destination.name,
            "cases_sha256": ge.file_digest(destination),
            "cases": len(records),
            "token_digest_method": "SHA256 of sorted-key compact JSON of input_ids/attention_mask",
            "raw_tokens_retained_in_persistent_source": True,
        }
    write_json(output / "fidelity.json", summaries)


def publish_tracking(runs, output):
    """Verify completed online histories and attach figures to the existing runs."""
    import wandb

    api = wandb.Api(timeout=60)
    evidence = {}
    for name, report in runs.items():
        parts = urlparse(report["tracking"]["url"]).path.strip("/").split("/")
        position = parts.index("runs")
        remote = api.run("/".join([*parts[position - 2 : position], parts[position + 1]]))
        gradient_keys = [f"{path}/gradient_norm" for path in PATHS]
        # Query above the bounded run's record count, then require every expected
        # update/measurement below. Refuse sampling loss from this read endpoint.
        requested_samples = max(10000, report["steps"] + len(report["evaluations"]) + 10)
        history_raw = remote.history(
            keys=["train/step", *gradient_keys], samples=requested_samples, pandas=False
        )
        history = [
            row
            for row in history_raw
            if all(row.get(key) is not None for key in ["train/step", *gradient_keys])
        ]
        fitting_raw = remote.history(
            keys=["validation/step", "validation/fitting_cross_entropy"],
            samples=requested_samples,
            pandas=False,
        )
        # Columnar history may include explicit nulls for metrics absent at a
        # given SDK log call. Such rows are not fitting measurements.
        fitting = [
            row
            for row in fitting_raw
            if row.get("validation/step") is not None
            and row.get("validation/fitting_cross_entropy") is not None
        ]
        checks = {
            "finished": remote.state == "finished",
            "all_updates_uploaded": [row["train/step"] for row in history]
            == list(range(1, report["steps"] + 1)),
            "fitting_curve_uploaded": len(fitting) == len(report["evaluations"])
            and all(
                row["validation/step"] == point["step"]
                and abs(row["validation/fitting_cross_entropy"] - point["fitting_CE"]) < 1e-9
                for row, point in zip(fitting, report["evaluations"], strict=True)
            ),
            "selected_step": remote.summary.get("selected_step") == report["best_fitting"]["step"],
            "selected_validation_accuracy": abs(
                remote.summary["selected/validation/primary_accuracy"]
                - report["scores"]["validation"]["metrics"]["primary_accuracy"]
            )
            < 1e-12,
            "all_profile_tables": all(
                remote.summary.get(f"profiles/{phase}", {}).get("nrows") == 2048
                for phase in ("initial", "selected", "final")
            ),
        }
        uploads = {}
        rmse = read(output / "gate-rmse.json")["comparisons"][name]
        remote.summary.update(
            {f"gate_comparison/{path}/RMSE": values["gate_RMSE"] for path, values in rmse.items()}
        )
        for filename in (
            "learning.png",
            "gate-profiles.png",
            "comparison.png",
            "conditional.png",
            "comparison.json",
            "costs.json",
            "gate-rmse.json",
        ):
            path = output / filename
            uploaded = remote.upload_file(str(path.resolve()), root=str(output.resolve()))
            content = path.read_bytes()
            digest = hashlib.md5(content, usedforsecurity=False)
            checks[f"{filename}/uploaded_exactly"] = uploaded.size == len(
                content
            ) and uploaded.md5 in (digest.hexdigest(), base64.b64encode(digest.digest()).decode())
            uploads[filename] = {
                "sha256": ge.file_digest(path),
                "remote_md5": uploaded.md5,
                "bytes": uploaded.size,
            }
        evidence[name] = {
            "url": report["tracking"]["url"],
            "checks": checks,
            "uploads": uploads,
            "verification_passed": all(checks.values()),
            "history_rows": {
                "query_method": "public history query with exact expected completeness",
                "requested_samples": requested_samples,
                "raw_training": len(history_raw),
                "actual_updates": len(history),
                "raw_fitting": len(fitting_raw),
                "actual_fitting_measurements": len(fitting),
                "null_nonmeasurement_fitting_rows": len(fitting_raw) - len(fitting),
            },
            "fitting_hook_name": "validation/fitting_cross_entropy measures fitting, not held-out data",
        }
    write_json(output / "tracking-verification.json", evidence)
    return all(record["verification_passed"] for record in evidence.values())


def figures(runs, comparison, output):
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for row, (name, report) in enumerate(runs.items()):
        for col, minimum in enumerate((0, 100)):
            ax = axes[row, col]
            points = [p for p in report["evaluations"] if p["step"] >= minimum]
            ax.plot([p["step"] for p in points], [p["fitting_CE"] for p in points], "o-")
            ax.scatter(
                report["best_fitting"]["step"],
                report["best_fitting"]["fitting_CE"],
                marker="*",
                s=180,
                color="darkred",
                label="Fitting-selected",
            )
            ax.set(
                title=f"{name.capitalize()}: {'full curve' if col == 0 else 'late-stage scale'}",
                xlabel="Optimizer updates",
                ylabel="Full-fitting answer CE",
            )
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.legend()
    fig.suptitle("Full-fitting loss · separate y scales show diminishing improvements")
    export_figure(fig, output, "learning")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for row, (name, report) in enumerate(runs.items()):
        for col, path in enumerate(PATHS):
            ax = axes[row, col]
            phases = [("Initial", report["evaluations"][0])]
            if (
                report["selected_gate_state"]["targets"][path]["gates"]
                == report["final_gate_state"]["targets"][path]["gates"]
            ):
                phases.append(("Selected / final", report["selected_gate_state"]))
            else:
                phases.extend(
                    [
                        ("Selected", report["selected_gate_state"]),
                        ("Final", report["final_gate_state"]),
                    ]
                )
            for phase, state in phases:
                gates = state["targets"][path]["gates"]
                indices = range(1, len(gates) + 1)
                if name == "independent" and phase != "Initial":
                    ax.scatter(
                        indices,
                        gates,
                        label=phase,
                        s=4,
                        alpha=0.65,
                        color="#5966a7",
                        rasterized=True,
                    )
                else:
                    ax.plot(
                        indices,
                        gates,
                        label=phase,
                        linewidth=1.2,
                        linestyle="--" if phase == "Initial" else "-",
                        zorder=3 if phase == "Initial" else 2,
                    )
            ax.set(
                title=f"{name.capitalize()}: {path.replace('model.layers.', 'layer ')}",
                xlabel="Original singular component (one-based)",
                ylabel="Gate",
                ylim=(-0.03, 1.03),
            )
            ax.legend()
    export_figure(fig, output, "gate-profiles")
    labels = [
        "Base",
        "LASER\nretaining 80%",
        "Layer 26",
        "Layer 27",
        "Separate\npair",
        "Joint\npair",
    ]
    colors = ["#8e99a3", "#d69a32", "#477eae", "#66a99b", "#8768ab", "#bd5661"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for row, name in enumerate(FORMULATIONS):
        scores = comparison["scores"][name]
        for col, (metric, ylabel, multiplier) in enumerate(
            (
                ("CE", "Validation answer CE (lower is better)", 1),
                ("accuracy", "Validation accuracy % (higher is better)", 100),
            )
        ):
            values = [score["validation"][metric] * multiplier for score in scores.values()]
            ax = axes[row, col]
            bars = ax.bar(labels, values, color=colors)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
            ax.set(title=name.capitalize(), ylabel=ylabel, ylim=(0, max(values) * 1.17))
    fig.suptitle(
        "Frozen Qwen3-0.6B Base · reused CounterFact validation · final test unscored\n"
        "LASER: layer27 up_proj retaining 80% of singular components"
    )
    export_figure(fig, output, "comparison")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for row, name in enumerate(FORMULATIONS):
        controls = comparison["conditional"][name]
        names, values = ["Joint pair"], [comparison["scores"][name]["joint"]["validation"]]
        for path, results in controls.items():
            layer = path.split(".")[2]
            for control, score in results.items():
                names.append(
                    f"Layer {layer}\nother {'open' if control == 'other_all_open' else 'dense'}"
                )
                values.append(score["validation"])
        for col, (metric, scale) in enumerate((("CE", 1), ("accuracy", 100))):
            ax = axes[row, col]
            heights = [score[metric] * scale for score in values]
            bars = ax.bar(
                names, heights, color=["#bd5661", "#477eae", "#8db1cd", "#66a99b", "#aad0c8"]
            )
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
            ax.set(
                title=name.capitalize(),
                ylabel="Validation CE" if col == 0 else "Validation accuracy %",
                ylim=(0, max(heights) * 1.17),
            )
    fig.suptitle("Conditional usefulness without retraining · open factors versus original dense")
    export_figure(fig, output, "conditional")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--publish-tracking",
        action="store_true",
        help="Verify W&B histories and upload report figures to the existing runs",
    )
    parser.add_argument(
        "--snapshot", action="store_true", help="Create a new source snapshot before fitting"
    )
    args = parser.parse_args()
    if args.snapshot:
        snapshot_sources(args.artifact_root)
        return
    if args.output is None:
        parser.error("--output is required when reporting")
    args.output.mkdir(parents=True, exist_ok=True)
    runs, assessments, archives = {}, {}, {}
    for name in FORMULATIONS:
        runs[name], assessments[name] = assess(args.artifact_root, name)
        write_json(args.output / f"{name}-assessment.json", assessments[name])
        archives[f"{name}.json"] = compact_run_archive(
            args.artifact_root / f"{name}-v1/report.json", args.output / f"{name}.json"
        )
        archives[f"{name}-reload.json"] = compact_run_archive(
            args.artifact_root / f"{name}-reload-v1/report.json",
            args.output / f"{name}-reload.json",
        )
        source = args.artifact_root / f"{name}-v1/metrics.jsonl"
        destination = args.output / f"{name}-metrics.jsonl"
        destination.write_bytes(source.read_bytes())
        assert ge.file_digest(source) == ge.file_digest(destination)
    comparison = comparisons(runs)
    write_json(args.output / "comparison.json", comparison)
    write_json(args.output / "costs.json", cost_accounting(runs))
    write_json(args.output / "gate-rmse.json", gate_rmse(runs))
    write_json(args.output / "archive-fidelity.json", archives)
    archive_fidelity(args.artifact_root, args.output)
    artifacts = {
        "root": str(args.artifact_root.resolve()),
        "model": runs["independent"]["model"],
        "executed_source": {
            "directory": str(args.artifact_root / "executed-source"),
            "manifest_sha256": ge.file_digest(args.artifact_root / "executed-source/manifest.json"),
            "pre_execution_protocol_sha256": ge.file_digest(
                args.artifact_root
                / "executed-source/experiments/gates/task-learning/joint/PROTOCOL.md"
            ),
        },
        "runs": {
            name: {
                "directory": report["artifact_directory"],
                "factor_sources": report["factor_sources"],
                "target_manifest": report["target_manifest"],
                "checkpoints": report["checkpoint_sha256"],
                "source_sha256": report["source_sha256"],
                "tracking": report["tracking"],
                "metrics_sha256": ge.file_digest(args.artifact_root / f"{name}-v1/metrics.jsonl"),
            }
            for name, report in runs.items()
        },
        "reporting_source_sha256": ge.file_digest(__file__),
        "reload_executed_source": {
            "directory": str(args.artifact_root / "reload-executed-source"),
            "manifest_sha256": ge.file_digest(
                args.artifact_root / "reload-executed-source/manifest.json"
            ),
        },
    }
    write_json(args.output / "artifacts.json", artifacts)
    figures(runs, comparison, args.output)
    passed = (
        all(a["verification_passed"] for a in assessments.values())
        and comparison["all_references_compatible"]
    )
    tracking_passed = publish_tracking(runs, args.output) if args.publish_tracking else None
    if tracking_passed is not None:
        passed = passed and tracking_passed
    write_json(
        args.output / "verification.json",
        {
            "verification_passed": passed,
            "formulations": {name: a["verification_passed"] for name, a in assessments.items()},
            "references_compatible": comparison["all_references_compatible"],
            "tracking_remote_verified": tracking_passed,
        },
    )
    print(json.dumps({"verification_passed": passed, "output": str(args.output.resolve())}))
    if not passed:
        raise SystemExit("DO NOT MERGE — required verification failed")


if __name__ == "__main__":
    main()
