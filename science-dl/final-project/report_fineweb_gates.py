"""Audit completed generic-text gate runs and export compact curves and evidence.

Raw checkpoints, token data and per-example scorer outputs stay in persistent
storage. This report retains their hashes, exact LM sums/counts, all task scores
and regressions, gate movement and measured cost. Diagnostic profiles remain
explicitly separate from fresh scientific runs.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "experiments/gates/task-learning"))
from full_fitting import write_json

from base_evaluation import PRIMARY, SECONDARY
from fineweb_lm import load_prepared
from gate_evaluation import content_digest
from gate_training import EpochSampler, file_digest
from multidataset_evaluation import EvaluationJournal
from plot_multidataset_evaluation import plot_history


def reference(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": file_digest(path), "bytes": path.stat().st_size}


def gate_changes(initial, current):
    result = {}
    for path, before in initial["targets"].items():
        after = current["targets"][path]
        deltas = [b - a for a, b in zip(before["gates"], after["gates"], strict=True)]
        gates = after["gates"]
        result[path] = {
            "mean": math.fsum(gates) / len(gates),
            "minimum": min(gates),
            "maximum": max(gates),
            "gate_delta_l2": math.sqrt(math.fsum(x * x for x in deltas)),
            "gate_delta_max_absolute": max(map(abs, deltas)),
            "below_001": sum(g < 0.01 for g in gates),
            "above_0999": sum(g > 0.999 for g in gates),
            "cutoff": after["cutoff"],
        }
    return result


def audit_events(completed):
    """Recompute sums, counts and macro arithmetic from retained example rows."""
    checks, artifacts = [], {}
    for event in completed:
        for item in event["artifacts"]:
            if file_digest(item["path"]) != item["sha256"]:
                raise ValueError(f"Evaluation artifact changed: {item['path']}")
            artifacts[item["path"]] = item["sha256"]
        metrics = event["result"]["metrics"]
        directory = Path(event["output_dir"])
        if event["key"]["channel"] == "lm":
            chunks = [
                json.loads(line)
                for line in (directory / "lm/chunks.jsonl").read_text().splitlines()
            ]
            count = sum(row["valid_targets"] for row in chunks)
            nll = math.fsum(row["nll_sum"] for row in chunks)
            ids = [row["example_id"] for row in chunks]
            if (
                len(ids) != len(set(ids))
                or len(chunks) != metrics["chunks"]
                or len({row["group_id"] for row in chunks}) != metrics["documents"]
                or count != metrics["valid_targets"]
                or nll != metrics["nll_sum"]
                or nll / count != metrics["token_mean_ce"]
                or math.exp(nll / count) != metrics["perplexity"]
                or content_digest(ids) != metrics["ordered_ids_sha256"]
            ):
                raise ValueError("Independent LM row arithmetic/coverage failed")
        else:
            tasks = event["result"]["tasks"]
            if set(tasks) != set(PRIMARY + SECONDARY):
                raise ValueError("Incomplete downstream task coverage")
            for name, task in tasks.items():
                rows = [
                    json.loads(line)
                    for line in (directory / name / "examples.jsonl").read_text().splitlines()
                ]
                saved = task["metrics"]
                ids = [row["example_id"] for row in rows]
                score = math.fsum(row["primary_score"] for row in rows)
                nll = math.fsum(row["answer_nll"] for row in rows)
                count = sum(row["answer_tokens"] for row in rows)
                if (
                    len(ids) != len(set(ids))
                    or len(ids) != saved["examples"]
                    or len({row["group_id"] for row in rows}) != saved["groups"]
                    or count != saved["answer_tokens"]
                    or not math.isclose(
                        score, saved["primary_score_sum"], rel_tol=1e-12, abs_tol=1e-12
                    )
                    or not math.isclose(
                        score / len(rows), saved["primary_score"], rel_tol=1e-12, abs_tol=1e-12
                    )
                    or not math.isclose(nll, saved["answer_nll"], rel_tol=1e-12, abs_tol=1e-9)
                    or not math.isclose(
                        nll / count, saved["token_mean_answer_loss"], rel_tol=1e-12, abs_tol=1e-12
                    )
                    or task["weight"] != (1 / 8 if name in PRIMARY else 0)
                    or "correct_count" in saved
                    and sum(int(row["primary_score"]) for row in rows) != saved["correct_count"]
                ):
                    raise ValueError(f"Independent task arithmetic failed: {name}")
            macro = 100 * math.fsum(tasks[name]["metrics"]["primary_score"] / 8 for name in PRIMARY)
            if macro != metrics["macro_task_score"]:
                raise ValueError("Independent macro-score arithmetic failed")
        checks.append(
            {
                "phase": event["key"]["phase"],
                "step": event["key"]["step"],
                "channel": event["key"]["channel"],
                "passed": True,
            }
        )
    return {"events": checks, "verified_artifact_files": len(artifacts)}


def audit_selection(report, events):
    """Independently replay LM minimum/ties and the separate patience anchor."""
    measurements = sorted(
        (r for r in events if r["phase"] == "training" and r["channel"] == "lm"),
        key=lambda r: r["step"],
    )
    best = min(measurements, key=lambda r: (r["metrics"]["token_mean_ce"], r["step"]))
    if report["selection"] != {
        "step": best["step"],
        "token_mean_ce": best["metrics"]["token_mean_ce"],
    }:
        raise ValueError("Selected checkpoint is not the earliest true LM minimum")
    actual = report["stopping_state"]["lm_selection"]
    rule = actual["rule"]
    anchor, misses, first_stop = None, 0, None
    diagnostic_stop_steps = []
    for event in measurements:
        ce = event["metrics"]["token_mean_ce"]
        if anchor is None or (anchor - ce) / anchor >= rule["relative_delta"]:
            anchor, misses = ce, 0
        else:
            misses += 1
        if event["step"] >= rule["minimum_steps"] and misses >= rule["patience"]:
            diagnostic_stop_steps.append(event["step"])
            if first_stop is None:
                first_stop = event["step"]
    first_pass = report.get("first_pass", False)
    expected_stopped = (
        report["final_step"] in diagnostic_stop_steps if first_pass else first_stop is not None
    )
    if (
        anchor != actual["anchor"]
        or misses != actual["bad_measurements"]
        or actual["last_step"] != measurements[-1]["step"]
        or actual["last_ce"] != measurements[-1]["metrics"]["token_mean_ce"]
        or actual["stopped"] != expected_stopped
        or not first_pass
        and first_stop is not None
        and first_stop != report["final_step"]
    ):
        raise ValueError("LM patience/stopping state differs from independent replay")
    result = {"earliest_minimum": True, "patience_replay": True, "first_stop_step": first_stop}
    if first_pass:
        if report["actual_exposure"] != report["planned_exposure"] or (
            report["final_step"] != report["planned_exposure"]["optimizer_updates"]
        ):
            raise ValueError("First-pass execution differs from its declared exposure endpoint")
        result.update(
            diagnostic_stop_steps=diagnostic_stop_steps,
            plateau_stop_effect="diagnostic only; explicit first-pass endpoint",
        )
    return result


def audit_exposure(report, updates, runner):
    """Replay every seeded chunk window and check exact targets, IDs and cursor."""
    if "baseline" in report:
        binding = report["baseline"]["index"]
    else:
        binding = json.loads(
            (Path(__file__).parent / "experiments/base-evaluation/artifacts.json").read_text()
        )["baseline_index"]
    if file_digest(binding["path"]) != binding["sha256"]:
        raise ValueError("Frozen baseline index changed")
    baseline = json.loads(Path(binding["path"]).read_text())
    prepared = Path(baseline["lm"]["metadata"]["prepared_manifest"]).parent
    if file_digest(prepared / "manifest.json") != report["data"]["manifest_sha256"]:
        raise ValueError("Training manifest differs from the executed data identity")
    dataset = load_prepared(prepared)
    sampler = EpochSampler(len(dataset), report["config"]["shuffle_seed"])
    effective = report["config"]["microbatch_size"] * report["config"]["accumulation_steps"]
    targets, chunks, epoch, step, seen, partial = 0, 0, 0, 0, set(), []
    documents_seen = set()
    while step < report["final_step"]:
        order = sampler.order(epoch)
        for start in range(0, len(order), effective):
            indices = order[start : start + effective]
            count = 0
            for index in indices:
                chunk = dataset.chunks[dataset.indices[index]]
                doc = dataset.manifest["documents"][int(chunk["document"])]
                documents_seen.add(doc["document_id"])
                seen.add(f"{doc['document_id']}:{int(chunk['offset'])}")
                count += int(chunk["targets"])
            if count != updates[step]["train/window_valid_targets"]:
                raise ValueError(f"Exact target coverage differs at update {step + 1}")
            step += 1
            targets += count
            chunks += len(indices)
            if len(indices) < effective:
                partial.append({"step": step, "chunks": len(indices), "valid_targets": count})
            if step == report["final_step"]:
                break
        epoch += 1
    position = runner["data_position"]
    completed_epoch, cursor = divmod(chunks, len(dataset))
    if (
        targets != report["actual_exposure"]["valid_targets"]
        or chunks != report["actual_exposure"]["chunks"]
        or runner["cumulative_exposure"]["seen_ids"] != sorted(seen)
        or position["epoch"] != completed_epoch
        or position["cursor"] != cursor
        or position["order"] != sampler.order(completed_epoch)
    ):
        raise ValueError("Independent exposure/permutation replay failed")
    return {
        "updates": step,
        "chunks": chunks,
        "valid_targets": targets,
        "unique_chunks": len(seen),
        "unique_training_documents": len(documents_seen),
        "partial_windows": partial,
        "exact_permutation": True,
    }


def plot_learning(run, report, updates, events, output):
    """Show fitting windows separately from held-out LM and original-order gates."""
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].plot(
        [r["train/step"] for r in updates], [r["train/loss"] for r in updates], linewidth=0.7
    )
    axes[0].set(xlabel="Optimizer updates", ylabel="Training-window token CE")
    lm = [r for r in events if r["phase"] == "training" and r["channel"] == "lm"]
    axes[1].plot([r["step"] for r in lm], [r["metrics"]["token_mean_ce"] for r in lm], marker="o")
    if "baseline" in report:
        axes[1].axhline(
            report["baseline"]["lm_ce"], color="black", linestyle="--", label="Untouched base"
        )
    axes[1].axvline(
        report["selection"]["step"], color="tab:orange", linestyle=":", label="LM-selected"
    )
    axes[1].set(xlabel="Optimizer updates", ylabel="LM validation token CE")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.ticklabel_format(useOffset=False, axis="y")
    figure.suptitle(f"FineWeb {report['formulation']}: fitting and held-out behavior")
    figure.savefig(output / f"{report['formulation']}-learning.png", dpi=180)
    plt.close(figure)
    phases = [
        (phase, json.loads((run / f"{phase}-profile.json").read_text())["targets"])
        for phase in ("initial", "selected", "final")
    ]
    paths = report["target_manifest"]["module_paths"]
    matrices = [np.asarray([profile[path]["gates"] for path in paths]) for _, profile in phases]
    low = min(float(matrix.min()) for matrix in matrices)
    figure, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    for axis, (phase, _), matrix in zip(axes, phases, matrices, strict=True):
        image = axis.imshow(
            matrix, aspect="auto", interpolation="nearest", vmin=low, vmax=1, cmap="viridis"
        )
        axis.set(title=phase, xlabel="Original singular-component index")
        axis.set_xticks([0, 255, 511, 767, 1023], ["1", "256", "512", "768", "1024"])
        indices = list(range(0, 84, 12))
        axis.set_yticks(
            indices, [paths[i].replace("model.layers.", "").replace(".mlp.", "/") for i in indices]
        )
    axes[0].set_ylabel("Layer/projection (all 84 rows retained)")
    figure.colorbar(image, ax=axes, label="Attenuation gate g (observed range)")
    figure.suptitle(f"FineWeb {report['formulation']}: initial / LM-selected / final gates")
    figure.savefig(output / f"{report['formulation']}-gates.png", dpi=240)
    plt.close(figure)


def compare_behavior(report, events):
    """Keep initial, LM-selected and final scores distinct from descriptive peaks."""
    binding = report.get("baseline", {}).get("index")
    if binding is None:
        binding = json.loads(
            (Path(__file__).parent / "experiments/base-evaluation/artifacts.json").read_text()
        )["baseline_index"]
    if file_digest(binding["path"]) != binding["sha256"]:
        raise ValueError("Baseline bytes changed")
    baseline = json.loads(Path(binding["path"]).read_text())
    states = {}
    for name, phase, step in (
        ("initial", "training", 0),
        ("selected", "selected_reload", report["selection"]["step"]),
        ("final", "training", report["final_step"]),
    ):
        measured = {r["channel"]: r for r in events if r["phase"] == phase and r["step"] == step}
        lm = measured["lm"]["metrics"]
        downstream = measured.get("downstream")
        states[name] = {
            "step": step,
            "lm": lm,
            "downstream": downstream["metrics"] if downstream else None,
            "tasks": downstream["tasks"] if downstream else None,
            "lm_ce_delta_from_base": lm["token_mean_ce"]
            - baseline["lm"]["metrics"]["token_mean_ce"],
            "macro_delta_from_base": downstream["metrics"]["macro_task_score"]
            - baseline["aggregate"]["macro_task_score"]
            if downstream
            else None,
        }
    observed = [r for r in events if r["channel"] == "downstream"]
    peak = max(observed, key=lambda r: r["metrics"]["macro_task_score"])
    return {
        "baseline": {
            "lm": baseline["lm"]["metrics"],
            "aggregate": baseline["aggregate"],
            "tasks": {name: entry["metrics"] for name, entry in baseline["tasks"].items()},
        },
        "states": states,
        "descriptive_macro_peak": {
            "step": peak["step"],
            "phase": peak["phase"],
            "macro_task_score": peak["metrics"]["macro_task_score"],
            "used_for_selection": False,
        },
    }


def summarize(run, output):
    report = json.loads((run / "report.json").read_text())
    if report["status"] not in ("complete", "profile_complete"):
        raise ValueError(f"Incomplete run {run}: {report['status']}")
    output.mkdir(parents=True, exist_ok=True)
    reporting_source = output / "reporting-source.py"
    source_bytes = Path(__file__).read_bytes()
    if reporting_source.exists() and reporting_source.read_bytes() != source_bytes:
        raise ValueError("Use a new output directory for a changed reporting implementation")
    if not reporting_source.exists():
        reporting_source.write_bytes(source_bytes)
    rows = EvaluationJournal(run / "evaluation.jsonl").read()
    completed = [r for r in rows if r["status"] == "completed"]
    independent_evaluation_audit = audit_events(completed)
    events = []
    for row in completed:
        result = row["result"]
        event = {
            "phase": row["key"]["phase"],
            "step": row["key"]["step"],
            "channel": row["key"]["channel"],
            "metrics": result["metrics"],
            "duration_seconds": row["duration_seconds"],
            "preflight_seconds": row["preflight_seconds"],
            "gate_identity": row["key"],
            "output_dir": row["output_dir"],
        }
        if "tasks" in result:
            event["tasks"] = {
                task: {
                    key: entry[key]
                    for key in ("metrics", "primary_metric", "primary_score_delta", "weight")
                }
                for task, entry in result["tasks"].items()
            }
        events.append(event)
    required = {
        ("training", 0, "lm"),
        ("training", 0, "downstream"),
        ("training", report["final_step"], "lm"),
        ("selected_reload", report["selection"]["step"], "lm"),
    }
    if not report["diagnostic_only"]:
        required |= {
            ("training", report["final_step"], "downstream"),
            ("selected_reload", report["selection"]["step"], "downstream"),
        }
    actual = {(r["phase"], r["step"], r["channel"]) for r in events}
    if not required <= actual:
        raise ValueError("Initial, final or selected-reload evaluation is missing")
    selection_audit = audit_selection(report, events)
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    updates = [r for r in metrics if "train/window_valid_targets" in r]
    unique = {r["train/step"]: r for r in updates}
    updates = [unique[step] for step in sorted(unique)]
    if len(updates) != report["final_step"]:
        raise ValueError("Update diagnostics have incomplete coverage")
    paths = report["target_manifest"]["module_paths"]
    if len(paths) != 84:
        raise ValueError("Expected all 84 targets")
    if any(
        not math.isfinite(r[f"{path}/gradient_norm"]) or not math.isfinite(r[f"{path}/update_norm"])
        for r in updates
        for path in paths
    ):
        raise ValueError("Nonfinite target learning diagnostics")
    if report["frozen_before"] != report["frozen_after"]:
        raise ValueError("Frozen tensors changed")
    if "source_before" in report and report["source_before"] != report["source_after"]:
        raise ValueError("Restored original backbone changed")
    if (
        sum(r["train/window_valid_targets"] for r in updates)
        != report["actual_exposure"]["valid_targets"]
    ):
        raise ValueError("Per-update target totals disagree")
    initial = json.loads((run / "initial-profile.json").read_text())
    final = json.loads((run / "final-profile.json").read_text())
    selected = json.loads((run / "selected-profile.json").read_text())
    behavior = compare_behavior(report, events)
    for name, digest in report["sources"].items():
        if file_digest(run / "executed-source" / name) != digest:
            raise ValueError(f"Executed source archive changed: {name}")
    for entry in report["factor_sources"].values():
        if file_digest(entry["path"]) != entry["sha256"]:
            raise ValueError("Original factor input changed")
    runner = json.loads((run / "final/runner.json").read_text())
    if (
        runner["cumulative_exposure"]["answer_tokens"] != report["actual_exposure"]["valid_targets"]
        or runner["cumulative_exposure"]["input_tokens"]
        != report["actual_exposure"]["valid_targets"] + report["actual_exposure"]["chunks"]
        or runner["data_position"]["committed_examples"] != report["actual_exposure"]["chunks"]
    ):
        raise ValueError("Final checkpoint exposure/cursor disagrees with reported exposure")
    exposure_audit = audit_exposure(report, updates, runner)
    # For an uninterrupted short profile, updates 2..N have no intervening
    # validation. Recover their elapsed interval from the exact cumulative rate;
    # it includes periodic checkpoint I/O and excludes the full initial suite.
    timing = None
    if report["diagnostic_only"] and len(updates) > 1:
        first, last = updates[0], updates[-1]
        count = last["train/valid_targets_seen"] - first["train/valid_targets_seen"]
        seconds = (
            last["train/valid_targets_seen"] / last["train/valid_targets_per_second"]
            - first["train/valid_targets_seen"] / first["train/valid_targets_per_second"]
        )
        timing = {
            "updates": [2, last["train/step"]],
            "valid_targets": count,
            "seconds_including_checkpoint_io": seconds,
            "valid_targets_per_second": count / seconds,
        }
    summary = {
        "status": report["status"],
        "diagnostic_only": report["diagnostic_only"],
        "dependency_head": report["dependency_head"],
        "formulation": report["formulation"],
        "config": report["config"],
        "actual_exposure": report["actual_exposure"],
        "declared_horizon_exposure": report["declared_horizon_exposure"],
        "selection": report["selection"],
        "stopping_state": report["stopping_state"],
        "independent_evaluation_audit": independent_evaluation_audit,
        "independent_selection_audit": selection_audit,
        "independent_exposure_audit": exposure_audit,
        "behavior_comparison": behavior,
        "reporting_source": reference(reporting_source),
        "trainable_parameters": report["trainable_parameters"],
        "elapsed_seconds": report["elapsed_seconds"],
        "training_profile_interval": timing,
        "peak_allocated_bytes": report["peak_allocated_bytes"],
        "peak_reserved_bytes": report["peak_reserved_bytes"],
        "training_loss": [
            {
                "step": r["train/step"],
                "ce": r["train/loss"],
                "valid_targets": r["train/window_valid_targets"],
            }
            for r in updates
        ],
        "gradient_norm_min": min(r[f"{path}/gradient_norm"] for r in updates for path in paths),
        "gradient_norm_max": max(r[f"{path}/gradient_norm"] for r in updates for path in paths),
        "final_gate_changes": gate_changes(initial, final),
        "selected_gate_changes": gate_changes(initial, selected),
        "events": events,
        "tracking": report["tracking"],
        "numerical_controls": report["numerical_controls"],
        "factor_sources": report["factor_sources"],
        "executed_sources": report["sources"],
        "files": {
            name: reference(run / name)
            for name in (
                "report.json",
                "evaluation.jsonl",
                "metrics.jsonl",
                "initial-gates.pt",
                "best/gates.pt",
                "final/gates.pt",
                "initial-profile.json",
                "selected-profile.json",
                "final-profile.json",
            )
        },
    }
    unique_preflights = {
        (r["phase"], r["step"], r["gate_identity"]["model_state_sha256"], r["preflight_seconds"])
        for r in events
    }
    evaluation_seconds = math.fsum(r["duration_seconds"] for r in events) + math.fsum(
        key[-1] for key in unique_preflights
    )
    summary["cost"] = {
        "scientific_process_seconds": report["elapsed_seconds"],
        "allocated_gpu_hours": report["elapsed_seconds"] / 3600,
        "evaluation_seconds_including_shared_preflights": evaluation_seconds,
        "other_seconds_including_setup_training_io_cached_checks": report["elapsed_seconds"]
        - evaluation_seconds,
        "end_to_end_training_targets_per_second": report["actual_exposure"]["valid_targets"]
        / report["elapsed_seconds"],
        "wandb_final_upload_excluded": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"{report['formulation']}-summary.json", summary)
    plot_history(
        run / "evaluation.jsonl",
        output / f"{report['formulation']}-evaluation.png",
        title=f"FineWeb {report['formulation']}: "
        + ("diagnostic profile" if report["diagnostic_only"] else "LM-selected training"),
    )
    plot_learning(run, report, updates, events, output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for run in args.runs:
        summary = summarize(run, args.output)
        print(
            json.dumps(
                {
                    key: summary[key]
                    for key in (
                        "formulation",
                        "status",
                        "selection",
                        "actual_exposure",
                        "training_profile_interval",
                    )
                }
            )
        )


if __name__ == "__main__":
    main()
