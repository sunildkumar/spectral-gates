"""Verify and archive a matched full-fitting spectral-gate comparison.

Check source identities, all fitting tokens, finite gradients and gate updates,
unchanged saved factors, fitting-only selection and checkpoint reproduction.
Archive compact complete trajectories, scalar logs, scorer metadata and raw
evidence hashes, then plot fitting curves, gate profiles and matched behavioral
scores. Historical layer-26 results supply context with their distinct budgets.
Large checkpoints and per-example predictions remain in the persistent root.
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from full_fitting import source_hashes, write_json

import gate_evaluation as ge


def read(path):
    return json.loads(Path(path).read_text())


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def canonical_digest(value):
    """Hash parsed data via sorted-key compact UTF-8 JSON, allowing no NaNs."""
    return ge.content_digest(value)


def archive_json(source, destination):
    """Compact raw JSON without changing any parsed value, and record fidelity."""
    value = read(source)
    write_json(destination, value)
    if read(destination) != value:
        raise RuntimeError(f"Archive changed parsed data: {source}")
    return {
        "raw_path": str(Path(source).resolve()),
        "raw_sha256": ge.file_digest(source),
        "archive_sha256": ge.file_digest(destination),
        "canonical_parsed_sha256": canonical_digest(value),
        "raw_lines": len(Path(source).read_text().splitlines()),
        "archive_lines": len(Path(destination).read_text().splitlines()),
        "parsed_equal": True,
    }


def factors_equal(saved, original):
    """Compare frozen factors while treating omitted and null bias as absent."""
    return all(
        torch.equal(saved[key], original[key])
        if original.get(key) is not None
        else saved.get(key) is None
        for key in ("U", "s", "Vh", "bias")
    )


def assess_run(root, name):
    """Validate run integrity independently of whether learning beats a baseline."""
    run = root / f"{name}-v1"
    report = read(run / "report.json")
    evaluations = report["evaluations"]
    best = min(evaluations, key=lambda point: point["fitting_CE"])
    train = [row for row in records(run / "metrics.jsonl") if "train/step" in row]
    prefix = report["target_path"] + "/"
    checks = {
        "completed": report["status"] == "completed",
        "source_identity": report["source_sha256"] == source_hashes(),
        "all_fitting_tokens": all(row["answer_tokens"] == 10662 for row in evaluations),
        "all_fitting_examples_seen": report["all_fitting_examples_seen"]
        and report["unique_fitting_examples_seen"] == 10518,
        "fitting_only_selection": report["best_fitting"]
        == {
            "step": best["step"],
            "fitting_CE": best["fitting_CE"],
        }
        and report["checkpoint_selection_partition"] == report["stopping_partition"] == "fitting",
        "all_updates_logged": [row["train/step"] for row in train]
        == list(range(1, report["steps"] + 1)),
        "finite_training_metrics": all(
            math.isfinite(value)
            for row in train
            for value in row.values()
            if isinstance(value, (int, float))
        ),
        "gradients_and_updates_occurred": any(row["train/gradient_norm"] > 0 for row in train)
        and any(row[prefix + "update_norm"] > 0 for row in train),
        "frozen_unchanged": report["frozen_unchanged"]
        and report["source_frozen_unchanged"]
        and report["selected_frozen_unchanged"],
        "selected_reload_reproduces_fitting_CE": report["selected_reload_error"] <= 1e-6,
        "test_unscored": not report["test_evaluated"],
    }
    factors = torch.load(report["factor_checkpoint"], map_location="cpu", weights_only=True)
    original = factors["targets"][report["target_path"]]["state_dict"]
    for label, filename, state in (
        ("initial", "initial-gates.pt", evaluations[0]),
        ("selected", "best-fitting-gates.pt", best),
        ("final", "final-gates.pt", report["final_gate_state"]),
    ):
        checkpoint = torch.load(run / filename, map_location="cpu", weights_only=True)
        checks[f"{label}_only_declared_target"] = list(checkpoint["targets"]) == [
            report["target_path"]
        ]
        saved = checkpoint["targets"][report["target_path"]]["state_dict"]
        checks[f"{label}_factors_exact"] = factors_equal(saved, original)
        checks[f"{label}_logits_exact"] = saved["gate_logits"].tolist() == state["gate_logits"]
        checks[f"{label}_checkpoint_hash"] = (
            ge.file_digest(run / filename) == report["checkpoint_sha256"][filename]
        )
    saved = run / f"checkpoint-{report['steps'] // 100 * 100}"
    checks["resumable_checkpoint_complete"] = all(
        (saved / filename).is_file()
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
    last = torch.load(saved / "gates.pt", map_location="cpu", weights_only=True)
    checks["resumable_checkpoint_matches_final"] = (
        last["targets"][report["target_path"]]["state_dict"]["gate_logits"].tolist()
        == report["final_gate_state"]["gate_logits"]
    )
    fitting = report["scores"]["fitting"]["metrics"]["answer_cross_entropy_token_mean"]
    checks["shared_scorer_reproduces_selected_fitting_CE"] = (
        abs(fitting - best["fitting_CE"]) < 1e-6
    )
    return report, {
        "verification_passed": all(checks.values()),
        "checks": checks,
        "learning_observed": evaluations[0]["fitting_CE"] - best["fitting_CE"] > 0.001,
        "learning_is_required_for_completion": False,
        "initial_fitting_CE": evaluations[0]["fitting_CE"],
        "selected_fitting_CE": best["fitting_CE"],
        "final_fitting_CE": evaluations[-1]["fitting_CE"],
        "selected_step": best["step"],
        "shared_scorer_fitting_CE_error": abs(fitting - best["fitting_CE"]),
        "updates_with_nonzero_gradient": sum(row["train/gradient_norm"] > 0 for row in train),
        "updates_with_nonzero_parameter_change": sum(
            row[prefix + "update_norm"] > 0 for row in train
        ),
    }


def normalized_metadata(score):
    """Compare scientific settings while allowing the physical GPU to differ."""
    metadata = score["metadata"]
    numerics = dict(metadata["numerics"])
    numerics.pop("cuda_visible_devices")
    return {
        key: metadata[key]
        for key in (
            "model",
            "dataset_sha256",
            "manifest_sha256",
            "partition",
            "partition_examples",
            "example_ids_sha256",
            "scoring",
            "evaluator_sha256",
            "evaluation_entry_sha256",
            "tokenization",
            "batch_size",
            "software",
        )
    } | {"numerics": numerics}


def export_figure(figure, output, name):
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"{name}.{suffix}", dpi=170)
    plt.close(figure)


def figures(runs, rows, output):
    colors = {"independent": "#1565c0", "cutoff": "#d55e00"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for index, (name, report) in enumerate(runs.items(), start=1):
        xs = [point["step"] for point in report["evaluations"]]
        ys = [point["fitting_CE"] for point in report["evaluations"]]
        axes[0].plot(xs, ys, "o-", label=name.capitalize(), color=colors[name])
        axes[index].plot(xs[1:], ys[1:], "o-", label=name.capitalize(), color=colors[name])
        axes[index].set_title(f"{name.capitalize()}: after step 100")
        axes[index].ticklabel_format(axis="y", style="plain", useOffset=False)
    for ax in axes:
        ax.set(xlabel="Optimizer updates", ylabel="Full-fitting answer CE (nats/token)")
        ax.grid(alpha=0.2)
        ax.legend()
    axes[0].set_title("Initialization and optimization")
    export_figure(fig, output, "learning")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), constrained_layout=True)
    for ax, (name, report) in zip(axes, runs.items(), strict=True):
        best = min(report["evaluations"], key=lambda point: point["fitting_CE"])
        for state, label, style in (
            (report["evaluations"][0], "Initial", "--"),
            (best, f"Fitting-selected (step {best['step']})", "-"),
        ):
            indices = np.arange(1, len(state["gates"]) + 1)
            if name == "independent" and state is best:
                ax.scatter(indices, state["gates"], s=7, alpha=0.8, label=label, color="#d55e00")
            else:
                ax.plot(indices, state["gates"], style, label=label, linewidth=1.2)
        ax.axvline(819, color="#777777", linestyle=":", label="LASER80: 819 components")
        title = f"{name.capitalize()} gates"
        if name == "cutoff":
            title += f"; selected cutoff {best['cutoff']:.2f}, temperature 32"
        ax.set(
            title=title,
            xlabel="Original singular-component index (1-based)",
            ylabel="Gate attenuation",
            ylim=(-0.03, 1.03),
        )
        ax.legend(loc="lower left", fontsize=8)
        ax.grid(alpha=0.2)
    export_figure(fig, output, "gate-profiles")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    matched = rows[:4]
    labels = [row["label"] for row in matched]
    x = np.arange(len(matched))
    for ax, metric, ylabel in (
        (axes[0], "CE", "Answer CE (nats/token)"),
        (axes[1], "accuracy", "Greedy generation accuracy (%)"),
    ):
        for shift, partition, color in (
            (-0.19, "fitting", "#1565c0"),
            (0.19, "validation", "#e69f00"),
        ):
            values = [
                row[partition][metric] * (100 if metric == "accuracy" else 1) for row in matched
            ]
            bars = ax.bar(x + shift, values, width=0.38, label=partition.capitalize(), color=color)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
        ax.set_xticks(x, labels, rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.legend(loc="upper center", ncol=2, fontsize=9)
        ax.grid(axis="y", alpha=0.2)
    export_figure(fig, output, "comparison")


def metric_row(label, scores):
    return {"label": label} | {
        partition: {
            "CE": result["metrics"]["answer_cross_entropy_token_mean"],
            "accuracy": result["metrics"]["accuracy"],
            "correct": result["correct"],
            "examples": result["metrics"]["examples"],
        }
        for partition, result in scores.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.artifact_root, args.output
    output.mkdir(parents=True, exist_ok=False)
    runs, assessments, fidelity = {}, {}, {}
    for name in ("independent", "cutoff"):
        report, assessment = assess_run(root, name)
        runs[name], assessments[name] = report, assessment
        destination = output / name
        destination.mkdir()
        fidelity[f"{name}/report.json"] = archive_json(
            root / f"{name}-v1/report.json", destination / "report.json"
        )
        shutil.copyfile(root / f"{name}-v1/metrics.jsonl", destination / "metrics.jsonl")
        if records(root / f"{name}-v1/metrics.jsonl") != records(destination / "metrics.jsonl"):
            raise RuntimeError("Scalar log archive mismatch")
        write_json(destination / "assessment.json", assessment)
    references = read(root / "references-v1/report.json")
    if references["status"] != "completed" or not references["source_frozen_unchanged"]:
        raise RuntimeError("Reference evaluations are incomplete or changed source weights")
    fidelity["references.json"] = archive_json(
        root / "references-v1/report.json", output / "references.json"
    )
    acceptance_path = root / "fidelity-v1/numerical-acceptance-v2.json"
    acceptance = read(acceptance_path)
    archive_json(acceptance_path, output / "numerical-acceptance.json")
    raw_path = root / "fidelity-v1/report.json"
    raw = read(raw_path)
    sanitized = json.loads(json.dumps(raw))
    for result in sanitized["formulations"].values():
        for case in result["cases"]:
            for key in ("input_ids", "attention_mask"):
                case[f"{key}_sha256"] = canonical_digest(case.pop(key))
    sanitized["raw_evidence"] = {"path": str(raw_path), "sha256": ge.file_digest(raw_path)}
    sanitized["archive_scope"] = (
        "Exact inputs remain in raw evidence; committed arrays are replaced by canonical hashes."
    )
    original_sanitized = json.loads(json.dumps(sanitized))
    case_records = []
    for name, result in sanitized["formulations"].items():
        cases = result.pop("cases")
        result["cases_file"] = "fidelity-cases.jsonl"
        result["case_count"] = len(cases)
        case_records.extend({"formulation": name, "case": case} for case in cases)
    cases_path = output / "fidelity-cases.jsonl"
    cases_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in case_records))
    write_json(output / "fidelity.json", sanitized)
    reconstructed = read(output / "fidelity.json")
    archived_cases = records(cases_path)
    for name, result in reconstructed["formulations"].items():
        result.pop("cases_file")
        result.pop("case_count")
        result["cases"] = [row["case"] for row in archived_cases if row["formulation"] == name]
    if reconstructed != original_sanitized:
        raise RuntimeError("Fidelity layout migration changed measurements")
    fidelity["fidelity.json + fidelity-cases.jsonl"] = {
        "operation": "Token arrays replaced by hashes; all other records preserved in split JSON/JSONL layout.",
        "raw_sha256": ge.file_digest(raw_path),
        "summary_sha256": ge.file_digest(output / "fidelity.json"),
        "cases_sha256": ge.file_digest(cases_path),
        "sanitized_canonical_parsed_sha256": canonical_digest(original_sanitized),
        "reconstructed_records_equal": True,
        "raw_lines": len(raw_path.read_text().splitlines()),
        "archive_lines": len((output / "fidelity.json").read_text().splitlines())
        + len(archived_cases),
    }
    comparisons = {}
    for partition in ("fitting", "validation"):
        base = normalized_metadata(references["scores"]["base"][partition])
        comparisons[partition] = all(
            normalized_metadata(score[partition]) == base
            for score in (
                references["scores"]["laser"],
                runs["independent"]["scores"],
                runs["cutoff"]["scores"],
            )
        )
    verification = {
        "run_assessments_pass": all(item["verification_passed"] for item in assessments.values()),
        "matched_scoring_settings": all(comparisons.values()),
        "fidelity_accepted": acceptance["accepted_for_task_fitting"],
        "shared_factors": runs["independent"]["factor_checkpoint_sha256"]
        == runs["cutoff"]["factor_checkpoint_sha256"],
    }
    write_json(output / "verification.json", verification)
    if not all(verification.values()):
        raise RuntimeError("Required experiment verification failed")
    rows = [
        metric_row("Base", references["scores"]["base"]),
        metric_row("LASER80", references["scores"]["laser"]),
        metric_row("Independent", runs["independent"]["scores"]),
        metric_row("Cutoff", runs["cutoff"]["scores"]),
    ]
    project = Path(__file__).parent
    layer26_independent = read(project / "independent-full/run03-lr03/report.json")
    layer26_cutoff = read(project / "full-cutoff-fit/report.json")
    for label, report, validation in (
        (
            "Layer26 independent (context)",
            layer26_independent,
            layer26_independent["best_validation"],
        ),
        ("Layer26 cutoff (context)", layer26_cutoff, layer26_cutoff["final_validation"]),
    ):
        rows.append(
            {
                "label": label,
                "fitting": {"CE": report["best_fitting"]["fitting_CE"]},
                "validation": {
                    "CE": validation["metrics"]["answer_cross_entropy_token_mean"],
                    "accuracy": validation["metrics"]["accuracy"],
                    "correct": validation["correct"],
                },
                "steps": report["steps"],
                "comparison_scope": "historical context; matrix and training budget differ",
            }
        )
    summary = {
        "rows": rows,
        "verification": verification,
        "test_evaluated": False,
        "report_source_sha256": ge.file_digest(__file__),
    }
    write_json(output / "comparison.json", summary)
    artifact_index = {
        "root": str(root.resolve()),
        "model": runs["independent"]["model"],
        "manifest_sha256": runs["independent"]["data"]["manifest_sha256"],
        "basis": {
            "path": runs["independent"]["factor_checkpoint"],
            "sha256": runs["independent"]["factor_checkpoint_sha256"],
        },
        "layer27_up_proj": {
            name: {
                "checkpoint": str(root / f"{name}-v1/best-fitting-gates.pt"),
                "sha256": report["checkpoint_sha256"]["best-fitting-gates.pt"],
                "selected_step": report["best_fitting"]["step"],
                "selected_fitting_CE": report["best_fitting"]["fitting_CE"],
                "target_manifest": report["target_manifest"],
                "gate_values": f"{name}/report.json: selected_gate_state",
            }
            for name, report in runs.items()
        },
        "layer26_ticket011": {
            "directory": str(root / "upstream-ticket011"),
            "checkpoint_hashes": read(root / "upstream-ticket011/manifest.json")["files"],
        },
        "persistent_inputs": {
            "hf_home": str(root / "inputs/huggingface"),
            "dataset": str(root / "inputs/counterfact.json"),
            "manifest": str(root / "inputs/manifest.json"),
            "manifest_sha256": ge.file_digest(root / "inputs/manifest.json"),
        },
        "source_snapshot": {
            "directory": str(root / "executed-source"),
            "manifest_sha256": ge.file_digest(root / "executed-source/manifest.json"),
        },
        "downstream_scope": "Reuse these exact factors/checkpoints without retraining; no composition or joint-learning experiment is performed here.",
    }
    write_json(output / "artifacts.json", artifact_index)
    figures(runs, rows, output)
    write_json(
        output / "archive-fidelity.json",
        {
            "operation": "Lossless compact reports and byte-identical scalar logs; fidelity token arrays hashed and case layout migrated with explicit reconstruction equality.",
            "canonical_method": "UTF-8 json.dumps(sort_keys=True,separators=(',', ':'),allow_nan=False); SHA-256",
            "files": fidelity,
        },
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
