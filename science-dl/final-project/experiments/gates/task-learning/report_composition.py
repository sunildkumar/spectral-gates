"""Archive verified composition results and compare loss and accuracy separately.

Validate the provenance of reused single-model/base/LASER measurements against
the freshly evaluated pairs. Preserve compact parsed evidence and byte hashes,
compute deltas against each single intervention and the best single per metric,
and plot fitting and validation without accessing the reserved test partition.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from full_fitting import write_json

import gate_evaluation as ge

METRICS = ("token_mean_answer_loss", "primary_accuracy")


def compatible(reference, fresh):
    """Require the exact scorer, model, ordered data, software and arithmetic mode."""
    fields = (
        "model",
        "dataset_sha256",
        "manifest_sha256",
        "partition",
        "partition_examples",
        "limit",
        "example_ids_sha256",
        "scoring",
        "evaluator_sha256",
        "evaluation_entry_sha256",
        "tokenization",
        "batch_size",
        "software",
        "test_evaluated",
    )
    return all(reference[k] == fresh[k] for k in fields) and all(
        reference["numerics"][key] == fresh["numerics"][key]
        for key in ("dtype", "attention", "tf32_matmul", "tf32_cudnn", "deterministic_algorithms")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    previous = Path(__file__).parent / "second-matrix"
    index = json.loads((previous / "artifacts.json").read_text())
    references = json.loads((previous / "references.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    scores = {name: references["scores"][name] for name in ("base", "laser")}
    provenance, checks, artifacts, reports = {}, {}, {}, {}
    archive = []
    for formulation in ("independent", "cutoff"):
        source = args.root / formulation / "report.json"
        raw = json.loads(source.read_text())
        reports[formulation] = raw
        if raw["status"] != "completed" or not all(raw["checks"].values()):
            raise ValueError(f"Required verification failed: {formulation}")
        archive_path = args.output / f"{formulation}.json"
        write_json(archive_path, raw)
        if json.loads(archive_path.read_text()) != raw:
            raise AssertionError("Archive must preserve all parsed report evidence")
        archive.append(
            {
                "original": str(source),
                "original_sha256": ge.file_digest(source),
                "archive": archive_path.name,
                "archive_sha256": ge.file_digest(archive_path),
                "canonical_digest": ge.content_digest(raw),
            }
        )
        old_source = previous / formulation / "report.json"
        old = json.loads(old_source.read_text())
        scores[f"{formulation}_layer26"] = raw["scores"]["layer26_single"]
        scores[f"{formulation}_layer27"] = old["scores"]
        scores[f"{formulation}_pair"] = raw["scores"]["combined"]
        for partition in ("fitting", "validation"):
            fresh = raw["scores"]["combined"][partition]["metadata"]
            for name in ("base", "laser", f"{formulation}_layer27"):
                check = compatible(scores[name][partition]["metadata"], fresh)
                checks[f"{formulation}_{partition}_{name}_compatible"] = check
                if not check:
                    raise ValueError(f"Incompatible reused reference: {name} {partition}")
                saved = scores[name][partition]
                raw_dir = (
                    Path(index["root"]) / "references-v1" / name
                    if name in ("base", "laser")
                    else Path(index["root"]) / f"{formulation}-v1" / "selected"
                )
                row_path = raw_dir / partition / "examples.jsonl"
                if ge.file_digest(row_path) != saved["rows_sha256"]:
                    raise ValueError(f"Reference rows hash mismatch: {row_path}")
                provenance[f"{name}_{partition}"] = {
                    "rows": str(row_path),
                    "sha256": saved["rows_sha256"],
                    "report": str(
                        previous / "references.json" if name in ("base", "laser") else old_source
                    ),
                }
        checks[f"{formulation}_layer27_selected_checkpoint"] = (
            raw["checkpoint_lineage"][1]["sha256"]
            == old["checkpoint_sha256"]["best-fitting-gates.pt"]
        )
        artifacts[formulation] = {
            "combined": raw["combined_checkpoint"],
            "sources": raw["checkpoint_lineage"],
            "target_manifest": raw["target_manifest"],
            "raw_report": str(source),
            "raw_report_sha256": ge.file_digest(source),
            "raw_fidelity": str(source.parent / "fidelity.json"),
            "raw_fidelity_sha256": raw["numerical_controls"]["raw_sha256"],
        }
    if not all(checks.values()):
        raise AssertionError("Reference verification failed")
    comparison = {}
    deltas = {}
    for name, partitions in scores.items():
        comparison[name] = {}
        for partition, result in partitions.items():
            metrics = result["metrics"]
            comparison[name][partition] = {
                "CE": metrics[METRICS[0]],
                "accuracy": metrics[METRICS[1]],
                "correct": result["correct"],
                "examples": metrics["examples"],
                "answer_tokens": metrics["answer_tokens"],
            }
            if metrics["examples"] != (10518 if partition == "fitting" else 2631):
                raise ValueError("Incomplete coverage")
    for formulation in ("independent", "cutoff"):
        deltas[formulation] = {}
        for partition in ("fitting", "validation"):
            pair = comparison[f"{formulation}_pair"][partition]
            singles = {
                name: comparison[f"{formulation}_{name}"][partition]
                for name in ("layer26", "layer27")
            }
            deltas[formulation][partition] = {
                "vs_each_single": {
                    name: {
                        "CE": pair["CE"] - single["CE"],
                        "accuracy_percentage_points": 100 * (pair["accuracy"] - single["accuracy"]),
                        "correct": pair["correct"] - single["correct"],
                    }
                    for name, single in singles.items()
                },
                "vs_better_single_per_metric": {
                    "CE": pair["CE"] - min(s["CE"] for s in singles.values()),
                    "accuracy_percentage_points": 100
                    * (pair["accuracy"] - max(s["accuracy"] for s in singles.values())),
                    "correct": pair["correct"] - max(s["correct"] for s in singles.values()),
                },
            }
    write_json(
        args.output / "comparison.json",
        {"scores": comparison, "deltas_pair_minus_single": deltas, "reuse_checks": checks},
    )
    write_json(
        args.output / "artifacts.json",
        {
            "root": str(args.root),
            "model": index["model"],
            "formulations": artifacts,
            "reused_references": provenance,
            "upstream_index_sha256": ge.file_digest(previous / "artifacts.json"),
            "canonical_digest_method": "SHA256 of sorted-key compact JSON, allow_nan=False",
            "lossless_archives": archive,
            "reporting_source_sha256": ge.file_digest(__file__),
        },
    )
    labels = {
        "base": "Base",
        "laser": "LASER: layer27 up_proj, 80% retained",
        "independent_layer26": "Independent: layer26 only",
        "independent_layer27": "Independent: layer27 only",
        "independent_pair": "Independent: both",
        "cutoff_layer26": "Cutoff: layer26 only",
        "cutoff_layer27": "Cutoff: layer27 only",
        "cutoff_pair": "Cutoff: both",
    }
    colors = [
        "#999999",
        "#555555",
        "#9ecae1",
        "#4292c6",
        "#08519c",
        "#fdae6b",
        "#f16913",
        "#a63603",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=True, layout="constrained")
    for row, partition in enumerate(("fitting", "validation")):
        for column, (metric, scale, title) in enumerate(
            (("CE", 1, "Answer CE (lower is better)"), ("accuracy", 100, "Accuracy (%)"))
        ):
            ax = axes[row, column]
            values = [comparison[name][partition][metric] * scale for name in labels]
            bars = ax.barh(list(labels.values()), values, color=colors)
            ax.bar_label(bars, fmt="%.3f" if metric == "CE" else "%.2f", padding=3, fontsize=8)
            ax.set_xlim(0, max(values) * 1.14)
            ax.set_title(f"{partition.capitalize()}: {title}")
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
    axes[0, 0].invert_yaxis()
    for extension in ("png", "pdf"):
        fig.savefig(args.output / f"comparison.{extension}", dpi=180)
    plt.close(fig)
    lines = [
        "# Composition without retraining",
        "",
        (
            f"The independent pair reaches **{comparison['independent_pair']['validation']['correct']}"
            f"/2631 ({100 * comparison['independent_pair']['validation']['accuracy']:.2f}%)** "
            "validation accuracy; the cutoff pair reaches "
            f"**{comparison['cutoff_pair']['validation']['correct']}/2631 "
            f"({100 * comparison['cutoff_pair']['validation']['accuracy']:.2f}%)**."
        ),
        (
            "Both pairs improve validation answer CE and generation accuracy over either "
            "constituent single intervention. Composition reinforces these fixed interventions "
            "on this partition, with no adaptation."
            if all(
                deltas[f]["validation"]["vs_better_single_per_metric"]["CE"] < 0
                and deltas[f]["validation"]["vs_better_single_per_metric"][
                    "accuracy_percentage_points"
                ]
                > 0
                for f in ("independent", "cutoff")
            )
            else "Composition has metric-dependent effects; the exact deltas below "
            "separate loss from generation accuracy."
        ),
        (
            "The cutoff pair still trails the original LASER accuracy winner."
            if comparison["cutoff_pair"]["validation"]["accuracy"]
            < comparison["laser"]["validation"]["accuracy"]
            else "The cutoff pair matches or exceeds the original LASER reference accuracy."
        ),
        "",
        "The fixed fitting-selected interventions are installed together at zero-based",
        "layer26 `down_proj` and layer27 `up_proj`, preserving their saved FP32 factors,",
        "gate parameters and cutoff temperatures. No optimizer updates, hardening,",
        "checkpoint-pair selection or reserved-test scoring occur.",
        "",
        "| Intervention | Fitting CE | Fitting correct / 10518 | Validation CE | Validation correct / 2631 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, label in labels.items():
        fitting, validation = (comparison[name][p] for p in ("fitting", "validation"))
        lines.append(
            f"| {label} | {fitting['CE']:.6f} | {fitting['correct']} "
            f"({100 * fitting['accuracy']:.2f}%) | {validation['CE']:.6f} | "
            f"{validation['correct']} ({100 * validation['accuracy']:.2f}%) |"
        )
    lines += [
        "",
        "The original LASER accuracy winner is layer27 `up_proj` retaining 80% of",
        "singular components (hard rank 819), not a learned cutoff or a two-matrix intervention.",
        "",
        "![Fitting and validation loss and accuracy](comparison.png)",
        "",
        "## Interaction",
        "",
    ]
    for formulation in ("independent", "cutoff"):
        for partition in ("fitting", "validation"):
            delta = deltas[formulation][partition]["vs_better_single_per_metric"]
            lines.append(
                f"- {formulation.capitalize()}, {partition}: pair minus the better single "
                f"is {delta['CE']:+.6f} CE nats/token and "
                f"{delta['accuracy_percentage_points']:+.3f} accuracy percentage points "
                f"({delta['correct']:+d} correct). The better single is chosen separately "
                "for each metric."
            )
    lines += [
        "",
        "These comparisons describe composition of exactly these two fitted states;",
        "they do not establish semantic component roles or additive accuracy gains.",
        "Validation facts were excluded from gate fitting but were included in the",
        "historical LASER matrix-selection calibration pool. This reused validation",
        "partition is not an untouched confirmation. The reserved final test is unscored.",
        "A negative interaction is a scientific result; no tuning follows here.",
        "",
        "## Verification and provenance",
        "",
        "Both complete fitting and validation evaluations repeat exactly after saving",
        "and reloading the combined checkpoint: per-example answer NLL, completions and",
        "correctness agree. Removing either installed target and restoring its original",
        "dense module exactly reproduces the separately loaded remaining intervention",
        "on all 24 saved fitting diagnostics. The removed gated module is then restored;",
        "its combined predictions match a fresh combined reload. These removal checks",
        "do not substitute an all-open factorization for the original dense module.",
        "",
        "Each pair contains exactly the two intended targets. Complete checkpoint",
        "state equality preserves factors, gate logits, temperatures and provenance;",
        "only gate parameters have trainability flags, and no optimizer is created.",
        "Frozen-state digests agree through scoring/reload and the complete original",
        "backbone, frozen flags and ungated module structure are restored afterward.",
        "",
        "All-open source-repeat, dense-SVD and factorized controls retain their",
        "original strict thresholds and flags. Scientific acceptance is separate and",
        "uses the established numerical policy: exact source repeat, valid weight",
        "reconstruction, relative output errors, answer-CE effects and greedy outputs.",
    ]
    for formulation, raw in reports.items():
        numerical = raw["numerical_controls"]
        strict = sum(v["strict_failures"] for v in numerical["summaries"].values())
        lines.append(
            f"{formulation.capitalize()}: {strict} strict elementwise failures remain; "
            f"maximum diagnostic answer-CE effect is "
            f"{numerical['max_answer_CE_error']:.8g} nats/token, with unchanged "
            "greedy completions. All scientific acceptance controls pass."
        )
    lines += [
        "",
        "The layer26 independent checkpoint is ticket011 Run3 `run03-lr03`, step 1000;",
        "the layer26 learned cutoff is approximately 513.72. Layer27 independent selects",
        "step 1000 and cutoff selects step 200 (1015.426758, temperature 32). Selection",
        "uses fitting loss, including earliest tie-breaking; no validation-selected",
        "alternative is substituted. Exact gate vectors and manifests are retained",
        "in the per-formulation reports. Full checkpoint byte hashes, source identities",
        "and factor hashes are in the artifact index and those reports.",
        "",
        "Base, the original LASER reference and layer27 single measurements reuse",
        "ticket013 evidence only after matching model/revision, ordered coverage,",
        "dataset/manifest hashes, scorer/entry hashes, software, tokenization, batch",
        "size and FP32/eager/deterministic/TF32-off settings. Reused row-file hashes",
        "are checked. Layer26 singles are freshly scored, including fitting generation",
        "accuracy missing from the historical cutoff report.",
        "",
        "Every scored configuration covers exactly 10,518 fitting prompts/10,662",
        "answer tokens and 2,631 validation prompts/2,640 answer tokens. Greedy completion",
        "matching uses up to 10 new tokens and answer-only CE through the shared scorer.",
        "",
        "[Exact metrics and all deltas](comparison.json) ·",
        "[Independent evidence](independent.json) · [Cutoff evidence](cutoff.json) ·",
        "[Artifacts, hashes and reuse checks](artifacts.json)",
        "",
        "## Compute and reproduction",
        "",
    ]
    for formulation, raw in reports.items():
        lines.append(
            f"- {formulation.capitalize()}: {raw['elapsed_seconds']:.2f} seconds; "
            f"peak allocated {raw['peak_allocated_bytes'] / 2**30:.3f} GiB, "
            f"reserved {raw['peak_reserved_bytes'] / 2**30:.3f} GiB."
        )
    lines += [
        "",
        "One process runs per physical GPU: independent on 0, cutoff on 1. Times",
        "include loading, diagnostics, full scoring/reload and verification; they",
        "are process wall times, not kernel time. Jobs overlap. No wall-clock cap",
        "or optimization budget applies to this fixed evaluation list.",
        "",
        "From `science-dl/final-project`, prepare the locked general `.venv` once",
        "with `uv sync --locked`; never synchronize it while jobs are running.",
        "The separate historical LASER environment is unused.",
        "",
        "```sh",
        f"export HF_HOME={index['persistent_inputs']['hf_home']}",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4",
        "# Choose a NEW output root; existing evidence must not be overwritten.",
        "export COMPOSITION_ROOT=/path/to/new/persistent/output",
        "CUDA_VISIBLE_DEVICES=0 uv run --locked --no-sync python \\",
        "  experiments/gates/task-learning/combine_interventions.py \\",
        "  --artifact-index experiments/gates/task-learning/second-matrix/artifacts.json \\",
        '  --formulation independent --output "$COMPOSITION_ROOT/independent" &',
        "CUDA_VISIBLE_DEVICES=1 uv run --locked --no-sync python \\",
        "  experiments/gates/task-learning/combine_interventions.py \\",
        "  --artifact-index experiments/gates/task-learning/second-matrix/artifacts.json \\",
        '  --formulation cutoff --output "$COMPOSITION_ROOT/cutoff" &',
        "wait",
        "CUDA_VISIBLE_DEVICES='' uv run --locked --no-sync python \\",
        "  experiments/gates/task-learning/report_composition.py \\",
        '  --root "$COMPOSITION_ROOT" --output /path/to/new/report',
        "```",
        "",
        f"Persistent artifacts: `{args.root}`. Large checkpoints, cached model/data",
        "and raw predictions remain outside Git. The exact saved combined artifacts",
        "provide the unchanged-pair reference for ticket015; no ticket015 run is started.",
    ]
    (args.output / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
