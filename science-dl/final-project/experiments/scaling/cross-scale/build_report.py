"""Compare archived Qwen3 adaptation and transfer results across three sizes.

Read hash-bound aggregate cells, native-fit summaries and scalar training
metadata. Preserve each result's own controls and paired intervals, verify
common semantic assessment identities, and render the predeclared descriptive
cross-scale tables and figures. This report performs no model evaluation,
checkpoint loading, resampling, fitting or gate-direction analysis. Input
archives and unknown cost components retain their original scopes.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIZES = ("0.6B", "1.7B", "4B")
FAMILIES = ("independent", "cutoff", "lora")
TASKS = (
    "counterfact",
    "hotpotqa",
    "fever",
    "bios_gender",
    "bios_profession",
    "epistemic",
    "wikidataqa",
    "truthfulqa",
)
LABELS = ("CF", "Hotpot", "FEVER", "Bios G", "Bios P", "Epistemic", "Wiki", "Truthful")
COLORS = {"independent": "#0072B2", "cutoff": "#D55E00", "lora": "#009E73"}
SEEN = {}


def checked(ref):
    path = Path(ref["path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError(f"Input changed: {path}")
    SEEN[str(path)] = ref
    return data


def obj(ref):
    return json.loads(checked(ref))


def rows(ref):
    return [json.loads(line) for line in checked(ref).splitlines() if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_rows(path, values):
    path.write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in values))


def mean(values):
    values = list(values)
    if not values or any(x is None for x in values):
        return None
    return math.fsum(values) / len(values)


def total_count(config):
    h, layers = config["hidden_size"], config["num_hidden_layers"]
    q = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    assert config["tie_word_embeddings"] and not config["attention_bias"]
    return (
        config["vocab_size"] * h
        + layers
        * (
            h * (q + 2 * kv)
            + q * h
            + 3 * h * config["intermediate_size"]
            + 2 * h
            + 2 * config["head_dim"]
        )
        + h
    )


def save_figure(fig, output, name):
    fig.savefig(output / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def heatmaps(output, all_cells, field, name, limits, percent=True):
    fig, axes = plt.subplots(3, 3, figsize=(15, 13), layout="constrained")
    image = None
    for i, size in enumerate(SIZES):
        for j, family in enumerate(FAMILIES):
            ax = axes[i, j]
            selected = {
                (x["source"], x["destination"]): x
                for x in all_cells
                if x["size"] == size and x["family"] == family
            }
            values = [selected[a, z][field] for a in TASKS for z in TASKS]
            ax.set_title(f"{size} · {family}")
            if all(v is None for v in values):
                ax.text(
                    0.5,
                    0.5,
                    "Unmeasured LoRA initialization",
                    ha="center",
                    va="center",
                    wrap=True,
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
                continue
            assert all(v is not None for v in values)
            mat = np.asarray(values).reshape(8, 8) * (100 if percent else 1)
            image = ax.imshow(mat, vmin=limits[0], vmax=limits[1], cmap="RdBu")
            ax.set_xticks(range(8), LABELS, rotation=45, ha="right")
            ax.set_yticks(range(8), LABELS)
            for a in range(8):
                for z in range(8):
                    ax.text(
                        z,
                        a,
                        f"{mat[a, z]:.1f}",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="white" if abs(mat[a, z]) > 0.65 * limits[1] else "black",
                    )
            if j == 0:
                ax.set_ylabel("Fitting source")
            if i == 2:
                ax.set_xlabel("Common-transfer destination")
    fig.colorbar(image, ax=axes, shrink=0.6, label="Percentage-point change; common scale")
    fig.suptitle("Selected − own-scope " + ("base" if field == "delta_base" else "initialization"))
    save_figure(fig, output, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError("Fresh output directory required")
    inputs = obj({"path": args.inputs, "sha256": args.inputs_sha256})
    supplement = obj(inputs["bridge_preparation_counts"])
    preparation_rows = {row["size"]: row for row in supplement["rows"]}
    tuning = obj(inputs["tuning_qualification_cost_ledger"])
    for record in tuning["unique_native_report_records"]:
        native = obj(record["report"])
        assert native["elapsed_seconds"] == record["driver_elapsed_seconds"]
        assert native["status"] == record["status"]
        assert native["job"]["id"] == record["job"]
        assert native["job"]["formulation"] == record["method"]
        assert native["plan"] == record["native_plan_identity"]
    for group in tuning["summary"]:
        included = [
            r
            for r in tuning["unique_native_report_records"]
            if r["size"] == group["size"] and r["stage"] == group["stage"]
        ]
        assert len(included) == group["recorded_reports"]
        assert (
            math.fsum(
                r["driver_elapsed_seconds"]
                for r in included
                if r["driver_elapsed_seconds"] is not None
            )
            == group["known_driver_seconds"]
        )
        assert sum(r["status"] == "completed" for r in included) == group["completed_reports"]

    cells, own, budgets, costs, identities = [], [], [], [], []
    native_costs = {}
    bridges = []
    for size in SIZES:
        refs = inputs["sizes"][size]
        native = obj(refs["own_comparisons"]) if size != "0.6B" else rows(refs["own_comparisons"])
        own_records = native["completed"] if size != "0.6B" else native
        bridge = obj(refs["numerical_bridge"])
        assert bridge["accepted_roundoff"] is True
        bridges.append(
            {
                "size": size,
                "source": refs["numerical_bridge"],
                **{
                    k: bridge[k]
                    for k in (
                        "accepted_roundoff",
                        "scope",
                        "checks",
                        "raw_diagnostic_checks",
                        "raw_diagnostic_accepted",
                        "original_comparison_checks",
                        "direct_numerical_floors",
                        "direct_task_CE_effects",
                        "strict_diagnostic_policy",
                        "policy",
                        "limits",
                    )
                    if k in bridge
                },
            }
        )
        grid = rows(refs["transfer_cells"])
        original_macros = rows(refs["transfer_macros"])
        transfer = obj(refs["transfer_summary"])
        assert len(grid) == 192 and len(own_records) == 24 and len(original_macros) == 24
        assert {(c["family"], c["source"], c["destination"]) for c in grid} == {
            (f, a, z) for f in FAMILIES for a in TASKS for z in TASKS
        }
        for c in grid:
            assert math.isclose(c["score"] - c["base"], c["delta_base"], abs_tol=1e-14)
            if c["initial"] is None:
                assert c["delta_initial"] is None and c["paired_initial"] is None
            else:
                assert math.isclose(c["score"] - c["initial"], c["delta_initial"], abs_tol=1e-14)
            identities.append(
                {
                    "kind": "transfer",
                    "size": size,
                    "family": c["family"],
                    "task": c["destination"],
                    "identity": c["identity"],
                }
            )
            cells.append({"size": size, **c})
        for macro in original_macros:
            source = [
                c for c in grid if c["family"] == macro["family"] and c["source"] == macro["source"]
            ]
            assert len(source) == 8
            for key in ("score", "base", "initial", "delta_base", "delta_initial"):
                calculated = mean(c[key] for c in source)
                assert calculated == macro[key] or (
                    calculated is not None
                    and macro[key] is not None
                    and math.isclose(calculated, macro[key], rel_tol=0, abs_tol=1e-13)
                )
        if size == "0.6B":
            config = obj(refs["config"])
            counts = {f: transfer["overview"][f]["parameters"] for f in FAMILIES}
            total = total_count(config)
            historical = obj(refs["historical_costs"])
            native_costs[size] = {
                "completed_fit_driver_seconds": math.fsum(
                    x["driver_elapsed_seconds"] for x in own_records
                ),
                "lora_lr_pilots_driver_seconds": historical["lora"]["lr_pilots"][
                    "driver_seconds_sum"
                ],
                "other_tuning_driver_seconds": None,
                "gate_tuning_scope": "Historical fixed LR0.3; task-specific LoRA pilot grids. Prior gate procedure-development cost separate.",
                "complete_campaign_GPU_hours": None,
            }
            factor = {
                "factor_preparation_seconds": preparation_rows[size][
                    "factor_preparation_elapsed_seconds_recorded"
                ],
                "factor_storage_bytes": preparation_rows[size]["factor_storage_bytes_recorded"],
                "factor_cost_scope": preparation_rows[size]["factor_cost_scope"],
            }
        else:
            model = obj(refs["model_manifest"])
            config = obj(refs["factor_metadata"])["config"]
            count = obj(refs["model_counts"])
            total = count["total_parameters"]
            assert total == total_count(config)
            counts = {
                "independent": count["independent_parameters"],
                "cutoff": count["cutoff_parameters"],
                "lora": count["rank_one_lora_parameters"],
            }
            prep = obj(refs["factor_preparation"])
            factor = {
                "factor_preparation_seconds": prep["elapsed_this_invocation_seconds"],
                "factor_storage_bytes": sum(
                    Path(r["path"]).stat().st_size for r in model["factors"].values()
                ),
                "factor_cost_scope": "Exact used FP64-SVD→FP32-factor preparation invocation time only; other invocations/download/failed preparation excluded or unknown. Storage is current stat size, no content rehash.",
            }
            native_costs[size] = {
                "native_collector_cost": native["cost"],
                "lr_pilots_driver_seconds": None,
                "fit_qualification_driver_seconds": None,
                "complete_campaign_GPU_hours": None,
                "cost_scope": "Native included fitting/retry/corrective intervals only; pilot/qualification and unknown proof timings excluded. A collector zero for absent qualification refs is not zero campaign qualification cost.",
            }
        preparation = preparation_rows[size]
        assert total == preparation["total_parameters"]
        assert counts == {
            "independent": preparation["trainable_parameters"]["independent"],
            "cutoff": preparation["trainable_parameters"]["cutoff"],
            "lora": preparation["trainable_parameters"]["rank1_all_MLP_LoRA"],
        }
        assert factor["factor_storage_bytes"] == preparation["factor_storage_bytes_recorded"]
        assert (
            factor["factor_preparation_seconds"]
            == preparation["factor_preparation_elapsed_seconds_recorded"]
        )
        factor.update(
            factor_cost_scope=preparation["factor_cost_scope"],
            sum_per_matrix_factor_preparation_seconds=preparation[
                "sum_per_matrix_factor_preparation_seconds"
            ],
            inherited_or_failed_preparation_cost_seconds=preparation[
                "inherited_or_failed_preparation_cost_seconds"
            ],
            factor_cost_source=preparation["factor_cost_source"],
        )
        assert counts == {f: transfer["overview"][f]["parameters"] for f in FAMILIES}
        for rec in own_records:
            family, task = rec["formulation"], rec["task"]
            metadata = refs["fit_metadata"][family + "/" + task]
            report, run = obj(metadata["native_report"]), obj(metadata["run_metadata"])
            assessment = report["selected_assessment"][
                "truthfulqa_mc2" if task == "truthfulqa" else task
            ]
            identities.append(
                {
                    "kind": "own_native",
                    "size": size,
                    "family": family,
                    "task": task,
                    "identity": assessment["identity"],
                }
            )
            assert rec["selected"]["primary_score"] == assessment["metrics"]["primary_score"]
            selected_step = rec["selection"]["step"]
            selected_examples = 0 if selected_step == 0 else None
            if metadata["training_history"] is not None:
                history = rows(metadata["training_history"])
                matches = [
                    h["train/examples_seen"]
                    for h in history
                    if h.get("train/step") == selected_step and "train/examples_seen" in h
                ]
                if matches:
                    assert len(set(matches)) == 1
                    selected_examples = matches[0]
            own.append(
                {
                    "size": size,
                    "family": family,
                    "task": task,
                    "base": rec["base"],
                    "initial": rec["initial"],
                    "selected": rec["selected"],
                    "delta_base": rec["selected_minus_base"],
                    "delta_initial": rec["selected_minus_initial"],
                    "paired_uncertainty": rec["paired_uncertainty"],
                    "selection": rec["selection"],
                    "native_report": rec["report"],
                    "assessment_identity": assessment["identity"],
                    "training_config": run["config"],
                    "software": run["software"],
                    "numerics": run["numerics"],
                    "fitting_identity": run["metadata"]["task_identity"]["fitting"],
                    "exposure": rec["exposure"],
                    "selected_examples": selected_examples,
                    "final_steps": rec["steps"],
                    "ceiling": rec["ceiling"],
                    "hardware": rec["hardware"],
                    "training_peak_allocated_bytes": rec["training_peak_allocated_bytes"],
                    "driver_elapsed_seconds": rec["driver_elapsed_seconds"],
                    "portable_replay": rec.get("portable_replay"),
                    "raw_status": report["status"],
                    "raw_checks": report["checks"],
                    "linked_acceptance": rec.get("linked_acceptance"),
                }
            )
        if size in ("1.7B", "4B"):
            measured = {g["stage"]: g for g in tuning["summary"] if g["size"] == size}
            native_costs[size].update(
                lr_pilots_driver_seconds=measured["pilot"]["known_driver_seconds"],
                fit_qualification_driver_seconds=measured["fit_qualification"][
                    "known_driver_seconds"
                ],
                pilot_qualification_partial_coverage=measured,
                pilot_qualification_cost_source=inputs["tuning_qualification_cost_ledger"],
                cost_scope="Original fit collector intervals retain their own exclusions. The separately reported pilot/qualification ledger includes known native driver intervals and incomplete attempts, counted once by report path. No-report or unreported attempts and complete campaign/GPU-kernel/allocated hours remain unknown.",
            )
        for family in FAMILIES:
            selected = [x for x in own if x["size"] == size and x["family"] == family]
            budgets.append(
                {
                    "size": size,
                    "family": family,
                    "total_parameters": total,
                    "trainable_parameters": counts[family],
                    "placement": "all three MLP projections",
                    "layers": config["num_hidden_layers"],
                    "target_matrices": 3 * config["num_hidden_layers"],
                    "learning_rates": sorted(
                        {x["training_config"]["learning_rate"] for x in selected}
                    ),
                    "selected_examples": None
                    if any(x["selected_examples"] is None for x in selected)
                    else sum(x["selected_examples"] for x in selected),
                    "final_committed_examples": sum(
                        x["exposure"]["committed_examples"] for x in selected
                    ),
                    "final_answer_tokens": sum(x["exposure"]["answer_tokens"] for x in selected),
                    "final_input_tokens": sum(x["exposure"]["input_tokens"] for x in selected),
                    "completed_fit_driver_seconds": math.fsum(
                        x["driver_elapsed_seconds"] for x in selected
                    ),
                    "hardware": sorted({x["hardware"]["name"] for x in selected}),
                    "max_reported_training_peak_allocated_bytes": max(
                        x["training_peak_allocated_bytes"] for x in selected
                    ),
                    "training_precision": "FP32/eager; exact recorded numerics and software in per-fit metadata",
                    "checkpoint_initialization_seeds": sorted(
                        {x["training_config"]["initialization_seed"] for x in selected}
                    ),
                    **factor,
                }
            )
        costs.append(
            {
                "size": size,
                "native_fitting": native_costs[size],
                "transfer_model_driver_seconds": transfer["total_process_seconds"],
                "transfer_qualification_driver_seconds": transfer["qualification_process_seconds"],
                "transfer_cost_note": "Summed measured model-job wall durations including loading/scoring/checks, not isolated GPU kernels or allocated-device hours. Running worker peaks not reset per job.",
            }
        )
    # Exact identities are checked separately for native-reference and common-transfer roles.
    identity_checks = []
    for kind in ("transfer", "own_native"):
        for task in TASKS:
            entries = [x for x in identities if x["kind"] == kind and x["task"] == task]
            keys = (
                "manifest_identity_sha256",
                "task",
                "role",
                "evaluation_variant",
                "protocol_sha256",
                "common_transfer_assessment",
                "supervised_ids_sha256",
                "evaluation_ids_sha256",
            )
            signatures = {tuple(x["identity"][k] for k in keys) for x in entries}
            if len(signatures) != 1:
                raise ValueError(f"Cross-size semantic assessment identity mismatch: {kind}/{task}")
            identity_checks.append(
                {
                    "kind": kind,
                    "task": task,
                    "records": len(entries),
                    "identity": entries[0]["identity"],
                    "match": True,
                }
            )
    overview, sources, worst = [], [], []
    for size in SIZES:
        for family in FAMILIES:
            selected = [c for c in cells if c["size"] == size and c["family"] == family]
            off = [c for c in selected if c["source"] != c["destination"]]
            native = [x for x in own if x["size"] == size and x["family"] == family]
            assert len(off) == 56 and len(native) == 8
            overview.append(
                {
                    "size": size,
                    "family": family,
                    "own_native_base": mean(x["base"]["primary_score"] for x in native),
                    "own_native_initial": mean(x["initial"]["primary_score"] for x in native),
                    "own_native_selected": mean(x["selected"]["primary_score"] for x in native),
                    "own_native_delta_base": mean(x["delta_base"] for x in native),
                    "own_native_delta_initial": mean(x["delta_initial"] for x in native),
                    "common_transfer_diagonal_delta_base": mean(
                        c["delta_base"] for c in selected if c["source"] == c["destination"]
                    ),
                    "off_diagonal_delta_base": mean(c["delta_base"] for c in off),
                    "off_diagonal_delta_initial": mean(c["delta_initial"] for c in off),
                    "worst_off_diagonal_delta_base": min(c["delta_base"] for c in off),
                    "off_diagonal_negative_cells": sum(c["delta_base"] < 0 for c in off),
                    "off_diagonal_below_minus10pp_cells": sum(c["delta_base"] < -0.1 for c in off),
                    "macro_uncertainty": None,
                }
            )
            for task in TASKS:
                row = [c for c in off if c["source"] == task]
                sources.append(
                    {
                        "size": size,
                        "family": family,
                        "source": task,
                        "off_diagonal_cells": 7,
                        "off_diagonal_delta_base": mean(c["delta_base"] for c in row),
                        "off_diagonal_delta_initial": mean(c["delta_initial"] for c in row),
                        "worst_delta_base": min(c["delta_base"] for c in row),
                    }
                )
            for c in sorted(off, key=lambda c: (c["delta_base"], c["source"], c["destination"]))[
                :5
            ]:
                worst.append(
                    {
                        k: c[k]
                        for k in (
                            "size",
                            "family",
                            "source",
                            "destination",
                            "delta_base",
                            "delta_initial",
                            "paired_base",
                            "paired_initial",
                        )
                    }
                )
    output.mkdir(parents=True)
    for name, data in [
        ("cells.jsonl", cells),
        ("own-task.jsonl", own),
        ("per-source.jsonl", sources),
        ("worst-regressions.jsonl", worst),
        ("parameter-exposure-cost.jsonl", budgets),
    ]:
        write_rows(output / name, data)
    write_json(output / "overview.json", overview)
    write_json(output / "identity-checks.json", identity_checks)
    write_json(output / "cost-scope.json", costs)
    write_json(
        output / "tuning-costs.json",
        {
            "source": inputs["tuning_qualification_cost_ledger"],
            "summary": tuning["summary"],
            "coverage": tuning["coverage"],
            "deduplication": tuning["deduplication"],
            "unknown_costs": tuning["unknown_costs"],
            "unstarted_1_7B_candidates_omitted": 48,
        },
    )
    write_rows(
        output / "tuning-costs.jsonl",
        [
            {
                k: r[k]
                for k in (
                    "report",
                    "size",
                    "stage",
                    "job",
                    "method",
                    "status",
                    "driver_elapsed_seconds",
                    "main_update_seconds",
                    "main_optimizer_updates",
                    "failed_checks",
                    "error",
                    "hardware",
                )
            }
            for r in tuning["unique_native_report_records"]
        ],
    )

    write_json(output / "precision-bridge.json", bridges)
    (output / "bridge-preparation-source.json").write_bytes(
        checked(inputs["bridge_preparation_counts"])
    )
    (output / "bridge-preparation.csv").write_bytes(checked(inputs["bridge_preparation_csv"]))
    table = [
        "# Per-task native reference assessments",
        "",
        "Scores are percentages; deltas and inherited paired intervals are percentage points. Each row uses its own native controls. These are not the common-transfer diagonals.",
        "",
        "| Size | Method | Task | Base | Initial | Selected | Δ base | Δ initial | Base headroom | Selected step | Selected examples | Final examples |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in own:
        table.append(
            f"| {v['size']} | {v['family']} | {v['task']} | {100 * v['base']['primary_score']:.3f} | {100 * v['initial']['primary_score']:.3f} | {100 * v['selected']['primary_score']:.3f} | {100 * v['delta_base']:+.3f} | {100 * v['delta_initial']:+.3f} | {100 * (1 - v['base']['primary_score']):.3f} | {v['selection']['step']} | {v['selected_examples']} | {v['exposure']['committed_examples']} |"
        )
    (output / "own-task.md").write_text("\n".join(table) + "\n")
    table = [
        "# Per-source common-transfer summaries",
        "",
        "All-task macros have eight destinations; off-task means have seven. Scores/deltas are percentages/percentage points. Missing initialization contrasts remain N/A.",
        "",
        "| Size | Method | Source | All-task selected | All-task Δ base | Off-task Δ base | Off-task Δ initial | Worst Δ base |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for v in sources:
        row = [
            c
            for c in cells
            if c["size"] == v["size"] and c["family"] == v["family"] and c["source"] == v["source"]
        ]
        initial = (
            "N/A"
            if v["off_diagonal_delta_initial"] is None
            else f"{100 * v['off_diagonal_delta_initial']:+.3f}"
        )
        table.append(
            f"| {v['size']} | {v['family']} | {v['source']} | {100 * mean(c['score'] for c in row):.3f} | {100 * mean(c['delta_base'] for c in row):+.3f} | {100 * v['off_diagonal_delta_base']:+.3f} | {initial} | {100 * v['worst_delta_base']:+.3f} |"
        )
    (output / "per-source.md").write_text("\n".join(table) + "\n")
    table = [
        "# Worst off-diagonal regressions",
        "",
        "Five lowest selected-minus-own-base cells for each size/method, with inherited conditional paired destination-group intervals (pp). This table does not rank or reselect checkpoints.",
        "",
        "| Size | Method | Source → destination | Δ base | Paired 95% interval | Groups |",
        "|---|---|---|---:|---|---:|",
    ]
    for v in worst:
        ci = v["paired_base"]["ci95"]
        table.append(
            f"| {v['size']} | {v['family']} | {v['source']} → {v['destination']} | {100 * v['delta_base']:+.3f} | [{100 * ci[0]:+.3f}, {100 * ci[1]:+.3f}] | {v['paired_base']['groups']} |"
        )
    (output / "worst-regressions.md").write_text("\n".join(table) + "\n")
    table = [
        "# Parameter, exposure and compute disclosures",
        "",
        "Exact model counts follow the pinned Qwen3 configuration and match actual counted 1.7B/4B metadata. All methods target the same three MLP projections per layer. LoRA rank one is not parameter matched. Selected examples come from the scalar history at the actual selected step, including exact zero for selected step zero. Final exposure includes later training before stopping.",
        "",
        "| Size | Method | Total parameters | Trainable | LR | Selected examples | Final examples | Fit driver seconds | Max recorded training peak GiB |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for v in budgets:
        table.append(
            f"| {v['size']} | {v['family']} | {v['total_parameters']:,} | {v['trainable_parameters']:,} | {v['learning_rates']} | {v['selected_examples']:,} | {v['final_committed_examples']:,} | {v['completed_fit_driver_seconds']:.3f} | {v['max_reported_training_peak_allocated_bytes'] / 2**30:.3f} |"
        )
    table += [
        "",
        "| Size | Transfer model-driver seconds | Transfer qualifications seconds | Used-factor bytes | Preparation invocation seconds |",
        "|---|---:|---:|---:|---:|",
    ]
    for v in costs:
        budget = next(z for z in budgets if z["size"] == v["size"])
        table.append(
            f"| {v['size']} | {v['transfer_model_driver_seconds']:.3f} | {v['transfer_qualification_driver_seconds']:.3f} | {budget['factor_storage_bytes']} | {budget['factor_preparation_seconds']} |"
        )
    table += [
        "",
        "Historical 0.6B LoRA pilots: 32,389.597290931735 driver seconds across 24 task-specific candidates, 1,023 main optimizer updates; not total historical tuning cost. Larger model known pilot and fitting-qualification intervals are consolidated in tuning-costs.md with partial coverage, failures and exclusions; truly missing durations remain null. In particular, zero qualification seconds in a full-fit collector with no qualification references means excluded/uncollected, not zero campaign cost. Original failed/retry/corrective intervals and unknown proof timing remain in cost-scope.json. Do not sum nested cost fields as disjoint components.",
        "",
        "Native fitting hardware includes RTX 3090, RTX 4090 and A100 80GB; 4B common-transfer scoring used RTX 3090/4090; exact host/UUID/runtime per fit is in own-task.jsonl. Per-fit software/numerics and 028 basis-specific precision bridge checks are retained in precision-bridge.json. Production uses FP32 factors and FP32/eager execution; larger bases use FP64 SVD cast to FP32 rather than the historical 0.6B FP32 factorization. These accepted roundoff controls are fixture-specific, not cross-scale model-state or CE equivalence. Original failed strict diagnostic flags stay visible and are distinct from scoped numerical acceptance.",
        "",
        "Training peaks reset by Trainer construction and final-phase values have a different scope; the maximum reported training peak is not whole-campaign memory. Transfer peaks accumulate within persistent workers and are upper bounds. Factor preparation seconds cover only the recorded used-basis invocation; earlier attempts/download are excluded or unknown. Historical 0.6B preparation records 1,409,630,208 factor bytes and 79.46740891225636 seconds for 82 new FP32 CUDA gesvd decompositions; two inherited factors were reused. Their inherited preparation cost remains null, so 79.467s is not total84-basis lifetime cost. No complete allocated-device GPU hours or FLOPs are inferred. Native driver seconds include loading, validation, assessment, state checks and recovery, not isolated optimizer/kernel time.",
    ]
    cost_table = [
        "# Known pilot and fitting-qualification costs",
        "",
        "These are recorded native driver intervals from known plan-declared reports, including incomplete attempts. They are a measured partial sum, not whole-campaign, allocated-device or GPU-kernel hours. Distinct report paths count once across cohort/method/resource declarations; optimizer windows overlap driver elapsed and are not added to it.",
        "",
        "| Size | Stage | Native reports | Completed | Incomplete/failed | Completed driver s | Incomplete/failed driver s | Known partial driver s |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in tuning["summary"]:
        cost_table.append(
            f"| {g['size']} | {g['stage']} | {g['recorded_reports']} | {g['completed_reports']} | {g['failed_or_incomplete_reports']} | {g['completed_driver_seconds']:.6f} | {g['failed_or_incomplete_driver_seconds']:.6f} | {g['known_driver_seconds']:.6f} |"
        )
    cost_table += [
        "",
        "| Size | Stage | Method | Reports | Completed | Incomplete/failed | Known partial driver s |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for g in tuning["summary"]:
        for method, v in g["by_method"].items():
            cost_table.append(
                f"| {g['size']} | {g['stage']} | {method} | {v['recorded_reports']} | {v['completed_reports']} | {v['failed_or_incomplete_reports']} | {v['known_driver_seconds']:.6f} |"
            )
    cost_table += [
        "",
        "The1.7B pilot total reproduces the established24-report disposition: 9CounterFact candidates and15 other observed candidates retained as descriptive crosschecks; 48 unstarted candidates were omitted under the owner revision. Unequal partial tuning exposure remains explicit. The4B completed grid has9CounterFact candidates,3permethod. These are separate from the24fresh full fits per size and transfer qualifications.",
        "",
        "The fitting-qualification ledger retains26 reports for1.7B (24completed and2incomplete) and8completed4B reports across the enumerated hardware/resource variants. The two incomplete1.7B attempts retain their raw status/checks/errors and635.9250137791969 combined recorded seconds; cost inclusion grants no scientific PASS. A zero failed-report subtotal means none recorded in that scoped group, not absence of unrecorded failures. Missing native reports, prelaunch/import failures and unknown durations are not zero-cost successes.",
        "",
        "tuning-costs.jsonl contains all67 exact report references and scalar cost/status records; tuning-costs.json binds the full known-plan ledger and exclusions. Fullfits, failed-fit replacements and linked corrective intervals stay separately scoped in cost-scope.json; transfer qualification, factor preparation, bridge/proof work and inherited costs are not silently folded into the tuning subtotal. No whole-project cost, pure kernel time, causal hardware speed comparison or allocated GPU hours is inferred.",
    ]
    (output / "tuning-costs.md").write_text("\n".join(cost_table) + "\n")
    table += [
        "",
        "## Known pilot and fitting-qualification intervals",
        "",
        "[The cost ledger](tuning-costs.md) now consolidates available larger-model native intervals with explicit completed/incomplete splits:1.7B pilots76,245.70658935094s and fitting qualifications19,046.30317532271s;4B pilots47,541.62788208434s and fitting qualifications13,751.639237814117s. These known partial sums are not complete campaign cost. Two incomplete1.7B qualifications contribute635.9250137791969s; raw failures are preserved. Unknown/no-report durations remain null. Transfer qualification and native fitting/corrective costs are separately scoped, and overlapping optimizer windows are not added.",
    ]
    table += [
        "",
        "## Bounded source/runtime bridge",
        "",
        "[The exact bridge/preparation source](bridge-preparation-source.json) and [compact table](bridge-preparation.csv) retain the accepted record references and caveats. The accepted old-versus-model-configured 0.6B source comparison uses one RTX4090, the same recorded PyTorch2.14.1+cu126/Transformers5.20.2/Python3.13.1 runtime, five fixture rows and 36 total diagnostic optimizer updates across three methods. The archived comparison records 6,698 checks for each gate method and 8,042 for LoRA, with maximum reported absolute error zero. This bounds source parity on those fixtures; it is not a new cross-version, cross-hardware or all-task precision equivalence result, and it authorizes no new evaluations. The three method counts agree with the independent exact configuration formula and recorded1.7B/4B counts. FP64 per-matrix times overlap preparation invocation time and must not be added to it. No inherited/failed-preparation or whole-campaign cost is invented.",
    ]
    (output / "compute.md").write_text("\n".join(table) + "\n")
    x = [0.6, 1.7, 4]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, key, title in zip(
        axes,
        ("own_native_delta_base", "off_diagonal_delta_base", "worst_off_diagonal_delta_base"),
        (
            "Own-task reference assessment",
            "Mean off-diagonal transfer (56 cells)",
            "Worst off-diagonal cell",
        ),
        strict=True,
    ):
        for family in FAMILIES:
            y = [
                100 * next(v[key] for v in overview if v["size"] == size and v["family"] == family)
                for size in SIZES
            ]
            ax.plot(x, y, marker="o", color=COLORS[family], label=family)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks(x, SIZES)
        ax.set_title(title)
        ax.set_xlabel("Qwen3 Base size; descriptive only")
        ax.set_ylabel("Selected − own base (pp)")
        ax.grid(alpha=0.2)
    axes[0].legend()
    save_figure(fig, output, "scaling-overview.png")
    limit = (
        math.ceil(
            max(
                abs(100 * c[k])
                for c in cells
                for k in ("delta_base", "delta_initial")
                if c[k] is not None
            )
            / 10
        )
        * 10
    )
    heatmaps(output, cells, "delta_base", "transfer-delta-base.png", (-limit, limit))
    heatmaps(output, cells, "delta_initial", "transfer-delta-initial.png", (-limit, limit))
    fig, axes = plt.subplots(3, 3, figsize=(15, 9), layout="constrained")
    for i, size in enumerate(SIZES):
        for j, family in enumerate(FAMILIES):
            ax = axes[i, j]
            selected = {a["task"]: a for a in own if a["size"] == size and a["family"] == family}
            matrix = np.asarray(
                [
                    [100 * selected[t][stage]["primary_score"] for t in TASKS]
                    for stage in ("base", "initial", "selected")
                ]
            )
            image = ax.imshow(matrix, vmin=0, vmax=100, cmap="viridis", aspect="auto")
            ax.set_yticks(range(3), ("Own base", "Own initial", "Selected"))
            ax.set_xticks(range(8), LABELS, rotation=45, ha="right")
            ax.set_title(f"{size} · {family}")
            for a in range(3):
                for z in range(8):
                    ax.text(
                        z,
                        a,
                        f"{matrix[a, z]:.1f}",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="white" if matrix[a, z] < 50 else "black",
                    )
    fig.colorbar(image, ax=axes, shrink=0.6, label="Native own-task primary score (%)")
    fig.suptitle(
        "Own-task controls, selected scores and ceiling/headroom (100% − base); no headroom ratios"
    )
    save_figure(fig, output, "own-task-scores.png")
    lines = [
        "# Cross-scale adaptation and interference",
        "",
        "**DO NOT MERGE — required verification failed.** Strict shared-baseline identity remains failed; own-scope/native paired comparisons preserve that failure. This aggregate proposal awaits independent arithmetic, identity and visual review, ROOT publication review (the actual 4B consumer output is independently accepted).",
        "",
        "| Size | Method | Own selected (%) | Own Δ base (pp) | Off-task Δ base (pp) | Worst off-task (pp) | Negative / 56 | Below −10 pp / 56 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in overview:
        lines.append(
            f"| {v['size']} | {v['family']} | {100 * v['own_native_selected']:.3f} | {100 * v['own_native_delta_base']:+.3f} | {100 * v['off_diagonal_delta_base']:+.3f} | {100 * v['worst_off_diagonal_delta_base']:+.3f} | {v['off_diagonal_negative_cells']} | {v['off_diagonal_below_minus10pp_cells']} |"
        )
    lines += [
        "",
        "![Own-task change, mean off-task change and worst regression](scaling-overview.png)",
        "",
        "Selected absolute own-task scores rise across these three sizes, but own-base improvements shrink for all three methods as baseline scores rise. Mean off-task changes become more negative across sizes for independent and cutoff gates; LoRA is closest to zero at 1.7B. Worst regressions remain method- and size-dependent, so averaging can hide severe individual damage. The −10 pp count is a descriptive display threshold, not a selection or significance criterion. Connections between the three sizes guide reading and fit no scaling law.",
        "",
        "Native own-task reference assessment and common-transfer diagonals have distinct semantic membership and are never substituted. Identity checks verify the common membership/protocol within each role across sizes; model-specific token counts remain separate. Each primary eight-task macro includes TruthfulQA MC2 once. MC1/pointwise are secondary. The 56-cell off-task average and each seven-destination per-source average use fixed full coverage.",
        "",
        "![Native scores and controls](own-task-scores.png)",
        "",
        "![Selected minus own-scope base; identical color limits for all sizes/methods](transfer-delta-base.png)",
        "",
        "![Selected minus initialization; missing LoRA controls remain unmeasured](transfer-delta-initial.png)",
        "",
        "LoRA transfer initialization is unmeasured at 1.7B and 4B. Historical 0.6B values retain their recorded controls. Native own-task LoRA initial values do not fill missing transfer controls. Step-zero fits remain untrained initialization controls; per-fit selection steps and exposures are retained in own-task.jsonl.",
        "",
        "The larger campaigns used one CounterFact-validation-selected LR per method after unequal partial pilot exposure. Historical 0.6B gates used fixed LR 0.3 and LoRA used task-specific three-rate pilot grids. This is unequal tuning access, not a controlled size-only comparison. Full fitting diagnostics at 0.6B and fixed128-row diagnostics for larger models differ; full fitting training and full selection roles remain separate from this CE diagnostic. Architecture, pretraining, exact parameter budgets, hardware, tokenizer, runtime and precision also confound causal size claims.",
        "",
        "Paired intervals in the cell and own-task archives are preserved without recomputation. They condition on fixed selected checkpoints and destination groups; heterogeneous tasks are not independent replicates. No macro confidence interval, seed-level significance or universal superiority claim is supplied. Historical assessment access and identity exclusions do not establish semantic/pretraining decontamination.",
        "",
        "## Source summaries and regressions",
        "",
        "[Per-source tables](per-source.md) and per-source.jsonl contain all72 source/method/size summaries. [Worst-regression tables](worst-regressions.md) retain the original conditional intervals. [Per-task controls and exposures](own-task.md) show baseline headroom without unstable ratios. worst-regressions.jsonl retains the five worst off-diagonal cells per method/size with original paired intervals. cells.jsonl retains every576 cell with its original immutable evidence references; own-task.jsonl retains all72 native comparisons, exact exposure, selected step, configuration and raw verification flags.",
        "",
        "## Parameter, exposure and compute scope",
        "",
        "[Compute tables](compute.md) and parameter-exposure-cost.jsonl record exact total/trainable counts, per-method selected and final example exposure, token exposure, LR, hardware and recorded training-peak bounds. Costs remain process durations including evaluation/checks, not GPU-kernel time. LoRA is placement-matched, not parameter-matched; equal exposure is not equal FLOPs. Factor storage uses recorded historical bytes or current stat sizes for the larger models, never a new content hash. FP64 preparation invocation times exclude unknown earlier attempts and download time. Historical 0.6B factor storage and partial82-new-decomposition time are now reported from the cited records; the two reused factors inherited cost and unreported/no-report stage costs remain null rather than zero. Known larger pilot/fitting-qualification intervals are consolidated separately in [tuning-costs.md](tuning-costs.md) with failure and coverage scopes. cost-scope.json preserves the original collector cost records, including failed/corrective attempts and unknown proof timing; no complete campaign GPU-hour total is inferred. Transfer running peaks are not independent per-job memory measurements.",
        "",
        "The original 4B FEVER resume_extended_state failures remain false with their linked scoped acceptances. Omitted replay remains omitted. Strict baseline failures are not waived by successful own-scope transfer arithmetic. New directions/consistency exploration, fits, evaluations, seeds, ranks and models are outside this report.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    write_json(
        output / "input-evidence.json",
        {
            "inputs": {"path": args.inputs, "sha256": args.inputs_sha256},
            "read_refs": SEEN,
            "cells": 576,
            "own_comparisons": 72,
            "identity_checks": 16,
            "new_model_scoring": 0,
            "factor_model_checkpoint_content_reads": 0,
            "new_bootstrap_runs": 0,
            "geometry_or_direction_analysis": 0,
        },
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "cells": 576,
                "own_comparisons": 72,
                "figures": 4,
                "source_summaries": 72,
                "worst_cells": 45,
                "identity_checks": 16,
                "common_heatmap_limit_pp": limit,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
