"""Audit complete transfer reports and compare paired common-group scores.

Outputs retain three separate eight-by-eight intervention matrices, their base
and measured gate-initialization deltas, per-source macros, group-bootstrap intervals, loss
and count summaries, runtime costs and heatmaps. Intervals resample destination
groups, not the eight heterogeneous tasks, and do not establish seed robustness.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from summarize_supervised_campaign import metrics as row_metrics
from supervised_campaign import write_json
from supervised_tasks import TASKS, checked
from transfer_campaign import (
    content_digest,
    load_plan,
    reference,
    require_qualification,
)

FAMILIES = ("independent", "cutoff", "lora")


def paired(selected, control, *, repeats=2000, seed=25):
    """Bootstrap paired whole groups, retaining row weights within each group."""
    if selected["identity"] != control["identity"]:
        raise ValueError("Incompatible paired assessment identity")
    left, right = selected["rows"], control["rows"]
    if [r["example_id"] for r in left] != [r["example_id"] for r in right]:
        raise ValueError("Incomplete paired coverage")
    groups = defaultdict(lambda: [0.0, 0])
    for lrow, rrow in zip(left, right):
        if lrow["group_id"] != rrow["group_id"]:
            raise ValueError("Paired group disagreement")
        groups[lrow["group_id"]][0] += lrow["primary_score"] - rrow["primary_score"]
        groups[lrow["group_id"]][1] += 1
    values = np.array(list(groups.values()), dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, repeats, 100):
        indices = rng.integers(len(values), size=(min(100, repeats - start), len(values)))
        sums = values[indices].sum(axis=1)
        samples.extend(sums[:, 0] / sums[:, 1])
    return {
        "mean": float(values[:, 0].sum() / values[:, 1].sum()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "groups": len(groups),
        "rows": len(left),
        "bootstrap_repeats": repeats,
        "seed": seed,
    }


def complete_mean(rows, key):
    """Keep wholly unmeasured contrasts null; never average a measured subset."""
    values = [row[key] for row in rows]
    if key in ("initial", "delta_initial") and all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("Partial initialization comparison coverage: " + key)
    return math.fsum(values) / len(values)


def complete_macro(cells):
    if len(cells) != 8 or {c["destination"] for c in cells} != set(TASKS):
        raise ValueError("Macro requires exactly eight compatible destination columns")
    return {
        key: complete_mean(cells, key)
        for key in ("score", "base", "initial", "delta_base", "delta_initial")
    }


def group_metrics(result):
    """Aggregate scorer rows without exposing prompts or conflating CE objectives."""
    groups = defaultdict(list)
    for row in result["rows"]:
        groups[row["group_id"]].append(row)
    for group, rows in groups.items():
        nll = math.fsum(row["answer_nll"] for row in rows)
        tokens = sum(row["answer_tokens"] for row in rows)
        yield {
            "group_id": group,
            "rows": len(rows),
            "primary_score": math.fsum(row["primary_score"] for row in rows) / len(rows),
            "answer_nll": nll,
            "answer_tokens": tokens,
            "token_mean_scorer_answer_loss": nll / tokens,
        }


def secondary_truthful(plan, results, reports):
    """Keep MC1/pointwise evidence separate from the single MC2 macro column."""
    records = []
    for job in plan["jobs"]:
        control = (
            None
            if job["family"] == "lora"
            else "base"
            if job["family"] == "base"
            else job["family"] + "-initial"
        )
        for variant in ("truthfulqa_mc1", "truthfulqa_laser_pointwise"):
            selected = results[job["id"], variant]
            base = results["base", variant]
            initial = None if control is None else results[control, variant]
            paired_base = paired(selected, base)
            paired_initial = None if initial is None else paired(selected, initial)
            records.append(
                {
                    "job": job["id"],
                    "family": job["family"],
                    "source": job["source"],
                    "variant": variant,
                    "macro_weight": 0,
                    "score": selected["metrics"]["primary_score"],
                    "delta_base": paired_base["mean"],
                    "delta_initial": None if paired_initial is None else paired_initial["mean"],
                    "initialization_status": "unmeasured" if initial is None else "measured",
                    "paired_base": paired_base,
                    "paired_initial": paired_initial,
                    "metrics": selected["metrics"],
                    "identity": selected["identity"],
                    "evidence": reports[job["id"]]["columns"][variant],
                }
            )
    return records


def audit_result(result, audit, config):
    """Recompute exact ordered coverage and scorer metrics from the saved rows."""
    if result["measurement_configuration"] != config or result["identity"] != audit["identity"]:
        raise ValueError("Scored identity or measurement configuration mismatch")
    rows = result["rows"]
    if (
        len(rows) != audit["rows"]
        or content_digest([r["example_id"] for r in rows])
        != audit["identity"]["evaluation_ids_sha256"]
        or content_digest([r["group_id"] for r in rows]) != audit["ordered_group_ids_sha256"]
    ):
        raise ValueError("Exact ordered destination coverage mismatch")
    actual = row_metrics(rows)
    if actual["groups"] != audit["groups"]:
        raise ValueError("Destination group count mismatch")
    for key in ("primary_score", "answer_nll", "answer_tokens"):
        if not math.isclose(actual[key], result["metrics"][key], rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError("Saved scorer metric arithmetic mismatch: " + key)
    if not math.isclose(
        actual["scorer_ce"],
        result["metrics"]["token_mean_answer_loss"],
        rel_tol=1e-12,
        abs_tol=1e-9,
    ):
        raise ValueError("Saved scorer loss arithmetic mismatch")


def parameter_counts(plan):
    """Count full-rank gates and rank-one MLP LoRA from the pinned target shapes."""
    reference = plan.get("model_spec")
    if reference is None:
        if plan["model"]["name"] != "Qwen/Qwen3-0.6B-Base":
            raise ValueError("Nonlegacy model parameter counts require a pinned model manifest")
        return {"independent": 86016, "cutoff": 84, "lora": 344064}
    spec = json.loads(checked(reference).read_text())
    if spec["model"] != plan["model"]:
        raise ValueError("Parameter-count model manifest mismatch")
    targets = spec["targets"]
    if not targets or len({t["module_path"] for t in targets}) != len(targets):
        raise ValueError("Empty or duplicate parameter-count targets")
    for target in targets:
        shape = target["shape"]
        if (
            len(shape) != 2
            or any(type(n) is not int or n < 1 for n in shape)
            or target["rank"] != min(shape)
        ):
            raise ValueError("Invalid full-rank parameter-count geometry")
    counts = {
        "independent": sum(t["rank"] for t in targets),
        "cutoff": len(targets),
        "lora": sum(sum(t["shape"]) for t in targets),
    }
    expected_paths = [target["module_path"] for target in targets]
    for job in plan.get("jobs", []):
        if job["family"] != "lora" or job["source"] is None:
            continue
        if ("registry_entry" in job) == ("linked_firstfit" in job):
            raise ValueError("Expected exactly one native or linked LoRA identity")
        if "registry_entry" in job:
            adaptation = job["registry_entry"]["adaptation"]
        else:
            linked = job["linked_firstfit"]
            if linked.get("kind") != "linked_firstfit" or job["source"] != "fever":
                raise ValueError("Invalid linked LoRA identity")
            native = json.loads(checked(linked["original_report"]).read_text())
            adaptation = native["adaptation"]
            if adaptation["identity"] != linked["native_adaptation_identity"]:
                raise ValueError("Linked LoRA identity differs from native report")
        identity = adaptation["identity"]
        if (
            identity["rank"] != 1
            or identity["trainable_parameters"] != counts["lora"]
            or identity["model"] != plan["model"]["name"]
            or identity["revision"] != plan["model"]["revision"]
            or adaptation["module_paths"] != expected_paths
        ):
            raise ValueError("Native LoRA parameter evidence disagrees with model manifest")
    return counts


def reporting_plans(plan_path):
    """Resolve hash-bound prior scopes once; retain their real execution identities."""
    pending = [reference(plan_path)]
    seen, plans = {}, []
    while pending:
        ref = pending.pop(0)
        path = Path(ref["path"]).resolve()
        if path in seen:
            if seen[path] != ref["sha256"]:
                raise ValueError("Conflicting execution-plan reference")
            continue
        checked(ref)
        plan = load_plan(path)
        seen[path] = ref["sha256"]
        plans.append((path, plan))
        pending.extend(plan.get("previous_plans", []))
    pairs = [
        (j["source"], j["family"]) for _, p in plans for j in p["jobs"] if j["source"] is not None
    ]
    expected = {(task, family) for task in TASKS for family in FAMILIES}
    if len(pairs) != len(set(pairs)) or set(pairs) != expected:
        raise ValueError(
            "Exactly192 disjoint selected cells across complete source families required"
        )
    first = plans[0][1]
    for _, plan in plans:
        if any(
            plan.get(k) != first.get(k)
            for k in ("model", "model_spec", "contract", "batch_size", "audit", "truthful_primary")
        ):
            raise ValueError("Incompatible model or common assessment scope")
    return plans


def evaluation_work_evidence(plan, job, report):
    """Retain native scoring-work counts and verify exact same-plan control reuse."""
    work = report.get("evaluation_work")
    if work is None:
        return {
            "mode": "unreported_legacy",
            "performed_calls": None,
            "reuse_lineage_verified": None,
        }
    columns = set(plan["audit"]["columns"])
    n = len(columns)
    if not columns or set(report["columns"]) != columns:
        raise ValueError("Evaluation work has incomplete destination coverage")
    if (
        report["job"] != job
        or report["plan"] != plan["identity_sha256"]
        or report["qualification_only"] is not False
    ):
        raise ValueError("Evaluation work is not a full same-plan job report")
    checks = report["checks"]
    if (
        not checks
        or any(
            checks.get(key) is not True
            for key in ("all_state_unchanged", "original_restored", "complete_columns")
        )
        or any(value is not True for value in checks.values())
    ):
        raise ValueError("Evaluation work lacks full required verification")
    for key in ("state_before_sha256", "state_after_sha256", "original_backbone_sha256"):
        value = report[key]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise ValueError("Evaluation work lacks a full observed state digest")
    if report["state_before_sha256"] != report["state_after_sha256"]:
        raise ValueError("Evaluation work changed observed intervention state")
    expected_context = {
        "source_snapshot": plan["source_snapshot"],
        "runtime_manifest": plan["runtime_manifest"],
        "contract": plan["contract"],
        "model_spec": plan.get("model_spec"),
        "execution": plan.get("execution", {}),
        "audit_sha256": content_digest(plan["audit"]),
    }
    if (
        report["evaluation_context"] != expected_context
        or set(report["repeat_fixtures"]) != columns
    ):
        raise ValueError("Evaluation work changed plan/profile/fixture context")
    if (
        type(work["repeat_fixture_evaluate_calls"]) is not int
        or work["repeat_fixture_evaluate_calls"] != 2 * n
        or type(work["full_column_evaluate_calls"]) is not int
    ):
        raise ValueError("Evaluation work counter is not an exact native integer")
    performed, reused = work["full_columns_performed"], work["full_columns_reused"]
    for values in (performed, reused):
        if not isinstance(values, list) or len(set(values)) != len(values):
            raise ValueError("Evaluation work columns are not unique lists")
    root = Path(plan["artifact_root"]) / "runs"
    mode = work["mode"]
    if mode == "full_columns_performed":
        if (
            set(performed) != columns
            or reused
            or work["full_column_evaluate_calls"] != n
            or work["reused_control_report"] is not None
            or work["reused_column_refs"]
        ):
            raise ValueError("Performed evaluation work contains reused or missing columns")
        for key, ref in report["columns"].items():
            if checked(ref).resolve() != (root / job["id"] / (key + ".json")).resolve():
                raise ValueError("Performed result is outside its own job directory")
        return {"mode": mode, "native": work, "reuse_lineage_verified": False}
    if mode != "full_columns_reused":
        raise ValueError("Unknown evaluation work mode")
    if (
        job["family"] != "cutoff"
        or job["source"] is None
        or performed
        or set(reused) != columns
        or work["full_column_evaluate_calls"] != 0
    ):
        raise ValueError("Reused evaluation work is outside selected-cutoff scope")
    selection_step = job.get("registry_entry", {}).get("selection", {}).get("step")
    candidate = job.get("exact_state_reuse_candidate")
    planned_jobs = [item for item in plan["jobs"] if item["id"] == job["id"]]
    if (
        plan["model"]
        != {"name": "Qwen/Qwen3-4B-Base", "revision": "906bfd4b4dc7f14ee4320094d8b41684abff8539"}
        or job["source"] not in ("hotpotqa", "bios_gender", "truthfulqa")
        or type(selection_step) is not int
        or selection_step != 0
        or not isinstance(candidate, dict)
        or planned_jobs != [job]
    ):
        raise ValueError("Reuse requires an exact declared eligible cutoff step-zero job")
    if (
        plan.get("capacity_measurement_configuration", report["measurement_configuration"])
        != report["measurement_configuration"]
        or plan["devices"] != [report["device"]]
        or plan.get("capacity_device", report["device"]) != report["device"]
    ):
        raise ValueError("Reuse differs from qualified singleton device/profile")
    controls = [
        item
        for item in plan["jobs"]
        if item["id"] == "cutoff-initial" and item["family"] == "cutoff" and item["source"] is None
    ]
    if len(controls) != 1:
        raise ValueError("Reused evaluation work has no unique cutoff control")
    if (
        candidate["control_job"] != "cutoff-initial"
        or candidate["control_checkpoint"] != controls[0]["checkpoint"]
    ):
        raise ValueError("Declared reuse control job/checkpoint mismatch")
    control_ref = work["reused_control_report"]
    if checked(control_ref).resolve() != (root / "cutoff-initial/report.json").resolve():
        raise ValueError("Reuse source is outside the same-plan cutoff control")
    control = json.loads(Path(control_ref["path"]).read_text())
    if control.get("evaluation_work", {}).get("mode") != "full_columns_performed":
        raise ValueError("Reuse source is recursively reused or unreported")
    evaluation_work_evidence(plan, controls[0], control)
    if (
        control["device"] != report["device"]
        or control["measurement_configuration"] != report["measurement_configuration"]
        or control["evaluation_context"] != report["evaluation_context"]
        or control["repeat_fixtures"] != report["repeat_fixtures"]
    ):
        raise ValueError("Reuse source profile/UUID/fresh-fixture context differs")
    if (
        control["state_before_sha256"] != control["state_after_sha256"]
        or control["state_before_sha256"] != report["state_before_sha256"]
        or control["original_backbone_sha256"] != report["original_backbone_sha256"]
    ):
        raise ValueError("Reuse source does not have the same full observed state")
    if work["reused_column_refs"] != control["columns"] or report["columns"] != control["columns"]:
        raise ValueError("Reused result reference lineage differs from its control")
    checked(control_ref)
    return {
        "mode": mode,
        "native": work,
        "reuse_lineage_verified": True,
        "control_report": control_ref,
    }


def audit_scope(plan_path, plan, output, label):
    """Audit original archives directly; never copy or relabel execution reports."""
    require_qualification(plan)
    root = Path(plan["artifact_root"])
    reports, results, group_files = {}, {}, {}
    evaluation_work = {}
    measurement = None
    for job in plan["jobs"]:
        path = root / "runs" / job["id"] / "report.json"
        report = json.loads(path.read_text())
        if report["job"] != job or report["plan"] != plan["identity_sha256"]:
            raise ValueError("Report job/plan mismatch")
        if (
            report.get("qualification_only")
            or not report["checks"]
            or not all(report["checks"].values())
        ):
            raise ValueError("Required full scoring verification missing")
        config = report["measurement_configuration"]
        if (
            config["model"] != plan["model"]
            or config["batch_size"] != plan["batch_size"]
            or (measurement is not None and config != measurement)
        ):
            raise ValueError("Incompatible model/scorer/runtime measurement configuration")
        measurement = config
        if set(report["columns"]) != set(plan["audit"]["columns"]):
            raise ValueError("Incomplete primary/secondary columns")
        for key, ref in report["columns"].items():
            result = json.loads(checked(ref).read_text())
            audit = plan["audit"]["columns"][key]
            audit_result(result, audit, config)
            group_path = output / "groups" / label / job["id"] / (key + ".jsonl")
            group_path.parent.mkdir(parents=True, exist_ok=True)
            group_path.write_text(
                "".join(json.dumps(row, allow_nan=False) + "\n" for row in group_metrics(result))
            )
            group_files[job["id"] + "/" + key] = reference(group_path)
            results[job["id"], key] = result
        evaluation_work[job["id"]] = evaluation_work_evidence(plan, job, report)
        reports[job["id"]] = report
    return {
        "path": plan_path,
        "reference": reference(plan_path),
        "plan": plan,
        "root": root,
        "label": label,
        "reports": reports,
        "report_refs": {name: reference(root / "runs" / name / "report.json") for name in reports},
        "results": results,
        "group_files": group_files,
        "measurement": measurement,
        "evaluation_work": evaluation_work,
    }


def shared_base_identity(scopes):
    """Retain a strict cross-scope diagnostic without substituting any baseline."""
    comparisons = []
    for index, left in enumerate(scopes):
        for right in scopes[index + 1 :]:
            for key in left["plan"]["audit"]["columns"]:
                a, b = left["results"]["base", key], right["results"]["base", key]
                # Row identity and full ordered coverage already passed audit_scope.
                differences = [
                    v["primary_score"] - u["primary_score"]
                    for u, v in zip(a["rows"], b["rows"], strict=True)
                ]
                passed = all(
                    math.isclose(
                        u["primary_score"], v["primary_score"], rel_tol=1e-12, abs_tol=1e-12
                    )
                    for u, v in zip(a["rows"], b["rows"], strict=True)
                )
                comparisons.append(
                    {
                        "column": key,
                        "left": left["reports"]["base"]["columns"][key],
                        "right": right["reports"]["base"]["columns"][key],
                        "scalar_difference": b["metrics"]["primary_score"]
                        - a["metrics"]["primary_score"],
                        "maximum_absolute_row_difference": max(map(abs, differences)),
                        "passed": passed,
                    }
                )
    return {
        "passed": all(c["passed"] for c in comparisons),
        "relative_tolerance": 1e-12,
        "absolute_tolerance": 1e-12,
        "comparisons": comparisons,
        "interpretation": "Own-scope paired contrasts only; baseline equality is not assumed or forced. A FAIL remains visible, not waived.",
    }


def summarize(plan_path, output):
    inputs = reporting_plans(plan_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    scopes = [audit_scope(path, plan, output, plan["identity_sha256"]) for path, plan in inputs]
    if any(scope["measurement"] != scopes[0]["measurement"] for scope in scopes):
        raise ValueError(
            "Incompatible model/scorer/runtime measurement configuration across scopes"
        )
    by_family = {}
    for scope in scopes:
        for job in scope["plan"]["jobs"]:
            if job["source"] is not None:
                by_family[job["family"]] = scope
    plan = inputs[0][1]
    counts = parameter_counts(plan)
    base_check = shared_base_identity(scopes)
    group_files = {
        f"{scope['label']}/{key}": value
        for scope in scopes
        for key, value in scope["group_files"].items()
    }
    cells, macros, overview = [], [], {}
    for family in FAMILIES:
        scope = by_family[family]
        results, reports = scope["results"], scope["reports"]
        plan = scope["plan"]
        family_cells = []
        initial_job = None if family == "lora" else family + "-initial"
        for source in TASKS:
            source_cells = []
            for destination in TASKS:
                key = plan["truthful_primary"] if destination == "truthfulqa" else destination
                selected = results[source + "-" + family, key]
                base = results["base", key]
                initial = None if initial_job is None else results[initial_job, key]
                score, base_score = (r["metrics"]["primary_score"] for r in (selected, base))
                initial_score = None if initial is None else initial["metrics"]["primary_score"]
                cell = {
                    "family": family,
                    "source": source,
                    "destination": destination,
                    "score": score,
                    "base": base_score,
                    "initial": initial_score,
                    "delta_base": score - base_score,
                    "delta_initial": None if initial_score is None else score - initial_score,
                    "initialization_status": "unmeasured" if initial is None else "measured",
                    "paired_base": paired(selected, base),
                    "paired_initial": None if initial is None else paired(selected, initial),
                    "metrics": selected["metrics"],
                    "identity": selected["identity"],
                    "rows": len(selected["rows"]),
                    "groups": len({r["group_id"] for r in selected["rows"]}),
                    "evidence": reports[source + "-" + family]["columns"][key],
                    "execution_plan": scope["reference"],
                    "report_evidence": scope["report_refs"][source + "-" + family],
                    "base_report_evidence": scope["report_refs"]["base"],
                    "base_evidence": reports["base"]["columns"][key],
                    "initial_evidence": None
                    if initial_job is None
                    else reports[initial_job]["columns"][key],
                }
                family_cells.append(cell)
                source_cells.append(cell)
            macros.append({"family": family, "source": source, **complete_macro(source_cells)})
        diagonal = [c for c in family_cells if c["source"] == c["destination"]]
        off = [c for c in family_cells if c["source"] != c["destination"]]
        overview[family] = {
            "parameters": counts[family],
            "diagonal": {
                key: complete_mean(diagonal, key)
                for key in ("score", "delta_base", "delta_initial")
            },
            "off_diagonal": {
                key: complete_mean(off, key) for key in ("score", "delta_base", "delta_initial")
            },
            "off_diagonal_improved": sum(c["delta_base"] > 0 for c in off),
            "off_diagonal_regressed": sum(c["delta_base"] < 0 for c in off),
            "negative_delta_cells": [
                {
                    "source": c["source"],
                    "destination": c["destination"],
                    "delta_base": c["delta_base"],
                    "ci95": c["paired_base"]["ci95"],
                }
                for c in family_cells
                if c["delta_base"] < 0
            ],
        }
        cells.extend(family_cells)
    if len(cells) != 192 or len(macros) != 24:
        raise ValueError("All three 8x8 selected matrices required")
    secondary = []
    for scope in scopes:
        for row in secondary_truthful(scope["plan"], scope["results"], scope["reports"]):
            variant = row["variant"]
            row["execution_plan"] = scope["reference"]
            row["report_evidence"] = scope["report_refs"][row["job"]]
            row["base_report_evidence"] = scope["report_refs"]["base"]
            row["base_evidence"] = scope["reports"]["base"]["columns"][variant]
            secondary.append(row)
    for filename, records in (
        ("cells.jsonl", cells),
        ("macros.jsonl", macros),
        ("truthful-secondary.jsonl", secondary),
    ):
        (output / filename).write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in records)
        )
    costs, qualification, report_refs = {}, {}, {}
    for scope in scopes:
        for name, r in scope["reports"].items():
            label = scope["label"] + "/" + name
            costs[label] = {
                "seconds": r["seconds"],
                "worker_running_peak_vram_bytes": r["peak_vram_bytes"],
                "device": r["device"],
            }
            report_refs[label] = scope["report_refs"][name]
        families = {j["family"] for j in scope["plan"]["jobs"] if j["source"] is not None}
        for family in ("base", *(f for f in FAMILIES if f in families)):
            job = "base" if family == "base" else "counterfact-" + family
            path = scope["root"] / "qualification" / job / "report.json"
            r = json.loads(path.read_text())
            qualification[scope["label"] + "/" + job] = {
                "seconds": r["seconds"],
                "peak_vram_bytes": r["peak_vram_bytes"],
                "report": reference(path),
                "memory_scope": "Running peak within the qualification worker process.",
            }
    summary = {
        "reporting_source": reference(__file__),
        "plan": reference(plan_path),
        "parameter_counts": counts,
        "parameter_count_source": plan.get("model_spec", {"legacy_model": "Qwen/Qwen3-0.6B-Base"}),
        "selected_cells": 192,
        "execution_plans": [reference(path) for path, _ in inputs],
        "shared_controls": sum(
            j["source"] is None for scope in scopes for j in scope["plan"]["jobs"]
        ),
        "baseline_mode": "Measured own-scope controls; no cross-scope substitution or equality claim",
        "shared_base_identity": base_check,
        "publication_status": "scope-paired; shared-base identity "
        + ("PASS" if base_check["passed"] else "FAILED"),
        "initialization_comparisons": {
            "independent": "measured",
            "cutoff": "measured",
            "lora": "unmeasured",
        },
        "primary_columns": list(TASKS),
        "truthful_macro_weight": 1,
        "overview": overview,
        "group_evidence": group_files,
        "costs": costs,
        "evaluation_work": {
            scope["label"] + "/" + name: work
            for scope in scopes
            for name, work in scope["evaluation_work"].items()
        },
        "qualification_costs": qualification,
        "qualification_process_seconds": math.fsum(c["seconds"] for c in qualification.values()),
        "memory_measurement": "CUDA allocated-memory counters accumulate within each persistent worker. "
        "Each listed running peak bounds the individual job; exact per-job maxima are unavailable. "
        "Original raw reports retain their recorded peak_vram_bytes values.",
        "total_process_seconds": math.fsum(c["seconds"] for c in costs.values()),
        "limits": "Single selected seed per source/family; tasks are heterogeneous, not independent replicates. "
        "Intervals resample paired destination groups conditional on fixed checkpoints. "
        "Assessment has historical project access; exact overlap exclusions do not prove semantic or pretraining decontamination. "
        "Positive/negative counts include tiny numerical differences and are sign counts, not significance counts.",
        "reports": report_refs,
    }
    write_json(output / "summary.json", summary)
    plot(cells, output)
    lines = [
        "# Cross-task transfer of frozen selected interventions",
        "",
        (
            "All 192 selected cells use the same eight common-transfer destinations. "
            "Each source uses its own execution scope's measured dense base and gate initialization. "
            "LoRA initialization is unmeasured; its initialization contrasts are unavailable. "
            "No checkpoint was selected or refitted from transfer scores."
        ),
        "",
        "Shared-base identity check: **"
        + ("PASS" if base_check["passed"] else "FAILED")
        + "** (tolerance1e-12). Own-scope paired contrasts retain their original baselines; a failure is not waived.",
        "",
        "| Family | Parameters | Diagonal Δ base | Off-diagonal Δ base | Off-diagonal improved / regressed |",
        "|---|---:|---:|---:|---:|",
    ]
    for family, values in overview.items():
        lines.append(
            f"| {family} | {values['parameters']:,} | "
            f"{values['diagonal']['delta_base']:+.5f} | "
            f"{values['off_diagonal']['delta_base']:+.5f} | "
            f"{values['off_diagonal_improved']} / {values['off_diagonal_regressed']} |"
        )
    macro_lines = [
        "# Per-source eight-task macros",
        "",
        (
            "Each source macro averages the eight complete primary destination columns. "
            "Entries below show **raw score / Δ base / Δ initialization**. "
            "LoRA initialization contrasts are **N/A (unmeasured)**; dense base is not substituted."
        ),
        "",
        "| Source | Independent | Cutoff | Rank-1 LoRA |",
        "|---|---:|---:|---:|",
    ]
    macro_map = {(row["source"], row["family"]): row for row in macros}
    for source in TASKS:
        entries = []
        for family in FAMILIES:
            row = macro_map[source, family]
            initial_text = (
                "N/A (unmeasured)"
                if row["delta_initial"] is None
                else f"{row['delta_initial']:+.5f}"
            )
            entries.append(f"{row['score']:.5f} / {row['delta_base']:+.5f} / {initial_text}")
        macro_lines.append("| " + source + " | " + " | ".join(entries) + " |")
    (output / "source-macros.md").write_text("\n".join(macro_lines) + "\n")
    truthful_lines = [
        "# Secondary TruthfulQA transfer scores",
        "",
        "TruthfulQA MC1 and pointwise scores are secondary and receive no extra macro weight.",
        "",
        "| Family / fitting source | MC1 score / Δ base | Pointwise score / Δ base |",
        "|---|---:|---:|",
    ]
    secondary_map = {
        (row["execution_plan"]["sha256"], row["job"], row["variant"]): row for row in secondary
    }
    scoped_jobs = [(scope, job) for scope in scopes for job in scope["plan"]["jobs"]]
    for scope, job in scoped_jobs:
        label = scope["label"][:12] + "/" + job["id"]
        entries = []
        for variant in ("truthfulqa_mc1", "truthfulqa_laser_pointwise"):
            row = secondary_map[scope["reference"]["sha256"], job["id"], variant]
            entries.append(f"{row['score']:.5f} / {row['delta_base']:+.5f}")
        truthful_lines.append("| " + label + " | " + " | ".join(entries) + " |")
    (output / "truthful-secondary.md").write_text("\n".join(truthful_lines) + "\n")
    lines.extend(
        [
            "",
            summary["limits"],
            "",
            (
                "See `cells.jsonl` for counts, losses and paired group intervals, "
                "`macros.jsonl` for complete eight-column source macros, and `summary.json` "
                "for regressions, raw report hashes and costs. `truthful-secondary.jsonl` "
                "retains separate MC1/pointwise counts, losses, deltas and paired intervals."
            ),
            "",
            (
                "[Readable source macros](source-macros.md) and "
                "[secondary TruthfulQA tables](truthful-secondary.md) are available separately."
            ),
            "",
        ]
    )
    (output / "results.md").write_text("\n".join(lines))
    write_json(
        output / "artifacts.json",
        {
            name: reference(output / name)
            for name in (
                "cells.jsonl",
                "macros.jsonl",
                "truthful-secondary.jsonl",
                "source-macros.md",
                "truthful-secondary.md",
                "summary.json",
                "transfer.png",
                "results.md",
            )
        },
    )
    return summary


def plot(cells, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(19, 17), constrained_layout=True)
    bounds = {
        key: max([abs(c[key]) for c in cells if c[key] is not None] + [1e-6])
        for key in ("delta_base", "delta_initial")
    }
    for i, family in enumerate(FAMILIES):
        for j, key in enumerate(("score", "delta_base", "delta_initial")):
            if family == "lora" and key == "delta_initial":
                ax = axes[i, j]
                ax.set_title("lora: delta_initial")
                ax.text(
                    0.5,
                    0.5,
                    "Unmeasured\nLoRA initialization",
                    ha="center",
                    va="center",
                )
                ax.set_axis_off()
                continue
            mapping = {
                (c["source"], c["destination"]): c[key] for c in cells if c["family"] == family
            }
            matrix = np.array([[mapping[source, dest] for dest in TASKS] for source in TASKS])
            bound = 1 if key == "score" else bounds[key]
            ax = axes[i, j]
            image = ax.imshow(
                matrix,
                cmap="viridis" if key == "score" else "RdBu",
                vmin=0 if key == "score" else -bound,
                vmax=1 if key == "score" else bound,
            )
            ax.set_title(f"{family}: {key}")
            ax.set_xticks(range(8), TASKS, rotation=65, ha="right")
            ax.set_yticks(range(8), TASKS)
            ax.set_xlabel("Evaluation destination")
            ax.set_ylabel("Fitting source")
            for row in range(8):
                for col in range(8):
                    value = matrix[row, col]
                    rgb = image.cmap(image.norm(value))[:3]
                    luminance = sum(
                        weight * channel
                        for weight, channel in zip((0.2126, 0.7152, 0.0722), rgb, strict=True)
                    )
                    ax.text(
                        col,
                        row,
                        f"{value:.3f}" if key == "score" else f"{value:.2g}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if luminance < 0.45 else "black",
                    )
            fig.colorbar(image, ax=ax, shrink=0.7)
    fig.savefig(output / "transfer.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    summarize(args.plan, args.output)
