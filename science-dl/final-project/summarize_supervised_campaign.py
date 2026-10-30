"""Audit completed task fits and assemble matched reference-assessment comparisons.

Read immutable campaign reports, checkpoint registries and per-example scorer
outputs without loading a model. Require identical frozen assessment membership
for base, initial and selected states, preserving TruthfulQA's distinct pointwise
CE and MC2 score. Equal-task macros require all eight primary tasks; paired group
bootstrap intervals describe assessment sampling, not seed or pretraining uncertainty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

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
FAMILIES = ("independent", "cutoff")
SUPPORTED_FAMILIES = (*FAMILIES, "lora")
CHECKS = {
    "target_coverage",
    "input_coverage",
    "data_order",
    "committed_exposure",
    "optimizer_only_gates",
    "frozen_training",
    "finite_gates",
    "selected_reload",
    "finite_learning",
    "finite_training_losses",
    "frozen_selected",
    "resume",
    "frozen_resume",
    "source_restored",
}


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def checked(ref):
    if reference(ref["path"])["sha256"] != ref["sha256"]:
        raise ValueError(f"Changed evidence bytes: {ref['path']}")
    return Path(ref["path"])


def metrics(rows):
    """Recompute row-weighted primary score and token-weighted scorer CE."""
    if not rows or len({r["example_id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate assessment coverage")
    if any(
        not math.isfinite(r["primary_score"])
        or not 0 <= r["primary_score"] <= 1
        or not math.isfinite(r["answer_nll"])
        or r["answer_nll"] < 0
        or type(r["answer_tokens"]) is not int
        or r["answer_tokens"] < 1
        for r in rows
    ):
        raise ValueError("Invalid assessment score or target count")
    nll = math.fsum(r["answer_nll"] for r in rows)
    count = sum(r["answer_tokens"] for r in rows)
    return {
        "primary_score": math.fsum(r["primary_score"] for r in rows) / len(rows),
        "scorer_ce": nll / count,
        "answer_nll": nll,
        "answer_tokens": count,
        "rows": len(rows),
        "groups": len({r["group_id"] for r in rows}),
    }


def assessment(ref, expected_identity, *, model=None):
    result = read(checked(ref))
    if model is not None and result.get("measurement_configuration", {}).get("model") != model:
        raise ValueError("Assessment measured a different model")
    if result["identity"] != expected_identity or expected_identity["role"] != "assessment":
        raise ValueError("Assessment membership/role mismatch")
    if expected_identity["common_transfer_assessment"]:
        raise ValueError("Reference results cannot substitute common-transfer membership")
    rows = result["rows"]
    if digest([r["example_id"] for r in rows]) != expected_identity["evaluation_ids_sha256"]:
        raise ValueError("Ordered assessment coverage mismatch")
    actual = metrics(rows)
    recorded = result.get("metrics", result.get("reuse", {}).get("matched_metrics"))
    if recorded is None:
        raise ValueError("Missing actual or reused measurement metrics")
    for key in ("primary_score", "answer_nll", "answer_tokens"):
        if not math.isclose(actual[key], recorded[key], rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError(f"Recorded metric does not match rows: {key}")
    if "reuse" in result:
        if result["reuse"]["status"] != "reused-complete":
            raise ValueError("Partial baseline cannot be reported as matched")
        checked(result["predictions"])
    return result, actual


def paired_groups(base, initial, selected):
    """Retain group sums and row weights so duplicate biographies are not independent."""
    keys = lambda rows: [(r["example_id"], r["group_id"]) for r in rows]
    if not keys(base) == keys(initial) == keys(selected):
        raise ValueError("Base/initial/selected paired assessment IDs or groups differ")
    groups = defaultdict(lambda: {"rows": 0, "base": 0.0, "initial": 0.0, "selected": 0.0})
    for a, b, c in zip(base, initial, selected, strict=True):
        group = groups[a["group_id"]]
        group["rows"] += 1
        for name, row in (("base", a), ("initial", b), ("selected", c)):
            group[name] += row["primary_score"]
    return [{"group_id": group, **value} for group, value in groups.items()]


def bootstrap(groups, *, repetitions=2000, seed=23023):
    """Resample paired groups while retaining the scorer's original row weighting."""
    import numpy as np

    if repetitions < 1 or not groups:
        raise ValueError("Positive bootstrap count and nonempty groups required")
    rng = np.random.default_rng(seed)
    weights = np.asarray([g["rows"] for g in groups], dtype=float)
    delta = np.asarray([g["selected"] - g["base"] for g in groups])
    learned = np.asarray([g["selected"] - g["initial"] for g in groups])
    values, learning = [], []
    for start in range(0, repetitions, 128):
        indices = rng.integers(len(groups), size=(min(128, repetitions - start), len(groups)))
        denominators = weights[indices].sum(axis=1)
        values.extend((delta[indices].sum(axis=1) / denominators).tolist())
        learning.extend((learned[indices].sum(axis=1) / denominators).tolist())
    return {
        "method": "paired group percentile bootstrap, row-weighted original task metric",
        "numpy_version": np.__version__,
        "seed": seed,
        "repetitions": repetitions,
        "selected_minus_base_95": np.quantile(values, [0.025, 0.975]).tolist(),
        "selected_minus_initial_95": np.quantile(learning, [0.025, 0.975]).tolist(),
    }


def macro(comparisons, *, families=FAMILIES):
    """Require the exact eight-task set for each family's equal-weight macro."""
    result = {}
    for family in families:
        rows = [r for r in comparisons if r["formulation"] == family]
        names = [r["task"] for r in rows]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate task weight")
        if set(names) != set(TASKS):
            result[family] = {"status": "incomplete", "completed_tasks": names, "score": None}
            continue
        result[family] = {
            "status": "complete",
            "tasks": list(TASKS),
            **{
                stage: math.fsum(r[stage]["primary_score"] for r in rows) / 8
                for stage in ("base", "initial", "selected")
            },
            "selected_minus_base": math.fsum(r["selected_minus_base"] for r in rows) / 8,
            "selected_minus_initial": math.fsum(r["selected_minus_initial"] for r in rows) / 8,
        }
    return result


def overview(comparisons, *, families=FAMILIES):
    """Put datasets on rows and matched base/trained formulations on columns."""
    names = {
        "counterfact": "CounterFact",
        "hotpotqa": "HotpotQA",
        "fever": "FEVER",
        "bios_gender": "Bios Gender",
        "bios_profession": "Bios Profession",
        "epistemic": "Epistemic",
        "wikidataqa": "WikidataQA",
        "truthfulqa": "TruthfulQA",
    }
    labels = {"independent": "Independent gates", "cutoff": "Cutoff gates", "lora": "LoRA"}
    lines = [
        "| Dataset | Base model | " + " | ".join(labels[f] for f in families) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in families) + " |",
    ]
    for task in TASKS:
        rows = [row for row in comparisons if row["task"] == task]
        by_family = {row["formulation"]: row for row in rows}
        if len(rows) != len(by_family):
            raise ValueError("Duplicate dataset/formulation result")
        base = rows[0]["base"]["primary_score"] if rows else None
        if any(
            not math.isclose(row["base"]["primary_score"], base, rel_tol=0, abs_tol=1e-12)
            for row in rows
        ):
            raise ValueError("Matched base scores disagree across formulations")
        cells = [names[task], f"{100 * base:.2f}" if base is not None else "Pending"]
        for family in families:
            row = by_family.get(family)
            cells.append(
                f"{100 * row['selected']['primary_score']:.2f} "
                f"({100 * row['selected_minus_base']:+.2f})"
                if row
                else "Pending"
            )
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def audit_selection(records, job, report):
    """Replay exact checkpoint ties and exposure-based score patience from raw logs."""
    observations = [r for r in records if "validation/step" in r]
    policy, size = job["policy"], job["fitting_rows"]
    config = job["run_config"]
    cadence = config["validation_steps"]
    expected_steps = list(range(0, report["steps"] + 1, cadence))
    if expected_steps[-1] != report["steps"]:
        expected_steps.append(report["steps"])
    if [r["validation/step"] for r in observations] != expected_steps:
        raise ValueError("Missing or extra declared selection measurements")
    batch = config["microbatch_size"] * config["accumulation_steps"]
    updates = job["resolved"]["updates_per_epoch"]
    best = None
    control = {
        "anchor_score": None,
        "anchor_examples": 0,
        "last_step": None,
        "stop_reason": None,
    }
    key = lambda item: (-item["primary_score"], item["selection_ce"], item["step"])
    for row in observations:
        step = row["validation/step"]
        if control["stop_reason"] or (
            control["last_step"] is not None and step <= control["last_step"]
        ):
            raise ValueError("Fit validation continued after stopping or repeated a step")
        epochs, within = divmod(step, updates)
        seen = epochs * size + min(within * batch, size)
        score = row["validation/primary_score"]
        candidate = {
            "step": step,
            "primary_score": score,
            "selection_ce": row["validation/selection_ce"],
        }
        if best is None or key(candidate) < key(best):
            best = candidate
        if (
            control["anchor_score"] is None
            or score > control["anchor_score"] + policy["score_min_delta"]
        ):
            control.update(anchor_score=score, anchor_examples=seen)
        control["last_step"] = step
        if seen >= math.ceil(policy["grace_epochs"] * size) and seen - control[
            "anchor_examples"
        ] >= math.ceil(policy["patience_epochs"] * size):
            control["stop_reason"] = "validation_score_plateau"
    if (
        best != report["selection"]
        or control != report["patience"]
        or control["last_step"] != report["steps"]
        or report["stop_reason"] != (control["stop_reason"] or "four_epoch_ceiling")
    ):
        raise ValueError("Selection/patience replay disagrees with actual fit")
    return {
        "passed": True,
        "observations": len(observations),
        "selection": best,
        "patience": control,
    }


def execution_provenance(item, job, report, root, plan_identity):
    """Verify any operational device override against its reserved tail-job mapping."""
    device = job["device"]
    provenance = None
    if "operational_transfer" in item:
        ref = item["operational_manifest"]
        manifest = read(checked(ref))
        identity = manifest["identity_sha256"]
        if digest({k: v for k, v in manifest.items() if k != "identity_sha256"}) != identity:
            raise ValueError("Operational transfer identity mismatch")
        matches = [w for w in manifest["workers"] if job["id"] in w["jobs"]]
        if (
            identity != item["operational_transfer"]
            or manifest["original_plan_identity_sha256"] != plan_identity
            or manifest["original_jobs"][job["id"]]
            != {"sha256": digest(job), "device": job["device"]}
            or len(matches) != 1
            or matches[0]["device"] != item["execution_device"]
        ):
            raise ValueError("Operational transfer changed the original job or device mapping")
        device = matches[0]["device"]
        sidecar = reference(root / "operational-transfer.json")
        if read(checked(sidecar)) != {
            "manifest": identity,
            "original_plan": manifest["original_plan"],
            "original_job_sha256": digest(job),
            "original_device": job["device"],
            "execution_device": device,
        }:
            raise ValueError("Actual transfer sidecar disagrees with reserved mapping")
        provenance = {"manifest": ref, "sidecar": sidecar, "execution_device": device}
    if (
        report["hardware"]["uuid"] != device["uuid"]
        or report["hardware"]["host"].split(".")[0].lower() != device["host"]
    ):
        raise ValueError("Actual GPU does not match the execution allocation")
    return provenance


def campaign_plans(paths):
    """Combine split execution plans without changing any run's original identity."""
    plans = []
    for path in paths:
        plan = read(path)
        identity = plan.pop("identity_sha256")
        if digest(plan) != identity:
            raise ValueError("Campaign plan identity mismatch")
        plan["identity_sha256"] = identity
        checked(plan["contract"])
        if plans and any(
            plan.get(key) != plans[0][1].get(key)
            for key in (
                "contract",
                "model",
                "model_spec",
                "source_head",
                "factors_root",
                "numerics",
                "runtime",
                "runtime_overlay",
                "manifest_identity_sha256",
            )
        ):
            raise ValueError("Split plans must share model, factors, source and protocol")
        queue = read(Path(plan["artifact_root"]) / "queue.json")
        plans.append((Path(path), plan, queue))
    return plans


def expected_geometry(plan):
    """Read the small signed target manifest without loading model or factor tensors."""
    if "model_spec" not in plan:
        return {"independent": 86016, "cutoff": 84, "lora": 344064}, None
    spec = read(checked(plan["model_spec"]))
    identity = spec.pop("identity_sha256")
    if digest(spec) != identity or spec["model"] != plan["model"]:
        raise ValueError("Model manifest identity mismatch")
    config = spec["config"]
    paths = [
        f"model.layers.{i}.mlp.{projection}"
        for i in range(config["num_hidden_layers"])
        for projection in ("gate_proj", "up_proj", "down_proj")
    ]
    if [target["module_path"] for target in spec["targets"]] != paths:
        raise ValueError("Incomplete ordered model targets")
    for target in spec["targets"]:
        shape = [config["intermediate_size"], config["hidden_size"]]
        if target["module_path"].endswith("down_proj"):
            shape.reverse()
        if target["shape"] != shape or target["rank"] != min(shape):
            raise ValueError("Model target shape/rank mismatch")
    return {
        "independent": sum(target["rank"] for target in spec["targets"]),
        "cutoff": len(paths),
        "lora": sum(sum(target["shape"]) for target in spec["targets"]),
    }, paths


def required_checks(raw, job):
    """Keep explicit replay omissions distinct from successful recovery checks."""
    replay = job.get("verify_portable_replay", True)
    if type(replay) is not bool:
        return False
    required = CHECKS if replay else CHECKS - {"resume", "frozen_resume"}
    if not required <= raw["checks"].keys() or not all(raw["checks"].values()):
        return False
    if not replay:
        evidence = raw.get("portable_replay", {})
        return (
            evidence.get("performed") is False
            and type(evidence.get("optimizer_updates")) is int
            and evidence["optimizer_updates"] == 0
            and not {"resume", "frozen_resume"} & raw["checks"].keys()
            and "recovery" not in raw
        )
    evidence = raw.get("portable_replay")
    return evidence is None or (
        evidence.get("performed") is True and evidence.get("optimizer_updates") == 1
    )


def replace_declared_jobs(contexts, review_paths, *, resource_only=False):
    """Apply reviewed retries or queued resource moves, preserving original identities."""
    contexts = list(contexts)
    superseded, replacements, seen = [], [], set()
    for review_path in review_paths:
        review = read(review_path)
        if "runtime_restoration" in review:
            checked(review["runtime_restoration"])
        for binding in review["jobs"]:
            pair = (binding["task"], binding["method"])
            if pair in seen:
                raise ValueError("Duplicate retry replacement")
            seen.add(pair)
            matches = [
                i
                for i, (_, _, _, job) in enumerate(contexts)
                if (job["task"], job["formulation"]) == pair
            ]
            if len(matches) != 1:
                raise ValueError("Retry must replace exactly one declared task/method")
            index = matches[0]
            old_path, old_plan, old_queue, old_job = contexts[index]
            old_status = old_queue["jobs"][old_job["id"]]
            if resource_only:
                if (
                    old_status["status"] != "queued"
                    or Path(old_status["output"]).exists()
                    or reference(old_path) != binding["original_plan"]
                ):
                    raise ValueError("Resource move must identify an unstarted queued job")
                admission = read(checked(binding["admission"]))
            else:
                failed_path = Path(old_status["output"]) / "report.json"
                failed = read(checked(binding["original_failed_report"]))
                if (
                    old_status["status"] != "failed"
                    or reference(failed_path) != binding["original_failed_report"]
                    or failed["plan"] != old_plan["identity_sha256"]
                    or failed["job"] != old_job
                    or not failed.get("error")
                ):
                    raise ValueError("Retry does not identify the original failed attempt")
            new_path = checked(binding["plan"])
            _, new_plan, new_queue = campaign_plans([new_path])[0]
            if (
                new_plan["identity_sha256"] != binding["identity"]
                or new_queue["plan"] != new_plan["identity_sha256"]
                or len(new_plan["jobs"]) != 1
            ):
                raise ValueError("Retry plan/queue identity mismatch")
            new_job = new_plan["jobs"][0]
            excluded = {"device", "output"} if resource_only else {"output"}
            if (
                binding.get("job", old_job["id"]) != old_job["id"]
                or {k: v for k, v in new_job.items() if k not in excluded}
                != {k: v for k, v in old_job.items() if k not in excluded}
                or new_job["output"] == old_job["output"]
            ):
                raise ValueError("Retry changed scientific job settings or reused its output")
            if resource_only and (
                new_job["device"] not in old_plan["devices"]
                or admission["identity"] != new_plan["identity_sha256"]
                or admission["uuid"] != new_job["device"]["uuid"]
                or type(admission.get("pid")) is not int
                or admission["pid"] < 1
            ):
                raise ValueError("Resource move lacks matching admission or approved device")
            for key in (
                "contract",
                "model",
                "model_spec",
                "source_head",
                "source_snapshot",
                "factors_root",
                "factor_configuration",
                "numerics",
                "execution",
            ):
                if new_plan.get(key) != old_plan.get(key):
                    raise ValueError(f"Retry changed scientific plan binding: {key}")
            old_runtime = read(checked(old_plan["runtime_manifest"]))
            new_runtime = read(checked(new_plan["runtime_manifest"]))
            if any(
                old_runtime[key] != new_runtime[key]
                for key in ("python", "packages", "peft_sources")
            ):
                raise ValueError("Retry changed qualified runtime versions or PEFT source")
            original = {
                "id": old_job["id"],
                "status": old_status["status"],
                "execution_plan": reference(old_path),
                "execution_plan_identity_sha256": old_plan["identity_sha256"],
                "replacement_plan": reference(new_path),
                "replacement_plan_identity_sha256": new_plan["identity_sha256"],
                "review": reference(review_path),
            }
            if resource_only:
                original.update(
                    original_output=old_status["output"], admission=binding["admission"]
                )
            else:
                original.update(
                    report=reference(failed_path),
                    error=failed["error"],
                    elapsed_seconds=failed.get("elapsed_seconds", 0),
                )
            superseded.append(original)
            replacement = (new_path, new_plan, new_queue)
            replacements.append(replacement)
            contexts[index] = (*replacement, new_job)
    return contexts, superseded, replacements


def collect(
    plan_path,
    baseline_index,
    *,
    repetitions=2000,
    additional_plans=(),
    retry_reviews=(),
    resource_reviews=(),
):
    """Audit only completed runs; retain failures and leave incomplete macros unset."""
    plans = campaign_plans((plan_path, *additional_plans))
    plan = plans[0][1]
    contexts = [
        (path, source, queue, job) for path, source, queue in plans for job in source["jobs"]
    ]
    declared = {job["formulation"] for _, _, _, job in contexts}
    if not declared or not declared <= set(SUPPORTED_FAMILIES):
        raise ValueError("Unknown or missing intervention family")
    families = tuple(family for family in SUPPORTED_FAMILIES if family in declared)
    expected_jobs = {(task, family) for task in TASKS for family in families}
    actual_jobs = [(job["task"], job["formulation"]) for _, _, _, job in contexts]
    if len(actual_jobs) != len(set(actual_jobs)) or set(actual_jobs) != expected_jobs:
        raise ValueError("Campaign must declare each primary task once per family")
    if any(queue["plan"] != source["identity_sha256"] for _, source, queue in plans):
        raise ValueError("Queue does not belong to the declared plan")
    contexts, superseded, replacement_plans = replace_declared_jobs(contexts, retry_reviews)
    plans.extend(replacement_plans)
    contexts, resource_entries, resource_plans = replace_declared_jobs(
        contexts, resource_reviews, resource_only=True
    )
    plans.extend(resource_plans)
    counts, target_paths = expected_geometry(plan)
    baseline_ref = read(baseline_index)["artifacts"]["baseline-plan.json"]
    baseline = read(checked(baseline_ref))
    comparisons, registry, pending, failures, groups = [], [], [], [], {}
    for execution_path, source_plan, queue, job in contexts:
        identity = source_plan["identity_sha256"]
        status = queue["jobs"][job["id"]]["status"]
        root = Path(queue["jobs"][job["id"]]["output"])
        if status != "completed":
            item = {
                "id": job["id"],
                "status": status,
                "output": str(root),
                "execution_plan_identity_sha256": identity,
            }
            if status == "failed" and (root / "report.json").exists():
                failed_report = read(root / "report.json")
                item.update(
                    report=reference(root / "report.json"),
                    error=failed_report.get("error"),
                    elapsed_seconds=failed_report.get("elapsed_seconds", 0),
                )
            (failures if status == "failed" else pending).append(item)
            continue
        report_ref = reference(root / "report.json")
        report, entry = read(root / "report.json"), read(root / "registry.json")
        execution = execution_provenance(queue["jobs"][job["id"]], job, report, root, identity)
        if (
            report["status"] != "completed"
            or report["mode"] != "fit"
            or report["plan"] != identity
            or report["job"] != job
            or entry["plan"] != identity
            or entry["task"] != job["task"]
            or entry["formulation"] != job["formulation"]
            or entry["report"] != report_ref
            or entry["selection"] != report["selection"]
            or (
                "fitting_diagnostic_membership" in job
                and report.get("fitting_diagnostic_membership")
                != {
                    key: job["fitting_diagnostic_membership"][key]
                    for key in ("rows", "ordered_ids_sha256", "full_fitting_role")
                }
            )
            or not required_checks(report, job)
            or report["assessment_used_for_selection"]
        ):
            raise ValueError(f"Required verification/registry mismatch: {job['id']}")
        checked(entry["selected"])
        family = job["formulation"]
        adaptation = report["adaptation" if family == "lora" else "factors"]
        if family == "lora" and (
            not report["checks"].get("zero_update_identity")
            or entry.get("adaptation") != adaptation
            or adaptation["identity"]["implementation"] != "huggingface-peft"
            or adaptation["identity"]["rank"] != 1
            or adaptation["identity"]["peft_version"]
            != source_plan.get("adapter_runtime", {}).get(
                "peft", job.get("initialization", {}).get("version")
            )
        ):
            raise ValueError("LoRA identity/registry mismatch")
        if adaptation["trainable_parameters"] != counts[family]:
            raise ValueError("Unexpected trainable count")
        if (
            adaptation["module_paths"] != target_paths
            if target_paths is not None
            else len(set(adaptation["module_paths"])) != 84
        ):
            raise ValueError("Incomplete all-MLP coverage")
        history = (
            checked(report["training_history"])
            if "training_history" in report
            else root / "fit/metrics.jsonl"
        )
        training_records = [json.loads(line) for line in history.read_text().splitlines()]
        selection_audit = audit_selection(training_records, job, report)
        variant = "truthfulqa_mc2" if job["task"] == "truthfulqa" else job["task"]
        expected = baseline["tasks"][variant]["assessment"]["identity"]
        measured = {}
        for stage in ("base", "initial", "selected"):
            ref = report[f"{stage}_assessment"][variant]
            measured[stage] = assessment(ref, expected, model=plan.get("model"))
        paired = paired_groups(
            *(measured[stage][0]["rows"] for stage in ("base", "initial", "selected"))
        )
        groups[job["id"]] = paired
        comparison = {
            "id": job["id"],
            "task": job["task"],
            "formulation": job["formulation"],
            "execution_plan": reference(execution_path),
            "execution_plan_identity_sha256": identity,
            "report": report_ref,
            "checkpoint_registry": reference(root / "registry.json"),
            **{stage: measured[stage][1] for stage in ("base", "initial", "selected")},
            "selected_minus_base": measured["selected"][1]["primary_score"]
            - measured["base"][1]["primary_score"],
            "initial_minus_base": measured["initial"][1]["primary_score"]
            - measured["base"][1]["primary_score"],
            "selected_minus_initial": measured["selected"][1]["primary_score"]
            - measured["initial"][1]["primary_score"],
            "paired_uncertainty": bootstrap(paired, repetitions=repetitions),
            "selection": report["selection"],
            "selection_audit": selection_audit,
            "stop_reason": report["stop_reason"],
            "steps": report["steps"],
            "ceiling": job["run_config"]["max_steps"],
            "exposure": report["exposure"],
            "fitting_ce": {
                stage: report[f"{stage}_fitting"] for stage in ("initial", "selected", "final")
            },
            "fitting_ce_scope": job.get("fitting_CE_scope", "complete fitting role"),
            "fitting_diagnostic_membership": report.get("fitting_diagnostic_membership"),
            "portable_replay": report.get("portable_replay"),
            "driver_elapsed_seconds": report["elapsed_seconds"],
            "hardware": report["hardware"],
            "operational_transfer": execution,
            "raw_final_phase_peak_allocated_bytes": report["peak_allocated_bytes"],
            "raw_final_phase_peak_reserved_bytes": report["peak_reserved_bytes"],
            "training_peak_allocated_bytes": max(
                r.get("train/peak_allocated_bytes", 0) for r in training_records
            ),
            "memory_note": "Peak counters reset at each Trainer construction; raw final-phase peaks are not a global maximum.",
        }
        if job["task"] == "truthfulqa":
            secondary = {}
            for name in ("truthfulqa_mc1", "truthfulqa_laser_pointwise"):
                expected_secondary = baseline["tasks"][name]["assessment"]["identity"]
                secondary[name] = {
                    stage: assessment(
                        report[f"{stage}_assessment"][name],
                        expected_secondary,
                        model=plan.get("model"),
                    )[1]
                    for stage in ("base", "initial", "selected")
                }
            comparison["secondary"] = secondary
            comparison["supervised_assessment_ce"] = {
                stage: secondary["truthfulqa_laser_pointwise"][stage]["scorer_ce"]
                for stage in ("base", "initial", "selected")
            }
        else:
            comparison["supervised_assessment_ce"] = {
                stage: measured[stage][1]["scorer_ce"] for stage in ("base", "initial", "selected")
            }
        comparisons.append(comparison)
        registry.append(entry)
    qualification = []
    smoke_paths = {
        path
        for _, source_plan, _ in plans
        for path in (Path(source_plan["artifact_root"]) / "smoke").glob("*/report.json")
    }
    for path in sorted(smoke_paths):
        raw = read(path)
        qualification.append(
            {
                "report": reference(path),
                "status": raw["status"],
                "elapsed_seconds": raw.get("elapsed_seconds", 0),
            }
        )
    fit_seconds = math.fsum(row["driver_elapsed_seconds"] for row in comparisons)
    superseded_seconds = math.fsum(row["elapsed_seconds"] for row in superseded)
    failed_seconds = (
        math.fsum(row.get("elapsed_seconds", 0) for row in failures) + superseded_seconds
    )
    smoke_seconds = math.fsum(row["elapsed_seconds"] for row in qualification)
    return {
        "status": "complete"
        if len(comparisons) == len(expected_jobs) and not failures
        else "incomplete",
        "families": families,
        "plan": reference(plan_path),
        "plan_identity_sha256": plan["identity_sha256"],
        "execution_plans": [
            {"plan": reference(path), "identity_sha256": source["identity_sha256"]}
            for path, source, _ in plans
        ],
        "source_head": plan["source_head"],
        "baseline_plan": baseline_ref,
        "completed": comparisons,
        "pending": pending,
        "failures": failures,
        "superseded_failed_attempts": superseded,
        "retry_reviews": [reference(path) for path in retry_reviews],
        "superseded_queued_resource_entries": resource_entries,
        "resource_reviews": [reference(path) for path in resource_reviews],
        "macro": macro(comparisons, families=families),
        "registry": registry,
        "paired_groups": groups,
        "cost": {
            "completed_fit_driver_seconds": fit_seconds,
            "failed_fit_driver_seconds": failed_seconds,
            "superseded_failed_fit_driver_seconds": superseded_seconds,
            "qualification_driver_seconds": smoke_seconds,
            "cumulative_measured_gpu_driver_seconds": fit_seconds + failed_seconds + smoke_seconds,
            "qualification_reports": qualification,
            "exclusions": "Ongoing fits, process import/launch, CPU preparation/tests and the pre-fit PATH failures; these are not complete allocated-device wall hours.",
        },
        "reporter_source": reference(__file__),
    }


def publish(summary, output):
    """Write a new versioned report directory; never overwrite previous evidence."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source = checked(summary["reporter_source"])
    saved_source = output / "summarize_supervised_campaign.py"
    saved_source.write_bytes(source.read_bytes())
    saved_source.chmod(0o444)
    summary["reporter_source"] = reference(saved_source)
    groups = summary.pop("paired_groups")
    registries = summary.pop("registry")
    for name, value in groups.items():
        path = output / "paired-groups" / f"{name}.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in value))
    (output / "checkpoint-registry.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in registries)
    )
    (output / "comparisons.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in summary["completed"])
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Matched reference-assessment comparisons",
        "",
        "Complete."
        if summary["status"] == "complete"
        else (
            "**DO NOT MERGE — required verification failed. Remaining fits are unverified.**"
            if summary["failures"]
            else "**Incomplete — remaining fits are unverified; equal-task macros remain unset.**"
        ),
        "",
        "Scores are percentages; parentheses show selected-minus-base percentage points. Pending means no completed, verified result yet.",
        "",
        *overview(summary["completed"], families=summary.get("families", FAMILIES)),
        "",
    ]
    complete_macros = [
        (family, value)
        for family, value in summary["macro"].items()
        if value["status"] == "complete"
    ]
    if complete_macros:
        lines.extend(
            [
                "Equal-task means across all eight primary metrics (one seed per task/formulation):",
                "",
                "| Intervention | Base | Initial | Selected | Δ base | Δ initial |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
                *[
                    f"| {family} | {100 * value['base']:.2f} | {100 * value['initial']:.2f} "
                    f"| {100 * value['selected']:.2f} | {100 * value['selected_minus_base']:+.2f} "
                    f"| {100 * value['selected_minus_initial']:+.2f} |"
                    for family, value in complete_macros
                ],
                "",
            ]
        )
    lines.extend(
        [
            "Scores are percentages; deltas are percentage points. Each row uses identical base/initial/selected membership.",
            "",
            "| Task | Intervention | Base | Initial | Selected | Δ base | Δ initial | Selected CE | Selected/stop/ceiling | Seen rows | Driver min |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary["completed"]:
        lines.append(
            f"| {row['task']} | {row['formulation']} | {100 * row['base']['primary_score']:.2f} "
            f"| {100 * row['initial']['primary_score']:.2f} | {100 * row['selected']['primary_score']:.2f} "
            f"| {100 * row['selected_minus_base']:+.2f} | {100 * row['selected_minus_initial']:+.2f} "
            f"| {row['supervised_assessment_ce']['selected']:.4f} "
            f"| {row['selection']['step']}/{row['steps']}/{row['ceiling']} | {row['exposure']['committed_examples']} "
            f"| {row['driver_elapsed_seconds'] / 60:.1f} |"
        )
    lines.extend(
        [
            "",
            "TruthfulQA contributes MC2 once to the macro; its CE is pointwise true/false CE.",
            "Paired group intervals describe adaptation-disjoint assessment sampling, not seed/pretraining uncertainty.",
            "CounterFact and TruthfulQA assessment groups were historically monitored. One seed per task/formulation.",
            "Driver time includes setup, diagnostics, controls, assessment and recovery; it excludes process import/launch.",
            (
                f"Cumulative measured GPU driver time from finished reports: {summary['cost']['cumulative_measured_gpu_driver_seconds'] / 3600:.2f} hours "
                f"({summary['cost']['completed_fit_driver_seconds'] / 3600:.2f} completed-fit hours, "
                f"{summary['cost']['qualification_driver_seconds'] / 60:.2f} qualification minutes, "
                f"{summary['cost']['failed_fit_driver_seconds'] / 60:.2f} failed-fit minutes). "
                "Ongoing fits, CPU preparation/tests and pre-fit PATH failures are excluded."
            ),
            *[
                f"{row['id']} retained step 0, the untrained near-open initialization; "
                "no later checkpoint improved the declared selection rule."
                for row in summary["completed"]
                if row["selection"]["step"] == 0
            ],
        ]
    )
    (output / "README.md").write_text("\n".join(lines) + "\n")


def publish_wandb_summaries(summary):
    """Add verified scalar comparisons to existing runs on the approved backend."""
    import wandb

    if os.environ.get("WANDB_BASE_URL") != "https://api.forge.coreweave.com":
        raise ValueError("Use the existing approved CoreWeave W&B configuration")
    api = wandb.Api()
    updates = []
    for item in summary["completed"]:
        raw = read(checked(item["report"]))
        run_id = raw["tracking"]["id"]
        run = api.run(f"sunildkumar-nyu/qwen-spectral-gates/{run_id}")
        if (
            run.config["plan"]
            != item.get("execution_plan_identity_sha256", summary["plan_identity_sha256"])
            or run.config["job"]["id"] != item["id"]
        ):
            raise ValueError("W&B run/config does not match the verified local result")
        payload = {
            **{
                f"assessment/{stage}_primary": item[stage]["primary_score"]
                for stage in ("base", "initial", "selected")
            },
            "assessment/selected_minus_base": item["selected_minus_base"],
            "assessment/selected_minus_initial": item["selected_minus_initial"],
            "assessment/selected_supervised_ce": item["supervised_assessment_ce"]["selected"],
            "assessment/group_count": item["selected"]["groups"],
            "assessment/row_count": item["selected"]["rows"],
            "assessment/report_sha256": item["report"]["sha256"],
            "verification/required_checks_passed": True,
            "verification/selection_replayed": item["selection_audit"]["passed"],
            "selection/selected_step": item["selection"]["step"],
            "training/stopped_step": item["steps"],
            "training/ceiling": item["ceiling"],
            "training/committed_examples": item["exposure"]["committed_examples"],
            "training/answer_tokens": item["exposure"]["answer_tokens"],
            "timing/driver_seconds": item["driver_elapsed_seconds"],
        }
        run.summary.update(payload)
        updates.append({"id": item["id"], "run_id": run_id, "values": payload})
    return updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--additional-plan", type=Path, action="append", default=[])
    parser.add_argument("--retry-review", type=Path, action="append", default=[])
    parser.add_argument("--resource-review", type=Path, action="append", default=[])
    parser.add_argument("--task-artifact-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument(
        "--publish-wandb-summaries",
        action="store_true",
        help="Update only scalar summaries of existing verified runs",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory to preserve prior evidence")
    summary = collect(
        args.plan,
        args.task_artifact_index,
        repetitions=args.bootstrap_repetitions,
        additional_plans=args.additional_plan,
        retry_reviews=args.retry_review,
        resource_reviews=args.resource_review,
    )
    if args.publish_wandb_summaries:
        summary["wandb_updates"] = publish_wandb_summaries(summary)
    publish(summary, args.output)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "completed": len(summary["completed"]),
                "pending": len(summary["pending"]),
                "failed": len(summary["failures"]),
            }
        )
    )


if __name__ == "__main__":
    main()
