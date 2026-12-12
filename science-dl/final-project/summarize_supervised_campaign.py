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
PROJECTED_ARMS = {
    "attenuation": (0, 1),
    "amplification": (0, 2),
    "reversal": (-1, 1),
}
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
            result[family] = {
                "status": "incomplete",
                "completed_tasks": names,
                "score": None,
            }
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
    labels = {
        "independent": "Independent gates",
        "cutoff": "Cutoff gates",
        "lora": "LoRA",
    }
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


STRICT_BASELINE_POLICY = "strict-shared-baseline"
OWN_RUN_BASELINE_POLICY = "qualified-own-run-baselines"
REVIEWED_OWN_RUN_POLICY = "b01ea46ae363135e82ade5e4b60e14adcaf03f1145026800986dcfc329ff7e18"


def baseline_policy(mode, policy_ref):
    """Require explicit opt-in plus the exact separately reviewed scientific policy."""
    if mode == STRICT_BASELINE_POLICY:
        if policy_ref is not None:
            raise ValueError("Strict default does not accept an own-run policy reference")
        return {"mode": mode, "reviewed_policy": None}
    if (
        mode != OWN_RUN_BASELINE_POLICY
        or policy_ref is None
        or policy_ref["sha256"] != REVIEWED_OWN_RUN_POLICY
    ):
        raise ValueError("Qualified own-run mode requires its exact reviewed policy")
    policy = read(checked(policy_ref))
    if (
        policy["reviewer"] != "029"
        or policy["policy_id"] != "qualified-own-run-baselines-v1-PROPOSED"
        or policy["raw_reports_or_tolerances_changed"] is not False
    ):
        raise ValueError("Unreviewed own-run scientific policy")
    return {
        "mode": mode,
        "reviewed_policy": policy_ref,
        "policy_id": policy["policy_id"],
        "scope": "Own-run matched comparisons only; strict shared-baseline equivalence and publication authorization are separate.",
    }


def own_run_archive_evidence(
    plan, job, raw, variant, measured, stage_refs, *, finalization_ref=None
):
    """Bind each stage to its own archived case, role, native profile and allocation."""
    root = Path(job["output"]).resolve()
    native_ref = reference(root / "fit/run.json")
    native = read(checked(native_ref))
    identity = native["metadata"]["task_identity"]
    model = plan["model"]
    runtime = read(checked(plan["runtime_manifest"]))
    software = native["software"]
    if (
        software.get("python") != runtime["python"]
        or not {"torch", "transformers"} <= software.keys()
        or any(
            runtime["packages"].get(key) != value
            for key, value in software.items()
            if key != "python"
        )
    ):
        raise ValueError("Own-run native software differs from qualified runtime")
    source = read(checked(plan["source_snapshot"]))
    if (
        not model.get("name")
        or not model.get("revision")
        or raw["plan"] != plan["identity_sha256"]
        or raw["job"] != job
        or raw["hardware"]["uuid"] != job["device"]["uuid"]
        or raw["hardware"]["host"].split(".")[0].lower() != job["device"]["host"]
        or identity["campaign_plan"] != plan["identity_sha256"]
        or identity["source_head"] != plan["source_head"]
        or source["head"] != plan["source_head"]
        or not identity["model_manifest"]
        or identity["tokenization"]["model"] != model["name"]
        or identity["tokenization"]["tokenizer_revision"] != model["revision"]
        or identity["tokenization"]["max_length"] != plan["tokenizer_max_length"]
    ):
        raise ValueError("Own-run native model/source/tokenizer/case identity mismatch")
    if plan.get("model_spec"):
        spec = read(checked(plan["model_spec"]))
        if (
            identity["model_manifest"] != spec["identity_sha256"]
            or spec["model"] != model
            or digest({key: value for key, value in spec.items() if key != "identity_sha256"})
            != spec["identity_sha256"]
        ):
            raise ValueError("Own-run model manifest mismatch")
    stages, profile = {}, None
    for stage in ("base", "initial", "selected"):
        ref = stage_refs[stage]
        archive, metric = measured[stage]
        allocation = raw["hardware"]
        archive_root = root
        if stage == "base" and finalization_ref is not None:
            final = read(checked(finalization_ref))
            if ref != final["base_assessment"][variant]:
                raise ValueError("Own-run linked dense baseline differs from accepted finalizer")
            archive_root = Path(finalization_ref["path"]).parent.resolve()
            allocation = final["hardware"]
        expected_path = archive_root / "assessment" / stage / (variant + ".json")
        if checked(ref).resolve() != expected_path:
            raise ValueError("Own-run assessment is a cross-run or wrong-stage archive alias")
        if (
            archive["identity"]["task"] != job["task"]
            or archive["identity"]["evaluation_variant"] != variant
            or archive["tokenization"] != identity["tokenization"]
        ):
            raise ValueError("Own-run assessment role/task/tokenization mismatch")
        cfg = archive["measurement_configuration"]
        if profile is None:
            profile = cfg
        if (
            cfg != profile
            or cfg["model"] != model
            or type(cfg["batch_size"]) is not int
            or cfg["batch_size"] != job["evaluation_batch"]
            or type(cfg["max_length"]) is not int
            or cfg["max_length"] != plan["tokenizer_max_length"]
            or cfg["python"] != runtime["python"]
            or cfg["cuda_runtime"] != allocation["cuda_runtime"]
            or cfg["scorer_sha256"] != source["files"]["suite_scoring.py"]
            or not {"torch", "transformers", "tokenizers", "huggingface-hub", "numpy"}
            <= cfg["software"].keys()
            or any(runtime["packages"].get(k) != v for k, v in cfg["software"].items())
            or cfg["numerics"]["dtype"] != plan["numerics"]["dtype"]
            or cfg["numerics"]["attention"] != plan["numerics"]["attention"]
            or cfg["numerics"]["tf32_matmul"] is not False
            or cfg["numerics"]["tf32_cudnn"] is not False
            or cfg["numerics"]["deterministic_algorithms"] is not True
        ):
            raise ValueError("Own-run scorer/batch/model/runtime/numerical profile mismatch")
        if ref.get("identity", archive["identity"]) != archive["identity"] or (
            "metrics" in ref and ref["metrics"] != archive["metrics"]
        ):
            raise ValueError("Own-run raw candidate identity/metrics differ from archive")
        stages[stage] = {
            "assessment": {"path": ref["path"], "sha256": ref["sha256"]},
            "allocation": allocation,
            "metrics": metric,
        }
    return {
        "native_training_metadata": native_ref,
        "model": model,
        "assessment_identity": measured["base"][0]["identity"],
        "tokenization": identity["tokenization"],
        "measurement_configuration": profile,
        "stages": stages,
    }


def shared_baseline_diagnostic(comparisons, *, families=FAMILIES):
    """Run the unchanged strict test; only its exact known equivalence error is scoped."""
    pairs = [(row["task"], row["formulation"]) for row in comparisons]
    if len(pairs) != len(set(pairs)) or not set(pairs) <= {
        (task, family) for task in TASKS for family in families
    }:
        raise ValueError("Duplicate or unknown own-run task/formulation")
    status = "PASS"
    try:
        overview(comparisons, families=families)
    except ValueError as error:
        if str(error) != "Matched base scores disagree across formulations":
            raise
        status = "FAIL"
    differences = []
    for task in TASKS:
        rows = [row for row in comparisons if row["task"] == task]
        for index, left in enumerate(rows):
            for right in rows[index + 1 :]:
                differences.append(
                    {
                        "task": task,
                        "left_formulation": left["formulation"],
                        "right_formulation": right["formulation"],
                        "left_base": left["base"]["primary_score"],
                        "right_base": right["base"]["primary_score"],
                        "difference": left["base"]["primary_score"]
                        - right["base"]["primary_score"],
                        "left_base_archive": left["own_run_evidence"]["primary"]["stages"]["base"][
                            "assessment"
                        ],
                        "right_base_archive": right["own_run_evidence"]["primary"]["stages"][
                            "base"
                        ]["assessment"],
                    }
                )
    complete = {(row["task"], row["formulation"]) for row in comparisons} == {
        (task, family) for task in TASKS for family in families
    }
    if status == "PASS" and not differences:
        status = "NOT_COMPARABLE"
    elif status == "PASS" and not complete:
        status = "INCOMPLETE"
    return {
        "status": status,
        "coverage": "complete" if complete else "partial",
        "abs_tol": 1e-12,
        "rel_tol": 0,
        "validator": "unchanged overview primary-score shared-baseline test",
        "scope": "Primary score agreement only; not state/logit/CE or hardware equivalence, not publication authorization.",
        "raw_differences": differences,
    }


def own_run_overview(comparisons, *, families=FAMILIES):
    """Display a separate dense baseline for every task/formulation, never a global column."""
    lines = [
        "| Task | Formulation | Own dense | Own initial | Selected | Delta own dense | Delta initial | Own-delta 95% paired CI | Initial-delta 95% paired CI | Selected/final state |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for task in TASKS:
        for family in families:
            rows = [
                row for row in comparisons if row["task"] == task and row["formulation"] == family
            ]
            if len(rows) > 1:
                raise ValueError("Duplicate own-run task/formulation")
            if not rows:
                lines.append(
                    f"| {task} | {family} | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Unverified |"
                )
                continue
            row = rows[0]
            if row["selection"]["step"] == 0:
                state = (
                    "step 0: untrained zero-update LoRA initialization"
                    if family == "lora"
                    else "step 0: untrained near-open initialization"
                )
            else:
                state = f"selected step {row['selection']['step']}"
            dense_ci = row["paired_uncertainty"]["selected_minus_base_95"]
            initial_ci = row["paired_uncertainty"]["selected_minus_initial_95"]
            lines.append(
                f"| {task} | {family} | {100 * row['base']['primary_score']:.2f} | {100 * row['initial']['primary_score']:.2f} | {100 * row['selected']['primary_score']:.2f} | {100 * row['selected_minus_base']:+.6f} | {100 * row['selected_minus_initial']:+.6f} | [{100 * dense_ci[0]:+.6f}, {100 * dense_ci[1]:+.6f}] | [{100 * initial_ci[0]:+.6f}, {100 * initial_ci[1]:+.6f}] | {state}; final {row['steps']}/{row['ceiling']} |"
            )
    return lines


def verify_own_run_export(summary):
    """Reject changed scoped scores or a relabeled shared-baseline diagnostic before output."""
    policy = summary["reporting_policy"]
    if baseline_policy(policy["mode"], policy["reviewed_policy"]) != policy:
        raise ValueError("Own-run serialized policy differs from reviewed selector")
    if summary["publication_authorization"] != {
        "status": "not_granted",
        "required": "Separate exact source, input/command, output and publication review",
    }:
        raise ValueError("Own-run verification cannot grant publication authorization")
    baseline = read(checked(summary["baseline_plan"]))
    for row in summary["completed"]:
        variant = "truthfulqa_mc2" if row["task"] == "truthfulqa" else row["task"]
        native = read(checked(row["report"]))
        plan = read(checked(row["execution_plan"]))
        job = native["job"]
        if (
            row["id"] != job["id"]
            or row["task"] != job["task"]
            or row["formulation"] != job["formulation"]
            or plan["model"] != summary["model"]
            or native["plan"] != row["execution_plan_identity_sha256"]
        ):
            raise ValueError("Own-run export mixed case/model/execution identities")
        finalization_ref = row.get("linked_acceptance", {}).get("finalization")
        variants = [
            (
                variant,
                row["own_run_evidence"]["primary"],
                {stage: row[stage] for stage in ("base", "initial", "selected")},
            )
        ]
        variants += [
            (name, evidence, row["secondary"][name])
            for name, evidence in row["own_run_evidence"]["secondary"].items()
        ]
        for name, evidence, expected_metrics in variants:
            stage_refs = {
                stage: native[f"{stage}_assessment"][name] for stage in ("initial", "selected")
            }
            stage_refs["base"] = (
                read(checked(finalization_ref))["base_assessment"]
                if finalization_ref
                else native["base_assessment"]
            )[name]
            measured = {
                stage: assessment(
                    stage_refs[stage],
                    baseline["tasks"][name]["assessment"]["identity"],
                    model=plan["model"],
                )
                for stage in ("base", "initial", "selected")
            }
            rebuilt = own_run_archive_evidence(
                plan, job, native, name, measured, stage_refs, finalization_ref=finalization_ref
            )
            if rebuilt != evidence or any(
                expected_metrics[stage] != value[1] for stage, value in measured.items()
            ):
                raise ValueError("Own-run export changed archived case scores or provenance")
        if (
            row["selected_minus_base"]
            != row["selected"]["primary_score"] - row["base"]["primary_score"]
            or row["initial_minus_base"]
            != row["initial"]["primary_score"] - row["base"]["primary_score"]
            or row["selected_minus_initial"]
            != row["selected"]["primary_score"] - row["initial"]["primary_score"]
        ):
            raise ValueError("Own-run export changed a case delta")
    if (
        shared_baseline_diagnostic(summary["completed"], families=summary["families"])
        != summary["strict_shared_baseline_diagnostic"]
    ):
        raise ValueError("Own-run export changed strict shared-baseline diagnostic")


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


def projected_assessment_delta(reference_rows, selected_rows, *, repetitions):
    """Compare two fixed interventions on paired CounterFact groups."""
    groups = paired_groups(reference_rows, reference_rows, selected_rows)
    return {
        "score_delta": metrics(selected_rows)["primary_score"]
        - metrics(reference_rows)["primary_score"],
        "paired_uncertainty": bootstrap(groups, repetitions=repetitions),
    }, groups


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


# These are narrow, independently reviewed exceptions, not a general FAIL waiver.
# New acceptance cases require an explicit source review.
REVIEWED_SOURCE_ADOPTION = "cf6a151d8d195b6ea7f0381d4e6962cf2b6ce7233f0ca00a3ab4af78263b00da"
REVIEWED_LINKED_ACCEPTANCES = {
    (
        "fever",
        "independent",
    ): "5857d5213e825773732d6bf16fd716201501c624818ebcbcffede43fd3a6aea9",
    (
        "fever",
        "cutoff",
    ): "9f2a39de7937b8740afdfce3fd108e9179e3d8a6c0d3117c3d564188c7306860",
    ("fever", "lora"): "8fa4313d7bb64c2fb1bf398335370d42eb90cb2d189b9ee135a0cec6b01c2fe8",
}

REVIEWED_HARDWARE_ADOPTIONS = {
    ("truthfulqa", "cutoff"): (
        "1bd06d27006d11efb214e96462dcd551afc6ff06a748a861853e78c553269cb6",
        "6a33ffaf18cf3fd64f09f9f81af286fb2824a2b551968cb697061029375fc2eb",
    ),
    ("truthfulqa", "lora"): (
        "118fd1ba39e93416d8443ea0af6dfe80e38886c6b89096a3dcd2941158a3ceea",
        "484d0a0e0c7641b2366a5e55bc1f5dc1a470a2471b668331692d346ec5cd9001",
    ),
    ("bios_profession", "cutoff"): (
        "a32ac6e03e9347262fc24bf85c2b4ce0efcd2c2b86d5bc2e2ebd8e9ebfeb2de0",
        "3fcc912a5f34d0ede709453b5f3050bc8124c16dcb4385a0235e7389213493cc",
    ),
    ("bios_gender", "lora"): (
        "5b5d84d6943de360464e21ca9c37b28bc1eaefca559d74576e77420ef885a821",
        "d3aacc975677e01463259daf98bac11abe13808fe8fdaac27055bc2cfd9e97c0",
    ),
}


# Exact operational receipts, not a GPU-class or arbitrary-admission allowance.
REVIEWED_TRUTHFUL_OPERATIONS = {
    "cutoff": {
        "actual_plan": "66a58891b55b08b39a07732de3724a1c8d71e7197d69c6f42a008660b37be406",
        "admission": "bad22ede8944ed835b42e232c8f9b78aa4d04891e795bd74a3357b2154a05e1b",
        "actual_adoption": "2d81d26151c07c497fe379e66081bc24f05ece6f61fa941e07f93be12e496044",
        "supersession": "236bdc645cb2cd8aefc0a9bf1df0ad70546681d1b37650599578e7f7d2b06d31",
        "hardware_release": "bee31cace15d1acd33f9e076b3404fc784013f17f0cd0665bdd750f9ad56d47e",
        "pid": 435380,
        "device": {
            "host": "bumbershoot2",
            "physical_index": 0,
            "uuid": "GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6",
            "model": "RTX 4090",
        },
    },
    "lora": {
        "actual_plan": "2ad558e5be7d6a34f322201e4b2a8acbf282951ccad717992f17abac71199c72",
        "admission": "bc2a5ef186478f8e72096856a4aed0ceb4689bbb431498ba003435da567893ed",
        "actual_adoption": "cb9c0b49cd4d5fcc1b0652c7810d3a12d085e7c47ceee5e45a41497aa82378b2",
        "supersession": "3256541b5664af5c6d33fe8c647330ed2c8ebf658cb737dd61374fa5574570f0",
        "hardware_release": "b622410d414fd655a174486595eff7a94ed3d066dc314e24dd747473e2cc5ede",
        "pid": 443552,
        "device": {
            "host": "bumbershoot2",
            "physical_index": 1,
            "uuid": "GPU-78f61f97-3526-216d-f682-95adf299afe8",
            "model": "RTX 4090",
        },
    },
}
for _truthful_pin in REVIEWED_TRUTHFUL_OPERATIONS.values():
    _truthful_pin.update(
        source_snapshot="3cf4219a1388c24f5521ec73377f9e103420780863630cde5c98ef26b6637992",
        runtime_manifest="e1ee12be0d8218a43068ebfba80a91f355ab42efa9e848d85e828dde86696d6c",
        source_adoption=REVIEWED_SOURCE_ADOPTION,
    )
del _truthful_pin


def truthful_hardware_adoption(row, declared, actual, job, binding):
    """Validate the two exact Truthful native schemas, retaining every raw receipt."""
    method = job["formulation"]
    pins = REVIEWED_TRUTHFUL_OPERATIONS[method]
    refs = {
        key: binding[key]
        for key in (
            "admission",
            "actual_adoption",
            "supersession",
            "hardware_release",
            "source_adoption",
        )
    }
    refs.update(
        actual_plan=row["actual_plan"],
        source_snapshot=actual["source_snapshot"],
        runtime_manifest=actual["runtime_manifest"],
    )
    if any(ref["sha256"] != pins[key] for key, ref in refs.items()):
        raise ValueError("Truthful operation is outside exact reviewed receipts")
    for ref in refs.values():
        checked(ref)
    proposal_ref, review_ref = binding["proposal"], binding["review"]
    proposal, review = read(checked(proposal_ref)), read(checked(review_ref))
    admission = read(checked(refs["admission"]))
    adopted = read(checked(refs["actual_adoption"]))
    aggregate = read(checked(refs["supersession"]))
    release = read(checked(refs["hardware_release"]))
    parent_ref = binding["active_parent_plan"]
    parent = read(checked(parent_ref))
    if (
        read(checked(row["actual_plan"])) != actual
        or read(checked(row["declared_plan"])) != declared
        or review.get("new_hardware_adoption_accepted_for_exact_plan") is not True
        or not str(review.get("reviewer", "")).startswith("029")
        or not review["checks"]
        or not all(v is True for v in review["checks"].values())
        or review["plan"] != row["actual_plan"]
        or review["identity"] != actual["identity_sha256"]
        or review["launcher"] != admission["launcher"]
        or review["device"] != pins["device"]
        or admission["plan"] != row["actual_plan"]
        or admission["identity_sha256"] != actual["identity_sha256"]
        or type(admission["pid"]) is not int
        or admission["pid"] != pins["pid"]
        or admission["host"] != pins["device"]["host"]
        or admission["device"] != pins["device"]
        or job["device"] != pins["device"]
        or len(actual["jobs"]) != 1
        or actual["jobs"][0] != job
        or actual["devices"] != [pins["device"]]
        or release["method"] != method
        or release["model"] != actual["model"]
        or release["qualified_resource"] != pins["device"]
        or release["eligible_devices"] != [pins["device"]]
        or release["runtime"] != actual["runtime"]
        or release["runtime_manifest"] != actual["runtime_manifest"]
        or actual["resource_qualification_review"] != refs["hardware_release"]
        or job["review"]["qualification_review"] != refs["hardware_release"]
        or actual["reviewed_source_adoption"] != refs["source_adoption"]
        or adopted["proposal"] != proposal_ref
        or adopted["actual_admission"] != refs["admission"]
        or adopted["actual_hardware_release"] != refs["hardware_release"]
    ):
        raise ValueError("Truthful exact hardware/admission identity mismatch")
    checked(admission["launcher"])
    checked(release["qualification_report"])
    checked(release["actual_verdict"])
    own_gate = release[
        "accepted_cutoff_firstfit" if method == "cutoff" else "accepted_lora_firstfit"
    ]
    checked(own_gate)
    if own_gate != actual["method_first_fit_gate"]["linked_actual_acceptance"]:
        raise ValueError("Truthful hardware release changed own first-fit gate")
    for ref, plan in (
        (row["declared_plan"], declared),
        (row["actual_plan"], actual),
        (parent_ref, parent),
    ):
        if (
            digest({k: v for k, v in plan.items() if k != "identity_sha256"})
            != plan["identity_sha256"]
        ):
            raise ValueError("Truthful noncanonical plan")
        checked(ref)
    compatible_context_plans(declared, actual, refs["source_adoption"])
    compatible_context_plans(declared, parent, refs["source_adoption"])
    if method == "cutoff":
        if (
            proposal["genuine_B1_ancestor"] != row["declared_plan"]
            or proposal["active_FC0_descendant"] != parent_ref
            or admission["proposed_hardware_adoption"] != proposal_ref
            or admission["review029"] != review_ref
            or aggregate["review029"] != review_ref
            or adopted["review029"] != review_ref
            or admission["supersession_sha256"] != refs["supersession"]["sha256"]
            or adopted["supersession"] != refs["supersession"]
            or adopted["actual_plan"] != row["actual_plan"]
            or adopted["actual_UUID"] != pins["device"]["uuid"]
            or adopted["genuine_original_B1_plan"] != row["declared_plan"]
            or adopted["active_FC0_plan"] != parent_ref
            or adopted["reviewed_source_adoption"] != refs["source_adoption"]
            or admission["hardware_release"] != refs["hardware_release"]
            or admission["own_cutoff_acceptance"] != own_gate
            or admission["only_Truthful_retired_three_FC_representations"] is not True
            or admission["FC_Wiki_untouched"] is not True
            or admission["r71_Truthful_never_launch"] is not True
        ):
            raise ValueError("Truthful cutoff raw receipt link mismatch")
        extras = proposal["unexecuted_FC0_continuations_to_retire"]
        if len(extras) != 2:
            raise ValueError("Truthful cutoff requires both obsolete continuations")
    else:
        wrapper_ref = adopted["exact_review029"]
        wrapper = read(checked(wrapper_ref))
        if (
            wrapper["review"] != review_ref
            or admission["review029"] != wrapper_ref
            or proposal["genuine_B1_original_plan"] != row["declared_plan"]
            or proposal["active_r55_plan"] != parent_ref
            or admission["proposed_new_hardware_adoption"] != proposal_ref
            or aggregate["review029"] != wrapper_ref
            or adopted["actual_B2_plan"] != row["actual_plan"]
            or adopted["B2_UUID"] != pins["device"]["uuid"]
            or adopted["genuine_original_B1_plan"] != row["declared_plan"]
            or adopted["active_r55_plan"] != parent_ref
            or adopted["source_adoption"] != refs["source_adoption"]
            or admission["all_Truthful_retirements"] != refs["supersession"]
            or adopted["all_Truthful_retirements"] != refs["supersession"]
            or admission["supersession"] != adopted["actual_r55_retirement"]
            or admission["unexecuted_B1_continuation_supersession"]
            != adopted["unexecuted_B1_continuation_retirement"]
            or admission["r75_B1_Truthful_NEVER_launch"] is not True
            or admission["existing_Epistemic_untouched"] is not True
        ):
            raise ValueError("Truthful LoRA raw receipt link mismatch")
        extras = [proposal["unexecuted_B1_Truthful_representation_to_retire"]]
    expected = [(parent_ref, None)] + [(entry["plan"], entry) for entry in extras]
    queue_paths = [str(checked(ref).parent / "queue.json") for ref, _ in expected]
    mappings = aggregate["mappings"]
    observed_paths = [m["queue"] for m in mappings]
    if (
        len(set(queue_paths)) != len(expected)
        or len(mappings) != len(expected)
        or len(set(observed_paths)) != len(mappings)
        or set(observed_paths) != set(queue_paths)
    ):
        raise ValueError("Truthful extra, missing or duplicate retirement mapping")
    for index, ((plan_ref, entry), queue_path) in enumerate(zip(expected, queue_paths)):
        source = read(checked(plan_ref))
        if (
            digest({k: v for k, v in source.items() if k != "identity_sha256"})
            != source["identity_sha256"]
        ):
            raise ValueError("Truthful retirement plan identity mismatch")
        compatible_context_plans(parent, source, refs["source_adoption"])
        matches = [j for j in source["jobs"] if j["id"] == job["id"]]
        if len(matches) != 1:
            raise ValueError("Truthful retirement lacks unique original job")
        old = matches[0]
        mapping = next(m for m in mappings if m["queue"] == queue_path)
        before, after = mapping["before"], mapping["after"]
        status = after["jobs"][job["id"]]
        if (
            before["plan"] != source["identity_sha256"]
            or after["plan"] != before["plan"]
            or set(before["jobs"]) != {j["id"] for j in source["jobs"]}
            or set(before["jobs"]) != set(after["jobs"])
            or [k for k in before["jobs"] if before["jobs"][k] != after["jobs"][k]] != [job["id"]]
            or before["jobs"][job["id"]]["status"] != "queued"
            or before["jobs"][job["id"]]["output"] != old["output"]
            or status["status"] != "superseded"
            or status["output"] != old["output"]
            or status.get("device") != before["jobs"][job["id"]].get("device")
            or Path(old["output"]).exists()
            or {k: v for k, v in old.items() if k not in {"device", "output", "review"}}
            != {k: v for k, v in job.items() if k not in {"device", "output", "review"}}
            or {k: v for k, v in old["review"].items() if k != "qualification_review"}
            != {k: v for k, v in job["review"].items() if k != "qualification_review"}
            or (
                entry is not None
                and (
                    entry["identity"] != source["identity_sha256"]
                    or entry["queued_entry_observed"] != before["jobs"][job["id"]]
                )
            )
        ):
            raise ValueError("Truthful retirement changed queued job or preserved entries")
        if method == "cutoff":
            if (
                status["superseded_by"]
                != {
                    "plan": row["actual_plan"]["path"],
                    "identity": actual["identity_sha256"],
                    "output": job["output"],
                }
                or status["review029"] != review_ref
            ):
                raise ValueError("Truthful cutoff nested replacement mismatch")
        else:
            receipt_ref = mapping["receipt"]
            target_ref = adopted[
                "actual_r55_retirement" if index == 0 else "unexecuted_B1_continuation_retirement"
            ]
            receipt = read(checked(receipt_ref))
            if (
                receipt_ref != target_ref
                or receipt["before"] != before
                or receipt["after"] != after
                or receipt["review029"] != wrapper_ref
                or receipt["replacement_plan"] != row["actual_plan"]
                or receipt["only_changed_job"] != job["id"]
                or receipt["other_entries_preserved"] is not True
                or receipt["existing_Epistemic_untouched"] is not True
                or status["replacement_plan"] != row["actual_plan"]["path"]
                or status["replacement_identity"] != actual["identity_sha256"]
                or status["root_supersession_receipt"] != receipt_ref["path"]
            ):
                raise ValueError("Truthful LoRA aggregate/separate retirement mismatch")
    return {
        "binding": row["new_hardware_binding"],
        "schema": "truthful-" + method,
        "retirements": len(mappings),
        "legacy_pool_guard_waived": False,
    }


def hardware_adoption(row, declared, actual, job):
    """Verify explicit observed-device adoption without changing the old pool guard."""
    binding = read(checked(row["new_hardware_binding"]))
    proposal_ref, review_ref = binding["proposal"], binding["review"]
    if (proposal_ref["sha256"], review_ref["sha256"]) != REVIEWED_HARDWARE_ADOPTIONS.get(
        (job["task"], job["formulation"])
    ):
        raise ValueError("Unreviewed hardware adoption")
    if job["task"] == "truthfulqa":
        return truthful_hardware_adoption(row, declared, actual, job, binding)
    proposal, review = read(checked(proposal_ref)), read(checked(review_ref))
    admission = read(checked(binding["admission"]))
    retirement = read(checked(binding["supersession"]))
    adopted = read(checked(binding["actual_adoption"]))
    release_ref = binding["hardware_release"]
    release = read(checked(release_ref))
    parent_ref = binding["active_parent_plan"]
    parent = read(checked(parent_ref))
    if (
        review.get("new_hardware_adoption_accepted_for_exact_plan") is not True
        or not review["checks"]
        or not all(v is True for v in review["checks"].values())
        or review["plan"] != row["actual_plan"]
        or review["identity"] != actual["identity_sha256"]
        or admission["plan"] != row["actual_plan"]
        or admission["identity_sha256"] != actual["identity_sha256"]
        or admission["device"] != job["device"]
        or admission["host"] != job["device"]["host"]
        or type(admission.get("pid")) is not int
        or admission["pid"] < 1
        or admission["supersession"] != binding["supersession"]
        or admission["proposed_new_hardware_adoption"] != proposal_ref
        or release["method"] != job["formulation"]
        or release["model"] != actual["model"]
        or job["device"] not in release["eligible_devices"]
        or release["qualified_resource"] != job["device"]
        or actual["resource_qualification_review"] != release_ref
        or job["review"]["qualification_review"] != release_ref
        or release["runtime_manifest"] != actual["runtime_manifest"]
        or release["runtime"] != actual["runtime"]
        or adopted["proposal"] != proposal_ref
        or adopted["actual_admission"] != binding["admission"]
        or adopted["actual_hardware_release"] != release_ref
        or adopted["actual_B2_plan"] != row["actual_plan"]
        or adopted.get("actual_B2_UUID", adopted.get("B2_UUID")) != job["device"]["uuid"]
        or adopted.get("B1_ancestor_plan", adopted.get("genuine_original_B1_plan"))
        != row["declared_plan"]
        or adopted.get("active_FC0_plan", adopted.get("active_r55_plan")) != parent_ref
        or adopted.get("reviewed_source_adoption", adopted.get("source_adoption"))
        != binding["source_adoption"]
    ):
        raise ValueError("Hardware adoption/admission binding mismatch")
    # Both actual sidecars retain the same evidence, with two historical field spellings.
    if (
        adopted.get("actual_supersession", adopted.get("actual_r55_retirement"))
        != binding["supersession"]
        or adopted.get("exact_029_review", adopted.get("exact_review029")) is None
    ):
        raise ValueError("Missing actual adoption retirement/review")
    actual_review = read(checked(adopted.get("exact_029_review", adopted.get("exact_review029"))))
    if actual_review.get("review", actual_review.get("verdict")) != review_ref or admission[
        "review029"
    ] != adopted.get("exact_029_review", adopted.get("exact_review029")):
        raise ValueError("Actual adoption cites another review")
    declared_ref = proposal.get("genuine_B1_ancestor", proposal.get("genuine_B1_original_plan"))
    active_ref = proposal.get("active_FC0_descendant", proposal.get("active_r55_plan"))
    if declared_ref != row["declared_plan"] or active_ref != parent_ref:
        raise ValueError("Hardware adoption changed genuine ancestry")
    compatible_context_plans(declared, parent, binding["source_adoption"])
    before, after = retirement["before"], retirement["after"]
    changes = [k for k in before["jobs"] if before["jobs"][k] != after["jobs"].get(k)]
    old = next(j for j in parent["jobs"] if j["id"] == job["id"])
    status = after["jobs"][job["id"]]
    if (
        digest({k: v for k, v in parent.items() if k != "identity_sha256"})
        != parent["identity_sha256"]
        or before["plan"] != after["plan"]
        or before["plan"] != parent["identity_sha256"]
        or set(before["jobs"]) != set(after["jobs"])
        or changes != [job["id"]]
        or before["jobs"][job["id"]]["status"] != "queued"
        or before["jobs"][job["id"]]["output"] != old["output"]
        or Path(old["output"]).exists()
        or status["status"] != "superseded"
        or status["replacement_identity"] != actual["identity_sha256"]
        or status["replacement_plan"] != row["actual_plan"]["path"]
        or {k: v for k, v in old.items() if k not in {"device", "output", "review"}}
        != {k: v for k, v in job.items() if k not in {"device", "output", "review"}}
    ):
        raise ValueError("Hardware adoption lacks single queued-job retirement")
    checked(release["qualification_report"])
    checked(release["actual_verdict"])
    if binding["source_adoption"] != actual["reviewed_source_adoption"]:
        raise ValueError("Hardware source adoption mismatch")
    return {"binding": row["new_hardware_binding"], "legacy_pool_guard_waived": False}


def native_lora_checkpoint(ref, raw, plan, base_digest):
    """Validate the adapter-only PEFT envelope on CPU, without constructing a model."""
    import torch

    counts, paths = expected_geometry(plan)
    spec = read(checked(plan["model_spec"]))
    adaptation = raw["adaptation"]
    identity = adaptation["identity"]
    expected = {
        "family": "lora",
        "implementation": "huggingface-peft",
        "rank": 1,
        "alpha": 1,
        "scaling": 1,
        "dropout": 0,
        "initialization": "kaiming-uniform-A-zero-B",
        "model": plan["model"]["name"],
        "revision": plan["model"]["revision"],
        "peft_version": plan.get("adapter_runtime", {}).get(
            "peft", raw["job"].get("initialization", {}).get("version")
        ),
        "base_sha256": base_digest,
        "trainable_parameters": counts["lora"],
    }
    if (
        any(identity.get(k) != v for k, v in expected.items())
        or adaptation["trainable_parameters"] != counts["lora"]
        or adaptation["module_paths"] != paths
        or raw["initial_identity"].get("exact_logits") is not True
        or raw["initial_identity"].get("backbone_hash") is not True
        or raw["checks"].get("zero_update_identity") is not True
    ):
        raise ValueError("Linked native PEFT identity mismatch")
    snapshot = torch.load(checked(ref), map_location="cpu", weights_only=True)
    targets = [
        {
            "module_path": t["module_path"],
            "shape": t["shape"],
            "target": {"family": "lora", "rank": 1, "alpha": 1, "dropout": 0},
        }
        for t in spec["targets"]
    ]
    if (
        snapshot.get("version") != 2
        or snapshot.get("format") != "qwen-mlp-peft-lora"
        or snapshot.get("manifest") != {"adaptation_identity": identity, "targets": targets}
    ):
        raise ValueError("Linked native PEFT checkpoint manifest mismatch")
    shapes = {}
    for target in targets:
        path, (out_features, in_features) = target["module_path"], target["shape"]
        shapes[path + ".lora_A.weight"] = (1, in_features)
        shapes[path + ".lora_B.weight"] = (out_features, 1)
    adapters = snapshot["adapters"]
    if set(adapters) != set(shapes) or any(
        tuple(adapters[k].shape) != shape
        or adapters[k].dtype != torch.float32
        or not bool(adapters[k].isfinite().all())
        for k, shape in shapes.items()
    ):
        raise ValueError("Linked native PEFT tensor coverage/shape/dtype/value mismatch")
    return {
        "checkpoint": ref,
        "identity": identity,
        "targets": len(targets),
        "trainable_parameters": sum(v.numel() for v in adapters.values()),
    }


def compatible_context_plans(old, new, adoption_ref=None):
    """Require the same science and runtime; permit only the reviewed source composition."""
    for key in (
        "contract",
        "model",
        "model_spec",
        "factors_root",
        "factor_configuration",
        "numerics",
        "execution",
        "manifest_identity_sha256",
        "runtime_overlay",
    ):
        if old.get(key) != new.get(key):
            raise ValueError(f"Context changed scientific plan binding: {key}")
    old_runtime = read(checked(old["runtime_manifest"]))
    new_runtime = read(checked(new["runtime_manifest"]))
    if any(old_runtime[key] != new_runtime[key] for key in ("python", "packages", "peft_sources")):
        raise ValueError("Context changed qualified runtime")
    for plan in (old, new):
        checked(plan["source_snapshot"])
    if (old["source_head"], old["source_snapshot"]) == (
        new["source_head"],
        new["source_snapshot"],
    ):
        return
    if adoption_ref is None or adoption_ref["sha256"] != REVIEWED_SOURCE_ADOPTION:
        raise ValueError("Context source change lacks exact reviewed adoption")
    adoption = read(checked(adoption_ref))
    for key in (
        "qualified_base_source",
        "adopted_source",
        "composition",
        "patch",
        "actual_029_code_review",
        "root_acceptance",
        "runtime_manifest",
    ):
        checked(adoption[key])
    allowed = {}
    for key in ("qualified_base_source", "adopted_source"):
        ref = adoption[key]
        manifest = read(checked(ref))
        allowed[ref["sha256"]] = manifest["head"]
    for plan in (old, new):
        if allowed.get(plan["source_snapshot"]["sha256"]) != plan["source_head"]:
            raise ValueError("Context source is outside reviewed composition")
    qualified = read(checked(adoption["runtime_manifest"]))
    if any(new_runtime[key] != qualified[key] for key in ("python", "packages", "peft_sources")):
        raise ValueError("Source adoption runtime mismatch")


def admission_schema_view(row, actual, job, *, source_adoption=None):
    """Check the real admission and queued descendant retirement behind a normalized view."""
    review = read(checked(row["resource_binding"]))
    native = read(checked(row["native_resource_binding"]))
    matches = [
        b for b in review["jobs"] if (b["task"], b["method"]) == (job["task"], job["formulation"])
    ]
    originals = [
        b for b in native["jobs"] if (b["task"], b["method"]) == (job["task"], job["formulation"])
    ]
    if len(matches) != 1 or len(originals) != 1:
        raise ValueError("Admission binding is not unique")
    binding, original = matches[0], originals[0]
    if {k: v for k, v in binding.items() if k != "admission"} != {
        k: v for k, v in original.items() if k != "admission"
    }:
        raise ValueError("Admission normalization changed resource review")
    view = read(checked(binding["admission"]))
    raw = read(checked(view["raw_admission"]))
    supersession_ref = row["active_FC0_descendant_supersession"]
    supersession = read(checked(supersession_ref))
    if (
        type(raw.get("pid")) is not int
        or type(view.get("pid")) is not int
        or raw["pid"] < 1
        or view["pid"] < 1
        or view["raw_admission"] != original["admission"]
        or binding["original_plan"] != row["declared_plan"]
        or binding["plan"] != row["actual_plan"]
        or raw["plan"] != row["actual_plan"]
        or binding["identity"] != actual["identity_sha256"]
        or binding.get("job", job["id"]) != job["id"]
        or raw["device"] != job["device"]
        or binding["replacement_output"] != job["output"]
        or view["identity"] != raw["identity_sha256"]
        or view["identity"] != actual["identity_sha256"]
        or view["uuid"] != raw["device"]["uuid"]
        or view["uuid"] != job["device"]["uuid"]
        or view["host"] != raw["host"]
        or view["host"] != job["device"]["host"]
        or view["pid"] != raw["pid"]
        or type(view["pid"]) is not int
        or view["pid"] < 1
        or view["supersession"] != supersession_ref
        or raw["supersession"] != supersession_ref
    ):
        raise ValueError("Normalized admission differs from actual admission")
    declared = read(checked(row["declared_plan"]))
    declared_jobs = [j for j in declared["jobs"] if j["id"] == job["id"]]
    if len(declared_jobs) != 1 or original["original_output"] != declared_jobs[0]["output"]:
        raise ValueError("Admission changed genuine original job/output")
    descendant_keys = (
        "active_descendant_plan",
        "active_descendant_output",
        "active_descendant_supersession_receipt",
    )
    has_descendant = any(k in original for k in descendant_keys)
    if has_descendant and not all(k in original for k in descendant_keys):
        raise ValueError("Admission lacks exact retirement parent binding")
    parent_ref = original["active_descendant_plan"] if has_descendant else original["original_plan"]
    parent = read(checked(parent_ref))
    if (
        digest({k: v for k, v in parent.items() if k != "identity_sha256"})
        != parent["identity_sha256"]
        or digest({k: v for k, v in declared.items() if k != "identity_sha256"})
        != declared["identity_sha256"]
        or (
            has_descendant
            and original["active_descendant_supersession_receipt"] != supersession_ref
        )
    ):
        raise ValueError("Admission retirement parent identity/ref mismatch")
    compatible_context_plans(declared, parent, source_adoption)
    compatible_context_plans(parent, actual, source_adoption)
    old_jobs = [j for j in parent["jobs"] if j["id"] == job["id"]]
    if len(old_jobs) != 1:
        raise ValueError("Admission retirement parent has no unique job")
    old = old_jobs[0]
    if (has_descendant and original["active_descendant_output"] != old["output"]) or {
        k: v for k, v in old.items() if k not in {"device", "output", "review"}
    } != {k: v for k, v in job.items() if k not in {"device", "output", "review"}}:
        raise ValueError("Admission retirement parent changed scientific job")
    before = supersession["before"]
    after = supersession["after"]
    changed = [k for k in before["jobs"] if before["jobs"][k] != after["jobs"].get(k)]
    retired = after["jobs"][job["id"]]
    if (
        set(before["jobs"]) != set(after["jobs"])
        or set(before["jobs"]) != {j["id"] for j in parent["jobs"]}
        or before["plan"] != after["plan"]
        or before["plan"] != parent["identity_sha256"]
        or before["jobs"][job["id"]]["output"] != old["output"]
        or retired["output"] != old["output"]
        or retired.get("device") != before["jobs"][job["id"]].get("device")
        or Path(old["output"]).exists()
        or changed != [job["id"]]
        or before["jobs"][job["id"]]["status"] != "queued"
        or retired["status"] != "superseded"
        or retired["replacement_identity"] != actual["identity_sha256"]
        or retired["replacement_plan"] != row["actual_plan"]["path"]
    ):
        raise ValueError("Admission lacks exact queued descendant supersession")
    return {
        "view": binding["admission"],
        "raw": view["raw_admission"],
        "supersession": supersession_ref,
        "retirement_parent_plan": parent_ref,
    }


NATIVE_RETIREMENT_CHAIN_INPUTS = {
    ("hotpotqa", "lora"): "61b56b74ba748ee75fa388fc38079955f98b0123fc9da746433abd891c3e8959",
    ("bios_profession", "lora"): "54f6d6176ef210873568d4aecbdb71c5c835023b6dba895a4cdc635fd7325659",
    ("epistemic", "lora"): "70fa440eaaa6a41f662f6a44bbfbf010792215716344d32e604eb73d9ca21bfa",
    ("wikidataqa", "lora"): "3d7d9f22a8e8fffe893e68fa4b6221297f281d2bd16d861140c642df4afb4438",
    ("wikidataqa", "cutoff"): "3d54a5196e7b14052851e498b16442526f627017a7c00e4c892d421dac953d8d",
}


def native_retirement_chain(row, declared, actual, job, *, source_adoption=None):
    """Read five exact applied native chains without rewriting their receipt schemas."""
    binding_ref = row["native_retirement_binding"]
    pair = job["task"], job["formulation"]
    if binding_ref["sha256"] != NATIVE_RETIREMENT_CHAIN_INPUTS.get(pair):
        raise ValueError("Unreviewed native retirement chain")
    binding = read(checked(binding_ref))
    raw = read(checked(binding["admission"]))
    retirement = read(checked(binding["retirement"]))
    review = read(checked(binding["exact_plan_review"]))
    if (
        binding["kind"] != "native-applied-retirement-chain-v1-PROPOSED"
        or (binding["task"], binding["method"]) != pair
        or binding["declared_plan"] != row["declared_plan"]
        or binding["actual_plan"] != row["actual_plan"]
        or binding["actual_identity"] != actual["identity_sha256"]
        or binding["job"] != job["id"]
        or binding["source_adoption"] != source_adoption
        or type(raw.get("pid")) is not int
        or raw["pid"] < 1
        or raw["device"] != job["device"]
        or raw["host"] != job["device"]["host"]
        or raw["identity_sha256"] != actual["identity_sha256"]
        or not str(review.get("state", "")).startswith("PASS ")
        or not review["checks"]
        or not all(value is True for value in review["checks"].values())
    ):
        raise ValueError("Native chain admission/identity/review mismatch")
    # Validate every present spelling; no conflicting alias may hide behind a fallback.
    for container, name, expected in (
        (raw, "plan", row["actual_plan"]),
        (raw, "plan_sha256", row["actual_plan"]["sha256"]),
        (raw, "review029", binding["exact_plan_review"]),
        (raw, "review029_sha256", binding["exact_plan_review"]["sha256"]),
        (retirement, "review029", binding["exact_plan_review"]),
        (retirement, "review029_sha256", binding["exact_plan_review"]["sha256"]),
        (raw, "supersession", binding["retirement"]),
        (raw, "supersession_sha256", binding["retirement"]["sha256"]),
        (raw, "supersession_receipt_sha256", binding["retirement"]["sha256"]),
    ):
        if name in container and container[name] != expected:
            raise ValueError("Conflicting native chain reference alias")
    for names in (
        ("plan", "plan_sha256"),
        ("review029", "review029_sha256"),
        ("supersession", "supersession_sha256", "supersession_receipt_sha256"),
    ):
        if not any(name in raw for name in names):
            raise ValueError("Native chain lacks required admission reference")
    if not any(name in retirement for name in ("review029", "review029_sha256")):
        raise ValueError("Native retirement lacks exact review binding")
    reviewed = review.get("reviewed_plans", [review])
    matches = [item for item in reviewed if item.get("plan") == row["actual_plan"]]
    if len(matches) != 1 or matches[0]["identity"] != actual["identity_sha256"]:
        raise ValueError("Native chain review does not bind the exact actual plan")
    for value, ref in ((declared, row["declared_plan"]), (actual, row["actual_plan"])):
        if (
            read(checked(ref)) != value
            or digest({k: v for k, v in value.items() if k != "identity_sha256"})
            != value["identity_sha256"]
        ):
            raise ValueError("Native chain plan is not canonical or hash-bound")
    compatible_context_plans(declared, actual, source_adoption)
    mappings = retirement.get("mappings", [retirement])
    parents = binding["retirement_parent_plans"]
    if (
        not mappings
        or len(mappings) != len(parents)
        or len({ref["path"] for ref in parents}) != len(parents)
    ):
        raise ValueError("Native chain lacks every unique retirement parent")
    for mapping, parent_ref in zip(mappings, parents, strict=True):
        parent = read(checked(parent_ref))
        if (
            digest({k: v for k, v in parent.items() if k != "identity_sha256"})
            != parent["identity_sha256"]
        ):
            raise ValueError("Native retirement parent identity mismatch")
        compatible_context_plans(declared, parent, source_adoption)
        compatible_context_plans(parent, actual, source_adoption)
        old_jobs = [item for item in parent["jobs"] if item["id"] == job["id"]]
        if len(old_jobs) != 1:
            raise ValueError("Native retirement parent has no unique scientific job")
        old = old_jobs[0]
        if {k: v for k, v in old.items() if k not in {"device", "output", "review"}} != {
            k: v for k, v in job.items() if k not in {"device", "output", "review"}
        }:
            raise ValueError("Native retirement changed scientific job")
        before, after = mapping["before"], mapping["after"]
        expected_ids = {item["id"] for item in parent["jobs"]}
        if (
            Path(mapping["queue"]).resolve() != checked(parent_ref).parent / "queue.json"
            or before["plan"] != parent["identity_sha256"]
            or after["plan"] != parent["identity_sha256"]
            or set(before["jobs"]) != expected_ids
            or set(after["jobs"]) != expected_ids
            or [key for key in before["jobs"] if before["jobs"][key] != after["jobs"][key]]
            != [job["id"]]
        ):
            raise ValueError("Native retirement changed parent identity/jobset/other entries")
        prior, retired = before["jobs"][job["id"]], after["jobs"][job["id"]]
        if (
            prior["status"] != "queued"
            or prior["output"] != old["output"]
            or prior["device"] != old["device"]
            or retired["status"] != "superseded"
            or retired["output"] != old["output"]
            or retired["device"] != prior["device"]
            or Path(old["output"]).exists()
        ):
            raise ValueError("Native retirement did not retire exactly an unstarted job")
        flat = "replacement_plan" in retired or "replacement_identity" in retired
        nested = "superseded_by" in retired
        if not flat and not nested:
            raise ValueError("Native retirement lacks actual replacement binding")
        if flat and (
            retired["replacement_plan"] != row["actual_plan"]["path"]
            or retired["replacement_identity"] != actual["identity_sha256"]
        ):
            raise ValueError("Native retirement flat replacement mismatch")
        if nested and retired["superseded_by"] != {
            "plan": row["actual_plan"]["path"],
            "identity": actual["identity_sha256"],
            "output": job["output"],
        }:
            raise ValueError("Native retirement nested replacement mismatch")
    outside_pool = job["device"] not in declared["devices"]
    if outside_pool:
        release_ref = binding["hardware_release"]
        if (
            release_ref["sha256"]
            != "e6bfc76e69ab8829a3f0e9013ab30af798e975814bd08af0ec59a876a59a25ae"
        ):
            raise ValueError("Native chain outside pool lacks exact own FC0 qualification")
        release = read(checked(release_ref))
        qualification = read(checked(release["qualification_plan"]))
        if (
            pair != ("wikidataqa", "cutoff")
            or release["method"] != job["formulation"]
            or qualification["model"] != actual["model"]
            or release["qualified_resource"] != job["device"]
            or release["runtime"] != actual["runtime"]
            or release["runtime_manifest"] != actual["runtime_manifest"]
            or actual["pilot_hardware_qualification_review"] != release_ref
            or job["review"]["qualification_review"] != release_ref
        ):
            raise ValueError("Native chain changed own qualified FC0 hardware/runtime")
        checked(release["qualification_report"])
        checked(release["actual_verdict"])
    return {
        "binding": binding_ref,
        "schema": "native-applied-retirement-chain-v1",
        "raw_admission": binding["admission"],
        "retirement": binding["retirement"],
        "retirement_parent_plans": parents,
        "applied_retirements": len(mappings),
        "outside_pool": outside_pool,
        "legacy_pool_guard_waived": False,
    }


REVIEWED_ANCESTOR_EXCLUSION_AUTHORITY = (
    "b8e0074b10e708b915f495a6c6016a30f0ebd92cb85d6c0f6cbfa27e7685424a"
)
ANCESTOR_EXCLUSION_REVIEW_SHA256 = (
    "e1fce8e5cc4997900b67022989c30f675cb557d38d29eecdbd4c1fd5e41190eb"
)
ANCESTOR_EXCLUSION_PROPOSAL_SHA256 = (
    "0737576cb701d9083ee21f2cee9691acb40c36e1a3f15e21d15b6f7633d31e63"
)
ANCESTOR_EXCLUSION_CASES_SHA256 = "808897487abcc2ed39369ee12d8c777a211827a9a87ef22885759987a22f8016"
ANCESTOR_EXCLUSION_PAIRS = {(task, "independent") for task in TASKS if task != "fever"} | {
    ("fever", "cutoff"),
    ("counterfact", "cutoff"),
    ("counterfact", "lora"),
}
ANCESTOR_EXCLUSION_FC0_RELEASE = "e6bfc76e69ab8829a3f0e9013ab30af798e975814bd08af0ec59a876a59a25ae"


def logical_ancestor_exclusion(row, declared, actual, job, *, source_adoption=None):
    """Read an explicitly approved logical exclusion; never invent an applied retirement."""
    authority_ref = row.get("ancestor_exclusion_authority")
    if (
        REVIEWED_ANCESTOR_EXCLUSION_AUTHORITY is None
        or not isinstance(authority_ref, dict)
        or authority_ref.get("sha256") != REVIEWED_ANCESTOR_EXCLUSION_AUTHORITY
    ):
        raise ValueError("Logical ancestor exclusion authority is unsealed or unreviewed")
    authority = read(checked(authority_ref))
    proposal_ref = authority["proposal"]
    if proposal_ref["sha256"] != ANCESTOR_EXCLUSION_PROPOSAL_SHA256:
        raise ValueError("Logical exclusion cites another exact case proposal")
    cases = read(checked(proposal_ref))["cases"]
    pairs = [(item["task"], item["method"]) for item in cases]
    case_hash = digest(cases)
    review_ref = authority["actual029_review"]
    if review_ref["sha256"] != ANCESTOR_EXCLUSION_REVIEW_SHA256:
        raise ValueError("Logical exclusion cites another independent policy review")
    review = read(checked(review_ref))
    representations = sum(len(item["retained_unexecuted_ancestors"]) for item in cases)
    reviewed_scope = review["reviewed_exact_scope"]
    if (
        authority["kind"] != "explicit-root029-unexecuted-ancestor-reporting-exclusion-v1"
        or authority["reporting_exclusion_authorized"] is not True
        or authority["native_queue_status"] != "queued"
        or any(
            authority[key] is not False
            for key in (
                "applied_retirement",
                "new_launch_authority",
                "fit_completion_authority",
                "source_parser_adoption",
                "actual_collection_authority",
                "publication_authority",
            )
        )
        or len(pairs) != 10
        or len(set(pairs)) != 10
        or set(pairs) != ANCESTOR_EXCLUSION_PAIRS
        or case_hash != ANCESTOR_EXCLUSION_CASES_SHA256
        or authority["case_list_canonical_sha256"] != case_hash
        or authority["cases"] != cases
        or authority["case_count"] != 10
        or authority["retained_representation_count"] != 12
        or representations != 12
        or review["proposal"] != proposal_ref
        or review["case_list_canonical_sha256"] != case_hash
        or not str(review.get("reviewer", "")).startswith("029")
        or not str(review.get("state", "")).startswith("PASS ")
        or reviewed_scope["cases"] != 10
        or reviewed_scope["retained_queue_representations"] != 12
        or reviewed_scope["case_membership"] != [list(pair) for pair in pairs]
        or review["actual_reporting_collection_or_publication_approved"] is not False
    ):
        raise ValueError("Logical exclusion lacks exact root/029 ten-case reporting-only approval")
    if authority["source_adoption"] != source_adoption:
        left, right = authority["source_adoption"], source_adoption
        if (
            not left
            or not right
            or left["sha256"] != right["sha256"]
            or read(checked(left)) != read(checked(right))
        ):
            raise ValueError("Logical exclusion changed reviewed source adoption")
    matches = [
        item
        for item in cases
        if (item["task"], item["method"]) == (job["task"], job["formulation"])
    ]
    if len(matches) != 1:
        raise ValueError("Logical exclusion is outside the exact ten-case scope")
    case = matches[0]
    if (
        case["job"] != job["id"]
        or case["declared_plan"] != row["declared_plan"]
        or case["actual_plan"] != row["actual_plan"]
        or case["actual_identity"] != actual["identity_sha256"]
        or case["actual_output"] != job["output"]
        or case["applied_retirement_receipt"] is not None
    ):
        raise ValueError("Logical exclusion changed its exact native case binding")
    for value, ref in ((declared, row["declared_plan"]), (actual, row["actual_plan"])):
        if (
            read(checked(ref)) != value
            or digest({k: v for k, v in value.items() if k != "identity_sha256"})
            != value["identity_sha256"]
        ):
            raise ValueError("Logical exclusion plan is not canonical or hash-bound")
    compatible_context_plans(declared, actual, source_adoption)
    checked(case["native_preparation_or_029_lineage_review"])
    raw = read(checked(case["native_launch"]))
    device = job["device"]
    if type(raw.get("pid")) is not int or raw["pid"] < 1 or raw["host"] != device["host"]:
        raise ValueError("Logical exclusion has an invalid native admission PID/host")
    if not any(key in raw for key in ("plan", "plan_sha256")):
        raise ValueError("Logical exclusion native admission lacks an exact plan reference")
    for key, expected in (
        ("plan", row["actual_plan"]),
        ("plan_sha256", row["actual_plan"]["sha256"]),
        ("identity", actual["identity_sha256"]),
        ("identity_sha256", actual["identity_sha256"]),
        ("device", device),
        ("uuid", device["uuid"]),
        ("physical_gpu", device.get("physical_index")),
    ):
        if key in raw and (
            raw[key] != expected or (key == "physical_gpu" and type(raw[key]) is not int)
        ):
            raise ValueError("Logical exclusion has conflicting native admission aliases")
    if "device" not in raw and raw.get("uuid") != device["uuid"]:
        raise ValueError("Logical exclusion flat native admission lacks exact UUID")
    if "worker_index" in raw:
        index = raw["worker_index"]
        if (
            type(index) is not int
            or not 0 <= index < len(actual["devices"])
            or actual["devices"][index] != device
        ):
            raise ValueError("Logical exclusion native worker/device mismatch")
    elif raw.get("job") != job["id"] and not (
        len(actual["devices"]) == 1
        and actual["devices"][0] == device
        and all(item["device"] == device for item in actual["jobs"])
    ):
        raise ValueError("Logical exclusion lacks a native job or singleton worker binding")
    if "job" in raw and raw["job"] != job["id"]:
        raise ValueError("Logical exclusion native admission names another job")
    if "jobs" in raw:
        ids = raw["jobs"]
        actual_jobs = {item["id"]: item for item in actual["jobs"]}
        if (
            not isinstance(ids, list)
            or len(set(ids)) != len(ids)
            or job["id"] not in ids
            or any(item not in actual_jobs or actual_jobs[item]["device"] != device for item in ids)
        ):
            raise ValueError("Logical exclusion native job list is inconsistent")
    if "serial_jobs" in raw and (
        type(raw["serial_jobs"]) is not int or raw["serial_jobs"] != len(actual["jobs"])
    ):
        raise ValueError("Logical exclusion native serial job count changed")
    ancestors = case["retained_unexecuted_ancestors"]
    if (
        not ancestors
        or row["declared_plan"] not in ancestors
        or len({ref["path"] for ref in ancestors}) != len(ancestors)
    ):
        raise ValueError("Logical exclusion lacks unique genuine ancestor bindings")
    observed = []
    for parent_ref in ancestors:
        parent = read(checked(parent_ref))
        if (
            digest({k: v for k, v in parent.items() if k != "identity_sha256"})
            != parent["identity_sha256"]
        ):
            raise ValueError("Logical ancestor identity mismatch")
        compatible_context_plans(declared, parent, source_adoption)
        compatible_context_plans(parent, actual, source_adoption)
        old_jobs = [item for item in parent["jobs"] if item["id"] == job["id"]]
        if len(old_jobs) != 1:
            raise ValueError("Logical ancestor lacks a unique scientific job")
        old = old_jobs[0]
        if {k: v for k, v in old.items() if k not in {"device", "output", "review"}} != {
            k: v for k, v in job.items() if k not in {"device", "output", "review"}
        }:
            raise ValueError("Logical ancestor changed scientific job")
        queue_ref = reference(checked(parent_ref).parent / "queue.json")
        queue = read(checked(queue_ref))
        if (
            queue["plan"] != parent["identity_sha256"]
            or set(queue["jobs"]) != {item["id"] for item in parent["jobs"]}
            or queue["jobs"][job["id"]]["status"] != "queued"
            or queue["jobs"][job["id"]]["output"] != old["output"]
            or (
                "device" in queue["jobs"][job["id"]]
                and queue["jobs"][job["id"]]["device"] != old["device"]
            )
            or any(
                key in queue["jobs"][job["id"]]
                for key in ("pid", "parent_pid", "worker_pid", "child_pid")
            )
            or Path(old["output"]).exists()
        ):
            raise ValueError("Logical ancestor is not its genuine queued unexecuted representation")
        observed.append(
            {
                "plan": parent_ref,
                "queue": queue_ref,
                "job": job["id"],
                "output": old["output"],
                "native_status": "queued",
                "output_exists": False,
            }
        )
    outside_pool = device not in declared["devices"]
    if outside_pool:
        release_ref = actual["pilot_hardware_qualification_review"]
        if release_ref["sha256"] != ANCESTOR_EXCLUSION_FC0_RELEASE:
            raise ValueError("Logical exclusion lacks exact own-method FC0 hardware release")
        release = read(checked(release_ref))
        qualification = read(checked(release["qualification_plan"]))
        if (
            (job["task"], job["formulation"])
            not in {("fever", "cutoff"), ("counterfact", "cutoff")}
            or release["method"] != "cutoff"
            or qualification["model"] != actual["model"]
            or qualification["model_spec"] != actual["model_spec"]
            or release["qualified_resource"] != device
            or release["runtime"] != actual["runtime"]
            or release["runtime_manifest"] != actual["runtime_manifest"]
            or actual["pilot_hardware_qualification_review"] != release_ref
            or job["review"]["qualification_review"] != release_ref
        ):
            raise ValueError("Logical exclusion changed own qualified FC0 model/device/runtime")
        checked(release["qualification_report"])
        checked(release["actual_verdict"])
    return {
        "schema": "logical-unexecuted-ancestor-reporting-exclusion-v1",
        "authority": authority_ref,
        "independent_029_review": review_ref,
        "case_proposal": proposal_ref,
        "native_launch": case["native_launch"],
        "retained_unexecuted_ancestors": observed,
        "applied_retirements": 0,
        "native_queues_modified": False,
        "outside_pool": outside_pool,
        "legacy_pool_guard_waived": False,
        "publication_or_execution_authority": False,
    }


def context_map_inputs(map_ref):
    """Resolve exactly 24 declared cases into their real per-job execution contexts."""
    declaration = read(checked(map_ref))
    rows = declaration["rows"]
    pairs = [(r["task"], r["method"]) for r in rows]
    if (
        len(pairs) != 24
        or len(set(pairs)) != 24
        or set(pairs) != {(task, family) for task in TASKS for family in SUPPORTED_FAMILIES}
    ):
        raise ValueError("Context map must declare exactly 24 unique task/method cases")
    plans, contexts, metadata, unadmitted, retired = {}, [], {}, [], []

    def load(ref):
        key = str(checked(ref))
        if key not in plans:
            value = campaign_plans([key])[0]
            if value[2]["plan"] != value[1]["identity_sha256"]:
                raise ValueError("Context queue identity mismatch")
            plans[key] = value
        return plans[key]

    for row in rows:
        path, plan, queue = load(row["declared_plan"])
        jobs = [j for j in plan["jobs"] if j["id"] == row["declared_job_id"]]
        if len(jobs) != 1:
            raise ValueError("Context declaration has no unique job")
        job = jobs[0]
        if (
            plan["identity_sha256"] != row["declared_identity"]
            or (job["task"], job["formulation"]) != (row["task"], row["method"])
            or job["output"] != row["declared_output"]
            or queue["jobs"][job["id"]]["output"] != job["output"]
        ):
            raise ValueError("Wrong declared case, identity or output")
        if not row["actual_plan"]:
            if queue["jobs"][job["id"]]["status"] != "queued" or Path(job["output"]).exists():
                raise ValueError("Unadmitted declaration has native execution evidence")
            if (
                row.get("linked_acceptance")
                or row.get("actual_identity")
                or row.get("actual_output")
            ):
                raise ValueError("Unadmitted case claims execution or acceptance")
            unadmitted.append({"id": job["id"], "status": "not_admitted", "output": job["output"]})
            continue
        execution_path, actual, actual_queue = load(row["actual_plan"])
        actual_jobs = [j for j in actual["jobs"] if j["id"] == job["id"]]
        if len(actual_jobs) != 1:
            raise ValueError("Context execution has no unique job")
        actual_job = actual_jobs[0]
        if (
            actual["identity_sha256"] != row["actual_identity"]
            or actual_job["output"] != row["actual_output"]
            or actual_queue["jobs"][job["id"]]["output"] != actual_job["output"]
            or {k: v for k, v in job.items() if k not in {"device", "output", "review"}}
            != {k: v for k, v in actual_job.items() if k not in {"device", "output", "review"}}
        ):
            raise ValueError("Context changed job science, identity or output")
        compatible_context_plans(plan, actual, declaration.get("source_adoption"))
        provenance = None
        if (
            sum(
                bool(row.get(key))
                for key in (
                    "resource_binding",
                    "new_hardware_binding",
                    "native_retirement_binding",
                    "ancestor_exclusion_authority",
                )
            )
            > 1
        ):
            raise ValueError("Conflicting admission normalization and hardware adoption")
        outside_pool = actual_job["device"] not in plan.get("devices", [])
        if outside_pool and not (
            row.get("new_hardware_binding")
            or row.get("native_retirement_binding")
            or row.get("ancestor_exclusion_authority")
        ):
            raise ValueError("Outside original device pool requires reviewed hardware adoption")
        if row.get("new_hardware_binding"):
            provenance = hardware_adoption(row, plan, actual, actual_job)
        elif row.get("native_retirement_binding"):
            provenance = native_retirement_chain(
                row, plan, actual, actual_job, source_adoption=declaration.get("source_adoption")
            )
        elif row.get("ancestor_exclusion_authority"):
            provenance = logical_ancestor_exclusion(
                row, plan, actual, actual_job, source_adoption=declaration.get("source_adoption")
            )
        elif row.get("resource_binding"):
            provenance = admission_schema_view(
                row, actual, actual_job, source_adoption=declaration.get("source_adoption")
            )
        if path != execution_path and provenance is None:
            raise ValueError("Replacement context requires verified admission and retirement")
        for key, filename in (
            ("native_report", "report.json"),
            ("native_registry", "registry.json"),
        ):
            if row.get(key) and checked(row[key]) != Path(actual_job["output"]) / filename:
                raise ValueError("Context reused another job's native evidence")
        if path != execution_path:
            if queue["jobs"][job["id"]]["status"] != "queued" or Path(job["output"]).exists():
                raise ValueError("Replaced declaration was already executed")
            if (
                not provenance
                or provenance.get("schema") != "logical-unexecuted-ancestor-reporting-exclusion-v1"
            ):
                retired.append(
                    {
                        "id": job["id"],
                        "original_output": job["output"],
                        "execution_plan": row["declared_plan"],
                        "elapsed_seconds": 0,
                    }
                )
        metadata[actual_job["id"]] = {**row, "verified_admission": provenance}
        contexts.append((execution_path, actual, actual_queue, actual_job))
    # Compare every source to the first declaration, including unadmitted families.
    first = next(iter(plans.values()))[1]
    for _, plan, _ in plans.values():
        compatible_context_plans(first, plan, declaration.get("source_adoption"))
    return list(plans.values()), contexts, metadata, unadmitted, retired


def linked_firstfit(row, report_ref, raw, plan, job):
    """Read an explicit accepted supplement while keeping the historical report untouched."""
    pair = (job["task"], job["formulation"])
    verdict_ref = row["linked_acceptance"]
    if verdict_ref["sha256"] != REVIEWED_LINKED_ACCEPTANCES.get(pair):
        raise ValueError("No reviewed own-method linked acceptance")
    verdict = read(checked(verdict_ref))
    final_ref = row["zero_update_finalization"]
    final = read(checked(final_ref))
    final_plan = read(checked(verdict["plan"]))
    final_identity = final_plan["identity_sha256"]
    if digest({k: v for k, v in final_plan.items() if k != "identity_sha256"}) != final_identity:
        raise ValueError("Finalization plan identity mismatch")
    inputs = final_plan["inputs"]
    proof_ref = verdict["controlled_proof"]
    proof = read(checked(proof_ref))
    proof_plan_ref, comparison_ref = (
        row["controlled_proof_plan"],
        row["controlled_comparison"],
    )
    proof_plan = read(checked(proof_plan_ref))
    comparison = read(checked(comparison_ref))
    proof_original = proof_plan["original_plan"]
    if isinstance(proof_original, str):
        proof_original = reference(proof_original)
    expected_checkpoint = Path(job["output"]) / "fit/best/gates.pt"
    required = CHECKS - {"source_restored"}
    if (
        verdict.get("reviewer") != "029"
        or verdict.get("actual_finalization_accepted") is not True
        or verdict.get("linked_firstfit_scientific_gate_satisfied") is not True
        or not verdict["checks"]
        or not all(v is True for v in verdict["checks"].values())
        or verdict["original_report"] != report_ref
        or final["original_report"] != report_ref
        or inputs["original_report"] != report_ref
        or inputs["original_plan"] != row["actual_plan"]
        or inputs["model_spec"] != plan["model_spec"]
        or verdict["finalization"] != final_ref
        or final["plan"] != final_identity
        or raw["status"] != "incomplete"
        or raw["mode"] != "fit"
        or raw["plan"] != plan["identity_sha256"]
        or raw["job"] != job
        or raw["assessment_used_for_selection"]
        or job.get("verify_portable_replay", True) is not True
        or not required <= raw["checks"].keys()
        or {k for k, v in raw["checks"].items() if v is not True} != {"resume_extended_state"}
        or final["original_historical_resume_extended_state"] is not False
        or final["original_selection"] != raw["selection"]
        or final["original_patience"] != raw["patience"]
        or final.get("formulation", pair[1]) != pair[1]
        or final["optimizer_updates"] != 0
        or final_plan["optimizer_updates"] != 0
        or final["new_selected_scoring"] is not False
        or len(final["checks"]) != 9
        or not all(v is True for v in final["checks"].values())
        or final["controlled_proof"] != proof_ref
        or inputs["proof_verdict"] != proof_ref
        or proof.get("reviewer") != "029"
        or proof.get("actual_proof_passed") is not True
        or proof["plan_sha256"] != proof_plan_ref["sha256"]
        or proof["comparison_sha256"] != comparison_ref["sha256"]
        or comparison.get("controlled_comparison_passed") is not True
        or proof_plan.get("original_failed_report", report_ref) != report_ref
        or proof_original != row["actual_plan"]
        or proof_plan["job_id"] != job["id"]
        or checked(final["selected_checkpoint"]) != expected_checkpoint
        or final["selected_checkpoint"] != inputs["selected_checkpoint"]
    ):
        raise ValueError("Linked first-fit evidence does not match its own native case")
    for key in ("initial_checkpoint", "final_checkpoint"):
        if final[key] != inputs[key]:
            raise ValueError("Linked checkpoint differs from reviewed finalizer input")
        checked(final[key])
    if (
        final["hardware"]["uuid"] != final_plan["device"]["uuid"]
        or final["hardware"]["host"].split(".")[0].lower() != final_plan["device"]["host"]
    ):
        raise ValueError("Linked finalizer differs from its reviewed allocation")
    base = final["base_assessment"]
    for stage in ("initial", "selected"):
        if final[f"reused_{stage}"] != raw[f"{stage}_assessment"]:
            raise ValueError("Linked finalizer changed original assessment")
    seconds = final["elapsed_seconds"]
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid finalizer time")
    evidence = {
        "acceptance": verdict_ref,
        "finalization": final_ref,
        "controlled_proof": proof_ref,
        "controlled_proof_plan": proof_plan_ref,
        "controlled_comparison": comparison_ref,
        "selected_checkpoint": final["selected_checkpoint"],
        "raw_status": raw["status"],
        "raw_checks": raw["checks"],
        "raw_error": raw.get("error"),
    }
    costs = [
        {
            "kind": "controlled_proof",
            "evidence": comparison_ref,
            "optimizer_updates": proof_plan["optimizer_update_budget"],
            "exposure": proof["exposure"],
            "measured_driver_seconds": None,
        },
        {
            "kind": "zero_update_finalization",
            "evidence": final_ref,
            "optimizer_updates": 0,
            "measured_driver_seconds": seconds,
        },
    ]
    if pair[1] == "lora":
        evidence["native_PEFT"] = native_lora_checkpoint(
            final["selected_checkpoint"], raw, plan, final["source_digest"]
        )
        prior = row["prior_failed_proof"]
        failed_verdict = read(checked(prior["verdict"]))
        if (
            failed_verdict.get("actual_proof_passed") is not False
            or failed_verdict["plan"] != prior["plan"]
            or failed_verdict["comparison"] != proof_plan["prior_failed_proof"]
            or proof_plan["prefix"]["mode"] != "original_prefit_132"
            or proof_plan["prior_failure_costs"]["original_full_fit_elapsed_seconds"]
            != raw["elapsed_seconds"]
        ):
            raise ValueError("Linked LoRA prior failure or prefix lineage mismatch")
        cold = failed_proof_cost(
            {
                "actual_plan": row["actual_plan"],
                "controlled_proof_plan": prior["plan"],
                "controlled_comparison": proof_plan["prior_failed_proof"],
            },
            job,
            report_ref,
        )
        cold["verdict"] = prior["verdict"]
        timing = proof["prefix_cost"]
        elapsed = timing["elapsed_seconds"]
        if (
            type(elapsed) not in (float, int)
            or not math.isfinite(elapsed)
            or elapsed < 0
            or any(
                type(timing[k]) not in (float, int) or not math.isfinite(timing[k])
                for k in ("started_unix", "finished_unix")
            )
            # Unix timestamps near 1.8e9 have coarser float precision than duration.
            # Bound subtraction rounding by the two stored timestamps' ULPs.
            or not math.isclose(
                timing["finished_unix"] - timing["started_unix"],
                elapsed,
                rel_tol=0,
                abs_tol=(math.ulp(timing["started_unix"]) + math.ulp(timing["finished_unix"])),
            )
            or timing["completed_new_optimizer_updates"] != proof_plan["optimizer_update_budget"]
            or timing["reported_new_training_examples"] != proof["exposure"]["examples"]
        ):
            raise ValueError("Invalid linked prefix execution cost")
        costs[0].update(
            kind="prefix_R2_controlled_proof",
            measured_execution_seconds=elapsed,
            timing_evidence=proof_ref,
            timing_scope=timing["scope"],
        )
        costs.insert(0, cold)
    return base, evidence, costs


def corrective_costs(entries, *, measurement="measured_driver_seconds"):
    """Reject duplicate corrective attempts rather than charge shared gates repeatedly."""
    keys = [(r["evidence"]["path"], r["evidence"]["sha256"]) for r in entries]
    if len(keys) != len(set(keys)) or len({k[0] for k in keys}) != len(keys):
        raise ValueError("Duplicate corrective cost evidence")
    if measurement not in {"measured_driver_seconds", "measured_execution_seconds"}:
        raise ValueError("Unknown time measurement")
    for row in entries:
        values = [row.get(k) for k in ("measured_driver_seconds", "measured_execution_seconds")]
        if sum(v is not None for v in values) > 1 or any(
            v is not None and (type(v) not in (int, float) or not math.isfinite(v) or v < 0)
            for v in values
        ):
            raise ValueError("Invalid or double-labeled corrective time")
    return math.fsum(r.get(measurement) or 0 for r in entries)


def failed_proof_cost(row, job, report_ref):
    """Retain a failed corrective attempt without releasing its original fit."""
    proof_ref, comparison_ref = (
        row["controlled_proof_plan"],
        row["controlled_comparison"],
    )
    proof = read(checked(proof_ref))
    comparison = read(checked(comparison_ref))
    original = proof["original_plan"]
    original = reference(original) if isinstance(original, str) else original
    if (
        original != row["actual_plan"]
        or proof["original_failed_report"] != report_ref
        or proof["job_id"] != job["id"]
        or comparison.get("controlled_comparison_passed") is not False
        or proof["optimizer_update_budget"] != 2
    ):
        raise ValueError("Failed corrective proof does not match native attempt")
    return {
        "kind": "failed_controlled_proof",
        "evidence": comparison_ref,
        "plan": proof_ref,
        "optimizer_update_budget": proof["optimizer_update_budget"],
        "scientific_budget": proof.get("actual_scientific_budget"),
        "measured_driver_seconds": None,
        "scientific_acceptance": False,
    }


def collect(
    plan_path,
    baseline_index,
    *,
    repetitions=2000,
    additional_plans=(),
    retry_reviews=(),
    resource_reviews=(),
    context_map=None,
    baseline_mode=STRICT_BASELINE_POLICY,
    reviewed_policy=None,
):
    """Audit only completed runs; retain failures and leave incomplete macros unset."""
    policy = baseline_policy(baseline_mode, reviewed_policy)
    own_mode = policy["mode"] == OWN_RUN_BASELINE_POLICY
    context_metadata, unadmitted, mapped_retirements = {}, [], []
    if context_map is not None:
        if additional_plans or retry_reviews or resource_reviews:
            raise ValueError("Context maps cannot be combined with whole-plan replacements")
        plans, contexts, context_metadata, unadmitted, mapped_retirements = context_map_inputs(
            context_map
        )
        if reference(plan_path) != reference(plans[0][0]):
            raise ValueError("Primary plan must be the map's first declaration")
    else:
        plans = campaign_plans((plan_path, *additional_plans))
        contexts = [
            (path, source, queue, job) for path, source, queue in plans for job in source["jobs"]
        ]
    plan = plans[0][1]
    declared = (
        set(SUPPORTED_FAMILIES)
        if context_map is not None
        else {job["formulation"] for _, _, _, job in contexts}
    )
    projected = declared == {"projected"}
    if projected:
        expected_arms = {
            f"counterfact-projected-{arm}": list(bounds) for arm, bounds in PROJECTED_ARMS.items()
        }
        if (
            len(plan["jobs"]) != len(expected_arms)
            or {job["id"]: job["gate_bounds"] for job in plan["jobs"]} != expected_arms
            or any(job["task"] != "counterfact" for job in plan["jobs"])
        ):
            raise ValueError("Expected the three declared projected CounterFact arms")
        control_job = next(job for job in plan["jobs"] if job["gate_bounds"] == [0, 1])
        matched_fields = (
            "run_config",
            "policy",
            "initialization",
            "resolved",
            "fitting_rows",
            "effective_batch",
            "evaluation_batch",
        )
        if any(
            job.get(key) != control_job.get(key) for job in plan["jobs"] for key in matched_fields
        ):
            raise ValueError("Projected CounterFact arms must have matched settings")
        families = ("projected",)
    else:
        if not declared or not declared <= set(SUPPORTED_FAMILIES):
            raise ValueError("Unknown or missing intervention family")
        families = tuple(family for family in SUPPORTED_FAMILIES if family in declared)
        expected_jobs = {(task, family) for task in TASKS for family in families}
        actual_jobs = [(job["task"], job["formulation"]) for _, _, _, job in contexts]
        if context_map is None and (
            len(actual_jobs) != len(set(actual_jobs)) or set(actual_jobs) != expected_jobs
        ):
            raise ValueError("Campaign must declare each primary task once per family")
    projected_rows = {}
    if any(queue["plan"] != source["identity_sha256"] for _, source, queue in plans):
        raise ValueError("Queue does not belong to the declared plan")
    contexts, superseded, replacement_plans = replace_declared_jobs(contexts, retry_reviews)
    plans.extend(replacement_plans)
    contexts, resource_entries, resource_plans = replace_declared_jobs(
        contexts, resource_reviews, resource_only=True
    )
    plans.extend(resource_plans)
    counts, target_paths = expected_geometry(plan)
    if projected:
        counts["projected"] = 86016
    baseline_ref = read(baseline_index)["artifacts"]["baseline-plan.json"]
    baseline = read(checked(baseline_ref))
    comparisons, registry, pending, failures, groups = [], [], list(unadmitted), [], {}
    linked_evidence, corrective, historical = [], [], []
    charged_reports = set()
    for execution_path, source_plan, queue, job in contexts:
        identity = source_plan["identity_sha256"]
        status = queue["jobs"][job["id"]]["status"]
        root = Path(queue["jobs"][job["id"]]["output"])
        row = context_metadata.get(job["id"], {})
        linked = bool(row.get("linked_acceptance"))
        if status != "completed" and not linked:
            item = {
                "id": job["id"],
                "status": status,
                "output": str(root),
                "execution_plan_identity_sha256": identity,
            }
            if status == "failed" and (root / "report.json").exists():
                failed_report = read(root / "report.json")
                if context_map is not None and (
                    failed_report.get("plan") != identity or failed_report.get("job") != job
                ):
                    raise ValueError("Failed report belongs to another native attempt")
                if row.get("controlled_comparison"):
                    corrective.append(failed_proof_cost(row, job, reference(root / "report.json")))
                item.update(
                    report=reference(root / "report.json"),
                    error=failed_report.get("error"),
                    elapsed_seconds=failed_report.get("elapsed_seconds", 0),
                )
            (failures if status == "failed" else pending).append(item)
            continue
        report_ref = reference(root / "report.json")
        if report_ref["path"] in charged_reports:
            raise ValueError("Duplicate native fit attempt cost")
        charged_reports.add(report_ref["path"])
        report = read(root / "report.json")
        entry = None if linked else read(root / "registry.json")
        supplement, base_assessment = None, None
        if linked:
            base_assessment, supplement, extra_costs = linked_firstfit(
                row, report_ref, report, source_plan, job
            )
            corrective.extend(extra_costs)
            linked_evidence.append({"id": job["id"], **supplement})
            historical.append(
                {
                    "id": job["id"],
                    "report": report_ref,
                    "status": report["status"],
                    "checks": report["checks"],
                    "error": report.get("error"),
                    "elapsed_seconds": report["elapsed_seconds"],
                    "cost_accounted_in": "completed_fit_driver_seconds",
                }
            )
        execution = execution_provenance(queue["jobs"][job["id"]], job, report, root, identity)
        if (
            (
                not linked
                and (
                    report["status"] != "completed"
                    or not required_checks(report, job)
                    or entry["plan"] != identity
                    or entry["task"] != job["task"]
                    or entry["formulation"] != job["formulation"]
                    or entry["report"] != report_ref
                    or entry["selection"] != report["selection"]
                )
            )
            or report["mode"] != "fit"
            or report["plan"] != identity
            or report["job"] != job
            or (
                "fitting_diagnostic_membership" in job
                and report.get("fitting_diagnostic_membership")
                != {
                    key: job["fitting_diagnostic_membership"][key]
                    for key in ("rows", "ordered_ids_sha256", "full_fitting_role")
                }
            )
            or report["assessment_used_for_selection"]
        ):
            raise ValueError(f"Required verification/registry mismatch: {job['id']}")
        if entry is not None:
            checked(entry["selected"])
        family = job["formulation"]
        adaptation = report["adaptation" if family == "lora" else "factors"]
        if family == "lora" and (
            not report["checks"].get("zero_update_identity")
            or (entry is not None and entry.get("adaptation") != adaptation)
            or (linked and supplement.get("native_PEFT") is None)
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
            refs = base_assessment if linked and stage == "base" else report[f"{stage}_assessment"]
            ref = refs[variant]
            measured[stage] = assessment(ref, expected, model=plan.get("model"))
        if (
            linked
            and len(measured["base"][0]["rows"])
            != read(checked(row["zero_update_finalization"]))["dense_assessment_row_count"]
        ):
            raise ValueError("Linked dense-base row count differs")
        own_evidence = None
        if own_mode:
            stage_refs = {
                stage: (
                    base_assessment if linked and stage == "base" else report[f"{stage}_assessment"]
                )[variant]
                for stage in ("base", "initial", "selected")
            }
            own_evidence = {
                "primary": own_run_archive_evidence(
                    source_plan,
                    job,
                    report,
                    variant,
                    measured,
                    stage_refs,
                    finalization_ref=row["zero_update_finalization"] if linked else None,
                ),
                "secondary": {},
            }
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
            "checkpoint_registry": reference(root / "registry.json") if entry is not None else None,
            **({"linked_acceptance": supplement} if linked else {}),
            **({"declared_context": row} if context_map is not None else {}),
            **({"own_run_evidence": own_evidence} if own_mode else {}),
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
                secondary_measured = {
                    stage: assessment(
                        report[f"{stage}_assessment"][name],
                        expected_secondary,
                        model=plan.get("model"),
                    )
                    for stage in ("base", "initial", "selected")
                }
                secondary[name] = {stage: value[1] for stage, value in secondary_measured.items()}
                if own_mode:
                    own_evidence["secondary"][name] = own_run_archive_evidence(
                        source_plan,
                        job,
                        report,
                        name,
                        secondary_measured,
                        {
                            stage: report[f"{stage}_assessment"][name]
                            for stage in ("base", "initial", "selected")
                        },
                    )
            comparison["secondary"] = secondary
            comparison["supervised_assessment_ce"] = {
                stage: secondary["truthfulqa_laser_pointwise"][stage]["scorer_ce"]
                for stage in ("base", "initial", "selected")
            }
        else:
            comparison["supervised_assessment_ce"] = {
                stage: measured[stage][1]["scorer_ce"] for stage in ("base", "initial", "selected")
            }
        if projected:
            ablation = report["selected_gate_ablation"]
            count = ablation["changed_gates"]
            norm = ablation["spectral_perturbation_l2"]
            if (
                type(count) is not int
                or not 0 <= count <= adaptation["trainable_parameters"]
                or not math.isfinite(norm)
                or norm < 0
                or (count == 0 and norm != 0)
                or (job["gate_bounds"] == [0, 1] and count != 0)
            ):
                raise ValueError("Invalid selected gate ablation diagnostics")
            selected_rows = measured["selected"][0]["rows"]
            projected_rows[job["id"]] = selected_rows
            if count:
                ablated, ablated_metrics = assessment(ablation["assessment"][variant], expected)
                ablated_rows = ablated["rows"]
            else:
                if (
                    ablation.get("assessment_reused") != "selected_assessment"
                    or "assessment" in ablation
                ):
                    raise ValueError("Identical ablation must refer to the selected assessment")
                ablated_rows, ablated_metrics = selected_rows, measured["selected"][1]
            delta, ablation_groups = projected_assessment_delta(
                ablated_rows, selected_rows, repetitions=repetitions
            )
            groups[f"{job['id']}-ablation"] = ablation_groups
            comparison.update(
                gate_bounds=job["gate_bounds"],
                ablation={
                    "changed_gates": count,
                    "spectral_perturbation_l2": norm,
                    "within_unit_interval": ablated_metrics,
                    "selected_minus_ablated": delta,
                },
            )
        comparisons.append(comparison)
        if entry is not None:
            registry.append(entry)
    if (
        projected
        and (control := projected_rows.get("counterfact-projected-attenuation")) is not None
    ):
        for row in comparisons:
            if row["id"] == "counterfact-projected-attenuation":
                continue
            delta, paired = projected_assessment_delta(
                control, projected_rows[row["id"]], repetitions=repetitions
            )
            groups[f"{row['id']}-vs-attenuation"] = paired
            row["selected_minus_attenuation"] = delta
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
    superseded_seconds = math.fsum(row.get("elapsed_seconds", 0) for row in superseded)
    failed_seconds = (
        math.fsum(row.get("elapsed_seconds", 0) for row in failures) + superseded_seconds
    )
    smoke_seconds = math.fsum(row["elapsed_seconds"] for row in qualification)
    extra_seconds = corrective_costs(corrective)
    extra_execution_seconds = corrective_costs(corrective, measurement="measured_execution_seconds")
    included_driver_seconds = fit_seconds + failed_seconds + smoke_seconds + extra_seconds
    included_attempt_seconds = included_driver_seconds + extra_execution_seconds
    qualified = {"reporting_policy": policy}
    if own_mode:
        qualified.update(
            model=plan["model"],
            status_scope="native_fit_coverage_only",
            fit_coverage={
                "validated_cases": len(comparisons),
                "declared_cases": len(expected_jobs),
                "complete": len(comparisons) == len(expected_jobs) and not failures,
                "full_24_complete": len(comparisons) == 24
                and len(expected_jobs) == 24
                and not failures,
            },
            own_run_comparison_verification={
                "status": "verified" if comparisons else "no_verified_cases",
                "verified_cases": len(comparisons),
                "scope": "Archived own-run matched comparisons only; not shared-base equivalence or global publication PASS",
            },
            strict_shared_baseline_diagnostic=shared_baseline_diagnostic(
                comparisons, families=families
            ),
            publication_authorization={
                "status": "not_granted",
                "required": "Separate exact source, input/command, output and publication review",
            },
        )
    return {
        **qualified,
        "status": "complete"
        if len(comparisons) == len(expected_arms if projected else expected_jobs) and not failures
        else "incomplete",
        "families": families,
        "plan": reference(plan_path),
        "plan_identity_sha256": plan["identity_sha256"],
        "execution_plans": [
            {"plan": reference(path), "identity_sha256": source["identity_sha256"]}
            for path, source, _ in plans
        ],
        "source_head": plan["source_head"],
        **(
            {"context_source_heads": sorted({source["source_head"] for _, source, _ in plans})}
            if context_map is not None
            else {}
        ),
        "baseline_plan": baseline_ref,
        "completed": comparisons,
        "pending": pending,
        "failures": failures,
        "historical_linked_failures": historical,
        "linked_checkpoint_evidence": linked_evidence,
        "context_map": context_map,
        "superseded_failed_attempts": superseded,
        "retry_reviews": [reference(path) for path in retry_reviews],
        "superseded_queued_resource_entries": resource_entries + mapped_retirements,
        "logical_reporting_exclusions": [
            row["verified_admission"]
            for row in context_metadata.values()
            if (row.get("verified_admission") or {}).get("schema")
            == "logical-unexecuted-ancestor-reporting-exclusion-v1"
        ],
        "resource_reviews": [reference(path) for path in resource_reviews],
        "macro": {} if projected else macro(comparisons, families=families),
        "registry": registry,
        "paired_groups": groups,
        "cost": {
            "completed_fit_driver_seconds": fit_seconds,
            "failed_fit_driver_seconds": failed_seconds,
            "superseded_failed_fit_driver_seconds": superseded_seconds,
            "included_smoke_driver_seconds": smoke_seconds,
            "included_measured_driver_seconds": included_driver_seconds,
            "included_measured_attempt_seconds": included_attempt_seconds,
            # Retain old numeric fields as bounded aliases, never additional cost components.
            "qualification_driver_seconds": smoke_seconds,
            "corrective_measured_driver_seconds": extra_seconds,
            "corrective_measured_execution_seconds": extra_execution_seconds,
            "cumulative_measured_attempt_seconds": included_attempt_seconds,
            "corrective_attempts": corrective,
            "cumulative_measured_gpu_driver_seconds": included_driver_seconds,
            "coverage": {
                "scope": "Only included finished full-fit/local-smoke/linked-corrective attempts; not complete campaign cost or allocated-device wall hours.",
                "is_complete_campaign_cost": False,
                "included_attempts": [
                    "Verified compared full-fit native driver time; linked original failed driver counted once in completed_fit_driver_seconds.",
                    "Recorded failed full-fit attempts and superseded failed retries, including their known native driver time.",
                    "Local smoke reports only at the listed execution-plan artifact roots and exact smoke/*/report.json glob, including failed reports.",
                    "Explicit bound corrective proof/finalizer records only; measured proof execution stays distinct from driver time, unknown proof time excluded and its budget/evidence retained.",
                ],
                "local_smoke_search_roots": sorted(
                    {
                        str(Path(source_plan["artifact_root"]) / "smoke")
                        for _, source_plan, _ in plans
                    }
                ),
                "local_smoke_report_glob": "*/report.json",
                "local_smoke_report_count": len(qualification),
                "external_lr_pilot_attempts_included": False,
                "external_hardware_qualification_attempts_included": False,
                "external_lr_pilot_driver_seconds": None,
                "external_hardware_qualification_driver_seconds": None,
                "complete_campaign_seconds": None,
                "excluded_external_attempts": "Measured LR-selection pilots and external fit-qualification/hardware-qualification attempts live outside the local smoke search and are not collected here. Their omitted costs are not zero.",
                "legacy_numeric_aliases": {
                    "qualification_driver_seconds": "included_smoke_driver_seconds only; not all actual qualification cost",
                    "cumulative_measured_gpu_driver_seconds": "included_measured_driver_seconds only; not cumulative whole-campaign cost",
                    "cumulative_measured_attempt_seconds": "included_measured_attempt_seconds only; not cumulative whole-campaign cost",
                },
            },
            "qualification_reports": qualification,
            "exclusions": "External LR-pilot and fit-qualification/hardware-qualification costs are uncounted, not zero, even when measured reports exist elsewhere. Ongoing fits, CPU preparation/tests and pre-fit PATH failures are excluded. Native driver totals retain their own scope; separately measured proof execution includes its reported loading/hashing/observations. Unknown failed-proof time is excluded while its evidence/budget remain retained. These bounded included-attempt totals are not complete campaign cost or allocated-device wall hours.",
        },
        "reporter_source": reference(__file__),
    }


def publish(summary, output):
    """Write a new versioned report directory; never overwrite previous evidence."""
    own_mode = summary.get("reporting_policy", {}).get("mode") == OWN_RUN_BASELINE_POLICY
    if own_mode:
        verify_own_run_export(summary)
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
    projected = tuple(summary.get("families", ())) == ("projected",)
    lines = [
        "# Qualified own-run reference-assessment comparisons"
        if own_mode
        else "# Matched reference-assessment comparisons",
        "",
        (
            f"Qualified own-run comparisons: {len(summary['completed'])} verified cases of {summary['fit_coverage']['declared_cases']} declared; full24 coverage {summary['fit_coverage']['full_24_complete']}. Native-fit coverage {summary['status']}. Strict shared-baseline diagnostic: {summary['strict_shared_baseline_diagnostic']['status']}. Publication authorization: not granted."
        )
        if own_mode
        else "Complete."
        if summary["status"] == "complete"
        else (
            "**DO NOT MERGE — required verification failed. Remaining fits are unverified.**"
            if summary["failures"]
            else "**Incomplete — remaining fits are unverified; equal-task macros remain unset.**"
        ),
        "",
        "Scores are percentages; parentheses show selected-minus-base percentage points. Pending means no completed, verified result yet.",
        "",
        *(
            []
            if projected
            else own_run_overview(summary["completed"], families=summary.get("families", FAMILIES))
            if own_mode
            else overview(summary["completed"], families=summary.get("families", FAMILIES))
        ),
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
        label = str(row["gate_bounds"]) if projected else row["formulation"]
        lines.append(
            f"| {row['task']} | {label} | {100 * row['base']['primary_score']:.2f} "
            f"| {100 * row['initial']['primary_score']:.2f} | {100 * row['selected']['primary_score']:.2f} "
            f"| {100 * row['selected_minus_base']:+.2f} | {100 * row['selected_minus_initial']:+.2f} "
            f"| {row['supervised_assessment_ce']['selected']:.4f} "
            f"| {row['selection']['step']}/{row['steps']}/{row['ceiling']} | {row['exposure']['committed_examples']} "
            f"| {row['driver_elapsed_seconds'] / 60:.1f} |"
        )
    if projected:
        lines.extend(
            [
                "",
                "| Gate bounds | Selected minus attenuation | Selected minus clipped | Gates clipped |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for row in summary["completed"]:
            control = row.get("selected_minus_attenuation")
            control_delta = f"{100 * control['score_delta']:+.2f}" if control else "—"
            ablation = row["ablation"]
            lines.append(
                f"| {row['gate_bounds']} | {control_delta} | "
                f"{100 * ablation['selected_minus_ablated']['score_delta']:+.2f} | {ablation['changed_gates']} |"
            )
    lines.extend(
        [
            "",
            *(
                []
                if projected
                else [
                    "TruthfulQA contributes MC2 once to the macro; its CE is pointwise true/false CE."
                ]
            ),
            "Paired group intervals describe adaptation-disjoint assessment sampling, not seed/pretraining uncertainty.",
            "CounterFact and TruthfulQA assessment groups were historically monitored. One seed per task/formulation.",
            "Driver time includes setup, diagnostics, controls, assessment and recovery; it excludes process import/launch.",
            (
                f"Included finished full-fit/local-smoke/linked-corrective driver time: {summary['cost']['included_measured_driver_seconds'] / 3600:.2f} hours "
                f"({summary['cost']['completed_fit_driver_seconds'] / 3600:.2f} completed-fit hours, "
                f"{summary['cost']['included_smoke_driver_seconds'] / 60:.2f} local-smoke minutes, "
                f"{summary['cost']['failed_fit_driver_seconds'] / 60:.2f} failed-fit minutes, "
                f"{summary['cost']['corrective_measured_driver_seconds'] / 60:.2f} corrective-driver minutes). "
                "These are bounded included-attempt totals, not complete campaign cost or allocated-device wall hours."
            ),
            "Local smoke time covers only execution-plan artifact_root/smoke/*/report.json. External LR-selection pilots and fit-qualification/hardware-qualification attempts are not collected, even when measured elsewhere; their omitted costs are not zero. Ongoing fits and unknown proof timing are also excluded.",
            *[
                f"{row['id']} retained step 0, the "
                + (
                    "untrained zero-update LoRA initialization; "
                    if own_mode and row["formulation"] == "lora"
                    else "untrained near-open initialization; "
                )
                + "no later checkpoint improved the declared selection rule."
                for row in summary["completed"]
                if row["selection"]["step"] == 0
            ],
        ]
    )
    for row in summary.get("historical_linked_failures", []):
        lines.append(
            f"{row['id']}: scientific outcome accepted through explicit linked evidence; "
            f"original report remains {row['status']} with failed checks "
            f"{[k for k, v in row['checks'].items() if v is not True]}. "
            "Its original driver time is counted once in accepted-fit time."
        )
    if summary["cost"].get("corrective_attempts"):
        lines.append(
            f"Separate corrective measured driver time: "
            f"{summary['cost']['corrective_measured_driver_seconds'] / 60:.2f} minutes. "
            f"Separate corrective measured execution time: "
            f"{summary['cost'].get('corrective_measured_execution_seconds', 0) / 60:.2f} minutes. "
            "Proof updates/exposure remain separate; unmeasured proof time is excluded."
        )
    if own_mode:
        (output / "shared-baseline-diagnostic.json").write_text(
            json.dumps(summary["strict_shared_baseline_diagnostic"], indent=2, allow_nan=False)
            + "\n"
        )
        lines.extend(
            [
                "Every dense/initial/selected value and delta belongs to that task/formulation's own archived run; there is no representative baseline substitution.",
                "Strict shared-baseline disagreement remains a separate diagnostic FAIL when observed. Display rounding cannot change it; full-precision values and archive hashes remain in JSON.",
                "Paired intervals are conditional on fixed selected checkpoints and destination-group sampling, not seed/pretraining or hardware equivalence. Incomplete equal-task macros remain unset; tasks are not replicate seeds.",
                "TruthfulQA MC2 contributes once to each primary macro; MC1 and pointwise true/false CE remain secondary. QA gold-answer scorer loss is distinct from pointwise supervised CE.",
                "Step 0 gate/cutoff selections are the untrained near-open initialization; a step 0 LoRA selection retains its untrained zero-update adapter. Replay omissions remain omitted. Own-run verification is not a global scientific/publication PASS.",
            ]
        )
    (output / "README.md").write_text("\n".join(lines) + "\n")


def publish_wandb_summaries(summary):
    """Add verified scalar comparisons to existing runs on the approved backend."""
    if summary.get("reporting_policy", {}).get("mode") == OWN_RUN_BASELINE_POLICY:
        raise ValueError(
            "Own-run W&B publication requires a separately reviewed scoped summary schema"
        )
    if summary.get("linked_checkpoint_evidence"):
        raise ValueError(
            "Linked acceptance cannot be labeled all native verification checks passed"
        )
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
    parser.add_argument(
        "--context-map", type=Path, help="Optional per-job declaration/execution map"
    )
    parser.add_argument(
        "--context-map-sha256",
        help="Required exact map hash when --context-map is used",
    )
    parser.add_argument("--task-artifact-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument(
        "--baseline-policy",
        choices=(STRICT_BASELINE_POLICY, OWN_RUN_BASELINE_POLICY),
        default=STRICT_BASELINE_POLICY,
    )
    parser.add_argument("--reviewed-baseline-policy", type=Path)
    parser.add_argument("--reviewed-baseline-policy-sha256")
    parser.add_argument(
        "--publish-wandb-summaries",
        action="store_true",
        help="Update only scalar summaries of existing verified runs",
    )
    args = parser.parse_args()
    if bool(args.context_map) != bool(args.context_map_sha256):
        parser.error("--context-map and --context-map-sha256 must be supplied together")
    if bool(args.reviewed_baseline_policy) != bool(args.reviewed_baseline_policy_sha256):
        parser.error(
            "--reviewed-baseline-policy and --reviewed-baseline-policy-sha256 must be supplied together"
        )
    if args.baseline_policy == OWN_RUN_BASELINE_POLICY and args.publish_wandb_summaries:
        parser.error(
            "Own-run mode supports the frozen local renderer only; W&B publication needs separate review"
        )
    if args.output.exists():
        parser.error("Choose a new output directory to preserve prior evidence")
    summary = collect(
        args.plan,
        args.task_artifact_index,
        repetitions=args.bootstrap_repetitions,
        baseline_mode=args.baseline_policy,
        reviewed_policy={
            "path": str(args.reviewed_baseline_policy.resolve()),
            "sha256": args.reviewed_baseline_policy_sha256,
        }
        if args.reviewed_baseline_policy
        else None,
        additional_plans=args.additional_plan,
        retry_reviews=args.retry_review,
        resource_reviews=args.resource_review,
        context_map={
            "path": str(args.context_map.resolve()),
            "sha256": args.context_map_sha256,
        }
        if args.context_map
        else None,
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
                **(
                    {
                        "baseline_policy": summary["reporting_policy"]["mode"],
                        "status_scope": summary["status_scope"],
                        "strict_shared_baseline_diagnostic": summary[
                            "strict_shared_baseline_diagnostic"
                        ]["status"],
                        "publication_authorization": summary["publication_authorization"]["status"],
                    }
                    if args.baseline_policy == OWN_RUN_BASELINE_POLICY
                    else {}
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
