"""Evaluate selected task interventions on frozen common assessment groups.

The existing supervised scorer, factor/PEFT codecs and host-qualified GPU leases
are reused without fitting. A hash-bound plan fixes complete declared source
families (all 24 checkpoints by default), their controls and eight destination
columns. Each queue job scores one model across destinations; gate jobs finish
before LoRA within the declared scope.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shlex
import time
from dataclasses import replace
from pathlib import Path

import torch

import qwen_gates as qg
from gate_evaluation import content_digest, file_digest
from lora_adapters import LoRACheckpoints
from qwen_recovery import frozen_digest
from referenced_factors import ReferencedFactors
from supervised_campaign import (
    DEVICES,
    hardware,
    lease,
    measurement_configuration,
    plan_model_spec,
    snapshot_sources,
    verify_snapshot,
    write_json,
)
from supervised_tasks import TASKS, TRUTHFUL, checked, evaluate_task, load_contract, task_data
from truthfulqa_tf import METRIC

PROJECT = Path(__file__).resolve().parent
DEPENDENCY = "db5719d45d410e3ba0a13ca403ac3f50ba377933"
FAMILIES = ("independent", "cutoff", "lora")


def family_scope(families=None):
    """Require an explicit, nonempty scope; omission retains all three families."""
    values = tuple(FAMILIES if families is None else families)
    if not values or len(set(values)) != len(values) or not set(values) <= set(FAMILIES):
        raise ValueError("Unknown, empty or duplicate transfer family scope")
    return tuple(family for family in FAMILIES if family in values)


def task_scope(tasks=None):
    """Omission preserves all eight source tasks; explicit subsets stay strict."""
    values = tuple(TASKS if tasks is None else tasks)
    if not values or len(set(values)) != len(values) or not set(values) <= set(TASKS):
        raise ValueError("Unknown, empty or duplicate transfer source task scope")
    return tuple(task for task in TASKS if task in values)


def qualification_families(plan):
    families = family_scope(plan.get("source_families"))
    tasks = task_scope(plan.get("source_tasks"))
    if "source_families" in plan or "source_tasks" in plan:
        selected = [(j["source"], j["family"]) for j in plan["jobs"] if j["source"] is not None]
        expected = {(task, family) for task in tasks for family in families}
        controls = [j["id"] for j in plan["jobs"] if j["source"] is None]
        expected_controls = {"base"} | {f"{f}-initial" for f in families if f != "lora"}
        if (
            len(selected) != len(expected)
            or set(selected) != expected
            or len(controls) != len(expected_controls)
            or set(controls) != expected_controls
            or plan.get("selected_primary_cells") != len(expected) * len(TASKS)
        ):
            raise ValueError("Transfer jobs/controls disagree with the declared family scope")
    if "source_tasks" in plan:
        if plan.get("lora_initial_control", "missing") is not None:
            raise ValueError("Scoped LoRA transfer initial must be unmeasured/null")
        for family in families:
            if family == "lora":
                continue
            control = next(j for j in plan["jobs"] if j["id"] == family + "-initial")
            candidates = [j for j in plan["jobs"] if j["source"] in tasks and j["family"] == family]
            if not any(
                control["checkpoint"] == j.get("initial_checkpoint")
                and control.get("initial_state_sha256") == j.get("initial_state_sha256")
                and control.get("initial_state_sha256") is not None
                for j in candidates
            ):
                raise ValueError("Scoped initial control is not bound to its native source")
    return ("base", *families)


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_digest(path)}


def destinations(manifest, pools, *, truthfulqa_primary_metric=None):
    """Opt in to aligned pointwise scores while retaining the secondary variants."""
    if truthfulqa_primary_metric not in (None, METRIC):
        raise ValueError("Unknown TruthfulQA transfer primary metric")
    return {
        variant or task: task_data(
            manifest,
            pools,
            task,
            "assessment",
            variant=variant,
            common_assessment=True,
            truthfulqa_primary_metric=truthfulqa_primary_metric if task == "truthfulqa" else None,
        )
        for task in TASKS
        for variant in (TRUTHFUL if task == "truthfulqa" else (None,))
    }


def audit_membership(manifest, pools, *, truthfulqa_primary_metric=None):
    """Replay identities and explicitly verify shared Bios and Truthful groups."""
    data = destinations(manifest, pools, truthfulqa_primary_metric=truthfulqa_primary_metric)
    audit = {}
    for key, dest in data.items():
        groups = {r["group_id"] for r in dest.evaluation}
        if not groups or not dest.evaluation or not dest.supervised:
            raise ValueError("Empty assessment column")
        own_fit = task_data(manifest, pools, dest.task, "fitting")
        if groups & {r["group_id"] for r in own_fit.supervised}:
            raise ValueError("Own fitting/assessment overlap")
        if dest.task.startswith("bios_"):
            for source in ("bios_gender", "bios_profession"):
                fitting = task_data(manifest, pools, source, "fitting")
                if groups & {r["group_id"] for r in fitting.supervised}:
                    raise ValueError("Shared biography fitting overlap")
        audit[key] = {
            "identity": dest.identity,
            "rows": len(dest.evaluation),
            "groups": len(groups),
            "excluded_groups": manifest["overlap_audit"]["common_assessment_excluded_groups"][
                dest.task
            ],
            "ordered_group_ids_sha256": content_digest([r["group_id"] for r in dest.evaluation]),
        }
    truthful_groups = [{r["group_id"] for r in data[variant].evaluation} for variant in TRUTHFUL]
    if any(groups != truthful_groups[0] for groups in truthful_groups):
        raise ValueError("Truthful variants disagree on assessment questions")
    return {
        "columns": audit,
        "overlap": manifest["overlap_audit"],
        "historical_access": manifest.get(
            "historical_access",
            "Repeatedly observed monitoring/assessment; adaptation-disjoint only.",
        ),
    }


def checkpoint_state_digest(snapshot):
    """Identify the complete small checkpoint independently of pickle bytes."""

    def normalize(value):
        if torch.is_tensor(value):
            return {
                "tensor_sha256": qg._digest(value),
                "dtype": str(value.dtype),
                "shape": list(value.shape),
            }
        if isinstance(value, dict):
            return {key: normalize(child) for key, child in value.items()}
        if isinstance(value, (tuple, list)):
            return [normalize(child) for child in value]
        return value

    return content_digest(normalize(snapshot))


def selected_zero_cutoff(job, model):
    return (
        model
        == {"name": "Qwen/Qwen3-4B-Base", "revision": "906bfd4b4dc7f14ee4320094d8b41684abff8539"}
        and job["family"] == "cutoff"
        and job["source"] in ("hotpotqa", "bios_gender", "truthfulqa")
        and job.get("registry_entry", {}).get("selection", {}).get("step") == 0
    )


def make_plan(
    output,
    head,
    *,
    gate_artifacts_path=None,
    lora_artifacts_path=None,
    families=None,
    source_tasks=None,
    previous_plans=(),
    linked_firstfit_supplements=None,
    truthfulqa_primary_metric=None,
):
    """Bind published checkpoint registries and all destination identities."""
    if truthfulqa_primary_metric not in (None, METRIC):
        raise ValueError("Unknown TruthfulQA transfer primary metric")
    gate_artifacts = json.loads(
        Path(
            gate_artifacts_path or PROJECT / "experiments/gates/supervised-campaign/artifacts.json"
        ).read_text()
    )
    families = family_scope(families)
    tasks = task_scope(source_tasks)
    if source_tasks is not None and linked_firstfit_supplements is not None:
        raise ValueError(
            "Scoped sources require explicit native registries, not linked supplements"
        )
    lora_artifacts = (
        json.loads(
            Path(
                lora_artifacts_path
                or PROJECT / "experiments/lora/supervised-baseline/artifacts.json"
            ).read_text()
        )
        if "lora" in families
        else None
    )
    gate_plan = json.loads(checked(gate_artifacts["plan"]).read_text())
    old_plan = (
        json.loads(checked(lora_artifacts["plan"]).read_text()) if lora_artifacts else gate_plan
    )
    spec = plan_model_spec(gate_plan)
    if gate_plan["model"] != old_plan["model"] or gate_plan.get("model_spec") != old_plan.get(
        "model_spec"
    ):
        raise ValueError("Gate/LoRA model manifest mismatch")
    expected_paths = (
        [t["module_path"] for t in spec["targets"]]
        if spec is not None
        else [f"model.layers.{i}.mlp.{p}" for i in range(28) for p in qg.PROJECTIONS]
    )
    manifest, pools = load_contract(checked(old_plan["contract"]))
    jobs = []
    initial_hashes = {}
    initial_checkpoints = []
    from transfer_linked_inputs import linked, native_file, ordinary, read, scoped_native_file

    registries = (
        [gate_artifacts["checkpoint_registry"]]
        if set(families) & {"independent", "cutoff"} and "checkpoint_registry" in gate_artifacts
        else []
    ) + ([lora_artifacts["registry"]] if lora_artifacts and "registry" in lora_artifacts else [])
    native_files = (
        gate_artifacts.get("checkpoint_registry_files", [])
        if set(families) & {"independent", "cutoff"}
        else []
    ) + (lora_artifacts.get("registry_files", []) if lora_artifacts else [])
    if source_tasks is not None and registries:
        raise ValueError("Scoped sources require individual registries and actual native plans")
    sources = []
    for registry in registries:
        for line in checked(registry).read_text().splitlines():
            entry = json.loads(line)
            if entry["formulation"] in families:
                sources.append(ordinary(entry))
    for item in native_files:
        if source_tasks is not None:
            if (
                set(item) != {"kind", "registry", "plan"}
                or item["kind"] != "scoped_native_registry"
            ):
                raise ValueError("Scoped source requires an explicit registry/actual-plan binding")
            entry = read(item["registry"])
            if entry["formulation"] not in families or entry["task"] not in tasks:
                raise ValueError("Native registry file outside declared source scope")
            parent = old_plan if entry["formulation"] == "lora" else gate_plan
            sources.append(
                scoped_native_file(
                    item["registry"],
                    item["plan"],
                    parent,
                    manifest,
                    pools,
                    metric=truthfulqa_primary_metric,
                )
            )
            continue
        if set(item) == {"path", "sha256"}:
            ref, parent_ref = item, None
        elif (
            set(item) == {"kind", "registry", "plan"}
            and item["kind"] == "native_registry_with_plan"
        ):
            ref, parent_ref = item["registry"], item["plan"]
        else:
            raise ValueError("Invalid native registry/actual-plan input")
        entry = read(ref)
        if entry["formulation"] not in families:
            raise ValueError("Native registry file outside declared family scope")
        parent = old_plan if entry["formulation"] == "lora" else gate_plan
        sources.append(native_file(ref, parent, manifest, pools, parent_ref=parent_ref))
    linked_index = None
    if linked_firstfit_supplements is not None:
        linked_index = reference(linked_firstfit_supplements)
        index = read(linked_index)
        if index.get("version") != 1 or not index.get("supplements"):
            raise ValueError("Invalid linked first-fit supplements index")
        for ref in index["supplements"]:
            method = read(ref)["method"]
            if method not in families:
                raise ValueError("Linked supplement outside declared family scope")
            parent = old_plan if method == "lora" else gate_plan
            sources.append(linked(ref, parent, manifest, pools))
    for source in sources:
        family, task, report = source["family"], source["task"], source["report"]
        if spec is not None and (
            source["model"] != spec["model"] or source["model_spec"] != gate_plan["model_spec"]
        ):
            raise ValueError("Registry model identity mismatch")
        if family != "lora":
            initial_ref = source.get("initial_checkpoint") or reference(
                Path(source["report_ref"]["path"]).parent / "initial-gates.pt"
            )
            snapshot = torch.load(checked(initial_ref), map_location="cpu", weights_only=True)
            digest = content_digest(
                {
                    path: {
                        name: qg._digest(value) for name, value in envelope["state_dict"].items()
                    }
                    for path, envelope in snapshot["targets"].items()
                }
            )
            if family in initial_hashes and initial_hashes[family] != digest:
                raise ValueError("Source-dependent gate initializations cannot share a control")
            initial_hashes[family] = digest
            initial_checkpoints.append(
                {
                    "source": task,
                    "family": family,
                    "checkpoint": initial_ref,
                    "state_sha256": digest,
                }
            )
        elif not all(report["initial_identity"][key] for key in ("exact_logits", "backbone_hash")):
            raise ValueError("LoRA zero-update/base identity was not verified")
        expected = task_data(manifest, pools, task, "fitting").identity
        if source["role_identity"]["fitting"] != expected:
            raise ValueError("Registry fitting membership mismatch")
        job = {
            "id": task + "-" + family,
            "source": task,
            "family": family,
            "checkpoint": source["selected"],
            "phase": "lora" if family == "lora" else "gates",
        }
        if source_tasks is not None and family != "lora":
            job["initial_checkpoint"] = initial_ref
            job["initial_state_sha256"] = digest
        if "registry_entry" in source:
            job["registry_entry"] = source["registry_entry"]
            if "provenance" in source:
                job["source_input"] = source["provenance"]
        else:
            job["linked_firstfit"] = source["provenance"]
        jobs.append(job)
    expected = {(task, family) for task in tasks for family in families}
    if len(jobs) != len(expected) or {(j["source"], j["family"]) for j in jobs} != expected:
        raise ValueError(f"Expected exactly {len(expected)} selected task models")
    prior_refs = [reference(path) for path in previous_plans]
    for ref in prior_refs:
        prior = load_plan(checked(ref))
        if prior["model"] != gate_plan["model"] or prior["contract"] != old_plan["contract"]:
            raise ValueError("Prior transfer scope has incompatible model or contract")
        if expected & {
            (j["source"], j["family"]) for j in prior["jobs"] if j["source"] is not None
        }:
            raise ValueError("Transfer source cells overlap a bound previous plan")
    jobs = (
        [{"id": "base", "source": None, "family": "base", "phase": "gates"}]
        + [
            {
                "id": family + "-initial",
                "source": None,
                "family": family,
                "phase": "gates",
                "checkpoint": next(
                    e["checkpoint"]
                    for e in initial_checkpoints
                    if e["source"] == tasks[0] and e["family"] == family
                ),
            }
            for family in ("independent", "cutoff")
            if family in families
        ]
        + jobs
    )
    if source_tasks is not None:
        for job in jobs:
            if job["source"] is None and job["family"] in initial_hashes:
                job["initial_state_sha256"] = initial_hashes[job["family"]]
    factor_references = None
    cutoff_control_digest = None
    cutoff_control_checkpoint = None
    for job in jobs:
        if "checkpoint" not in job:
            continue
        snapshot = torch.load(checked(job["checkpoint"]), map_location="cpu", weights_only=True)
        if job["family"] == "lora":
            if snapshot.get("format") != "qwen-mlp-peft-lora" or snapshot.get("version") != 2:
                raise ValueError("Expected PEFT v2 checkpoint")
            if snapshot["manifest"]["adaptation_identity"] != (
                job["registry_entry"]["adaptation"]["identity"]
                if "registry_entry" in job
                else job["linked_firstfit"]["native_adaptation_identity"]
            ):
                raise ValueError("LoRA registry/checkpoint identity mismatch")
        else:
            if snapshot.get("format") != "referenced-original-factors":
                raise ValueError("Expected original-factor gate checkpoint")
            refs = {path: e["factor_reference"] for path, e in snapshot["targets"].items()}
            if list(refs) != expected_paths or (
                factor_references is not None and refs != factor_references
            ):
                raise ValueError("Gate models do not share all ordered original factors")
            if spec is not None and refs != spec["factors"]:
                raise ValueError("Transfer factor/model manifest mismatch")
            factor_references = refs
            if job["id"] == "cutoff-initial":
                cutoff_control_digest = checkpoint_state_digest(snapshot)
                cutoff_control_checkpoint = job["checkpoint"]
            elif (
                selected_zero_cutoff(job, gate_plan["model"])
                and cutoff_control_digest is not None
                and checkpoint_state_digest(snapshot) == cutoff_control_digest
            ):
                job["exact_state_reuse_candidate"] = {
                    "control_job": "cutoff-initial",
                    "control_checkpoint": cutoff_control_checkpoint,
                    "small_checkpoint_state_sha256": cutoff_control_digest,
                }
    for ref in (factor_references or {}).values():
        checked(ref)
    devices = list(DEVICES)
    devices.insert(
        5,
        {
            "host": "bumbershoot2",
            "physical_index": 0,
            "uuid": "GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6",
            "model": "RTX 4090",
        },
    )
    plan = {
        "schema_version": 1,
        "source_head": head,
        "dependency_head": DEPENDENCY,
        "artifact_root": str(Path(output).resolve()),
        **({"lease_root": gate_plan["lease_root"]} if "lease_root" in gate_plan else {}),
        "contract": old_plan["contract"],
        "registries": registries,
        **({"native_registry_files": native_files} if native_files else {}),
        **({"linked_firstfit_supplements": linked_index} if linked_index is not None else {}),
        "factors_root": gate_plan["factors_root"],
        "runtime": old_plan["runtime"],
        "runtime_manifest": old_plan["runtime_manifest"],
        "model_cache": old_plan["model_cache"],
        "devices": devices,
        "jobs": jobs,
        "source_families": list(families),
        "previous_plans": prior_refs,
        "selected_primary_cells": len(expected) * len(TASKS),
        "batch_size": 4,
        "model": gate_plan["model"],
        **({"model_spec": gate_plan["model_spec"]} if spec is not None else {}),
        **({"execution": gate_plan["execution"]} if "execution" in gate_plan else {}),
        "audit": audit_membership(
            manifest, pools, truthfulqa_primary_metric=truthfulqa_primary_metric
        ),
        "factor_references": factor_references,
        "shared_initial_parameter_hashes": initial_hashes,
        "initial_checkpoint_audit": initial_checkpoints,
        "paired_uncertainty": {
            "method": "whole-destination-group percentile bootstrap retaining row weights",
            "repeats": 2000,
            "seed": 25,
            "limits": "conditional on fixed single-seed checkpoints; no eight-task macro confidence interval",
        },
        "reuse": f"No historical scores reused; {len(jobs)} scoped models each scored once on common membership. "
        "Shared base and initial controls reused across all source rows; LoRA zero-update is base.",
        "macro_tasks": list(TASKS),
        "truthful_primary": "truthfulqa_laser_pointwise"
        if truthfulqa_primary_metric
        else "truthfulqa_mc2",
        "repeat_fixture": "First whole group for every model/destination, twice; exact repeated scores required.",
        "exploratory_hypotheses": [
            "Bios interventions may be more similar than unrelated task pairs; a larger distance refutes this descriptive ordering.",
            "Changes may concentrate by layer, projection or spectral rank; diffuse profiles oppose concentration.",
            "Magnitude and normalized pattern similarity may differ; report both and initialization-centered changes.",
            "Gate distances may associate with symmetric or asymmetric transfer; weak associations oppose this single-seed description.",
        ],
    }
    if source_tasks is not None:
        plan["source_tasks"] = list(tasks)
        plan["lora_initial_control"] = None
        plan["reuse"] = (
            "Each declared source uses its own selected native checkpoint. Gate initial controls use the same native source's initial checkpoint; LoRA transfer initial remains unmeasured. All eight destinations are evaluated."
        )
    qualification_families(plan)
    if truthfulqa_primary_metric:
        plan["truthfulqa_primary_metric"] = truthfulqa_primary_metric
        plan["paired_uncertainty"]["truthfulqa"] = {
            "metric": truthfulqa_primary_metric,
            "method": "paired question bootstrap of within-question candidate means",
            "repeats": 2000,
            "seed": 25,
            "historical_intervals_reused": False,
        }
    if any("exact_state_reuse_candidate" in job for job in jobs):
        plan["reuse"] = (
            "All logical jobs retain own model loads, first-group repeats and frozen/restoration checks. "
            "Only declared exact-state cutoff step0 jobs may reuse same-plan completed initial-control "
            "full columns after full observed state/profile/provenance equality; otherwise full scoring. "
            "Reports distinguish performed columns and costs from reused references."
        )
    return plan


def freeze(
    output,
    head,
    *,
    gate_artifacts_path=None,
    lora_artifacts_path=None,
    families=None,
    source_tasks=None,
    previous_plans=(),
    device_indices=None,
    capacity_config=None,
    linked_firstfit_supplements=None,
    truthfulqa_primary_metric=None,
    qualification_adoption=None,
):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    plan = make_plan(
        output,
        head,
        gate_artifacts_path=gate_artifacts_path,
        lora_artifacts_path=lora_artifacts_path,
        families=families,
        source_tasks=source_tasks,
        previous_plans=previous_plans,
        linked_firstfit_supplements=linked_firstfit_supplements,
        truthfulqa_primary_metric=truthfulqa_primary_metric,
    )
    if device_indices is not None:
        if (
            not device_indices
            or len(set(device_indices)) != len(device_indices)
            or any(i < 0 or i >= len(plan["devices"]) for i in device_indices)
        ):
            raise ValueError("Invalid transfer device selection")
        plan["devices"] = [plan["devices"][i] for i in device_indices]
    if source_tasks is not None:
        if qualification_adoption is None or capacity_config is not None:
            raise ValueError(
                "Scoped transfer requires accepted existing qualification and capacity evidence"
            )
        from transfer_qualification_adoption import read, require_adoption

        plan["accepted_qualification_adoption"] = reference(qualification_adoption)
        record = read(plan["accepted_qualification_adoption"])
        profile = read(record["evidence"][0]["qualification_report"])["measurement_configuration"]
        require_adoption(plan, plan["devices"][0], profile, qualification_families(plan))
    elif qualification_adoption is not None:
        raise ValueError("Qualification adoption requires an explicit source task scope")
    if capacity_config is not None:
        from transfer_capacity import bind_plan

        bind_plan(plan, reference(capacity_config))
    plan["source_snapshot"] = snapshot_sources(output / "sources" / head, head)
    plan["identity_sha256"] = content_digest(plan)
    write_json(output / "plan.json", plan)
    source = Path(plan["source_snapshot"]["path"]).parent
    scripts = []
    for index, device in enumerate(plan["devices"]):
        path = output / "launchers" / f"{device['host']}-gpu{device['physical_index']}.sh"
        path.parent.mkdir(exist_ok=True)
        quote = lambda value: shlex.quote(str(value))
        body = f"""#!/usr/bin/env bash
set -euo pipefail
[[ "$(hostname -s)" == {quote(device["host"])} ]] || exit 2
export PATH=/millcreek/home/sunil/.local/bin:$PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export UV_CACHE_DIR={quote(output / "runtime-cache/uv")}
export MPLCONFIGDIR={quote(output / "runtime-cache/matplotlib")}
export HF_HOME={quote(plan["model_cache"])} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_PROJECT_ENVIRONMENT={quote(plan["runtime"])}
export CUDA_VISIBLE_DEVICES={quote(device["uuid"])}
exec uv run --no-sync --locked --project {quote(source)} python {quote(source / "transfer_campaign.py")} worker --plan {quote(output / "plan.json")} --device {index} --approved-plan-sha256 {quote(plan["identity_sha256"])}
"""
        path.write_text(body)
        path.chmod(0o555)
        scripts.append(reference(path))
    write_json(output / "launchers.json", scripts)
    return plan


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    identity = plan.pop("identity_sha256")
    if content_digest(plan) != identity:
        raise ValueError("Transfer plan identity mismatch")
    plan["identity_sha256"] = identity
    metric = plan.get("truthfulqa_primary_metric")
    if (
        metric not in (None, METRIC)
        or (metric and plan.get("truthful_primary") != "truthfulqa_laser_pointwise")
        or (plan.get("truthful_primary") == "truthfulqa_laser_pointwise" and metric != METRIC)
    ):
        raise ValueError("Inconsistent TruthfulQA transfer primary metric")
    spec = plan_model_spec(plan)
    if ("model" in plan or spec is not None) and plan["model"] != (
        spec["model"] if spec is not None else {"name": qg.MODEL, "revision": qg.REVISION}
    ):
        raise ValueError("Transfer model identity mismatch")
    if "source_families" in plan or "source_tasks" in plan:
        qualification_families(plan)
    if "source_tasks" in plan and "accepted_qualification_adoption" not in plan:
        raise ValueError("Scoped transfer requires accepted existing qualification")
    return plan


def claim(plan):
    """Claim one independent model, retaining failed jobs for explicit review."""
    root = Path(plan["artifact_root"])
    with (root / "queue.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "queue.json"
        state = json.loads(path.read_text()) if path.exists() else {}
        gates_done = all(
            state.get(j["id"], {}).get("status") == "complete"
            for j in plan["jobs"]
            if j["phase"] == "gates"
        )
        for job in plan["jobs"]:
            if job["id"] in state or (job["phase"] == "lora" and not gates_done):
                continue
            state[job["id"]] = {"status": "active", "pid": os.getpid(), "time": time.time()}
            write_json(path, state)
            return job
        return None


def finish(plan, job, status):
    root = Path(plan["artifact_root"])
    with (root / "queue.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads((root / "queue.json").read_text())
        state[job["id"]].update(status=status, time=time.time())
        write_json(root / "queue.json", state)


def state_digest(model):
    """Hash all parameters and buffers, including the learned intervention."""
    return content_digest(
        {name: qg._digest(value.detach().cpu()) for name, value in model.state_dict().items()}
    )


def repeat_fixture(model, tokenizer, data, batch_size):
    group = data.evaluation[0]["group_id"]
    fixture = replace(
        data,
        evaluation=[r for r in data.evaluation if r["group_id"] == group],
        supervised=[r for r in data.supervised if r["group_id"] == group],
    )
    first = evaluate_task(model, tokenizer, fixture, batch_size=batch_size)
    second = evaluate_task(model, tokenizer, fixture, batch_size=batch_size)
    if first != second:
        raise ValueError("Deterministic repeat fixture failed")
    return {
        "group_id": group,
        "rows": len(fixture.evaluation),
        "exact": True,
        "result_sha256": content_digest(first),
    }


def initial_control_reuse(plan, job, report, data, before):
    """Read one completed same-plan initial control, or decline to reuse it."""
    candidate = job.get("exact_state_reuse_candidate")
    if candidate is None:
        return None, None
    try:

        def require(condition, reason):
            if not condition:
                raise ValueError(reason)

        require(selected_zero_cutoff(job, plan["model"]), "not an allowed cutoff step0 job")
        require(
            job == next(j for j in plan["jobs"] if j["id"] == job["id"]),
            "reuse job is not the exact planned input",
        )
        require(
            plan.get("capacity_measurement_configuration", report["measurement_configuration"])
            == report["measurement_configuration"],
            "current profile differs from qualified plan",
        )
        require(
            plan["devices"] == [report["device"]]
            and plan.get("capacity_device", report["device"]) == report["device"],
            "reuse device is not the exact singleton",
        )
        require(candidate["control_job"] == "cutoff-initial", "wrong reuse control")
        control_job = next(j for j in plan["jobs"] if j["id"] == "cutoff-initial")
        require(
            control_job["source"] is None
            and control_job["family"] == "cutoff"
            and control_job["checkpoint"] == candidate["control_checkpoint"],
            "control checkpoint/job mismatch",
        )
        root = Path(plan["artifact_root"])
        queue = json.loads((root / "queue.json").read_text())
        require(queue.get("cutoff-initial", {}).get("status") == "complete", "control not complete")
        path = root / "runs/cutoff-initial/report.json"
        source_ref = reference(path)
        source = json.loads(checked(source_ref).read_text())
        require(
            source["job"] == control_job
            and source["plan"] == plan["identity_sha256"]
            and source["qualification_only"] is False
            and source["checks"]
            and all(
                source["checks"].get(key) is True
                for key in ("all_state_unchanged", "original_restored", "complete_columns")
            )
            and all(value is True for value in source["checks"].values()),
            "control is not a verified same-plan full worker report",
        )
        require(
            source["device"] == report["device"]
            and source["measurement_configuration"] == report["measurement_configuration"]
            and source["evaluation_context"] == report["evaluation_context"],
            "control profile/source/data/UUID mismatch",
        )
        require(
            source["state_before_sha256"] == source["state_after_sha256"] == before
            and source["original_backbone_sha256"] == report["original_backbone_sha256"],
            "full observed state mismatch",
        )
        require(source["repeat_fixtures"] == report["repeat_fixtures"], "fresh fixture mismatch")
        work = source["evaluation_work"]
        require(
            work["mode"] == "full_columns_performed"
            and work["full_columns_performed"] == list(data)
            and work["full_column_evaluate_calls"] == len(data)
            and work["repeat_fixture_evaluate_calls"] == 2 * len(data)
            and not work["full_columns_reused"]
            and set(source["columns"]) == set(data),
            "control incomplete or recursively reused",
        )
        results = {}
        for key, dest in data.items():
            ref = source["columns"][key]
            require(
                Path(ref["path"]).resolve() == (path.parent / f"{key}.json").resolve(),
                "control result is outside same-plan full-control directory",
            )
            result = json.loads(checked(ref).read_text())
            json.dumps(result, allow_nan=False)
            require(
                result["measurement_configuration"] == report["measurement_configuration"]
                and result["identity"] == plan["audit"]["columns"][key]["identity"]
                and [row["example_id"] for row in result["rows"]]
                == [row["example_id"] for row in dest.evaluation],
                "control result profile/identity/ordered coverage mismatch",
            )
            results[key] = result
        checked(source_ref)
        return {
            "control_report": source_ref,
            "columns": source["columns"],
            "results": results,
        }, None
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        return None, str(error)


def execute(plan, job, device, *, qualification=False):
    output = (
        Path(plan["artifact_root"]) / ("qualification" if qualification else "runs") / job["id"]
    )
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    manifest, pools = load_contract(checked(plan["contract"]))
    truthfulqa_primary_metric = plan.get("truthfulqa_primary_metric")
    data = destinations(manifest, pools, truthfulqa_primary_metric=truthfulqa_primary_metric)
    if (
        audit_membership(manifest, pools, truthfulqa_primary_metric=truthfulqa_primary_metric)
        != plan["audit"]
    ):
        raise ValueError("Common membership changed")
    spec = plan_model_spec(plan)
    model, tokenizer = qg.load_pretrained(**({} if spec is None else {"spec": spec}))
    expected_paths = (
        [t["module_path"] for t in spec["targets"]]
        if spec is not None
        else [
            f"model.layers.{i}.mlp.{p}"
            for i in range(model.config.num_hidden_layers)
            for p in qg.PROJECTIONS
        ]
    )
    offload_originals = plan.get("execution", {}).get("originals_on_cpu", False) and job[
        "family"
    ] in ("independent", "cutoff")
    model.to("cpu" if offload_originals else "cuda:0").eval().requires_grad_(False)
    original = frozen_digest(model)
    handle = None
    if job["family"] != "base":
        snapshot = torch.load(checked(job["checkpoint"]), map_location="cpu", weights_only=True)
        if job["family"] == "lora":
            handle = LoRACheckpoints(**({} if spec is None else {"spec": spec})).load(
                model, snapshot
            )
        else:
            if {e["formulation"] for e in snapshot["targets"].values()} != {job["family"]}:
                raise ValueError("Gate family identity mismatch")
            codec = ReferencedFactors(
                [
                    (path, envelope["factor_reference"]["path"])
                    for path, envelope in snapshot["targets"].items()
                ],
                **({"execution_device": "cuda:0"} if offload_originals else {}),
            )
            handle = codec.load(model, snapshot)
        if handle.module_paths != expected_paths:
            raise ValueError("Expected all ordered original MLP targets")
    if offload_originals:
        model.to("cuda:0")
    model.eval().requires_grad_(False)
    before = state_digest(model)
    report = {
        "job": job,
        "plan": plan["identity_sha256"],
        "device": device,
        "measurement_configuration": measurement_configuration(plan["batch_size"], spec=spec),
        "columns": {},
        "checks": {},
        "repeat_fixtures": {},
    }
    if not qualification:
        report.update(
            state_before_sha256=before,
            original_backbone_sha256=original,
            evaluation_context={
                "source_snapshot": plan["source_snapshot"],
                "runtime_manifest": plan["runtime_manifest"],
                "contract": plan["contract"],
                "model_spec": plan.get("model_spec"),
                "execution": plan.get("execution", {}),
                "audit_sha256": content_digest(plan["audit"]),
            },
        )
    if qualification and "capacity_qualification" in plan:
        from transfer_capacity import qualify

        capacity = json.loads(checked(plan["capacity_qualification"]).read_text())
        if plan["batch_size"] != 4:
            raise ValueError("Capacity qualification requires declared batch4")
        report["repeat_fixtures"], report["capacity"] = qualify(model, tokenizer, data, capacity)
    else:
        for key, dest in data.items():
            report["repeat_fixtures"][key] = repeat_fixture(
                model, tokenizer, dest, plan["batch_size"]
            )
    reused, rejection = (
        (None, None) if qualification else initial_control_reuse(plan, job, report, data, before)
    )
    # A failed reuse guard takes the ordinary scorer. A late source-file change
    # can also fall back while the current job's own model is still attached.
    for attempt in range(2):
        for key, dest in () if qualification else data.items():
            result = (
                reused["results"][key]
                if reused is not None
                else evaluate_task(model, tokenizer, dest, batch_size=plan["batch_size"])
            )
            if reused is None:
                result["measurement_configuration"] = report["measurement_configuration"]
            if result["identity"] != plan["audit"]["columns"][key]["identity"]:
                raise ValueError("Scored identity mismatch")
            if [r["example_id"] for r in result["rows"]] != [
                r["example_id"] for r in dest.evaluation
            ]:
                raise ValueError("Incomplete scorer coverage")
            if not all(
                math.isfinite(value)
                for value in result["metrics"].values()
                if isinstance(value, (float, int))
            ):
                raise ValueError("Nonfinite assessment metric")
            if reused is None:
                path = output / f"{key}.json"
                write_json(path, result)
                report["columns"][key] = reference(path)
            else:
                report["columns"][key] = reused["columns"][key]
            write_json(output / "progress.json", report)
        if reused is None:
            break
        refs = [reused["control_report"], *reused["columns"].values()]
        try:
            for ref in refs:
                checked(ref)
            break
        except (OSError, ValueError) as error:
            rejection = f"reuse source changed before seal: {error}"
            reused = None
            report["columns"] = {}
    after = state_digest(model)
    report["checks"]["all_state_unchanged"] = after == before
    if not qualification:
        report["state_after_sha256"] = after
        report["reuse_rejected_reason"] = rejection
        report["evaluation_work"] = {
            "mode": "full_columns_reused" if reused is not None else "full_columns_performed",
            "repeat_fixture_evaluate_calls": 2 * len(data),
            "full_columns_performed": list(data) if reused is None else [],
            "full_columns_reused": list(data) if reused is not None else [],
            "full_column_evaluate_calls": len(data) if reused is None else 0,
            "reused_control_report": reused["control_report"] if reused is not None else None,
            "reused_column_refs": reused["columns"] if reused is not None else {},
        }
    if handle:
        handle.restore()
    report["checks"]["original_restored"] = frozen_digest(model) == original
    report["checks"]["complete_columns"] = qualification or set(report["columns"]) == set(data)
    report["qualification_only"] = qualification
    report["seconds"] = time.time() - started
    report["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
    write_json(output / "report.json", report)
    if not all(report["checks"].values()):
        raise ValueError("Required frozen evaluation check failed")
    del handle, model
    torch.cuda.empty_cache()


def require_qualification(plan, device=None):
    """Full scoring requires exact whole-group fixtures for every declared family."""
    if "accepted_qualification_adoption" in plan:
        if device is None:
            raise ValueError("Qualification adoption requires the actual worker device")
        from transfer_qualification_adoption import require_adoption

        require_adoption(
            plan,
            device,
            measurement_configuration(plan["batch_size"], spec=plan_model_spec(plan)),
            qualification_families(plan),
        )
        return
    if "source_tasks" in plan:
        raise ValueError("Scoped transfer cannot fall back to a new qualification run")
    for family in qualification_families(plan):
        job = next(
            j
            for j in plan["jobs"]
            if j["family"] == family and (family == "base" or j["source"] == "counterfact")
        )
        path = Path(plan["artifact_root"]) / "qualification" / job["id"] / "report.json"
        report = json.loads(path.read_text())
        if (
            report["plan"] != plan["identity_sha256"]
            or report["job"] != job
            or not report.get("qualification_only")
            or not report["checks"]
            or not all(report["checks"].values())
            or set(report["repeat_fixtures"]) != set(plan["audit"]["columns"])
            or not all(fixture["exact"] for fixture in report["repeat_fixtures"].values())
        ):
            raise ValueError("Required qualification is incomplete or incompatible")
        if "capacity_qualification" in plan:
            from transfer_capacity import require_report

            require_report(
                json.loads(checked(plan["capacity_qualification"]).read_text()), report, plan
            )


def worker(path, index, approval):
    plan = load_plan(path)
    if plan["identity_sha256"] != approval:
        raise ValueError("Reviewed plan identity required")
    verify_snapshot(plan)
    device = plan["devices"][index]
    hardware(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require_qualification(plan, device)
    with lease(Path(plan.get("lease_root", plan["artifact_root"])), device, "transfer-worker"):
        while True:
            job = claim(plan)
            if job is None:
                state_path = Path(plan["artifact_root"]) / "queue.json"
                state = json.loads(state_path.read_text()) if state_path.exists() else {}
                if any(v["status"] == "failed_requires_review" for v in state.values()):
                    raise RuntimeError("A transfer job failed; explicit review required")
                if len(state) == len(plan["jobs"]) and all(
                    v["status"] == "complete" for v in state.values()
                ):
                    return
                time.sleep(10)
                continue
            try:
                execute(plan, job, device)
            except BaseException:
                finish(plan, job, "failed_requires_review")
                raise
            finish(plan, job, "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("freeze")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--source-head", required=True)
    prepare.add_argument("--capacity-config", help="Hash-bound batch4 capacity configuration")
    prepare.add_argument("--linked-firstfit-supplements", type=Path)
    prepare.add_argument("--gate-artifacts", type=Path)
    prepare.add_argument("--lora-artifacts", type=Path)
    prepare.add_argument("--family", choices=FAMILIES, action="append")
    prepare.add_argument("--source-task", choices=TASKS, action="append")
    prepare.add_argument("--qualification-adoption", type=Path)
    prepare.add_argument("--truthfulqa-primary-metric", choices=(METRIC,))
    prepare.add_argument("--previous-plan", type=Path, action="append", default=[])
    prepare.add_argument("--device-index", type=int, action="append")
    run = commands.add_parser("worker")
    run.add_argument("--plan", required=True)
    run.add_argument("--device", required=True, type=int)
    run.add_argument("--approved-plan-sha256", required=True)
    qualify = commands.add_parser("qualify")
    qualify.add_argument("--plan", required=True)
    qualify.add_argument("--device", required=True, type=int)
    qualify.add_argument("--approved-plan-sha256", required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        plan = freeze(
            args.output,
            args.source_head,
            gate_artifacts_path=args.gate_artifacts,
            lora_artifacts_path=args.lora_artifacts,
            families=args.family,
            source_tasks=args.source_task,
            qualification_adoption=args.qualification_adoption,
            previous_plans=args.previous_plan,
            device_indices=args.device_index,
            capacity_config=args.capacity_config,
            linked_firstfit_supplements=args.linked_firstfit_supplements,
            truthfulqa_primary_metric=args.truthfulqa_primary_metric,
        )
        print(
            json.dumps(
                {
                    "identity_sha256": plan["identity_sha256"],
                    "jobs": len(plan["jobs"]),
                    "audit": plan["audit"],
                }
            )
        )
    elif args.command == "worker":
        worker(args.plan, args.device, args.approved_plan_sha256)
    else:
        plan = load_plan(args.plan)
        if plan["identity_sha256"] != args.approved_plan_sha256:
            raise ValueError("Reviewed plan identity required")
        if "source_tasks" in plan:
            raise ValueError(
                "Scoped transfers adopt existing qualification; new GPU qualification is forbidden"
            )
        verify_snapshot(plan)
        device = plan["devices"][args.device]
        hardware(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with lease(
            Path(plan.get("lease_root", plan["artifact_root"])), device, "transfer-qualification"
        ):
            for family in qualification_families(plan):
                job = next(
                    j
                    for j in plan["jobs"]
                    if j["family"] == family and (family == "base" or j["source"] == "counterfact")
                )
                execute(plan, job, device, qualification=True)


if __name__ == "__main__":
    main()
