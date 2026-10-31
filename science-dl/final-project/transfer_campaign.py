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

PROJECT = Path(__file__).resolve().parent
DEPENDENCY = "db5719d45d410e3ba0a13ca403ac3f50ba377933"
FAMILIES = ("independent", "cutoff", "lora")


def family_scope(families=None):
    """Require an explicit, nonempty scope; omission retains all three families."""
    values = tuple(FAMILIES if families is None else families)
    if not values or len(set(values)) != len(values) or not set(values) <= set(FAMILIES):
        raise ValueError("Unknown, empty or duplicate transfer family scope")
    return tuple(family for family in FAMILIES if family in values)


def qualification_families(plan):
    families = family_scope(plan.get("source_families"))
    if "source_families" in plan:
        selected = [(j["source"], j["family"]) for j in plan["jobs"] if j["source"] is not None]
        expected = {(task, family) for task in TASKS for family in families}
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
    return ("base", *families)


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_digest(path)}


def destinations(manifest, pools):
    return {
        variant or task: task_data(
            manifest, pools, task, "assessment", variant=variant, common_assessment=True
        )
        for task in TASKS
        for variant in (TRUTHFUL if task == "truthfulqa" else (None,))
    }


def audit_membership(manifest, pools):
    """Replay identities and explicitly verify shared Bios and Truthful groups."""
    data = destinations(manifest, pools)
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


def make_plan(
    output,
    head,
    *,
    gate_artifacts_path=None,
    lora_artifacts_path=None,
    families=None,
    previous_plans=(),
    linked_firstfit_supplements=None,
):
    """Bind published checkpoint registries and all destination identities."""
    gate_artifacts = json.loads(
        Path(
            gate_artifacts_path or PROJECT / "experiments/gates/supervised-campaign/artifacts.json"
        ).read_text()
    )
    families = family_scope(families)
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
    from transfer_linked_inputs import linked, native_file, ordinary, read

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
    sources = []
    for registry in registries:
        for line in checked(registry).read_text().splitlines():
            entry = json.loads(line)
            if entry["formulation"] in families:
                sources.append(ordinary(entry))
    for item in native_files:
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
        if "registry_entry" in source:
            job["registry_entry"] = source["registry_entry"]
            if "provenance" in source:
                job["source_input"] = source["provenance"]
        else:
            job["linked_firstfit"] = source["provenance"]
        jobs.append(job)
    expected = {(task, family) for task in TASKS for family in families}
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
                    if e["source"] == "counterfact" and e["family"] == family
                ),
            }
            for family in ("independent", "cutoff")
            if family in families
        ]
        + jobs
    )
    factor_references = None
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
        "audit": audit_membership(manifest, pools),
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
        "truthful_primary": "truthfulqa_mc2",
        "repeat_fixture": "First whole group for every model/destination, twice; exact repeated scores required.",
        "exploratory_hypotheses": [
            "Bios interventions may be more similar than unrelated task pairs; a larger distance refutes this descriptive ordering.",
            "Changes may concentrate by layer, projection or spectral rank; diffuse profiles oppose concentration.",
            "Magnitude and normalized pattern similarity may differ; report both and initialization-centered changes.",
            "Gate distances may associate with symmetric or asymmetric transfer; weak associations oppose this single-seed description.",
        ],
    }
    return plan


def freeze(
    output,
    head,
    *,
    gate_artifacts_path=None,
    lora_artifacts_path=None,
    families=None,
    previous_plans=(),
    device_indices=None,
    capacity_config=None,
    linked_firstfit_supplements=None,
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
        previous_plans=previous_plans,
        linked_firstfit_supplements=linked_firstfit_supplements,
    )
    if device_indices is not None:
        if (
            not device_indices
            or len(set(device_indices)) != len(device_indices)
            or any(i < 0 or i >= len(plan["devices"]) for i in device_indices)
        ):
            raise ValueError("Invalid transfer device selection")
        plan["devices"] = [plan["devices"][i] for i in device_indices]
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
    spec = plan_model_spec(plan)
    if ("model" in plan or spec is not None) and plan["model"] != (
        spec["model"] if spec is not None else {"name": qg.MODEL, "revision": qg.REVISION}
    ):
        raise ValueError("Transfer model identity mismatch")
    if "source_families" in plan:
        qualification_families(plan)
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


def execute(plan, job, device, *, qualification=False):
    output = (
        Path(plan["artifact_root"]) / ("qualification" if qualification else "runs") / job["id"]
    )
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    manifest, pools = load_contract(checked(plan["contract"]))
    data = destinations(manifest, pools)
    if audit_membership(manifest, pools) != plan["audit"]:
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
    for key, dest in () if qualification else data.items():
        result = evaluate_task(model, tokenizer, dest, batch_size=plan["batch_size"])
        result["measurement_configuration"] = report["measurement_configuration"]
        if result["identity"] != plan["audit"]["columns"][key]["identity"]:
            raise ValueError("Scored identity mismatch")
        if [r["example_id"] for r in result["rows"]] != [r["example_id"] for r in dest.evaluation]:
            raise ValueError("Incomplete scorer coverage")
        if not all(
            math.isfinite(value)
            for value in result["metrics"].values()
            if isinstance(value, (float, int))
        ):
            raise ValueError("Nonfinite assessment metric")
        path = output / f"{key}.json"
        write_json(path, result)
        report["columns"][key] = reference(path)
        write_json(output / "progress.json", report)
    report["checks"]["all_state_unchanged"] = state_digest(model) == before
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


def require_qualification(plan):
    """Full scoring requires exact whole-group fixtures for every declared family."""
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
    require_qualification(plan)
    device = plan["devices"][index]
    hardware(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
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
            previous_plans=args.previous_plan,
            device_indices=args.device_index,
            capacity_config=args.capacity_config,
            linked_firstfit_supplements=args.linked_firstfit_supplements,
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
