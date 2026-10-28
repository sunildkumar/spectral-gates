"""Prepare LoRA configurations and launch the shared supervised campaign worker.

The CPU plan retains unresolved learning rates. Qualification and half-epoch LR
plans resolve explicit jobs, runtime identities and source snapshots for the
existing supervised_campaign executor, queue, leases and workers. Generated
host-specific shell launchers only prepare an unused temporary PEFT environment
and invoke that worker; this module contains no training or evaluation loop.
"""

import argparse
import json
import platform
import shlex
import subprocess
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import distribution, version
from pathlib import Path

from transformers import set_seed

import qwen_gates as qg
from gate_evaluation import content_digest, file_digest
from gate_training import GateTrainer
from lora_adapters import PEFT_VERSION, LoRACheckpoints, install_lora
from supervised_campaign import snapshot_sources, write_json
from supervised_tasks import TASKS, checked, load_contract
from supervised_training import ExposurePolicy

DEPENDENCY_HEAD = "3042017a433eb9da84953025b2640fd5377cb1c3"
ALLOCATED_DEVICES = [
    {
        "host": "bumbershoot2",
        "physical_index": 0,
        "uuid": "GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6",
        "model": "RTX 4090",
    },
    {
        "host": "bumbershoot2",
        "physical_index": 1,
        "uuid": "GPU-78f61f97-3526-216d-f682-95adf299afe8",
        "model": "RTX 4090",
    },
    {
        "host": "bumbershoot1",
        "physical_index": 0,
        "uuid": "GPU-9d7d0333-b823-a27a-69fc-70ce1a017cb4",
        "model": "RTX 3090",
    },
    {
        "host": "bumbershoot1",
        "physical_index": 4,
        "uuid": "GPU-749650cd-55ef-f3a8-a825-05b9d14bc496",
        "model": "RTX 3090",
    },
]


def make_plan(gate_plan_path, artifact_root, source_head):
    """Copy declared data/exposure/numerical contracts, leaving allocation unresolved."""
    gate_plan = json.loads(Path(gate_plan_path).read_text())
    saved_identity = gate_plan.pop("identity_sha256")
    if content_digest(gate_plan) != saved_identity:
        raise ValueError("Gate plan identity mismatch")
    checked(gate_plan["contract"])
    manifest, _ = load_contract(gate_plan["contract"]["path"])
    if gate_plan["manifest_identity_sha256"] != manifest["identity_sha256"]:
        raise ValueError("Gate and task manifest mismatch")
    if gate_plan["model"] != {"name": qg.MODEL, "revision": qg.REVISION}:
        raise ValueError("Pinned model mismatch")
    policy = ExposurePolicy()
    jobs = []
    for task in TASKS:
        reference = next(
            j for j in gate_plan["jobs"] if j["task"] == task and j["formulation"] == "independent"
        )
        config = deepcopy(reference["run_config"])
        if (
            reference["policy"] != asdict(policy)
            or reference["effective_batch"] != 128
            or tuple(config[k] for k in ("initialization_seed", "training_seed", "shuffle_seed"))
            != (11, 13, 17)
            or config["microbatch_size"] * config["accumulation_steps"] != 128
        ):
            raise ValueError("Unexpected gate data/exposure/seed contract")
        rows = manifest["tasks"][task]["roles"]["fitting"]["supervised"]["rows"]
        resolved = policy.resolve(rows, config["microbatch_size"], config["accumulation_steps"])
        if reference["resolved"] != resolved:
            raise ValueError("Exposure resolution mismatch")
        config["learning_rate"] = None
        jobs.append(
            {
                "id": f"{task}-lora-r1",
                "task": task,
                "formulation": "lora",
                "run_config": config,
                "policy": asdict(policy),
                "resolved": resolved,
                "effective_batch": 128,
                "fitting_rows": rows,
                "evaluation_batch": reference["evaluation_batch"],
                "adapter": {
                    "library": "peft",
                    "version": PEFT_VERSION,
                    "rank": 1,
                    "alpha": 1,
                    "dropout": 0,
                    "placement": "all-84-MLP",
                },
                "device": None,
                "output": str(Path(artifact_root).resolve() / "runs" / f"{task}-lora-r1"),
            }
        )
    plan = {
        "schema_version": 1,
        "state": "CPU preparation; GPU execution and assessments not authorized",
        "source_head": source_head,
        "dependency_head": DEPENDENCY_HEAD,
        "gate_plan": {
            "path": str(Path(gate_plan_path).resolve()),
            "sha256": file_digest(gate_plan_path),
        },
        "gate_plan_identity_sha256": saved_identity,
        "contract": gate_plan["contract"],
        "manifest_identity_sha256": manifest["identity_sha256"],
        "runtime": gate_plan["runtime"],
        "adapter_runtime": {
            "peft": PEFT_VERSION,
            "torch_base_version": "2.14.1",
            "transformers": "5.20.2",
            "accelerate": "1.11.0",
            "dependency_group": "lora",
        },
        "shared_environment_synchronized": False,
        "model": gate_plan["model"],
        "numerics": gate_plan["numerics"],
        "artifact_root": str(Path(artifact_root).resolve()),
        "parameters": {"lora": 344064, "independent_gates": 86016, "cutoffs": 84},
        "jobs": jobs,
        "proposed_pilots": {
            "learning_rates": [0.0001, 0.0003, 0.001],
            "budget_epochs_per_candidate": 0.5,
            "tasks": list(TASKS),
            "selection": (
                "selected pilot primary score, CE tie-break, earliest selected step, "
                "lower LR exact tie"
            ),
            "restart_winner_from_zero_update": True,
            "assessment_access": False,
            "status": "proposal only; root review and explicit allocation required",
        },
    }
    plan["identity_sha256"] = content_digest(plan)
    return plan


def build_lora_trainer(
    model, task, config, output, *, cpu=False, callbacks=None, require_pinned_shapes=True
):
    """Use a prepared shared task and declared LR with the ordinary supervised trainer."""
    set_seed(config.initialization_seed)
    handle = install_lora(model, require_pinned_shapes=require_pinned_shapes)
    try:
        return GateTrainer(
            handle=handle,
            run_config=config,
            output_dir=output,
            **task.trainer_kwargs(),
            selection_policy=ExposurePolicy(),
            checkpoint_io=LoRACheckpoints(require_pinned_shapes=require_pinned_shapes),
            cpu=cpu,
            callbacks=callbacks,
        )
    except BaseException:
        handle.restore()
        raise


def make_execution_plan(base, *, stage, runtime, runtime_manifest, model_cache):
    """Resolve bounded method-specific jobs for the unchanged shared worker."""
    if stage not in ("qualification", "pilot"):
        raise ValueError("Expected qualification or pilot")
    plan = deepcopy(base)
    plan.pop("identity_sha256")
    plan.update(
        schema_version=2,
        execution_stage=stage,
        state="qualification"
        if stage == "qualification"
        else "exact pilot queue awaits root review",
        runtime=str(Path(runtime).resolve()),
        runtime_manifest=runtime_manifest,
        model_cache=str(Path(model_cache).resolve()),
        runtime_overlay={"packages": [], "shared_environment_synchronized": False},
        lease_root=str(Path(base["artifact_root"]).parent / "device-leases"),
        devices=deepcopy(ALLOCATED_DEVICES),
        wandb_mode="disabled" if stage == "qualification" else "online",
    )
    jobs = []
    for original in base["jobs"]:
        if stage == "qualification" and original["task"] not in ("counterfact", "bios_gender"):
            continue
        for rate in [0.0003] if stage == "qualification" else [0.0001, 0.0003, 0.001]:
            job = deepcopy(original)
            policy = ExposurePolicy(
                **({"patience_epochs": 10} if stage == "qualification" else {"budget_epochs": 0.5})
            )
            config = job["run_config"]
            resolved = policy.resolve(
                job["fitting_rows"], config["microbatch_size"], config["accumulation_steps"]
            )
            config.update(
                learning_rate=rate,
                max_steps=3
                if stage == "qualification"
                else int(0.5 * job["fitting_rows"] // job["effective_batch"]),
                validation_steps=1 if stage == "qualification" else resolved["validation_steps"],
                save_steps=1
                if stage == "qualification"
                else min(resolved["updates_per_epoch"], resolved["max_steps"]),
            )
            if config["max_steps"] < 2:
                raise ValueError("A pilot must support the declared resumed-update check")
            suffix = "qualify" if stage == "qualification" else f"lr{rate:.0e}"
            job.update(
                id=f"{original['task']}-lora-r1-{suffix}",
                mode="qualify" if stage == "qualification" else "pilot",
                policy=asdict(policy),
                resolved=resolved
                | {
                    "max_steps": config["max_steps"],
                    "validation_steps": config["validation_steps"],
                },
                device=ALLOCATED_DEVICES[len(jobs) % len(ALLOCATED_DEVICES)],
                fitting_diagnostic_limit=32 if stage == "qualification" else 256,
            )
            if stage == "qualification":
                job["qualification_selection_groups"] = 4
            else:
                job["pilot_exposure_cap_examples"] = int(0.5 * job["fitting_rows"])
            job["output"] = str(Path(plan["artifact_root"]) / "runs" / job["id"])
            jobs.append(job)
    plan["jobs"] = jobs
    plan["assessment_access"] = False
    plan["pilot_selection"] = (
        "selected primary score, selection CE, earliest selected step, lower LR exact tie; "
        "restart winner from the original zero-update initialization"
    )
    plan["identity_sha256"] = content_digest(plan)
    return plan


def runtime_manifest(core_runtime):
    """Bind the maintained adapter package to the core numerical/scoring runtime."""
    packages = {
        name: version(name)
        for name in (
            "peft",
            "torch",
            "transformers",
            "accelerate",
            "huggingface-hub",
            "tokenizers",
            "safetensors",
            "numpy",
            "wandb",
        )
    }
    if packages["peft"] != PEFT_VERSION or packages["torch"] != "2.14.1+cu126":
        raise ValueError("Unexpected PEFT/CUDA runtime")
    if packages["transformers"] != "5.20.2" or packages["accelerate"] != "1.11.0":
        raise ValueError("Core runtime versions changed")
    return {
        "packages": packages,
        "python": platform.python_version(),
        "peft_sources": {
            name: file_digest(distribution("peft").locate_file(name))
            for name in (
                "peft/mapping.py",
                "peft/tuners/lora/layer.py",
                "peft/tuners/lora/model.py",
                "peft/tuners/tuners_utils.py",
                "peft/utils/save_and_load.py",
            )
        },
        "core_runtime": str(Path(core_runtime).resolve()),
        "core_site_packages": str(
            Path(core_runtime).resolve()
            / "lib"
            / f"python{platform.python_version_tuple()[0]}.{platform.python_version_tuple()[1]}"
            / "site-packages"
        ),
    }


def freeze_plan(plan):
    """Seal committed sources and initialize the shared worker's ordinary queue."""
    plan = deepcopy(plan)
    plan.pop("identity_sha256")
    source = Path(plan["artifact_root"]).parent / "sources" / plan["source_head"]
    if source.exists():
        manifest_path = source / "source-manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest["head"] != plan["source_head"] or any(
            file_digest(source / name) != digest for name, digest in manifest["files"].items()
        ):
            raise ValueError("Existing source snapshot changed")
        plan["source_snapshot"] = {"path": str(manifest_path), "sha256": file_digest(manifest_path)}
    else:
        plan["source_snapshot"] = snapshot_sources(source, plan["source_head"])
    plan["identity_sha256"] = content_digest(plan)
    root = Path(plan["artifact_root"])
    if (root / "queue.json").exists():
        raise FileExistsError("Do not overwrite an existing execution queue")
    write_json(
        root / "queue.json",
        {
            "plan": plan["identity_sha256"],
            "jobs": {
                job["id"]: {"status": "queued", "device": job["device"], "output": job["output"]}
                for job in plan["jobs"]
            },
        },
    )
    return plan


def write_launchers(plan, plan_path, directory):
    """Write explicit local-host invocations of the existing campaign worker."""
    source = Path(plan["source_snapshot"]["path"]).parent
    runtime = json.loads(Path(plan["runtime_manifest"]["path"]).read_text())
    environment = Path(plan["runtime"])
    core = Path(runtime["core_runtime"])

    def quote(value):
        return shlex.quote(str(value))

    scripts = []
    for index, device in enumerate(plan["devices"]):
        if not any(job["device"] == device for job in plan["jobs"]):
            continue
        path = Path(directory) / f"{device['host']}-gpu{device['physical_index']}.sh"
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = f"""#!/usr/bin/env bash
set -euo pipefail
[[ "$(hostname -s)" == {quote(device["host"])} ]] || exit 2
export PATH=/millcreek/home/sunil/.local/bin:$PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR={quote(Path(plan["artifact_root"]) / "runtime-cache/matplotlib")}
export HF_HOME={quote(plan["model_cache"])} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
(
  flock 9
  if [[ ! -d {quote(environment)} ]]; then
    uv venv --python {quote(core / "bin/python")} {quote(environment)}
    printf '%s\\n' {quote(runtime["core_site_packages"])} > {quote(environment / "lib" / ("python" + ".".join(platform.python_version_tuple()[:2])) / "site-packages/core-runtime.pth")}
    uv pip install --offline --no-deps --link-mode copy --python {quote(environment / "bin/python")} peft=={PEFT_VERSION}
  fi
) 9>{quote(str(environment) + "-setup.lock")}
export UV_PROJECT_ENVIRONMENT={quote(environment)}
export CUDA_VISIBLE_DEVICES={quote(device["uuid"])}
exec uv run --no-sync --locked --project {quote(source)} python {quote(source / "supervised_campaign.py")} worker --plan {quote(Path(plan_path).resolve())} --device {index} --approved-plan-sha256 {quote(plan["identity_sha256"])}
"""
        path.write_text(body)
        path.chmod(0o555)
        scripts.append(
            {
                "path": str(path.resolve()),
                "sha256": file_digest(path),
                "device": device,
                "index": index,
            }
        )
    return scripts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-plan", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("cpu", "qualification", "pilot"), default="cpu")
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--core-runtime", type=Path)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    plan = make_plan(args.gate_plan, args.artifact_root, head)
    if args.output.exists():
        raise FileExistsError("Do not overwrite a prepared plan")
    if args.stage != "cpu":
        if not all((args.runtime, args.core_runtime, args.model_cache, args.freeze)):
            parser.error("Execution plans require runtime, core-runtime, model-cache and --freeze")
        runtime_path = args.artifact_root / "runtime.json"
        write_json(runtime_path, runtime_manifest(args.core_runtime))
        runtime_path.chmod(0o444)
        plan = make_execution_plan(
            plan,
            stage=args.stage,
            runtime=args.runtime,
            runtime_manifest={
                "path": str(runtime_path.resolve()),
                "sha256": file_digest(runtime_path),
            },
            model_cache=args.model_cache,
        )
        plan = freeze_plan(plan)
    write_json(args.output, plan)
    if args.stage != "cpu":
        args.output.chmod(0o444)
        scripts = write_launchers(plan, args.output, args.artifact_root / "launchers")
        write_json(
            args.artifact_root / "launch-handoff.json",
            {
                "plan": {"path": str(args.output.resolve()), "sha256": file_digest(args.output)},
                "identity_sha256": plan["identity_sha256"],
                "source_head": head,
                "launchers": scripts,
            },
        )
    print(plan["identity_sha256"])


if __name__ == "__main__":
    main()
