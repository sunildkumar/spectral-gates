"""Prepare and execute comparable task-specific spectral-gate experiments.

One task-configured driver joins frozen supervised data contracts to GateTrainer.
Plans declare the selected fits before execution; source snapshots, device leases,
evaluation journals and checkpoint registries keep independent jobs auditable.
Selection uses only selection-validation rows. Reference assessment and untouched
base/near-open controls run after fitting and never influence stopping.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import io
import json
import math
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from copy import deepcopy
from dataclasses import asdict, replace
from importlib.metadata import distribution, version
from pathlib import Path

import torch
from transformers import TrainerCallback, set_seed

import qwen_gates as qg
from exact_evaluation_reuse import (
    SelectedValidationEvidence,
    evaluation_state,
    reuse_assessment,
)
from experiment_tracking import start_tracking
from gate_data import AnswerOnlyCollator, answer_loss
from gate_evaluation import content_digest, file_digest
from gate_training import EpochSampler, GateTrainer, RunConfig, require_single_device
from gate_training import content_digest as tensor_content_digest
from model_spec import discover_targets, load_spec, near_open_settings
from qwen_recovery import frozen_digest
from referenced_factors import ReferencedFactors
from summarize_supervised_campaign import PROJECTED_ARMS
from supervised_tasks import TASKS, TRUTHFUL, checked, evaluate_task, load_contract, task_data
from supervised_training import (
    ExposurePolicy,
    PreparedAnswerCollator,
    SupervisedTask,
    validation_metrics,
)
from validation_monitor import preserve_evaluation_state

PROJECT = Path(__file__).resolve().parent
DEPENDENCIES = {
    "021": "953cf916107f450eb01e42513e3b70b2311e3d64",
    "022": "edf90b6d30431af743d7ad49baa5bacf80ef2c8b",
    "integration": "a6d49858138b0d2605d1e3f86632b045f455df7b",
}
DEVICES = [
    {"host": "bumbershoot1", "physical_index": i, "uuid": uuid, "model": "RTX 3090"}
    for i, uuid in enumerate(
        (
            "GPU-9d7d0333-b823-a27a-69fc-70ce1a017cb4",
            "GPU-d6f4515f-7164-b3ca-620a-ac9b718e9219",
            "GPU-f5853a3d-11f2-4eb8-a689-e62bc471e8dc",
            "GPU-f7e4ab6a-cbae-86d5-300c-d0acd872e784",
            "GPU-749650cd-55ef-f3a8-a825-05b9d14bc496",
        )
    )
] + [
    {
        "host": "bumbershoot2",
        "physical_index": 1,
        "uuid": "GPU-78f61f97-3526-216d-f682-95adf299afe8",
        "model": "RTX 4090",
    }
]


def write_json(path, value):
    """Publish finite JSON atomically, retaining arrays on single lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def append_json(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def measurement_configuration(batch_size, spec=None):
    return {
        "model": {"name": qg.MODEL, "revision": qg.REVISION} if spec is None else spec["model"],
        "batch_size": batch_size,
        "max_length": 2048,
        "software": {
            name: version(name)
            for name in ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")
        },
        "python": platform.python_version(),
        "cuda_runtime": torch.version.cuda,
        "numerics": {
            "dtype": "float32",
            "attention": "eager",
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "scorer_sha256": file_digest(PROJECT / "suite_scoring.py"),
    }


def make_plan(
    manifest,
    *,
    contract,
    factors,
    artifact_root,
    source_head,
    runtime,
    projected_counterfact=False,
):
    """Declare one seed/config per task and formulation, with no assessment input."""
    policy = ExposurePolicy()
    jobs = []
    for task in ("counterfact",) if projected_counterfact else TASKS:
        # Conservative pending the bounded longest-sequence 3090 qualification.
        micro = 4 if task.startswith("bios_") else 8
        size = manifest["tasks"][task]["roles"]["fitting"]["supervised"]["rows"]
        resolved = policy.resolve(size, micro, 128 // micro)
        config = RunConfig(
            11,
            13,
            17,
            0.3,
            "cosine",
            micro,
            128 // micro,
            resolved["max_steps"],
            save_steps=resolved["updates_per_epoch"],
            validation_steps=resolved["validation_steps"],
            save_total_limit=2,
        )
        arms = (
            (("projected", arm, bounds) for arm, bounds in PROJECTED_ARMS.items())
            if projected_counterfact
            else ((name, name, None) for name in ("independent", "cutoff"))
        )
        for formulation, arm, bounds in arms:
            job_id = f"{task}-projected-{arm}" if bounds is not None else f"{task}-{arm}"
            if bounds is not None:
                initialization = {"projected_gates": 0.99}
            elif formulation == "independent":
                initialization = {"independent_gates": 0.99}
            else:
                initialization = {
                    "mapping": "last-gate-0.99-v1",
                    "temperature": 32,
                    "last_gate": 0.99,
                }
            jobs.append(
                {
                    "id": job_id,
                    "task": task,
                    "formulation": formulation,
                    "run_config": asdict(config),
                    "policy": asdict(policy),
                    "resolved": resolved,
                    "effective_batch": 128,
                    "evaluation_batch": 4,
                    "initialization": initialization,
                    **({"gate_bounds": list(bounds)} if bounds is not None else {}),
                    "fitting_rows": size,
                    "device": DEVICES[len(jobs) % len(DEVICES)],
                    "output": str(Path(artifact_root) / "runs" / job_id),
                }
            )
    plan = {
        "schema_version": 1,
        "dependencies": DEPENDENCIES,
        "codec_interface_source": {
            "head": "6086e783bd1fd6635835c83e8bbed28662f64b7f",
            "path": "science-dl/final-project/next_token_training.py",
            "scope": "ReferencedFactors and optional GateTrainer checkpoint_io only; not a merge",
        },
        "source_head": source_head,
        "contract": {"path": str(Path(contract).resolve()), "sha256": file_digest(contract)},
        "manifest_identity_sha256": manifest["identity_sha256"],
        "factors_root": str(Path(factors).resolve()),
        "factor_configuration": {
            name: {
                "path": str(Path(factors).resolve() / name),
                "sha256": file_digest(Path(factors) / name),
            }
            for name in (
                "independent-targets.json",
                "scientific-numerical-acceptance-v2.json",
                *(() if projected_counterfact else ("cutoff-targets.json",)),
            )
        },
        "runtime": str(Path(runtime).resolve()),
        "runtime_overlay": {
            "packages": ["pyarrow==19.0.1"],
            "execution": "uv run --no-sync --locked --with pyarrow==19.0.1 --project <snapshot>",
            "shared_environment_synchronized": False,
        },
        "artifact_root": str(Path(artifact_root).resolve()),
        "devices": DEVICES,
        "model": {"name": qg.MODEL, "revision": qg.REVISION},
        "numerics": {"dtype": "float32", "attention": "eager", "tf32": False},
        "jobs": jobs,
        "qualification": "3090 smoke and orchestrator review required before fits",
        "scope": "reference assessment only; common-transfer membership reserved for 025",
        "assessment_controls": "post-fit untouched base, untrained near-open, selected",
    }
    plan["identity_sha256"] = content_digest(plan)
    return plan


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    identity = plan.pop("identity_sha256")
    if content_digest(plan) != identity:
        raise ValueError("Plan identity mismatch")
    plan["identity_sha256"] = identity
    checked(plan["contract"])
    for ref in plan.get("factor_configuration", {}).values():
        checked(ref)
    for name in ("qualification_settings", "fixture_declaration"):
        if name in plan:
            checked(plan[name])
    spec = plan_model_spec(plan)
    if plan["model"] != (
        {"name": qg.MODEL, "revision": qg.REVISION} if spec is None else spec["model"]
    ):
        raise ValueError("Pinned model mismatch")
    return plan


def plan_model_spec(plan):
    """Resolve the optional hashed scaling manifest without altering legacy plans."""
    reference = plan.get("model_spec")
    return None if reference is None else load_spec(checked(reference))


def configure_model_plan(base, spec_path, execution):
    """Configure the existing worker's jobs for bounded scaling preparation.

    Execution settings declare HOST+UUID devices, task/method microbatches and
    candidate rates. Pilots restart independently and never assess held-out rows.
    Full fits require one selected rate and a hashed pilot-review record per job.
    This function prepares a plan; it does not allocate devices or launch work.
    """
    spec = load_spec(spec_path)
    if execution.get("example_model", spec["model"]) != spec["model"]:
        raise ValueError("Execution example model identity mismatch")
    if type(execution.get("originals_on_cpu", False)) is not bool:
        raise ValueError("originals_on_cpu must be an explicit boolean")
    stage = execution["stage"]
    if stage not in ("qualify", "pilot", "fit"):
        raise ValueError("Expected qualify, pilot or fit")
    plan = deepcopy(base)
    plan.pop("identity_sha256")
    devices = execution["devices"]
    if not devices or len({(d["host"], d["uuid"]) for d in devices}) != len(devices):
        raise ValueError("Declare unique host-qualified GPU devices")
    jobs = []
    expected = {(t, f) for t in TASKS for f in ("independent", "cutoff", "lora")}
    settings = execution["jobs"]
    if (
        len(settings) != len(expected)
        or {(s["task"], s["formulation"]) for s in settings} != expected
    ):
        raise ValueError("Declare exactly eight tasks and three methods")
    for setting in settings:
        task, family = setting["task"], setting["formulation"]
        template = next(
            j for j in base["jobs"] if j["task"] == task and j["formulation"] == "independent"
        )
        micro = setting["microbatch_size"]
        if type(micro) is not int or micro < 1 or 128 % micro:
            raise ValueError("Microbatch must divide effective batch 128")
        verify_replay = setting.get("verify_portable_replay", True)
        if type(verify_replay) is not bool or (stage == "qualify" and not verify_replay):
            raise ValueError("Portable replay must be boolean and enabled for qualification")
        if type(setting.get("gradient_checkpointing", False)) is not bool:
            raise ValueError("gradient_checkpointing must be boolean")
        diagnostic_limit = setting.get("fitting_diagnostic_limit")
        if diagnostic_limit is not None and (
            type(diagnostic_limit) is not int or diagnostic_limit < 1
        ):
            raise ValueError("Fitting diagnostic limit must be a positive integer")
        rates = setting["learning_rates"]
        if (
            not 1 <= len(rates) <= 3
            or len(set(rates)) != len(rates)
            or any(
                isinstance(r, bool)
                or not isinstance(r, (float, int))
                or not math.isfinite(r)
                or r <= 0
                for r in rates
            )
        ):
            raise ValueError("Declare one to three finite positive LR candidates")
        if stage == "fit":
            if len(rates) != 1:
                raise ValueError("Full fit requires one selected learning rate")
            checked(setting["pilot_review"])
            checked(setting["qualification_review"])
        for rate in rates:
            job = deepcopy(template)
            job.update(formulation=family, mode=stage, effective_batch=128)
            policy = ExposurePolicy(
                **(
                    {"budget_epochs": 0.5}
                    if stage == "pilot"
                    else {"patience_epochs": 10}
                    if stage == "qualify"
                    else {}
                )
            )
            resolved = policy.resolve(job["fitting_rows"], micro, 128 // micro)
            ceiling = (
                3
                if stage == "qualify"
                else int(0.5 * job["fitting_rows"] // 128)
                if stage == "pilot"
                else resolved["max_steps"]
            )
            if ceiling < 1:
                raise ValueError("Insufficient rows for a bounded pilot")
            job["run_config"].update(
                microbatch_size=micro,
                accumulation_steps=128 // micro,
                learning_rate=rate,
                max_steps=ceiling,
                validation_steps=1 if stage == "qualify" else resolved["validation_steps"],
                save_steps=1 if stage == "qualify" else min(resolved["updates_per_epoch"], ceiling),
            )
            if "gradient_checkpointing" in setting:
                job["run_config"]["gradient_checkpointing"] = setting["gradient_checkpointing"]
            job.update(
                policy=asdict(policy),
                resolved=resolved,
                verify_portable_replay=verify_replay,
                evaluation_batch=setting["evaluation_batch"],
                id=f"{task}-{family}-{stage}-lr{rate:g}",
                model=spec["model"],
                resource_requirements=setting["resource_requirements"],
            )
            if diagnostic_limit is not None:
                job["fitting_diagnostic_limit"] = diagnostic_limit
            job["device"] = devices[setting["device_index"]]
            if stage == "qualify":
                job["qualification_selection_groups"] = 4
            job["output"] = str(Path(plan["artifact_root"]) / stage / job["id"])
            job["initialization"] = (
                {
                    "mapping": "fractional-rank-last-gate-0.99-v1",
                    "temperature_fraction": 32 / 1024,
                    "last_gate": 0.99,
                }
                if family == "cutoff"
                else (
                    {"independent_gates": 0.99}
                    if family == "independent"
                    else {"implementation": "peft", "version": "0.21.0", "rank": 1, "alpha": 1}
                )
            )
            job["review"] = {
                k: setting[k] for k in ("pilot_review", "qualification_review") if k in setting
            }
            jobs.append(job)
    plan.update(
        schema_version=3,
        execution_stage=stage,
        jobs=jobs,
        devices=devices,
        model=spec["model"],
        model_spec={"path": str(Path(spec_path).resolve()), "sha256": file_digest(spec_path)},
        numerics=spec["execution"],
        execution={"originals_on_cpu": bool(execution.get("originals_on_cpu", False))},
        lease_root=str(
            Path(
                execution.get("lease_root", Path(base["artifact_root"]).parent / "device-leases")
            ).resolve()
        ),
        runtime_overlay={"packages": []},
        scope="frozen eight-task scaling; no assessment during pilots/qualification",
        pilot_selection="primary score, CE, earliest selected step, lower LR; restart fresh",
    )
    plan["identity_sha256"] = content_digest(plan)
    return plan


def snapshot_sources(destination, head):
    """Export committed runtime files once and seal their byte identities."""
    destination = Path(destination)
    repo = PROJECT.parents[1]
    prefix = str(PROJECT.relative_to(repo)) + "/"
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", head, "--", prefix],
        cwd=repo,
        text=True,
    ).splitlines()
    selected = [
        name
        for name in tracked
        if name.endswith(".py")
        or name
        in (
            prefix + "pyproject.toml",
            prefix + "uv.lock",
            prefix + "experiments/gates/data/counterfact-split-v1.json",
        )
    ]
    archive = subprocess.check_output(["git", "archive", head, "--", *selected], cwd=repo)
    destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        for member in stream:
            if not member.isfile():
                continue
            relative = Path(member.name.removeprefix(prefix))
            if member.name not in selected or ".." in relative.parts:
                raise ValueError("Unexpected archive member")
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(stream.extractfile(member).read())
            hashes[str(relative)] = file_digest(path)
            path.chmod(0o444)
    write_json(destination / "source-manifest.json", {"head": head, "files": hashes})
    (destination / "source-manifest.json").chmod(0o444)
    for path in sorted(destination.rglob("*"), reverse=True):
        if path.is_dir():
            path.chmod(0o555)
    destination.chmod(0o555)
    return {
        "path": str(destination / "source-manifest.json"),
        "sha256": file_digest(destination / "source-manifest.json"),
    }


def verify_snapshot(plan):
    ref = plan["source_snapshot"]
    path = checked(ref)
    manifest = json.loads(path.read_text())
    if manifest["head"] != plan["source_head"] or PROJECT != path.parent:
        raise ValueError("Run the exact immutable executed-source snapshot")
    for relative, digest in manifest["files"].items():
        if file_digest(PROJECT / relative) != digest:
            raise ValueError(f"Executed source changed: {relative}")
    if "runtime_manifest" in plan:
        runtime = json.loads(checked(plan["runtime_manifest"]).read_text())
        if Path(sys.prefix).resolve() != Path(plan["runtime"]).resolve():
            raise ValueError("Run the declared PEFT-enabled runtime")
        if platform.python_version() != runtime["python"] or any(
            version(name) != expected for name, expected in runtime["packages"].items()
        ):
            raise ValueError("Execution runtime package versions changed")
        if any(
            file_digest(distribution("peft").locate_file(name)) != digest
            for name, digest in runtime.get("peft_sources", {}).items()
        ):
            raise ValueError("PEFT implementation bytes changed")


def build_task(
    fitting,
    selection,
    tokenizer,
    journal,
    *,
    batch_size=4,
    spec=None,
    validation_observer=None,
):
    """Join the 022 evaluator envelope to the 021 numeric validation interface."""
    if fitting.task != selection.task or fitting.role != "fitting":
        raise ValueError("Fitting and selection must belong to the same task")
    if selection.role != "selection_validation":
        raise ValueError("Selection hook requires selection_validation")
    if {r["group_id"] for r in fitting.supervised} & {r["group_id"] for r in selection.supervised}:
        raise ValueError("Fitting/selection group overlap")
    collator = PreparedAnswerCollator(AnswerOnlyCollator(tokenizer), fitting.supervised)

    def validation(model, step):
        started = time.perf_counter()
        result = evaluate_task(model, tokenizer, selection, batch_size=batch_size)
        append_json(
            journal,
            {
                "step": step,
                "seconds": time.perf_counter() - started,
                "result": result,
            },
        )
        if validation_observer is not None:
            validation_observer.observe(model, step, result)
        return validation_metrics(result)

    identity = {"fitting": fitting.identity, "selection": selection.identity}
    if spec is not None:
        metadata = collator.collator.tokenization_metadata()
        if (
            metadata["model"] != spec["tokenizer"]["name"]
            or metadata["tokenizer_revision"] != spec["tokenizer"]["revision"]
        ):
            raise ValueError("Task tokenization identity disagrees with model manifest")
        identity.update(tokenization=metadata, model_manifest=spec["identity_sha256"])
    return SupervisedTask(
        fitting.task,
        fitting.supervised,
        collator,
        validation,
        identity,
    )


def expected_exposure(rows, collator, config, steps):
    """Replay committed windows, including each epoch's short last window."""
    size, batch = len(rows), config.microbatch_size * config.accumulation_steps
    per_epoch = math.ceil(size / batch)
    ids, targets, inputs = [], 0, 0
    sampler = EpochSampler(size, config.shuffle_seed)
    for step in range(steps):
        epoch, within = divmod(step, per_epoch)
        order = sampler.order(epoch)[within * batch : (within + 1) * batch]
        for i in order:
            row = rows[i]
            prompt, answer, _ = collator.encode(row)
            ids.append(row["example_id"])
            targets += len(answer)
            inputs += len(prompt) + len(answer)
    return {"ids": ids, "answer_tokens": targets, "input_tokens": inputs}


@torch.inference_mode()
def fitting_loss(model, rows, collator, batch_size):
    """Measure the full gold-response objective without task-generation diagnostics."""
    nll, tokens = 0.0, 0
    with preserve_evaluation_state(model):
        for start in range(0, len(rows), batch_size):
            device = next(model.parameters()).device
            batch = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in collator(rows[start : start + batch_size]).items()
            }
            inputs = AnswerOnlyCollator.model_inputs(batch)
            inputs = {k: v.to(device) for k, v in inputs.items() if k != "labels"}
            logits = model(**inputs, use_cache=False).logits
            loss = answer_loss(logits, batch)
            nll += float(loss["per_example_sum"].sum())
            tokens += sum(batch["answer_lengths"])
    return {"ce": nll / tokens, "answer_nll": nll, "answer_tokens": tokens}


def install_factors(model, root, formulation, spec=None, *, gate_bounds=None):
    """Load only original factor tensors and initialize fresh all-MLP gates."""
    # Reuse the established factor loader; its historical fitting policy is unused.
    directory = PROJECT / "experiments/gates/task-learning"
    sys.path.insert(0, str(directory))
    from full_fitting import install_configured, target_configuration

    source_formulation = "independent" if formulation == "projected" else formulation
    args = argparse.Namespace(targets=Path(root) / f"{source_formulation}-targets.json")
    targets, sources = target_configuration(args)
    acceptance_path = Path(root) / "scientific-numerical-acceptance-v2.json"
    acceptance = json.loads(acceptance_path.read_text())
    refs = {
        path: {"path": str(source.resolve()), "sha256": file_digest(source)}
        for path, source in sources
    }
    discovered = discover_targets(model)
    expected = [target["module_path"] for target in discovered]
    if [path for path, _ in sources] != expected:
        raise ValueError("Expected all ordered MLP projections")
    if spec is not None and (discovered != spec["targets"] or refs != spec["factors"]):
        raise ValueError("Factor model manifest identity mismatch")
    if not acceptance["accepted_roundoff"] or acceptance["factor_sources"] != refs:
        raise ValueError("Original-factor numerical acceptance identity mismatch")
    for target, descriptor in zip(targets, discovered, strict=True):
        if target.formulation != source_formulation:
            raise ValueError("Mixed formulation")
        if source_formulation == "independent" and target.initial_gates != 0.99:
            raise ValueError("Independent initialization must be 0.99")
        settings = near_open_settings(descriptor["rank"], formulation)
        if formulation == "cutoff" and any(
            getattr(target, key) != value for key, value in settings.items()
        ):
            raise ValueError("Versioned near-open cutoff mapping required")
    if formulation == "projected":
        if gate_bounds not in PROJECTED_ARMS.values():
            raise ValueError("Projected CounterFact arm must use a declared interval")
        # Reproduce the historical FP32 effective initialization, not its logits.
        initial_gate = float(torch.logit(torch.tensor(0.99, dtype=torch.float32)).sigmoid())
        targets = [
            replace(
                target, formulation="projected", initial_gates=initial_gate, gate_bounds=gate_bounds
            )
            for target in targets
        ]
    handle = install_configured(model, targets, sources)
    if handle.module_paths != expected:
        raise ValueError("Expected all ordered MLP projections")
    count = sum(p.numel() for _, p in handle.gate_parameters())
    if count != (
        sum(target["rank"] for target in discovered)
        if source_formulation == "independent"
        else len(discovered)
    ):
        raise ValueError("Unexpected trainable gate count")
    if formulation == "cutoff" and any(
        abs(float(module.gates[-1].detach()) - 0.99) > 1e-6
        for module in handle.gated_modules().values()
    ):
        raise ValueError("Cutoff last-gate initialization mismatch")
    return handle, {
        "sources": refs,
        "numerical_acceptance": {
            "path": str(acceptance_path),
            "sha256": file_digest(acceptance_path),
            "accepted_roundoff": acceptance["accepted_roundoff"],
        },
        "trainable_parameters": count,
        "module_paths": expected,
    }


def hardware(device):
    """Check the host/UUID allocation and reject any occupied device."""
    if socket.gethostname().split(".")[0].lower() != device["host"]:
        raise ValueError("GPU allocation belongs to another host")
    if require_single_device() != device["uuid"]:
        raise ValueError("Expose the allocated GPU by UUID")
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            device["uuid"],
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.stdout.strip():
        raise RuntimeError("Allocated GPU has an existing compute process; no process was stopped")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one compatible CUDA GPU is required")
    return {
        "host": socket.gethostname(),
        "uuid": device["uuid"],
        "name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "python": platform.python_version(),
        "driver": subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                device["uuid"],
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=15,
        ).strip(),
    }


@contextlib.contextmanager
def lease(root, device, job):
    """Serialize shared host/UUID ownership; retain failures for explicit review."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    key = device["host"] + "/" + device["uuid"]
    lock = (root / "leases.lock").open("a+")

    def update(status):
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            path = root / "leases.json"
            state = json.loads(path.read_text()) if path.exists() else {}
            if status == "active" and key in state and state[key]["status"] != "released":
                raise RuntimeError("Device lease requires review before reuse")
            state[key] = {
                "job": job,
                "pid": os.getpid(),
                "status": status,
                "updated_unix": time.time(),
            }
            write_json(path, state)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)

    update("active")
    try:
        yield
    except BaseException:
        update("failed_requires_review")
        raise
    else:
        update("released")
    finally:
        lock.close()


class RecoveryComplete(RuntimeError):
    """End the diagnostic immediately after its compared complete checkpoint."""


class RecoveryProbe(TrainerCallback):
    """Time updates and optionally persist a boundary for exact relocated replay."""

    def __init__(self, output, boundary=1, replay=False, capture_replay=True):
        self.output, self.boundary, self.replay = Path(output), boundary, replay
        self.capture_replay = capture_replay
        self.trainer = None
        self.update_seconds = []
        self.save_overhead_seconds = []

    def on_step_begin(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.started = time.perf_counter()

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.update_seconds.append(time.perf_counter() - self.started)
        self.update_ended = time.perf_counter()
        if not self.capture_replay:
            return
        if state.global_step == self.boundary and not self.replay:
            control.should_save = True
        if state.global_step == self.boundary + 1:
            control.should_save = True

    def on_save(self, args, state, control, optimizer=None, **kwargs):
        self.save_overhead_seconds.append(time.perf_counter() - self.update_ended)
        if not self.capture_replay:
            return
        if state.global_step == self.boundary and not self.replay:
            shutil.copytree(
                Path(args.output_dir) / f"checkpoint-{self.boundary}",
                self.output / "resume-input",
            )
        if state.global_step == self.boundary + 1:
            trainer = self.trainer
            numpy_state = __import__("numpy").random.get_state()
            torch.save(
                {
                    "gates": torch.cat(
                        [p.detach().cpu().flatten() for _, p in trainer.handle.gate_parameters()]
                    ),
                    "optimizer": optimizer.state_dict(),
                    "position": trainer.data_position(),
                    "scheduler": trainer.lr_scheduler.state_dict(),
                    "exposure": {
                        "examples": trainer.committed_examples,
                        "input_tokens": trainer.prior_input_tokens + trainer.input_tokens,
                        "answer_tokens": trainer.prior_answer_tokens + trainer.answer_tokens,
                    },
                    "selection": trainer.selection,
                    "patience": trainer.score_progress.state,
                    "selected_snapshot_sha256": tensor_content_digest(trainer.selection_gates),
                    "tokenization": trainer.metadata.get("task_identity", {}).get("tokenization"),
                    "rng_sha256": tensor_content_digest(
                        {
                            "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state_all()
                            if torch.cuda.is_available()
                            else [],
                            "python": random.getstate(),
                            "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
                        }
                    ),
                },
                self.output / ("replayed.pt" if self.replay else "next.pt"),
            )
            if self.replay:
                raise RecoveryComplete("Compared resumed next update after its complete checkpoint")


def compare_recovery(output):
    reference = torch.load(Path(output) / "next.pt", map_location="cpu", weights_only=True)
    actual = torch.load(Path(output) / "replayed.pt", map_location="cpu", weights_only=True)
    gate_error = float((reference["gates"] - actual["gates"]).abs().max())
    optimizer_error = max(
        float((value - actual["optimizer"]["state"][key][name]).abs().max())
        for key, state in reference["optimizer"]["state"].items()
        for name, value in state.items()
    )
    state_checks = {
        name: name in reference and name in actual and reference[name] == actual[name]
        for name in (
            "exposure",
            "selection",
            "patience",
            "rng_sha256",
            "selected_snapshot_sha256",
            "tokenization",
        )
    }
    return {
        "gate_max_abs_error": gate_error,
        "optimizer_max_abs_error": optimizer_error,
        "position_equal": reference["position"] == actual["position"],
        "scheduler_equal": reference["scheduler"] == actual["scheduler"],
        "state_checks": state_checks,
        "passed": gate_error <= 1e-6
        and optimizer_error <= 1e-6
        and reference["position"] == actual["position"]
        and reference["scheduler"] == actual["scheduler"],
        "extended_state_passed": all(state_checks.values()),
    }


def evaluation_profile(tokenizer, data, batch_size, *, plan, hardware, scope, spec=None):
    """Bind within-fit reuse to exact data, code, runtime and measurement identities."""
    runtime = json.loads(checked(plan["runtime_manifest"]).read_text())
    return {
        "within_fit": str(Path(scope).resolve()),
        "campaign_plan": plan["identity_sha256"],
        "model": plan.get("model"),
        "model_spec": plan.get("model_spec"),
        "data": data.identity,
        "evaluation_rows": content_digest(data.evaluation),
        "supervised_rows": content_digest(data.supervised),
        "protocol": data.protocol,
        "tokenization": AnswerOnlyCollator(tokenizer).tokenization_metadata(),
        "measurement": measurement_configuration(batch_size, spec=spec),
        "hardware": hardware,
        "runtime_manifest": plan["runtime_manifest"],
        "python": platform.python_version(),
        "packages": {name: version(name) for name in runtime["packages"]},
        "peft_sources": {
            name: file_digest(distribution("peft").locate_file(name))
            for name in runtime.get("peft_sources", {})
        },
        "tf32": [torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32],
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "sources": {
            name: file_digest(PROJECT / name)
            for name in (
                "supervised_campaign.py",
                "supervised_tasks.py",
                "suite_scoring.py",
                "gate_data.py",
                "gate_training.py",
                "qwen_gates.py",
                "spectral_gating.py",
                "lora_adapters.py",
                "referenced_factors.py",
                "validation_monitor.py",
                "exact_evaluation_reuse.py",
                "reporting_rng.py",
                "vendor/laser/src/intervention_qwen3_counterfact.py",
            )
            + (
                ("truthfulqa_tf.py",)
                if data.protocol.get("primary_metric") == "truthfulqa_tf_correct_label_probability"
                else ()
            )
        },
    }


def assessment(
    model,
    tokenizer,
    manifest,
    pools,
    task,
    output,
    batch_size,
    spec=None,
    *,
    reuse=None,
    truthfulqa_primary_metric=None,
):
    """Score fixed reference rows, keeping TruthfulQA's secondary variants separate."""
    results = {}
    for variant in TRUTHFUL if task == "truthfulqa" else (None,):
        data = task_data(
            manifest,
            pools,
            task,
            "assessment",
            variant=variant,
            truthfulqa_primary_metric=truthfulqa_primary_metric,
        )
        measurement = measurement_configuration(batch_size, spec=spec)
        result = None
        evidence = {"verification_mode": "full_score", "full_rescore_performed": False}
        if reuse is not None:
            previous, prior_state, current_state = reuse
            result, evidence = reuse_assessment(
                previous.get(variant or task, {}),
                prior_state,
                current_state,
                identity=data.identity,
                measurement=measurement,
            )
        if result is None:
            result = evaluate_task(model, tokenizer, data, batch_size=batch_size)
            result["measurement_configuration"] = measurement
            if reuse is not None:
                evidence.update(verification_mode="full_rescore", full_rescore_performed=True)
        result["evaluation_verification"] = evidence
        path = Path(output) / f"{variant or task}.json"
        write_json(path, result)
        results[variant or task] = {
            "path": str(path),
            "sha256": file_digest(path),
            "identity": result["identity"],
            "metrics": result["metrics"],
            "evaluation_verification": evidence,
        }
    return results


@contextlib.contextmanager
def remove_out_of_range_gates(handle):
    """Temporarily remove amplification and sign reversal from the selected gates."""
    originals = []
    count = 0
    squared_norm = 0.0
    try:
        with torch.no_grad():
            for module in handle.gated_modules().values():
                _, parameter = module.named_gate_parameter()
                original = parameter.detach().clone()
                attenuation = original.clamp(0, 1)
                originals.append((parameter, original))
                count += int(original.ne(attenuation).sum())
                squared_norm += float(((original - attenuation) * module.s).double().square().sum())
                parameter.copy_(attenuation)
        yield {"changed_gates": count, "spectral_perturbation_l2": math.sqrt(squared_norm)}
    finally:
        with torch.no_grad():
            for parameter, original in originals:
                parameter.copy_(original)


def require_checks(report):
    """Stop at a failed verification boundary before consuming later measurements."""
    failed = [name for name, passed in report["checks"].items() if not passed]
    if failed:
        raise RuntimeError(
            "DO NOT MERGE — required scientific verification failed: " + ", ".join(failed)
        )


def qualification_selection(selection, groups=4):
    """Keep a declared whole-group selection fixture, with its own ordered identity."""
    selected = list(dict.fromkeys(row["group_id"] for row in selection.evaluation))[:groups]
    supervised = [row for row in selection.supervised if row["group_id"] in selected]
    evaluation = [row for row in selection.evaluation if row["group_id"] in selected]
    return replace(
        selection,
        supervised=supervised,
        evaluation=evaluation,
        identity=selection.identity
        | {
            "qualification_parent_identity": content_digest(selection.identity),
            "qualification_groups": selected,
            "supervised_ids_sha256": content_digest([r["example_id"] for r in supervised]),
            "evaluation_ids_sha256": content_digest([r["example_id"] for r in evaluation]),
        },
    )


def placement_report(model, handle, *, device, originals_on_cpu):
    """Check registered execution tensors separately from retained dense originals."""
    execution = sorted({str(t.device) for t in [*model.parameters(), *model.buffers()]})
    originals = getattr(handle, "originals", {})
    original_devices = sorted({str(t.device) for m in originals.values() for t in m.parameters()})
    expected_original = "cpu" if originals_on_cpu else str(torch.device(device))
    return {
        "execution_devices": execution,
        "original_devices": original_devices,
        "original_bytes": sum(
            t.numel() * t.element_size() for m in originals.values() for t in m.parameters()
        ),
        "coherent": execution == [str(torch.device(device))]
        and original_devices == [expected_original],
    }


def qualification_shapes(model, handle, tokenizer, manifest, pools, job, *, output=None):
    """Measure declared fitting examples without changing their valid tokens."""
    report = {}
    collator = AnswerOnlyCollator(tokenizer)
    for name, reference in job["qualification_shapes"].items():
        data = task_data(manifest, pools, reference["task"], "fitting")
        row = next(r for r in data.supervised if r["example_id"] == reference["example_id"])
        if content_digest(row) != reference["row_sha256"]:
            raise ValueError("Qualification shape fitting row changed")
        try:
            report[name] = shape_probe(
                model,
                handle,
                [row],
                collator,
                job["run_config"]["microbatch_size"],
                padded_length=reference.get("padded_length"),
                batch_output=None if output is None else Path(output) / f"shape-{name}.pt",
            ) | {"fixture": reference, "tokenization": collator.tokenization_metadata()}
        except BaseException as error:
            if output is not None:
                write_json(
                    Path(output) / "shape-results.json",
                    {
                        "completed": report,
                        "failed_shape": name,
                        "error": f"{type(error).__name__}: {error}",
                    },
                )
            raise
        if output is not None:
            write_json(Path(output) / "shape-results.json", report)
    for name, reference in job["qualification_shapes"].items():
        if "padded_length" not in reference:
            continue
        original, padded = report["longest_observed"], report[name]
        if (
            original["target_tokens"] != padded["target_tokens"]
            or original["actual_input_tokens"] != padded["actual_input_tokens"]
            or abs(original["answer_ce"] - padded["answer_ce"]) > 1e-4
        ):
            raise RuntimeError("Right-padding changed valid-token normalization or answer CE")
    return report


def execute(
    plan,
    job,
    *,
    mode,
    approval=None,
    wandb_mode="online",
    device=None,
    resume_from=None,
    relocated_output=None,
):
    """Run one bounded qualification or one reviewed, complete task fit."""
    lora = job["formulation"] == "lora"
    projected = job["formulation"] == "projected"
    projected_bounds = tuple(job.get("gate_bounds", ()))
    if projected and (
        job["task"] != "counterfact"
        or projected_bounds not in PROJECTED_ARMS.values()
        or job.get("initialization") != {"projected_gates": 0.99}
    ):
        raise ValueError("Expected the declared projected CounterFact pilot settings")
    if not projected and "gate_bounds" in job:
        raise ValueError("Only projected jobs can declare gate bounds")
    if mode != "smoke" and approval != plan["identity_sha256"]:
        raise ValueError("Full fits require orchestrator approval of this exact plan digest")
    if mode not in ("smoke", "fit", "pilot", "qualify"):
        raise ValueError("Unsupported campaign mode or intervention")
    if job.get("mode", mode) != mode:
        raise ValueError("Execution mode differs from the approved job")
    verify_replay = job.get("verify_portable_replay", True)
    if type(verify_replay) is not bool or (mode == "qualify" and not verify_replay):
        raise ValueError("Portable replay must be boolean and enabled for qualification")
    frozen_model_digest = frozen_digest
    if lora:
        from lora_adapters import LoRACheckpoints, backbone_digest, install_lora

        frozen_model_digest = backbone_digest
    verify_snapshot(plan)
    output = (
        Path(job["output"])
        if mode != "smoke"
        else (Path(plan["artifact_root"]) / "smoke" / job["id"])
    )
    if relocated_output is not None:
        if mode == "fit" and resume_from is None:
            raise ValueError("Relocated output requires a fitting checkpoint resume")
        output = Path(relocated_output)
    elif resume_from is not None:
        raise ValueError("Resume into a new output directory to preserve interrupted evidence")
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "incomplete",
        "mode": mode,
        "plan": plan["identity_sha256"],
        "job": job,
        "checks": {},
        "assessment_used_for_selection": False,
    }
    started = time.perf_counter()
    handle = tracking = None
    config = RunConfig(**job["run_config"])
    policy = ExposurePolicy(**job["policy"])
    device = device or job["device"]
    with lease(plan.get("lease_root", plan["artifact_root"]), device, mode + "/" + job["id"]):
        try:
            write_json(output / "run-input.json", {"plan": plan, "job": job, "mode": mode})
            report["hardware"] = hardware(device)
            if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
                raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before process startup")
            set_seed(config.initialization_seed)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            manifest, pools = load_contract(checked(plan["contract"]))
            if manifest["identity_sha256"] != plan["manifest_identity_sha256"]:
                raise ValueError("Data contract identity changed")
            fit = task_data(manifest, pools, job["task"], "fitting")
            metric = job.get("truthfulqa_primary_metric")
            selection = task_data(
                manifest,
                pools,
                job["task"],
                "selection_validation",
                truthfulqa_primary_metric=metric,
            )
            diagnostic_rows = fit.supervised[: job.get("fitting_diagnostic_limit")]
            report["fitting_diagnostic_membership"] = {
                "rows": len(diagnostic_rows),
                "ordered_ids_sha256": content_digest([r["example_id"] for r in diagnostic_rows]),
                "full_fitting_role": len(diagnostic_rows) == len(fit.supervised),
            }
            if mode == "qualify":
                selection = qualification_selection(
                    selection, groups=job["qualification_selection_groups"]
                )
                if "fixture_declaration" in plan:
                    declaration = json.loads(checked(plan["fixture_declaration"]).read_text())
                    expected_fixture = next(
                        e for e in declaration["tasks"] if e["task"] == job["task"]
                    )
                    if (
                        selection.identity["qualification_groups"]
                        != expected_fixture["selection_group_ids"]
                        or [r["example_id"] for r in selection.evaluation]
                        != expected_fixture["selection_example_ids"]
                    ):
                        raise ValueError("Frozen qualification selection fixture changed")
            spec = plan_model_spec(plan)
            model, tokenizer = qg.load_pretrained(**({} if spec is None else {"spec": spec}))
            offload_originals = (
                plan.get("execution", {}).get("originals_on_cpu", False) and not lora
            )
            model.to("cpu" if offload_originals else "cuda:0").eval().requires_grad_(False)
            source_digest = frozen_model_digest(model)
            if lora:
                identity_inputs = torch.tensor(
                    [[1, 2, 3, 4]], device=next(model.parameters()).device
                )
                with torch.inference_mode():
                    original_logits = model(identity_inputs, use_cache=False).logits.cpu()
                handle = install_lora(model, **({} if spec is None else {"spec": spec}))
                codec = LoRACheckpoints(**({} if spec is None else {"spec": spec}))
                with torch.inference_mode():
                    initial_logits = model(identity_inputs, use_cache=False).logits.cpu()
                report["initial_identity"] = {
                    "exact_logits": torch.equal(original_logits, initial_logits),
                    "max_abs_error": float((original_logits - initial_logits).abs().max()),
                    "backbone_hash": frozen_model_digest(model) == source_digest,
                }
                report["checks"]["zero_update_identity"] = all(
                    report["initial_identity"][key] for key in ("exact_logits", "backbone_hash")
                )
                report["adaptation"] = {
                    "identity": handle.manifest["adaptation_identity"],
                    "module_paths": handle.module_paths,
                    "trainable_parameters": sum(p.numel() for _, p in handle.gate_parameters()),
                }
                require_checks(report)
            else:
                handle, report["factors"] = install_factors(
                    model,
                    plan["factors_root"],
                    job["formulation"],
                    **({"gate_bounds": projected_bounds} if projected else {}),
                    **({} if spec is None else {"spec": spec}),
                )
                if offload_originals:
                    model.to("cuda:0")
                codec = ReferencedFactors(
                    [(path, ref["path"]) for path, ref in report["factors"]["sources"].items()],
                    expected_manifest=handle.manifest,
                    **({"execution_device": "cuda:0"} if offload_originals else {}),
                )
            frozen = frozen_model_digest(model)
            if spec is not None:
                report["placement"] = {
                    "initial": placement_report(
                        model, handle, device="cuda:0", originals_on_cpu=offload_originals
                    )
                }
                report["checks"]["initial_device_coherence"] = report["placement"]["initial"][
                    "coherent"
                ]
                require_checks(report)
            torch.save(codec.snapshot(handle), output / "initial-gates.pt")
            initial_vector = torch.cat(
                [p.detach().cpu().flatten() for _, p in handle.gate_parameters()]
            )
            report["initial_parameters_sha256"] = qg._digest(initial_vector)

            def score_profile(data):
                return evaluation_profile(
                    tokenizer,
                    data,
                    job["evaluation_batch"],
                    plan=plan,
                    hardware=report["hardware"],
                    scope=output,
                    spec=spec,
                )

            validation_evidence = (
                None
                if mode not in ("fit", "pilot")
                else SelectedValidationEvidence(
                    snapshot=lambda: codec.snapshot(trainer.handle),
                    frozen_digest=frozen_model_digest,
                    expected_backbone=frozen,
                    profile=lambda: score_profile(selection),
                    metrics=validation_metrics,
                )
            )
            task = build_task(
                fit,
                selection,
                tokenizer,
                output / "validation.jsonl",
                batch_size=job["evaluation_batch"],
                **({} if spec is None else {"spec": spec}),
                validation_observer=validation_evidence,
            )
            task.identity.update(
                campaign_plan=plan["identity_sha256"],
                source_head=plan["source_head"],
                factor_configuration=plan.get("factor_configuration", {}),
            )
            config_identity = {
                "plan": plan["identity_sha256"],
                "model": plan.get("model", {"name": qg.MODEL, "revision": qg.REVISION}),
                **({"model_spec": plan["model_spec"]} if "model_spec" in plan else {}),
                "job": job,
                "task_identity": task.identity,
                "source_head": plan["source_head"],
            }
            if "qualification_training" in job:
                expected = expected_exposure(
                    fit.supervised, task.collator, config, config.max_steps
                )
                frozen_training = job["qualification_training"]
                if expected != {k: frozen_training[k] for k in expected}:
                    raise ValueError("Frozen qualification tokenization/exposure changed")
                report["qualification_training"] = frozen_training
                first_ids = expected["ids"][: config.microbatch_size]
                by_id = {row["example_id"]: row for row in fit.supervised}
                batch_path = output / "first-training-microbatch.pt"
                torch.save(task.collator([by_id[key] for key in first_ids]), batch_path)
                report["first_training_microbatch"] = {
                    "path": str(batch_path),
                    "sha256": file_digest(batch_path),
                    "tokenization": task.identity["tokenization"],
                }
            if mode == "smoke":
                report["adapter_smoke"] = adapter_smoke(model, tokenizer, fit, selection)
                short = task_data(manifest, pools, "counterfact", "fitting")
                short_collator = PreparedAnswerCollator(
                    AnswerOnlyCollator(tokenizer), short.supervised
                )
                report["short_task_shape"] = shape_probe(
                    model, handle, short.supervised, short_collator, 8
                )
                report["qualification"] = smoke(
                    model, tokenizer, handle, task, config, output, codec
                )
                report["checks"]["smoke"] = report["qualification"]["passed"]
                report["checks"]["frozen"] = frozen_model_digest(model) == frozen
            else:
                tracking = start_tracking(
                    config_identity,
                    output,
                    project="qwen-spectral-gates",
                    name=job["id"],
                    group=(
                        "ticket035-projected-counterfact"
                        if projected
                        else "ticket024-supervised-lora"
                        if lora
                        else "ticket023-supervised-eight-task"
                    ),
                    mode=wandb_mode,
                )
                report["tracking"] = {"id": tracking.id, "url": tracking.url}
                resume_step = 0
                if resume_from is not None:
                    saved = json.loads((Path(resume_from) / "runner.json").read_text())
                    resume_step = saved["global_step"]
                    shutil.copytree(resume_from, output / "resume-input")
                probe = RecoveryProbe(
                    output, boundary=max(1, resume_step), capture_replay=verify_replay
                )
                trainer = GateTrainer(
                    handle=handle,
                    run_config=config,
                    output_dir=output / "fit",
                    **task.trainer_kwargs(),
                    selection_policy=policy,
                    metric_sink=tracking.log,
                    callbacks=[probe],
                    checkpoint_io=codec,
                    selection_observer=validation_evidence.seal if validation_evidence else None,
                )
                probe.trainer = trainer
                report["initial_fitting"] = fitting_loss(
                    model,
                    diagnostic_rows,
                    task.collator,
                    config.microbatch_size,
                )
                # Each task's real adapter gets a bounded end-to-end check before fitting.
                report["adapter_smoke"] = adapter_smoke(model, tokenizer, fit, selection)
                if mode == "qualify":
                    if "qualification_shapes" in job:
                        report["qualification_shapes"] = qualification_shapes(
                            model, handle, tokenizer, manifest, pools, job, output=output
                        )
                    else:
                        report["qualification_shape"] = shape_probe(
                            model, handle, fit.supervised, task.collator, config.microbatch_size
                        )
                    total = torch.cuda.get_device_properties(0).total_memory
                    if "qualification_shapes" in job:
                        report["larger_microbatch_shape"] = {
                            "separate_job": "Every microbatch candidate has its own frozen qualification job"
                        }
                    elif (
                        config.microbatch_size * 2 <= 128
                        and 2 * report["qualification_shape"]["peak_allocated_bytes"] < 0.8 * total
                    ):
                        report["larger_microbatch_shape"] = shape_probe(
                            model,
                            handle,
                            fit.supervised,
                            task.collator,
                            config.microbatch_size * 2,
                        )
                    else:
                        report["larger_microbatch_shape"] = {
                            "skipped": "Conservative doubled peak estimate exceeds 80% of VRAM"
                        }
                write_json(output / "report.json", report)
                trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
                if validation_evidence is not None:
                    validation_evidence.finish_training()
                history = output / "fit/training-history.jsonl"
                history.write_bytes(trainer.metrics_history())
                report["training_history"] = {
                    "path": str(history),
                    "sha256": file_digest(history),
                }
                handle = trainer.handle
                final_vector = torch.cat(
                    [p.detach().cpu().flatten() for _, p in handle.gate_parameters()]
                )
                difference = final_vector - initial_vector
                if mode == "qualify":
                    report["checks"]["actual_adapter_update"] = bool(difference.ne(0).any())
                change_key = (
                    "projected_gate_change"
                    if projected
                    else "adapter_parameter_change"
                    if lora
                    else "gate_logit_change"
                )
                report[change_key] = {
                    "max_abs": float(difference.abs().max()),
                    "l2": float(difference.norm()),
                    "changed_parameters": int(difference.ne(0).sum()),
                }
                report["selection"] = trainer.selection
                report["patience"] = trainer.score_progress.state.copy()
                report["stop_reason"] = report["patience"]["stop_reason"] or (
                    "qualification_update_ceiling"
                    if mode == "qualify"
                    else f"{policy.budget_epochs:g}_epoch_ceiling"
                    if mode == "pilot"
                    else "four_epoch_ceiling"
                )
                report["steps"] = trainer.state.global_step
                if mode == "qualify":
                    report["checks"]["three_declared_updates"] = (
                        trainer.state.global_step == config.max_steps == 3
                    )
                expected = expected_exposure(
                    fit.supervised, task.collator, config, trainer.state.global_step
                )
                prefix = expected_exposure(fit.supervised, task.collator, config, resume_step)[
                    "ids"
                ]
                consumed_ids = prefix + trainer.data_trace
                report["exposure"] = {
                    "committed_examples": trainer.committed_examples,
                    "answer_tokens": trainer.prior_answer_tokens + trainer.answer_tokens,
                    "input_tokens": trainer.prior_input_tokens + trainer.input_tokens,
                    "unique_examples": len(trainer.prior_seen_ids | set(trainer.data_trace)),
                    "ordered_ids_sha256": content_digest(consumed_ids),
                    "expected_ordered_ids_sha256": content_digest(expected["ids"]),
                }
                training_backbone = frozen_model_digest(model)
                report["checks"].update(
                    {
                        "target_coverage": trainer.prior_answer_tokens + trainer.answer_tokens
                        == expected["answer_tokens"],
                        "input_coverage": trainer.prior_input_tokens + trainer.input_tokens
                        == expected["input_tokens"],
                        "data_order": consumed_ids == expected["ids"],
                        "committed_exposure": trainer.committed_examples == len(expected["ids"]),
                        "optimizer_only_gates": {
                            id(p) for g in trainer.optimizer.param_groups for p in g["params"]
                        }
                        == {id(p) for _, p in handle.gate_parameters()},
                        "frozen_training": training_backbone == frozen,
                        "finite_gates": bool(final_vector.isfinite().all()),
                    }
                )
                require_checks(report)
                report["final_fitting"] = fitting_loss(
                    model,
                    diagnostic_rows,
                    task.collator,
                    config.microbatch_size,
                )
                torch.save(codec.snapshot(handle), output / "final-gates.pt")
                handle.restore()
                if spec is not None and offload_originals:
                    report["checks"]["restored_originals_on_cpu"] = all(
                        p.device.type == "cpu"
                        for path in handle.module_paths
                        for p in model.get_submodule(path).parameters()
                    )
                handle = codec.load(
                    model,
                    torch.load(
                        output / "fit/best/gates.pt",
                        map_location="cpu",
                        weights_only=True,
                    ),
                )
                if spec is not None:
                    report["placement"]["selected_reload"] = placement_report(
                        model, handle, device="cuda:0", originals_on_cpu=offload_originals
                    )
                    report["checks"]["selected_reload_device_coherence"] = report["placement"][
                        "selected_reload"
                    ]["coherent"]
                selected_backbone = None
                metrics, verification = None, {}
                if validation_evidence is not None:
                    metrics, verification = validation_evidence.reuse(
                        model,
                        trainer.selection_gates,
                        output / "fit/best/gates.pt",
                        trainer.selection,
                        codec.snapshot(handle),
                        training_backbone=training_backbone,
                        selected_backbone=lambda: frozen_model_digest(model),
                        frozen_invariants=report["checks"],
                    )
                    selected_backbone = verification.get("selected_backbone_sha256")
                    if selected_backbone is not None:
                        report["checks"]["frozen_selected"] = selected_backbone == frozen
                        require_checks(report)
                    verification.update(
                        observation_seconds=validation_evidence.observer_seconds,
                        sealing_seconds=validation_evidence.seal_seconds,
                        observation_backbone_scans=0,
                    )
                if metrics is None:
                    metrics = task.validation(model, trainer.selection["step"])
                    verification.update(
                        verification_mode="full_rescore", full_rescore_performed=True
                    )
                report["selected_reload"] = metrics
                report["selected_reload_verification"] = verification
                report["checks"]["selected_reload"] = all(
                    abs(report["selected_reload"][key] - trainer.selection[key]) <= 1e-6
                    for key in ("primary_score", "selection_ce")
                )
                report["selected_fitting"] = fitting_loss(
                    model,
                    diagnostic_rows,
                    task.collator,
                    config.microbatch_size,
                )
                report["checks"]["finite_learning"] = all(
                    math.isfinite(report[key]["ce"])
                    for key in ("initial_fitting", "final_fitting", "selected_fitting")
                )
                training_rows = [
                    row
                    for row in map(json.loads, history.read_text().splitlines())
                    if "train/loss" in row
                ]
                report["checks"]["finite_training_losses"] = bool(training_rows) and all(
                    math.isfinite(row["train/loss"]) for row in training_rows
                )
                if mode == "qualify" and lora:
                    report["checks"]["lora_A_learning"] = any(
                        value > 0
                        for row in training_rows
                        for key, value in row.items()
                        if ".lora_A." in key
                        and key.endswith("/update_norm")
                        and row["train/step"] > 1
                    )
                    report["checks"]["lora_B_learning"] = any(
                        value > 0
                        for row in training_rows
                        for key, value in row.items()
                        if ".lora_B." in key and key.endswith("/update_norm")
                    )
                if selected_backbone is None:
                    selected_backbone = frozen_model_digest(model)
                report["checks"]["frozen_selected"] = selected_backbone == frozen
                require_checks(report)
                # Assessment begins only after selection and training are finished.
                selected_assessment_state = None

                def assessment_state(verified_backbone=None):
                    variants = TRUTHFUL if job["task"] == "truthfulqa" else (None,)
                    return evaluation_state(
                        model,
                        codec.snapshot(handle),
                        frozen_model_digest,
                        lambda: {
                            variant or job["task"]: score_profile(
                                task_data(
                                    manifest,
                                    pools,
                                    job["task"],
                                    "assessment",
                                    variant=variant,
                                    truthfulqa_primary_metric=metric,
                                )
                            )
                            for variant in variants
                        },
                        verified_backbone=verified_backbone,
                    )

                if mode == "fit":
                    if trainer.selection["step"] == 0:
                        try:
                            selected_assessment_state = assessment_state(selected_backbone)
                        except (ValueError, OSError, KeyError, TypeError):
                            pass  # Unsupported graph/profile: retain full independent scores.
                    report["selected_assessment"] = assessment(
                        model,
                        tokenizer,
                        manifest,
                        pools,
                        job["task"],
                        output / "assessment/selected",
                        job["evaluation_batch"],
                        **({} if spec is None else {"spec": spec}),
                        truthfulqa_primary_metric=metric,
                    )
                    if projected:
                        with remove_out_of_range_gates(handle) as ablation:
                            if ablation["changed_gates"]:
                                ablation["assessment"] = assessment(
                                    model,
                                    tokenizer,
                                    manifest,
                                    pools,
                                    job["task"],
                                    output / "assessment/selected-within-unit-interval",
                                    job["evaluation_batch"],
                                )
                            else:
                                ablation["assessment_reused"] = "selected_assessment"
                        report["selected_gate_ablation"] = ablation
                if verify_replay or mode == "fit":
                    handle.restore()
                    handle = codec.load(
                        model,
                        torch.load(
                            output / "initial-gates.pt",
                            map_location="cpu",
                            weights_only=True,
                        ),
                    )
                if mode == "fit":
                    assessment_reuse = None
                    if selected_assessment_state is not None:
                        try:
                            assessment_reuse = (
                                report["selected_assessment"],
                                selected_assessment_state,
                                assessment_state(),
                            )
                        except (ValueError, OSError, KeyError, TypeError):
                            pass
                    report["initial_assessment"] = assessment(
                        model,
                        tokenizer,
                        manifest,
                        pools,
                        job["task"],
                        output / "assessment/initial",
                        job["evaluation_batch"],
                        **({} if spec is None else {"spec": spec}),
                        reuse=assessment_reuse,
                        truthfulqa_primary_metric=metric,
                    )
                if verify_replay:
                    replay = RecoveryProbe(output, boundary=max(1, resume_step), replay=True)
                    recovery = GateTrainer(
                        handle=handle,
                        run_config=config,
                        output_dir=output / "recovery",
                        **task.trainer_kwargs(),
                        selection_policy=policy,
                        callbacks=[replay],
                        checkpoint_io=codec,
                    )
                    replay.trainer = recovery
                    try:
                        recovery.train(resume_from_checkpoint=str(output / "resume-input"))
                    except RecoveryComplete:
                        pass
                    else:
                        raise RuntimeError("Recovery probe exceeded its declared one-update replay")
                    handle = recovery.handle
                    report["recovery"] = compare_recovery(output)
                    report["checks"]["resume"] = report["recovery"]["passed"]
                    if spec is not None:
                        report["checks"]["resume_extended_state"] = report["recovery"][
                            "extended_state_passed"
                        ]
                    report["checks"]["frozen_resume"] = frozen_model_digest(model) == frozen
                    if spec is not None:
                        report["placement"]["resumed"] = placement_report(
                            model, handle, device="cuda:0", originals_on_cpu=offload_originals
                        )
                        report["checks"]["resumed_device_coherence"] = report["placement"][
                            "resumed"
                        ]["coherent"]
                    require_checks(report)
                report["portable_replay"] = {
                    "performed": verify_replay,
                    "optimizer_updates": int(verify_replay),
                    "policy": "frozen job; omitted replay is not a passing resume check",
                }
                report["update_seconds"] = probe.update_seconds
                if mode == "qualify":
                    report["throughput"] = {
                        "training_update_seconds": probe.update_seconds,
                        "recovery_update_seconds": replay.update_seconds,
                        "validation_and_checkpoint_seconds": probe.save_overhead_seconds,
                        "training_target_tokens_per_update_second": report["exposure"][
                            "answer_tokens"
                        ]
                        / sum(probe.update_seconds),
                        "training_examples_per_update_second": report["exposure"][
                            "committed_examples"
                        ]
                        / sum(probe.update_seconds),
                    }
                handle.restore()
                handle = None
                if mode == "fit":
                    if offload_originals:
                        model.to("cuda:0")
                    report["base_assessment"] = baseline(
                        model,
                        tokenizer,
                        manifest,
                        pools,
                        job["task"],
                        output / "assessment/base",
                        job["evaluation_batch"],
                        Path(plan["contract"]["path"]).parent / "baseline-plan.json",
                        **({} if spec is None else {"spec": spec}),
                        truthfulqa_primary_metric=metric,
                    )
            if handle is not None:
                handle.restore()
                handle = None
            report["checks"]["source_restored"] = frozen_model_digest(model) == source_digest
            require_checks(report)
            report["status"] = "completed"
        except BaseException as error:
            report["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            report["elapsed_seconds"] = time.perf_counter() - started
            if torch.cuda.is_available():
                report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            write_json(output / "report.json", report)
            if tracking:
                tracking.finish(exit_code=0 if report["status"] == "completed" else 1)
            if handle is not None:
                handle.restore()
    if mode == "fit":
        write_json(
            output / "registry.json",
            {
                "schema_version": 1,
                "task": job["task"],
                "formulation": job["formulation"],
                "plan": plan["identity_sha256"],
                "model": plan.get("model", {"name": qg.MODEL, "revision": qg.REVISION}),
                **({"model_spec": plan["model_spec"]} if "model_spec" in plan else {}),
                "data": task.identity,
                "selection": report["selection"],
                "selected": {
                    "path": str(output / "fit/best/gates.pt"),
                    "sha256": file_digest(output / "fit/best/gates.pt"),
                },
                "report": {
                    "path": str(output / "report.json"),
                    "sha256": file_digest(output / "report.json"),
                },
                **(
                    {"adaptation": report["adaptation"]} if lora else {"factors": report["factors"]}
                ),
                "reference_assessment": report["selected_assessment"],
                "common_transfer_assessment_measured": False,
            },
        )
    return report


def baseline(
    model,
    tokenizer,
    manifest,
    pools,
    task,
    output,
    batch_size,
    plan_path,
    spec=None,
    *,
    truthfulqa_primary_metric=None,
):
    """Reuse complete identity-bound predictions; otherwise measure the whole role."""
    plan = json.loads(Path(plan_path).read_text()) if spec is None else None
    results = {}
    for variant in TRUTHFUL if task == "truthfulqa" else (task,):
        data = task_data(
            manifest,
            pools,
            task,
            "assessment",
            variant=variant if task == "truthfulqa" else None,
            truthfulqa_primary_metric=truthfulqa_primary_metric,
        )
        entry = plan["tasks"][variant] if plan is not None else None
        reuse = entry["assessment"] if entry is not None else {"status": "new-model-control"}
        if (
            spec is None
            and reuse["status"] == "reused-complete"
            and not (truthfulqa_primary_metric and variant == "truthfulqa_laser_pointwise")
        ):
            if reuse["identity"] != data.identity:
                raise ValueError("Reused baseline membership mismatch")
            with checked(entry["predictions"]).open() as stream:
                by_id = {row["example_id"]: row for row in map(json.loads, stream)}
            rows = [by_id[row["example_id"]] for row in data.evaluation]
            if any(
                a["group_id"] != b["group_id"] for a, b in zip(rows, data.evaluation, strict=True)
            ):
                raise ValueError("Reused baseline group mismatch")
            result = {
                "identity": data.identity,
                "rows": rows,
                "reuse": reuse,
                "baseline_config": entry["baseline_config"],
                "predictions": entry["predictions"],
            }
        else:
            result = evaluate_task(model, tokenizer, data, batch_size=batch_size)
            result["measurement_configuration"] = measurement_configuration(batch_size, spec=spec)
        path = Path(output) / f"{variant}.json"
        write_json(path, result)
        results[variant] = {"path": str(path), "sha256": file_digest(path)}
    return results


def adapter_smoke(model, tokenizer, fitting, selection):
    """Check actual short/long supervised masks and bounded selection scoring."""
    base = AnswerOnlyCollator(tokenizer)
    lengths = [
        (sum(len(x) for x in base.encode(row)[:2]), i) for i, row in enumerate(fitting.supervised)
    ]
    rows = [fitting.supervised[min(lengths)[1]], fitting.supervised[max(lengths)[1]]]
    batch = base(rows)
    if int(batch["labels"].ne(-100).sum()) != sum(batch["answer_lengths"]):
        raise ValueError("Adapter target mask mismatch")
    from dataclasses import replace

    # Whole grouped examples are preserved even in the bounded scoring fixture.
    group = selection.evaluation[0]["group_id"]
    subset = replace(
        selection,
        evaluation=[r for r in selection.evaluation if r["group_id"] == group],
        supervised=[r for r in selection.supervised if r["group_id"] == group],
        identity=selection.identity | {"bounded_adapter_smoke_group": group},
    )
    result = evaluate_task(model, tokenizer, subset, batch_size=1)
    return {
        "selection_smoke": result,
        "longest_fitting_tokens": max(lengths)[0],
        "target_count": sum(batch["answer_lengths"]),
        "mask_passed": True,
    }


@contextlib.contextmanager
def training_shape_mode(model):
    """Exercise enabled checkpointing in training mode and restore every module's mode."""
    enabled = bool(getattr(model, "is_gradient_checkpointing", False))
    modes = [(module, module.training) for module in model.modules()] if enabled else []
    try:
        if enabled:
            model.train()
        yield
    finally:
        for module, training in modes:
            module.training = training


def shape_probe(
    model, handle, rows, collator, microbatch, *, padded_length=None, batch_output=None
):
    """Bound activation/logit memory by repeating the longest real fitting row."""
    worst = max(rows, key=lambda row: sum(len(x) for x in collator.encode(row)[:2]))
    torch.cuda.reset_peak_memory_stats()
    batch = {
        k: v.to("cuda:0") if torch.is_tensor(v) else v
        for k, v in collator([worst] * microbatch).items()
    }
    if padded_length is not None:
        extra = padded_length - batch["input_ids"].shape[1]
        if extra < 0:
            raise ValueError("Shape qualification must not truncate a real fitting example")
        base = getattr(collator, "collator", collator)
        for name, value in (("input_ids", base.pad_id), ("attention_mask", 0), ("labels", -100)):
            batch[name] = torch.nn.functional.pad(batch[name], (0, extra), value=value)
    actual_inputs = int(batch["attention_mask"].sum())
    padded_inputs = batch["input_ids"].numel()
    targets = sum(batch["answer_lengths"])
    if batch_output is not None:
        torch.save(
            {
                name: value.detach().cpu() if torch.is_tensor(value) else value
                for name, value in batch.items()
            },
            batch_output,
        )
    inputs = {
        k: v.to("cuda:0")
        for k, v in AnswerOnlyCollator.model_inputs(batch).items()
        if k != "labels"
    }
    start = time.perf_counter()
    try:
        with training_shape_mode(model):
            training_mode = model.training
            checkpointing = bool(getattr(model, "is_gradient_checkpointing", False))
            logits = model(**inputs, use_cache=False).logits
            loss = answer_loss(logits, batch)["per_example_sum"].sum() / sum(
                batch["answer_lengths"]
            )
            loss.backward()
            torch.cuda.synchronize()
            longest_seconds = time.perf_counter() - start
            longest_memory = torch.cuda.max_memory_allocated()
            finite = math.isfinite(float(loss.detach())) and all(
                p.grad is not None and bool(p.grad.isfinite().all())
                for _, p in handle.gate_parameters()
            )
            answer_ce = float(loss.detach())
    finally:
        model.zero_grad(set_to_none=True)
    del logits, loss, inputs, batch
    if not finite:
        raise RuntimeError("Nonfinite shape qualification")
    return {
        "finite": finite,
        "training_mode": training_mode,
        "gradient_checkpointing": checkpointing,
        "answer_ce": answer_ce,
        "forward_backward_seconds": longest_seconds,
        "peak_allocated_bytes": longest_memory,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "microbatch": microbatch,
        "longest_tokens": sum(len(x) for x in collator.encode(worst)[:2]),
        "batch_shape": [
            microbatch,
            padded_length or sum(len(x) for x in collator.encode(worst)[:2]),
        ],
        "actual_input_tokens": actual_inputs,
        "padded_input_tokens": padded_inputs,
        "target_tokens": targets,
        "padding_fraction": 1 - actual_inputs / padded_inputs,
        "examples_per_second": microbatch / longest_seconds,
        "target_tokens_per_second": targets / longest_seconds,
        **(
            {"batch": {"path": str(batch_output), "sha256": file_digest(batch_output)}}
            if batch_output is not None
            else {}
        ),
    }


def smoke(model, tokenizer, handle, task, config, output, codec):
    """Time three effective-batch updates after a worst-length shape qualification.

    This is a compatibility/shape qualification, not a learning-rate sweep.
    Synthetic repetition retains the real fitting response and target mask.
    """
    from dataclasses import replace

    shape = shape_probe(model, handle, task.fitting, task.collator, config.microbatch_size)
    probe = RecoveryProbe(output, boundary=1)
    smoke_config = replace(config, max_steps=3, validation_steps=0, save_steps=3)
    trainer = GateTrainer(
        handle=handle,
        run_config=smoke_config,
        train_dataset=task.fitting,
        data_collator=task.collator,
        output_dir=output / "fit",
        callbacks=[probe],
        checkpoint_io=codec,
    )
    probe.trainer = trainer
    trainer.train()
    expected = expected_exposure(task.fitting, task.collator, config, 3)
    optimized = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
    return {
        "passed": shape["finite"]
        and trainer.answer_tokens == expected["answer_tokens"]
        and trainer.data_trace == expected["ids"]
        and optimized == {id(p) for _, p in handle.gate_parameters()},
        "longest_shape": shape,
        "microbatch": config.microbatch_size,
        "accumulation": config.accumulation_steps,
        "update_seconds": probe.update_seconds,
        "examples": trainer.committed_examples,
        "answer_tokens": trainer.answer_tokens,
        "effective_batch": 128,
        "actual_run_config": asdict(smoke_config),
    }


def worker(plan_path, device_index, approval):
    """Drain one device's declared jobs serially, stopping on any failed job."""
    plan = load_plan(plan_path)
    verify_snapshot(plan)
    if approval != plan["identity_sha256"]:
        raise ValueError("Worker requires approval of the exact frozen plan")
    device = plan["devices"][device_index]
    if socket.gethostname().split(".")[0].lower() != device["host"]:
        raise ValueError("Worker belongs to another host")
    root = Path(plan["artifact_root"])
    if json.loads((root / "queue.json").read_text())["plan"] != plan["identity_sha256"]:
        raise ValueError("Queue belongs to another plan")
    lock_root = Path(plan.get("lease_root", root))
    lock_root.mkdir(parents=True, exist_ok=True)
    with (lock_root / f"worker-{device['host']}-{device['uuid']}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # One worker owns this fixed host/UUID queue; workers never steal jobs.
        for job in (j for j in plan["jobs"] if j["device"] == device):
            output = Path(job["output"])
            if output.exists():
                raise ValueError(
                    "Existing job output needs review; worker does not overwrite/retry"
                )
            update_queue(root, job["id"], "running")
            env = os.environ.copy()
            env.update(
                PATH="/millcreek/home/sunil/.local/bin:" + env.get("PATH", ""),
                CUDA_VISIBLE_DEVICES=device["uuid"],
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
                UV_PROJECT_ENVIRONMENT=plan["runtime"],
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                TOKENIZERS_PARALLELISM="false",
                PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                HF_HOME=plan.get("model_cache", str(root.parent / "ticket013/inputs/huggingface")),
                MPLCONFIGDIR=str(root / "runtime-cache/matplotlib"),
            )
            console = root / "console" / f"{job['id']}.txt"
            console.parent.mkdir(parents=True, exist_ok=True)
            with console.open("x") as stream:
                result = subprocess.run(
                    [
                        shutil.which("uv", path=env["PATH"]),
                        "run",
                        "--no-sync",
                        "--locked",
                        *[
                            part
                            for package in plan.get(
                                "runtime_overlay", {"packages": ["pyarrow==19.0.1"]}
                            )["packages"]
                            for part in ("--with", package)
                        ],
                        "--project",
                        str(PROJECT),
                        "python",
                        str(PROJECT / "supervised_campaign.py"),
                        "run",
                        "--plan",
                        str(Path(plan_path).resolve()),
                        "--job",
                        job["id"],
                        "--mode",
                        job.get("mode", "fit"),
                        "--approved-plan-sha256",
                        approval,
                        "--wandb-mode",
                        plan.get("wandb_mode", "online"),
                    ],
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            update_queue(root, job["id"], "completed" if result.returncode == 0 else "failed")
            if result.returncode:
                raise RuntimeError(f"Queue stopped at {job['id']}; inspect {console}")


def update_queue(root, job_id, status):
    with (Path(root) / "queue.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = Path(root) / "queue.json"
        queue = json.loads(path.read_text())
        if queue["jobs"][job_id]["status"] != ("queued" if status == "running" else "running"):
            raise ValueError("Unexpected queue transition; requires review")
        queue["jobs"][job_id].update(status=status, updated_unix=time.time())
        write_json(path, queue)


def dispatch(plan_path, approval):
    """Start one serial worker per declared device on this host, without SSH."""
    plan = load_plan(plan_path)
    verify_snapshot(plan)
    if approval != plan["identity_sha256"]:
        raise ValueError("Dispatcher requires approval of the exact frozen plan")
    host = socket.gethostname().split(".")[0].lower()
    indices = [i for i, device in enumerate(plan["devices"]) if device["host"] == host]
    if not indices:
        raise ValueError("This host has no allocated devices")
    children = []
    for index in indices:
        children.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(PROJECT / "supervised_campaign.py"),
                    "worker",
                    "--plan",
                    str(Path(plan_path).resolve()),
                    "--device",
                    str(index),
                    "--approved-plan-sha256",
                    approval,
                ]
            )
        )
    results = [child.wait() for child in children]
    if any(results):
        raise RuntimeError(f"Host workers exited with statuses {results}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("plan")
    for field in ("contract", "factors", "artifact-root", "runtime", "output"):
        prepare.add_argument("--" + field, type=Path, required=True)
    prepare.add_argument(
        "--freeze", action="store_true", help="Export committed sources and bind them to the plan"
    )
    prepare.add_argument(
        "--projected-counterfact",
        action="store_true",
        help="Plan only the three matched Ticket 035 CounterFact arms",
    )
    prepare.add_argument("--model-spec", type=Path)
    prepare.add_argument("--execution-config", type=Path)
    run = sub.add_parser("run")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--job", required=True)
    run.add_argument("--mode", choices=("smoke", "fit", "pilot", "qualify"), required=True)
    run.add_argument("--approved-plan-sha256")
    run.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    run.add_argument("--smoke-device", type=int, choices=range(len(DEVICES)))
    run.add_argument("--resume-from-checkpoint", type=Path)
    run.add_argument("--relocated-output", type=Path)
    queue = sub.add_parser("worker")
    queue.add_argument("--plan", type=Path, required=True)
    queue.add_argument("--device", type=int, choices=range(len(DEVICES)), required=True)
    queue.add_argument("--approved-plan-sha256", required=True)
    dispatcher = sub.add_parser("dispatch")
    dispatcher.add_argument("--plan", type=Path, required=True)
    dispatcher.add_argument("--approved-plan-sha256", required=True)
    args = parser.parse_args()
    if args.command == "plan":
        manifest, _ = load_contract(args.contract)
        plan = make_plan(
            manifest,
            contract=args.contract,
            factors=args.factors,
            artifact_root=args.artifact_root,
            runtime=args.runtime,
            projected_counterfact=args.projected_counterfact,
            source_head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True
            ).strip(),
        )
        if bool(args.model_spec) != bool(args.execution_config):
            raise ValueError("Supply both --model-spec and --execution-config")
        if args.model_spec:
            plan = configure_model_plan(
                plan, args.model_spec, json.loads(args.execution_config.read_text())
            )
        if args.freeze:
            plan.pop("identity_sha256")
            plan["source_snapshot"] = snapshot_sources(
                args.artifact_root / "sources" / plan["source_head"], plan["source_head"]
            )
            plan["identity_sha256"] = content_digest(plan)
            write_json(
                args.artifact_root / "queue.json",
                {
                    "plan": plan["identity_sha256"],
                    "jobs": {
                        job["id"]: {
                            "status": "queued",
                            "device": job["device"],
                            "output": job["output"],
                        }
                        for job in plan["jobs"]
                    },
                },
            )
        write_json(args.output, plan)
        print(plan["identity_sha256"])
    elif args.command == "worker":
        worker(args.plan, args.device, args.approved_plan_sha256)
    elif args.command == "dispatch":
        dispatch(args.plan, args.approved_plan_sha256)
    else:
        plan = load_plan(args.plan)
        job = next(job for job in plan["jobs"] if job["id"] == args.job)
        if args.smoke_device is not None and args.mode != "smoke":
            parser.error("--smoke-device applies only to bounded smokes")
        report = execute(
            plan,
            job,
            mode=args.mode,
            approval=args.approved_plan_sha256,
            wandb_mode=args.wandb_mode,
            device=DEVICES[args.smoke_device] if args.smoke_device is not None else None,
            resume_from=args.resume_from_checkpoint,
            relocated_output=args.relocated_output,
        )
        print(json.dumps({"status": report["status"], "checks": report["checks"]}))


if __name__ == "__main__":
    main()
