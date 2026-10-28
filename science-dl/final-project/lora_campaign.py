"""Prepare eight LoRA configurations and connect adapters to the shared trainer.

Preparation validates the existing gate plan and supervised contracts without
loading a model or assigning compute. Learning rates remain unresolved until a
separate profiling and selection-validation pilot review. The trainer factory
reuses the same objective, checkpoint control and exposure policy as gates.
There is deliberately no training or GPU dispatch CLI in this preparation tool.
"""

import argparse
import json
import subprocess
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from transformers import set_seed

import qwen_gates as qg
from gate_evaluation import content_digest, file_digest
from gate_training import GateTrainer
from lora_adapters import PEFT_VERSION, LoRACheckpoints, install_lora
from supervised_campaign import write_json
from supervised_tasks import TASKS, checked, load_contract
from supervised_training import ExposurePolicy

DEPENDENCY_HEAD = "3042017a433eb9da84953025b2640fd5377cb1c3"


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-plan", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    plan = make_plan(args.gate_plan, args.artifact_root, head)
    write_json(args.output, plan)
    print(plan["identity_sha256"])


if __name__ == "__main__":
    main()
