"""Run the Ticket 036 joint gate via the existing single-device Trainer."""

import argparse
import fcntl
import inspect
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import torch

import qwen_gates as qg
from gate_evaluation import content_digest, file_digest
from gate_training import GateTrainer, RunConfig, set_seed
from gate_training import content_digest as tensor_digest
from joint_spectral_adapter import joint_trainer_kwargs, score_task
from joint_spectral_plan import resolve_fit
from qwen_recovery import frozen_digest
from referenced_factors import ReferencedFactors
from supervised_campaign import hardware, install_factors, lease, write_json
from supervised_tasks import TASKS, checked, load_contract, task_data
from supervised_training import ExposurePolicy

DEVICES = {
    0: "GPU-99a8056a-a202-2247-a469-58244896e077",
    2: "GPU-8a91270a-7895-efc2-ee25-18d4439e055e",
}


class JointTrainer(GateTrainer):
    """Use the checked balanced order on both accepted Trainer revisions."""

    def __init__(self, *, order_sampler, **kwargs):
        super().__init__(**kwargs)
        self.order_sampler = order_sampler

    def data_position(self):
        epoch, cursor = divmod(self.committed_examples, len(self.order_sampler))
        return {
            "epoch": epoch,
            "cursor": cursor,
            "order": self.order_sampler.order(epoch),
            "committed_examples": self.committed_examples,
        }


def read(path):
    return json.loads(Path(path).read_text())


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_digest(path)}


def source_refs():
    root = Path(__file__).resolve().parent
    files = list(root.glob("*.py")) + list((root / "experiments/gates/task-learning").glob("*.py"))
    return [reference(path) for path in sorted(files)]


def prepare(previous_path, output, device_index, lease_root):
    previous_ref = reference(previous_path)
    previous = read(previous_path)
    digest = previous.pop("identity_sha256")
    if content_digest(previous) != digest:
        raise ValueError("Prior campaign plan digest mismatch")
    if previous["model"]["name"] not in ("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base"):
        raise ValueError("Ticket 036 covers exactly Qwen3 0.6B and 1.7B Base")
    manifest, pools = load_contract(checked(previous["contract"]))
    sizes = {task: len(task_data(manifest, pools, task, "fitting").supervised) for task in TASKS}
    plan = {
        "ticket": "036",
        "previous": previous_ref,
        "source": source_refs(),
        "contract": previous["contract"],
        "model": previous["model"],
        "model_spec": previous.get("model_spec"),
        "factors_root": previous["factors_root"],
        "device": {
            "host": "floodcity",
            "physical_index": device_index,
            "uuid": DEVICES[device_index],
        },
        "lease_root": str(lease_root.resolve()),
        "evaluation_batch": 4,
        **resolve_fit(previous, sizes),
    }
    plan["identity"] = content_digest(plan)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    print(plan["identity"], flush=True)


def verify(plan, approval):
    identity = plan["identity"]
    if (
        identity != approval
        or content_digest({k: v for k, v in plan.items() if k != "identity"}) != identity
    ):
        raise ValueError("Exact approved joint plan is required")
    if plan["source"] != source_refs():
        raise ValueError("Executed joint source differs from the plan")
    device = plan["device"]
    if device["host"] != "floodcity" or DEVICES[device["physical_index"]] != device["uuid"]:
        raise ValueError("Invalid Floodcity physical GPU assignment")
    actual = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(device["physical_index"]),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if actual != device["uuid"] or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Physical GPU UUID or deterministic CUDA environment changed")
    checked(plan["previous"])


def load_model_and_factors(plan):
    model_spec = plan["model_spec"]
    model_args, factor_args = {}, {}
    if model_spec is not None:
        from model_spec import load_spec

        if "spec" not in inspect.signature(qg.load_pretrained).parameters:
            raise ValueError("1.7B requires the accepted model-configured source")
        spec = load_spec(checked(model_spec))
        if spec["model"] != plan["model"]:
            raise ValueError("Model spec changed")
        model_args["spec"] = factor_args["spec"] = spec
    elif plan["model"] != {"name": qg.MODEL, "revision": qg.REVISION}:
        raise ValueError("Legacy 0.6B identity mismatch")
    model, tokenizer = qg.load_pretrained(**model_args)
    model.to("cuda:0").eval().requires_grad_(False)
    return model, tokenizer, factor_args


def assess(model, tokenizer, manifest, pools, output, batch):
    for task in TASKS:
        data = task_data(
            manifest,
            pools,
            task,
            "assessment",
            common_assessment=True,
            variant="truthfulqa_laser_pointwise" if task == "truthfulqa" else None,
        )
        write_json(output / f"{task}.json", score_task(model, tokenizer, data, batch))


def gate_parameters(handle):
    return {name: value.detach().cpu().clone() for name, value in handle.gate_parameters()}


def train(plan, model, tokenizer, handle, factors, manifest, pools, output, mode):
    full_config = RunConfig(**plan["run_config"])
    policy = ExposurePolicy(**plan["policy"])
    frozen = frozen_digest(model)
    codec = factor_codec(handle, factors)
    initial = gate_parameters(handle)
    torch.save(codec.snapshot(handle), output / "initial-gates.pt")
    settings = joint_trainer_kwargs(
        manifest,
        pools,
        tokenizer,
        full_config,
        output / "validation.jsonl",
        evaluation_batch=plan["evaluation_batch"],
    )
    if mode == "qualify":
        # Keep the first full balanced block of the real fit, including its LR schedule.
        from transformers import TrainerCallback

        class StopAfterBlock(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step == 8:
                    control.should_training_stop = True

        settings["validation_hook"] = None
        trainer_options = {"callbacks": [StopAfterBlock()]}
    else:
        trainer_options = {"selection_policy": policy}
    trainer = JointTrainer(
        handle=handle,
        run_config=full_config,
        output_dir=output / "fit",
        checkpoint_io=codec,
        **settings,
        **trainer_options,
    )
    trainer.train()
    steps = trainer.state.global_step
    sampler = settings["order_sampler"]
    expected = [settings["train_dataset"][i]["example_id"] for i in sampler.order(0)[: steps * 128]]
    counts = Counter(key.split("/", 1)[0] for key in trainer.data_trace)
    if (
        trainer.data_trace != expected
        or not 0 < steps <= full_config.max_steps
        or steps % 8
        or set(counts) != set(TASKS)
        or set(counts.values()) != {steps * 128 // 8}
        or trainer.input_tokens < trainer.answer_tokens
        or trainer.answer_tokens <= 0
        or frozen_digest(model) != frozen
        or len(trainer.optimizer.state) != len(initial)
    ):
        raise ValueError("Exposure, optimizer, or frozen tensor verification failed")
    tokens_by_task = Counter()
    repeats = Counter(expected)
    for row in settings["train_dataset"]:
        key = row["example_id"]
        _, answer, _ = settings["data_collator"].encode(row)
        tokens_by_task[key.split("/", 1)[0]] += repeats[key] * len(answer)
    if sum(tokens_by_task.values()) != trainer.answer_tokens:
        raise ValueError("Per-task answer token exposure did not replay")
    final = gate_parameters(handle)
    if not all(torch.isfinite(value).all() for value in final.values()) or all(
        torch.equal(final[name], value) for name, value in initial.items()
    ):
        raise ValueError("Joint fit did not produce finite updates")
    result = {
        "steps": steps,
        "examples_by_task": dict(counts),
        "unique_examples_by_task": dict(Counter(key.split("/", 1)[0] for key in set(expected))),
        "answer_tokens": trainer.answer_tokens,
        "answer_tokens_by_task": dict(tokens_by_task),
        "input_tokens": trainer.input_tokens,
        "optimization_checks": True,
        "selection": trainer.selection,
    }
    if mode == "qualify":
        if steps != 8:
            raise ValueError("Qualification did not complete one balanced block")
        checkpoint = output / "qualification-gates.pt"
        expected = codec.snapshot(handle)
        torch.save(expected, checkpoint)
    else:
        if (
            steps < plan["coverage_step"]
            or result["unique_examples_by_task"] != plan["fitting_sizes"]
        ):
            raise ValueError("Joint fit did not visit every eligible fitting example")
        if trainer.selection is None or trainer.selection_gates is None:
            raise ValueError("Missing validation-selected checkpoint")
        checkpoint = output / "fit/best/gates.pt"
        expected = trainer.selection_gates
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        tensor_digest(snapshot) != tensor_digest(expected)
        or snapshot["manifest"] != handle.manifest
    ):
        raise ValueError("Saved checkpoint differs from in-memory gates or accepted manifest")
    handle.restore()
    handle = codec.load(model, snapshot)
    if frozen_digest(model) != frozen or tensor_digest(codec.snapshot(handle)) != tensor_digest(
        snapshot
    ):
        raise ValueError("Checkpoint reload changed exact state")
    if mode == "qualify":
        result["qualification_reload_verified"] = True
    else:
        result["selected_sha256"] = file_digest(checkpoint)
        result["selected_reload_verified"] = True
    return handle, result


def factor_codec(handle, factors):
    sources = [(path, ref["path"]) for path, ref in factors["sources"].items()]
    parameters = inspect.signature(ReferencedFactors).parameters
    if "expected_manifest" in parameters:
        return ReferencedFactors(sources, expected_manifest=handle.manifest)
    if "execution_device" in parameters:
        return ReferencedFactors(sources, execution_device=next(handle.model.parameters()).device)
    raise ValueError("Unsupported factor checkpoint codec interface")


def run(root, approval, mode):
    plan = read(root / "plan.json")
    verify(plan, approval)
    if mode == "fit":
        qualification = read(root / "qualify/report.json")
        if (
            qualification["plan"] != approval
            or qualification["status"] != "completed"
            or not qualification.get("qualification_reload_verified")
        ):
            raise ValueError("Verified qualification for this exact plan is required")
    output = root / mode
    device = plan["device"]
    leases = Path(plan["lease_root"])
    lease_key = f"floodcity/{device['uuid']}"
    with (leases / f"worker-floodcity-{device['uuid']}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        predecessor = read(leases / "leases.json").get(lease_key)
        if (
            predecessor is None
            or predecessor["status"] != "released"
            or Path(f"/proc/{predecessor['pid']}").exists()
        ):
            raise ValueError("Released device lease and exited predecessor required")
        info = hardware(device)
        if mode == "fit" and info != qualification["hardware"]:
            raise ValueError("Hardware/runtime differs from qualification")
        output.mkdir(exist_ok=False)
        report = {"plan": approval, "hardware": info, "status": "incomplete"}
        with lease(leases, device, f"ticket036/{mode}/{plan['model']['name']}"):
            try:
                manifest, pools = load_contract(checked(plan["contract"]))
                config = RunConfig(**plan["run_config"])
                set_seed(config.initialization_seed)
                torch.use_deterministic_algorithms(True)
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                model, tokenizer, factor_args = load_model_and_factors(plan)
                original = frozen_digest(model)
                if mode == "fit":
                    assess(
                        model,
                        tokenizer,
                        manifest,
                        pools,
                        output / "dense-assessment",
                        plan["evaluation_batch"],
                    )
                    if frozen_digest(model) != original:
                        raise ValueError("Dense assessment changed source weights")
                handle, factors = install_factors(
                    model, plan["factors_root"], "independent", **factor_args
                )
                report["trainable_parameters"] = factors["trainable_parameters"]
                if mode == "fit":
                    initial_frozen = frozen_digest(model)
                    initial_gates = gate_parameters(handle)
                    assess(
                        model,
                        tokenizer,
                        manifest,
                        pools,
                        output / "initial-assessment",
                        plan["evaluation_batch"],
                    )
                    if frozen_digest(model) != initial_frozen or tensor_digest(
                        gate_parameters(handle)
                    ) != tensor_digest(initial_gates):
                        raise ValueError("Initialization assessment changed model state")
                handle, checks = train(
                    plan, model, tokenizer, handle, factors, manifest, pools, output, mode
                )
                if mode == "fit":
                    selected_frozen = frozen_digest(model)
                    selected_gates = gate_parameters(handle)
                    assess(
                        model,
                        tokenizer,
                        manifest,
                        pools,
                        output / "selected-assessment",
                        plan["evaluation_batch"],
                    )
                    if frozen_digest(model) != selected_frozen or tensor_digest(
                        gate_parameters(handle)
                    ) != tensor_digest(selected_gates):
                        raise ValueError("Selected assessment changed model state")
                handle.restore()
                if frozen_digest(model) != original:
                    raise ValueError("Dense weights not restored")
                report.update(
                    checks,
                    status="completed",
                    original_restored=True,
                    assessment_used_for_selection=False,
                )
                write_json(output / "report.json", report)
            except BaseException as error:
                write_json(
                    output / "report.json", report | {"status": "failed", "error": repr(error)}
                )
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("plan")
    prep.add_argument("previous", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("gpu", type=int, choices=DEVICES)
    prep.add_argument("lease_root", type=Path)
    for mode in ("qualify", "fit"):
        work = sub.add_parser(mode)
        work.add_argument("output", type=Path)
        work.add_argument("approval")
    args = parser.parse_args()
    if args.command == "plan":
        prepare(args.previous, args.output, args.gpu, args.lease_root)
    else:
        run(args.output, args.approval, args.command)


if __name__ == "__main__":
    main()
