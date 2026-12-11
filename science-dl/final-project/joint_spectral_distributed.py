"""Train a shared spectral gate with replicated frozen weights on four CUDA ranks.

Use the established joint schedule, task evaluators, and checkpoint codec. Each
rank accumulates answer loss for a disjoint part of a single-task update. Reduce
only gate gradients and scalar totals, and assign whole evaluation tasks to ranks.
"""

import argparse
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from model_spec import load_spec
from transformers import get_scheduler, set_seed

import qwen_gates as qg
from gate_evaluation import content_digest, file_digest
from gate_training import AnswerCrossEntropy, RunConfig
from gate_training import content_digest as tensor_digest
from joint_spectral_adapter import joint_trainer_kwargs, score_task
from joint_spectral_plan import resolve_fit
from joint_spectral_schedule import macro_selection
from qwen_recovery import frozen_digest
from referenced_factors import ReferencedFactors
from supervised_campaign import append_json, install_factors, write_json
from supervised_tasks import TASKS, checked, load_contract, task_data
from supervised_training import ExposurePolicy, ScoreProgress

RANKS = 4
TRAINABLE = 276480
MODEL = "Qwen/Qwen3-4B-Base"
PRIOR_PLAN = "63466059ebfe26315c9ebb4aaab92a5840321450f5597880991b8b8f0af6923e"
SOURCE_SHA256 = "3cf4219a1388c24f5521ec73377f9e103420780863630cde5c98ef26b6637992"


def read(path):
    return json.loads(Path(path).read_text())


def bind(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": file_digest(path)}


def prepare(previous, output):
    prior = read(previous)
    identity = prior.pop("identity_sha256")
    if (
        identity != PRIOR_PLAN
        or content_digest(prior) != identity
        or prior["model"]["name"] != MODEL
    ):
        raise ValueError("Expected the accepted 4B independent specialist plan")
    if prior["source_snapshot"]["sha256"] != SOURCE_SHA256:
        raise ValueError("Unexpected original 4B source manifest")
    checked(prior["source_snapshot"])
    spec = load_spec(checked(prior["model_spec"]))
    if spec["model"] != prior["model"] or len(spec["targets"]) != 108:
        raise ValueError("4B model and original factor manifest disagree")
    manifest, pools = load_contract(checked(prior["contract"]))
    fitting_sizes = {
        task: len(task_data(manifest, pools, task, "fitting").supervised) for task in TASKS
    }
    settings = resolve_fit(prior, fitting_sizes)
    if settings["run_config"]["learning_rate"] != 0.3 or settings["effective_batch"] != 128:
        raise ValueError("Joint plan must use accepted 4B shared LR and batch")
    plan = {
        "prior": bind(previous),
        "source_snapshot": prior["source_snapshot"],
        "overlay": [bind(path) for path in sorted(Path(__file__).resolve().parent.glob("*.py"))],
        "model": prior["model"],
        "model_spec": prior["model_spec"],
        "contract": prior["contract"],
        "factors_root": prior["factors_root"],
        "evaluation_batch": 4,
        "ranks": RANKS,
        **settings,
    }
    plan["identity"] = content_digest(plan)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)


def gather(value, group):
    """Exchange small objects without the training NCCL watchdog."""
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def sync_gradients(parameters):
    """Each rank divided by the global denominator, so combine gradients by sum."""
    gradients = [p.grad for p in parameters]
    if any(grad is None for grad in gradients):
        raise ValueError("A declared gate did not receive a gradient")
    flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    if not torch.isfinite(flat).all():
        raise ValueError("Nonfinite global gradient")
    for gradient, merged in zip(gradients, flat.split([g.numel() for g in gradients]), strict=True):
        gradient.copy_(merged.view_as(gradient))
    return flat


def backward(model, batch_rows, collator, microbatch, denominator, device):
    """Return local summed NLL and input/answer counts for an update shard."""
    objective = AnswerCrossEntropy()
    nll = torch.zeros((), device=device, dtype=torch.float64)
    input_tokens = answer_tokens = 0
    for start in range(0, len(batch_rows), microbatch):
        batch = collator(batch_rows[start : start + microbatch])
        input_tokens += int(batch["attention_mask"].sum())
        answer_tokens += objective.count(batch)
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        loss_sum = objective.loss_sum(model, inputs)
        (loss_sum / denominator).backward()
        nll += loss_sum.detach()
    return nll, input_tokens, answer_tokens


def gradient_reference(
    model, rows, collator, config, denominator, parameters, reduced, optim, device
):
    """Compare the first true distributed update to a serial replay of its rows."""
    from copy import deepcopy

    distributed_parameters = [p.detach().clone() for p in parameters]
    # Reconstruct the independent Adam update from the same initial parameters.
    ref_parameters = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
    ref_optim = torch.optim.Adam(ref_parameters, **optim.defaults)
    for p, gradient in zip(
        ref_parameters, reduced.split([p.numel() for p in parameters]), strict=True
    ):
        p.grad = gradient.view_as(p).clone()
    ref_optim.step()
    expected_update = [p.detach().clone() for p in ref_parameters]

    optim.zero_grad(set_to_none=True)
    _, _, tokens = backward(model, rows, collator, config.microbatch_size, denominator, device)
    reference = torch.cat([p.grad.reshape(-1) for p in parameters])
    diff = (reference - reduced).abs()
    relative = float(diff.norm() / reference.norm().clamp_min(1e-12))
    maximum = float(diff.max())
    serial_state = deepcopy(optim.state_dict())
    optim.step()
    compared = torch.cat(
        [
            (p.detach() - expected).reshape(-1)
            for p, expected in zip(parameters, expected_update, strict=True)
        ]
    )
    update_max = float(compared.abs().max())
    with torch.no_grad():
        for p, initial, grad in zip(
            parameters,
            distributed_parameters,
            reduced.split([p.numel() for p in parameters]),
            strict=True,
        ):
            p.copy_(initial)
            p.grad = grad.view_as(p).clone()
    optim.load_state_dict(serial_state)
    evidence = {
        "answer_tokens": tokens,
        "expected_answer_tokens": denominator,
        "gradient_max_abs": maximum,
        "gradient_relative_l2": relative,
        "gate_logit_after_adam_max_abs": update_max,
        "limits": {
            "gradient_max_abs": 1e-6,
            "gradient_relative_l2": 1e-3,
            "gate_logit_after_adam_max_abs": 5e-4,
        },
    }
    evidence["passed"] = tokens == denominator and all(
        evidence[key] <= limit for key, limit in evidence["limits"].items()
    )
    return evidence


def evaluate(model, tokenizer, manifest, pools, output, batch, role, rank, control_group):
    model.eval()
    started = time.monotonic()
    local = {}
    for task in TASKS[rank::RANKS]:
        rows = task_data(
            manifest,
            pools,
            task,
            role,
            common_assessment=role == "assessment",
            variant="truthfulqa_laser_pointwise" if task == "truthfulqa" else None,
        )
        outcome = score_task(model, tokenizer, rows, batch)
        write_json(output / f"{task}.json", outcome)
        local[task] = outcome["metrics"]
    all_metrics = {
        task: value for shard in gather(local, control_group) for task, value in shard.items()
    }
    if set(all_metrics) != set(TASKS):
        raise ValueError("Incomplete distributed evaluation")
    return macro_selection([all_metrics[task] for task in TASKS]), time.monotonic() - started


def ensure_replicas(handle, control_group):
    digests = gather(
        tensor_digest({name: p for name, p in handle.gate_parameters()}), control_group
    )
    if len(set(digests)) != 1:
        raise ValueError("Replicated gate state differs across ranks")
    return digests[0]


def run(plan_path, output):
    plan = read(plan_path)
    identity = plan.pop("identity")
    if content_digest(plan) != identity:
        raise ValueError("Joint plan digest changed")
    for reference in (plan["prior"], plan["source_snapshot"], *plan["overlay"]):
        checked(reference)
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != RANKS or plan["ranks"] != RANKS:
        raise ValueError("Exactly four local ranks are required")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    # Entire task evaluators can finish many minutes apart. Keep their waits
    # separate from the quicker NCCL optimizer collectives.
    control_group = dist.new_group(backend="gloo", timeout=timedelta(hours=1))
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    config = RunConfig(**plan["run_config"])
    spec = load_spec(checked(plan["model_spec"]))
    manifest, pools = load_contract(checked(plan["contract"]))
    set_seed(config.initialization_seed)
    model, tokenizer = qg.load_pretrained(spec=spec)
    model.to(device).eval().requires_grad_(False)
    original = frozen_digest(model)
    if len(set(gather(original, control_group))) != 1:
        raise ValueError("Rank source models differ")
    handle, factors = install_factors(model, plan["factors_root"], "independent", spec=spec)
    frozen = frozen_digest(model)
    if len(set(gather(frozen, control_group))) != 1:
        raise ValueError("Rank frozen tensors differ")
    parameters = [p for _, p in handle.gate_parameters()]
    if (
        len(parameters) != 108
        or sum(p.numel() for p in parameters) != TRAINABLE
        or {id(p) for p in parameters} != {id(p) for p in model.parameters() if p.requires_grad}
    ):
        raise ValueError("Only the 4B independent spectral gates may be optimized")
    codec = ReferencedFactors(
        [(path, ref["path"]) for path, ref in factors["sources"].items()], execution_device=device
    )
    initial = ensure_replicas(handle, control_group)
    config.configure_model(model)
    settings = joint_trainer_kwargs(
        manifest,
        pools,
        tokenizer,
        config,
        output / "unused",
        evaluation_batch=plan["evaluation_batch"],
    )
    rows, collator = settings["train_dataset"], settings["data_collator"]
    sampler = settings["order_sampler"]
    lengths = [len(collator.encode(row)[1]) for row in rows]
    if sampler.batch_size != 128 or 128 % (RANKS * config.microbatch_size):
        raise ValueError("Cannot evenly shard the original global optimizer window")
    optimizer = torch.optim.Adam(
        parameters,
        lr=config.learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_epsilon,
        weight_decay=0,
    )
    scheduler = get_scheduler(
        config.scheduler,
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=config.max_steps,
    )
    if config.optimizer != "adam" or config.max_grad_norm:
        raise ValueError("Expected the accepted unclipped Adam protocol")
    progress = ScoreProgress(ExposurePolicy(**plan["policy"]), len(rows))
    set_seed(config.training_seed)
    by_task, answer_by_task, visited = Counter(), Counter(), set()
    elapsed_updates = []
    best = None
    reference_evidence = None
    input_tokens = 0
    validation_seconds = []

    def assess_here(name, role):
        directory = output / name
        if rank == 0:
            directory.mkdir()
        dist.barrier(group=control_group)
        return evaluate(
            model,
            tokenizer,
            manifest,
            pools,
            directory,
            plan["evaluation_batch"],
            role,
            rank,
            control_group,
        )

    def observe(step):
        nonlocal best
        metrics, seconds = assess_here(f"validation-{step:04d}", "selection_validation")
        validation_seconds.append(seconds)
        candidate = {"step": step, **metrics}
        if best is None or (candidate["primary_score"], -candidate["selection_ce"]) > (
            best["primary_score"],
            -best["selection_ce"],
        ):
            best = candidate
            if rank == 0:
                checkpoint = output / "best-gates.pending"
                torch.save(codec.snapshot(handle), checkpoint)
                checkpoint.replace(output / "best-gates.pt")
                write_json(output / "best.json", best)
        if rank == 0:
            append_json(
                output / "progress.jsonl",
                {
                    "event": "validation",
                    **candidate,
                    "seconds": seconds,
                    "best": best,
                },
            )
        return progress.observe(candidate["primary_score"], step * 128, step)

    observe(0)
    torch.cuda.reset_peak_memory_stats(device)
    for step, (task, window) in enumerate(sampler.windows(), start=1):
        step_started = time.monotonic()
        model.train()
        block = len(window) // RANKS
        indexes = window[rank * block : (rank + 1) * block]
        denominator = sum(lengths[index] for index in window)
        if denominator <= 0:
            raise ValueError("An optimizer window has no answer targets")
        optimizer.zero_grad(set_to_none=True)
        nll, count, answer_tokens = backward(
            model,
            [rows[index] for index in indexes],
            collator,
            config.microbatch_size,
            denominator,
            device,
        )
        totals = torch.stack([nll, nll.new_tensor(count), nll.new_tensor(answer_tokens)])
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        global_nll, global_input, global_answers = totals.tolist()
        if global_answers != denominator or not torch.isfinite(totals).all():
            raise ValueError("Global loss or answer-token accounting failed")
        reduced = sync_gradients(parameters)
        if step == 1:
            if (
                tuple(index for shard in gather(indexes, control_group) for index in shard)
                != window
            ):
                raise ValueError("Rank sharding changed the original update order")
            if rank == 0:
                reference_evidence = gradient_reference(
                    model,
                    [rows[index] for index in window],
                    collator,
                    config,
                    denominator,
                    parameters,
                    reduced,
                    optimizer,
                    device,
                )
                write_json(output / "first-update-verification.json", reference_evidence)
            reference_evidence = gather(reference_evidence, control_group)[0]
            if not reference_evidence["passed"]:
                raise ValueError("Serial and distributed first update failed numerical parity")
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize(device)
        seconds = time.monotonic() - step_started
        elapsed_updates.append(seconds)
        by_task[task] += 128
        answer_by_task[task] += denominator
        input_tokens += int(global_input)
        visited.update(window)
        if rank == 0:
            append_json(
                output / "progress.jsonl",
                {
                    "event": "update",
                    "step": step,
                    "task": task,
                    "seconds": seconds,
                    "answer_loss": global_nll / denominator,
                    "input_tokens": int(global_input),
                    "answer_tokens": denominator,
                    "lr": scheduler.get_last_lr()[0],
                },
            )
        if step == 8:
            ensure_replicas(handle, control_group)
        if step % config.validation_steps == 0 or step == config.max_steps:
            ensure_replicas(handle, control_group)
            if observe(step):
                break

    final_gate = ensure_replicas(handle, control_group)
    if (
        not step % 8 == 0
        or step < plan["coverage_step"]
        or len(visited) != len(rows)
        or set(by_task.values()) != {step * 16}
        or len(by_task) != len(TASKS)
        or final_gate == initial
        or frozen_digest(model) != frozen
        or set(optimizer.state) != set(parameters)
    ):
        raise ValueError("Exposure, optimizer or frozen-state verification failed")
    if rank == 0:
        torch.save(codec.snapshot(handle), output / "final-gates.pt")
    dist.barrier(group=control_group)
    checkpoint = output / "best-gates.pt"
    selected = torch.load(checkpoint, weights_only=True, map_location="cpu")
    handle.restore()
    if frozen_digest(model) != original:
        raise ValueError("Restoration changed the dense backbone")
    dense, dense_seconds = assess_here("dense-assessment", "assessment")
    handle, _ = install_factors(model, plan["factors_root"], "independent", spec=spec)
    if ensure_replicas(handle, control_group) != initial:
        raise ValueError("Near-open initialization did not replay")
    near_open, initial_seconds = assess_here("initial-assessment", "assessment")
    handle.restore()
    handle = codec.load(model, selected)
    if tensor_digest(codec.snapshot(handle)) != tensor_digest(selected):
        raise ValueError("Selected gate did not reload exactly")
    selected_gate = ensure_replicas(handle, control_group)
    assessed, assessment_seconds = assess_here("selected-assessment", "assessment")
    if ensure_replicas(handle, control_group) != selected_gate or frozen_digest(model) != frozen:
        raise ValueError("Assessment changed the selected state")
    handle.restore()
    if frozen_digest(model) != original:
        raise ValueError("Final restoration changed the dense backbone")
    memory = gather(torch.cuda.max_memory_allocated(device), control_group)
    if rank == 0:
        write_json(
            output / "report.json",
            {
                "plan": identity,
                "status": "completed",
                "steps": step,
                "selection": best,
                "selected_sha256": file_digest(checkpoint),
                "selected_reload_verified": True,
                "original_restored": True,
                "assessment_used_for_selection": False,
                "optimization_checks": True,
                "trainable_parameters": TRAINABLE,
                "examples_by_task": dict(by_task),
                "answer_tokens_by_task": dict(answer_by_task),
                "input_tokens": input_tokens,
                "unique_examples_by_task": plan["fitting_sizes"],
                "answer_tokens": sum(answer_by_task.values()),
                "first_update": reference_evidence,
                "dense": dense,
                "near_open": near_open,
                "selected_assessment": assessed,
                "timings": {
                    "fit_updates": sum(elapsed_updates),
                    "validation": validation_seconds,
                    "dense_assessment": dense_seconds,
                    "initial_assessment": initial_seconds,
                    "selected_assessment": assessment_seconds,
                    "wall_seconds": time.monotonic() - started,
                },
                "peak_cuda_allocated_bytes": memory,
                "ranks": RANKS,
                "stop_reason": progress.state["stop_reason"] or "budget",
                "config": asdict(config),
            },
        )
    dist.destroy_process_group(control_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan_parser = sub.add_parser("plan")
    plan_parser.add_argument("previous", type=Path)
    plan_parser.add_argument("output", type=Path)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("plan", type=Path)
    run_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        prepare(args.previous, args.output)
    else:
        run(args.plan, args.output)
