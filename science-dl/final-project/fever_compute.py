"""Compare FEVER accuracy at measured fitting or search workloads.

Use the established grouped FEVER scorer, the pinned Qwen MLP factors, and
the shared supervised trainer. Provide a reproducible split and a logical
order for greedy LASER trials even when the seven ranks run in parallel.
"""

import argparse
import contextlib
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from transformers import TrainerCallback, set_seed
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

import qwen_gates as qg
from gate_training import GateTrainer, RunConfig, content_digest, file_digest
from lora_adapters import LoRACheckpoints, install_lora
from qwen_recovery import frozen_digest
from referenced_factors import ReferencedFactors
from spectral_gating import SpectralLinear
from supervised_campaign import build_task, expected_exposure, hardware, install_factors, lease
from supervised_tasks import ROLES, TaskData, evaluate_task, gold_responses, load_contract, select
from supervised_training import ExposurePolicy, ScoreProgress

RANK_FRACTIONS = (0.01, 0.05, 0.1, 0.2, 0.6, 0.8, 0.9)
METHODS = ("independent", "lora-r1", "lora-r8")
MODEL_PATHS = tuple(
    f"model.layers.{layer}.mlp.{name}" for layer in reversed(range(28)) for name in qg.PROJECTIONS
)
LEARNING_RATES = {"independent": 0.3, "lora-r1": 0.001, "lora-r8": 0.001}
PLACEMENT_FILE = Path(__file__).parent / "experiments/fever-matched-lora/placements.json"
PLACEMENT_SHA256 = "976bc9ff420a937974a959791956a7232b9f123ce7a929663e62459b8026c478"
FULL_FEVER_SPLIT_SHA256 = "b180948b8595c3296330b75e80f928ecb850b44c015c035bcfe4fdeb3f9f3bde"


def placement(seed):
    """Read a frozen random placement and verify its ordered draw on the 039 universe."""
    if file_digest(PLACEMENT_FILE) != PLACEMENT_SHA256:
        raise ValueError("Frozen FEVER placement file changed")
    draws = read(PLACEMENT_FILE)
    paths = draws["draws"][str(seed)]
    if paths != random.Random(seed).sample(sorted(MODEL_PATHS), 21):
        raise ValueError("FEVER placement does not replay on the canonical universe")
    return {"seed": seed, "sha256": PLACEMENT_SHA256, "paths": paths}


def publish(path, value):
    """Atomically publish immutable input or result JSON to the shared run directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def read(path):
    return json.loads(Path(path).read_text())


def validation_steps(ceiling):
    """Return observation steps; this schedule never controls optimizer stopping."""
    return sorted({0, ceiling, *range(10, min(ceiling, 100) + 1, 10), *range(125, ceiling + 1, 25)})


def split_manifest(source):
    """Preserve historical assessment groups and size FEVER validation to one fifth."""
    old, pools = load_contract(source)
    pool, rows = pools["fever"]
    prior = old["tasks"]["fever"]["assignments"]
    groups = Counter(row["group_id"] for row in rows)
    if set(groups) != prior.keys():
        raise ValueError("Historical FEVER groups do not cover the source pool")
    assessment = {key for key, role in prior.items() if role == "assessment"}
    seed = old["split"]["seed"]
    remaining = sorted(
        groups.keys() - assessment, key=lambda key: (content_digest([seed, key]), key)
    )
    target = len(rows) // 5
    chosen, count = set(), 0
    for key in remaining:
        if abs(target - count) <= abs(target - (count + groups[key])):
            break
        chosen.add(key)
        count += groups[key]
    label_coverage = {}
    assignments = {
        key: "assessment"
        if key in assessment
        else "selection_validation"
        if key in chosen
        else "fitting"
        for key in sorted(groups)
    }
    roles = {}
    for role in ROLES:
        selected = select(rows, assignments, role)
        ids = [row["example_id"] for row in selected]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"Empty or duplicate FEVER role {role}")
        labels = dict(sorted(Counter(str(row["labels"].index(1)) for row in selected).items()))
        label_coverage[role] = set(labels)
        roles[role] = {
            "examples": len(ids),
            "groups": len({row["group_id"] for row in selected}),
            "label_counts": labels,
            "example_ids": ids,
            "ordered_ids_sha256": content_digest(ids),
        }
    if len({frozenset(labels) for labels in label_coverage.values()}) != 1:
        raise ValueError("FEVER roles do not have identical label coverage")
    manifest = {
        "source": {"path": str(Path(source).resolve()), "sha256": file_digest(source)},
        "source_identity_sha256": old["identity_sha256"],
        "protocol_sha256": pool["protocol_sha256"],
        "seed": seed,
        "rule": "keep historical assessment; SHA256-ranked remaining groups to floor(20% total rows), nearest whole group",
        "assessment_exposure": "historical FEVER assessment, reused and excluded from this run's fitting and selection",
        "total_examples": len(rows),
        "roles": roles,
        "assignments": assignments,
    }
    return manifest | {"identity_sha256": content_digest(manifest)}, pool, rows


def data_for(manifest, pool, rows, role, *, smoke=False):
    selected = select(rows, manifest["assignments"], role)
    if smoke:
        # Qualification does not read assessment scores; train on two full steps.
        limit = 256 if role == "fitting" else 16
        selected = selected[:limit]
    ids = [row["example_id"] for row in selected]
    identity = {
        "manifest_identity_sha256": manifest["identity_sha256"],
        "protocol_sha256": pool["protocol_sha256"],
        "role": role,
        "evaluation_ids_sha256": content_digest(ids),
        "qualification_subset": smoke,
    }
    return TaskData("fever", role, gold_responses(selected), selected, pool["protocol"], identity)


class ForwardCosts:
    """Accumulate analytical FLOP estimates from the shapes actually executed.

    Count multiply and add separately for linear layers and eager attention
    products, including tensor padding and full causal score matrices. Estimate
    reverse products only for inputs or weights that autograd differentiates.
    Factorized gates use two functionals rather than child Linear modules.
    Report the separately estimated Adam update. Small non-matrix work such
    as normalization, activations, softmax, and loss is outside this estimate.
    """

    def __init__(self, model):
        self.enabled = False
        self.cost = Counter()
        self.hooks = []
        for module in model.modules():
            if isinstance(module, nn.Linear):
                self.hooks.append(module.register_forward_hook(self.linear))
            elif isinstance(module, SpectralLinear):
                self.hooks.append(module.register_forward_hook(self.spectral))
            elif isinstance(module, Qwen3Attention):
                self.hooks.append(module.register_forward_hook(self.attention, with_kwargs=True))

    def linear(self, layer, args, output):
        if self.enabled:
            value = args[0]
            flops = 2 * output.numel() * layer.in_features
            self.cost["forward"] += flops
            if output.requires_grad:
                self.cost["backward"] += flops * (
                    int(value.requires_grad) + int(layer.weight.requires_grad)
                )

    def spectral(self, module, args, output):
        if not self.enabled:
            return
        value = args[0]
        rank = module.s.numel()
        tokens = value.numel() // value.shape[-1]
        project = 2 * tokens * value.shape[-1] * rank
        expand = 2 * output.numel() * rank
        scale = tokens * rank
        self.cost["forward"] += project + expand + scale
        if output.requires_grad:
            self.cost["backward"] += expand + 2 * scale
            if value.requires_grad:
                self.cost["backward"] += project

    def attention(self, layer, args, kwargs, output):
        if self.enabled:
            value = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            batch, length, _ = value.shape
            product = (
                4 * batch * length * length * layer.config.num_attention_heads * layer.head_dim
            )
            self.cost["forward"] += product
            if output[0].requires_grad:
                self.cost["backward"] += 2 * product

    @contextlib.contextmanager
    def measure(self):
        if self.enabled:
            raise RuntimeError("Cannot nest FLOP recording")
        self.enabled = True
        try:
            yield
        finally:
            self.enabled = False

    def drain(self):
        result = {key: self.cost[key] for key in ("forward", "backward")}
        self.cost.clear()
        return result

    def close(self):
        for hook in self.hooks:
            hook.remove()


class CountedTrainer(GateTrainer):
    """Count training products only; validation and step diagnostics are excluded."""

    def compute_loss(self, *args, **kwargs):
        with self.costs.measure():
            return super().compute_loss(*args, **kwargs)


class Measurements(TrainerCallback):
    def __init__(self, trainer, output, steps, parameter_count):
        self.trainer = trainer
        self.output = output
        self.steps = set(steps)
        self.parameter_count = parameter_count
        self.observed = []
        self.total = 0

    def on_train_begin(self, args, state, control, **kwargs):
        if self.trainer.score_progress is None:
            self.trainer.validate()

    def on_step_end(self, args, state, control, **kwargs):
        cost = self.trainer.costs.drain() | {"adam_estimate": 16 * self.parameter_count}
        self.total += sum(cost.values())
        row = {
            "step": state.global_step,
            "flops": cost,
            "cumulative_flops": self.total,
            "input_tokens": self.trainer.input_tokens,
        }
        publish(self.output / "step-costs" / f"{state.global_step:03d}.json", row)
        if state.global_step in self.steps:
            metric = self.trainer.validate()
            self.observed.append(
                row | {"accuracy": metric["primary_score"], "ce": metric["selection_ce"]}
            )


def score(model, tokenizer, data, batch):
    return evaluate_task(model, tokenizer, data, batch_size=batch)["metrics"]


def paired_assessment(model, tokenizer, data, batch):
    """Keep only the assessment identities and per-example scores used for pairing."""
    result = evaluate_task(model, tokenizer, data, batch_size=batch)
    result["rows"] = [
        {key: row[key] for key in ("example_id", "group_id", "primary_score")}
        for row in result["rows"]
    ]
    return result


def learn(method, model, tokenizer, fit, validation, test, args, output, draw=None):
    if method == "independent":
        handle, factors = install_factors(model, args.factors, method)
        codec = ReferencedFactors(
            [(path, ref["path"]) for path, ref in factors["sources"].items()],
            expected_manifest=handle.manifest,
        )
        digest = frozen_digest
    else:
        rank = int(method.rsplit("r", 1)[1])
        targets = None if draw is None else draw["paths"]
        handle = install_lora(model, rank=rank, target_paths=targets)
        codec = LoRACheckpoints(rank=rank, target_paths=targets)
        from lora_adapters import backbone_digest

        digest = backbone_digest
    before_training = digest(model)
    count = sum(value.numel() for _, value in handle.gate_parameters())
    expected_count = (
        {"independent": 86016, "lora-r1": 344064, "lora-r8": 2752512}[method]
        if draw is None
        else 86016
    )
    if count != expected_count:
        raise RuntimeError("Trainable parameter count differs from the protocol")
    verify_full = draw is not None or args.early_stop

    def intervention():
        return dict(handle.gate_parameters())

    initial_state = content_digest(intervention()) if verify_full else None
    task = build_task(
        fit, validation, tokenizer, output / "validation.jsonl", batch_size=args.batch
    )
    policy = ExposurePolicy() if args.early_stop else None
    resolved = policy.resolve(len(task.fitting), 8, 16) if policy else None
    config = RunConfig(
        initialization_seed=11,
        training_seed=13,
        shuffle_seed=17,
        learning_rate=LEARNING_RATES[method],
        scheduler="cosine",
        microbatch_size=8,
        accumulation_steps=16,
        max_steps=resolved["max_steps"] if resolved else args.steps,
        save_steps=resolved["updates_per_epoch"] if resolved else 50,
        save_total_limit=2,
        validation_steps=resolved["validation_steps"] if resolved else 0,
    )
    trainer = CountedTrainer(
        handle=handle,
        run_config=config,
        train_dataset=task.fitting,
        data_collator=task.collator,
        output_dir=output / "fit",
        validation_hook=task.validation,
        selection_metric="primary_score",
        selection_loss_metric="selection_ce",
        checkpoint_io=codec,
        metadata=task.identity,
        selection_policy=policy,
    )
    trainer.costs = ForwardCosts(model)
    measurements = Measurements(
        trainer, output, [] if policy else validation_steps(args.steps), count
    )
    trainer.add_callback(measurements)
    start = time.perf_counter()
    trainer.train()
    trainer.costs.close()
    steps = trainer.state.global_step
    if digest(model) != before_training:
        raise RuntimeError("Fitting changed frozen model state")
    if policy:
        with (output / "validation.jsonl").open() as stream:
            observations = [json.loads(line) for line in stream]
        cadence = [0, *range(config.validation_steps, steps, config.validation_steps), steps]
        if [row["step"] for row in observations] != cadence:
            raise RuntimeError("Validation measurements differ from the exposure cadence")
        progress = ScoreProgress(policy, len(task.fitting))
        for row in observations:
            step = row["step"]
            epoch, within = divmod(step, resolved["updates_per_epoch"])
            examples = epoch * len(task.fitting) + (
                within * config.microbatch_size * config.accumulation_steps
            )
            metrics = row["result"]["metrics"]
            stopped = progress.observe(metrics["primary_score"], examples, step)
            if stopped and step != steps:
                raise RuntimeError("Training continued after the replayed early stop")
            if step:
                cost = read(output / "step-costs" / f"{step:03d}.json")
                measurements.observed.append(
                    dict(cost, accuracy=metrics["primary_score"], ce=metrics["selection_ce"])
                )
        if progress.state != trainer.score_progress.state or (
            not stopped and steps != config.max_steps
        ):
            raise RuntimeError("Training stopped outside the exposure policy")
        candidates = [(row["result"]["metrics"], row["step"]) for row in observations]
        best, best_step = min(
            candidates,
            key=lambda item: (-item[0]["primary_score"], item[0]["selection_ce"], item[1]),
        )
        if trainer.selection != {
            "step": best_step,
            "primary_score": best["primary_score"],
            "selection_ce": best["selection_ce"],
        }:
            raise RuntimeError("Selected checkpoint differs from validation replay")
    elif steps != args.steps or [
        0,
        *(row["step"] for row in measurements.observed),
    ] != validation_steps(args.steps):
        raise RuntimeError("Fitting failed the fixed budget or frozen validation cadence")
    verification = None
    if verify_full:
        installed = intervention()
        optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
        verification = {
            "exact_target_paths": (
                list(handle.module_paths) == draw["paths"]
                if draw is not None
                else set(handle.module_paths) == set(MODEL_PATHS)
            ),
            "adapter_only_optimizer": optimized == {id(p) for p in installed.values()},
            "finite_adapters": all(bool(value.isfinite().all()) for value in installed.values()),
            "at_least_one_adapter_changed": content_digest(installed) != initial_state,
        }
        if not all(verification.values()):
            raise RuntimeError(f"FEVER intervention verification failed: {verification}")
    replay = expected_exposure(task.fitting, task.collator, config, steps)
    if replay["ids"] != trainer.data_trace or replay["input_tokens"] != trainer.input_tokens:
        raise RuntimeError("Committed train order or input token coverage differs from replay")
    handle.restore()
    reloaded = codec.load(model, trainer.selection_gates)
    if digest(model) != before_training:
        raise RuntimeError("Reload did not reproduce the frozen model state")
    metrics = score(model, tokenizer, validation, args.batch)
    for key in ("primary_score", "selection_ce"):
        if not math.isclose(metrics[key], trainer.selection[key], rel_tol=1e-6, abs_tol=1e-6):
            raise RuntimeError("Reload changed the selected validation result")
    assessment_ref = None
    if verify_full:
        selected_path = output / "fit/best/gates.pt"
        saved = torch.load(selected_path, map_location="cpu", weights_only=True)
        verification["exact_selected_reload"] = (
            content_digest(saved)
            == content_digest(trainer.selection_gates)
            == content_digest(codec.snapshot(reloaded))
        )
        if not verification["exact_selected_reload"]:
            raise RuntimeError("Selected FEVER intervention did not reload exactly")
        if test is not None:
            assessment = paired_assessment(model, tokenizer, test, args.batch)
            path = output / "assessment.json"
            publish(path, assessment)
            assessment_ref = {"path": str(path.resolve()), "sha256": file_digest(path)}
        test_metrics = None if test is None else assessment["metrics"]
    else:
        test_metrics = score(model, tokenizer, test, args.batch) if test else None
    reloaded.restore()
    publish(
        output / "result.json",
        {
            "method": method,
            "trainable_parameters": count,
            "config": vars(config),
            "initial": initial_metrics(output),
            "curve": measurements.observed,
            "selection": trainer.selection,
            "test": test_metrics,
            "training_flops": measurements.total,
            "mean_flops_per_step": measurements.total / steps,
            "examples_seen": len(trainer.data_trace),
            "ordered_ids_sha256": content_digest(trainer.data_trace),
            "ordered_input_tokens": trainer.input_tokens,
            "seconds": time.perf_counter() - start,
        }
        | (
            {}
            if not verify_full
            else {
                "placement": draw,
                "checks": verification,
                "assessment": assessment_ref,
                "split_sha256": FULL_FEVER_SPLIT_SHA256,
                "selection_step": trainer.selection["step"],
                "selected_checkpoint_sha256": file_digest(output / "fit/best/gates.pt"),
                **(
                    {
                        "exposure_policy": vars(policy),
                        "resolved_policy": resolved,
                        "score_progress": progress.state,
                        "stop_reason": progress.state["stop_reason"] or "epoch_cap",
                    }
                    if policy
                    else {}
                ),
            }
        ),
    )


def initial_metrics(output):
    with (output / "validation.jsonl").open() as stream:
        return json.loads(next(stream))["result"]["metrics"]


def wait_record(path, output):
    """Wait for a peer's atomically published result and retain failure evidence."""
    while not path.is_file():
        if any(output.glob("failure-*.json")):
            raise RuntimeError("Another LASER worker failed")
        time.sleep(0.25)
    return read(path)


def choose_reduction(records, incumbent):
    """Use fixed rank order to resolve ties and never accept a flat edit."""
    winner = max(records, key=lambda row: (row["accuracy"], -row["index"]))
    return winner if winner["accuracy"] > incumbent else None


@torch.no_grad()
def reduced_weight(factor, fraction):
    retained = max(1, int(factor.s.numel() * fraction))
    left = factor.U[:, :retained]
    right = factor.Vh[:retained, :]
    weight = (left * factor.s[:retained]) @ right
    return weight, left.numel() + 2 * left.shape[0] * right.shape[1] * retained


def laser(model, tokenizer, validation, test, args, output):
    # Use identical accepted original bases and the runner's provenance checks.
    started = time.perf_counter()
    handle, metadata = install_factors(model, args.factors, "independent")
    factors = handle.gated_modules()
    handle.restore()
    setup_seconds = time.perf_counter() - started
    costs = ForwardCosts(model)
    if args.worker == 0:
        publish(output / "baseline.json", score(model, tokenizer, validation, args.batch))
        if test:
            publish(output / "base-test.json", score(model, tokenizer, test, args.batch))
    base = wait_record(output / "baseline.json", output)
    incumbent = base["primary_score"]
    plan = MODEL_PATHS[:1] if args.smoke else MODEL_PATHS
    accepted = []
    cumulative = 0
    curve = []
    timings = []
    for round_index, path in enumerate(plan):
        key = output / "search" / f"{round_index:02d}"
        weight = model.get_submodule(path).weight
        original = weight.detach().clone()
        factor = factors[path]
        last_candidate = None
        trials = RANK_FRACTIONS[:2] if args.smoke else RANK_FRACTIONS
        for index, fraction in enumerate(trials):
            if index % args.workers != args.worker:
                continue
            start = time.perf_counter()
            candidate, construction = reduced_weight(factor, fraction)
            try:
                weight.data.copy_(candidate)
                with costs.measure():
                    metric = score(model, tokenizer, validation, args.batch)
                scoring = costs.drain()["forward"]
            finally:
                weight.data.copy_(original)
            if not torch.equal(weight, original):
                raise RuntimeError("Failed to restore incumbent matrix")
            record = {
                "index": index,
                "fraction": fraction,
                "matrix": path,
                "accuracy": metric["primary_score"],
                "ce": metric["selection_ce"],
                "construction_flops": construction,
                "scoring_flops": scoring,
                "seconds": time.perf_counter() - start,
                "incumbent_sha256": content_digest(accepted),
            }
            publish(key / f"candidate-{index}.json", record)
            last_candidate = (fraction, candidate)
        records = [
            wait_record(key / f"candidate-{index}.json", output) for index in range(len(trials))
        ]
        if any(row["incumbent_sha256"] != content_digest(accepted) for row in records):
            raise RuntimeError("LASER shards evaluated different incumbents")
        winner = choose_reduction(records, incumbent)
        if winner:
            incumbent = winner["accuracy"]
            fraction = winner["fraction"]
            if last_candidate is not None and fraction == last_candidate[0]:
                candidate = last_candidate[1]
            else:
                candidate, _ = reduced_weight(factor, fraction)
            weight.data.copy_(candidate)
            accepted.append({"matrix": path, "fraction": fraction, "accuracy": incumbent})
        if args.worker == 0:
            for row in records:
                cumulative += row["construction_flops"] + row["scoring_flops"]
                curve.append(row | {"cumulative_flops": cumulative})
            publish(key / "accepted.json", {"edits": accepted, "accuracy": incumbent})
        timings.extend(row["seconds"] for row in records)
    costs.close()
    if args.worker == 0:
        # Recompose from records after restoring every affected source matrix.
        # The original base load is repeated only in this verification stage.
        restored_model, _ = qg.load_pretrained()
        restored_model.to("cuda:0").eval().requires_grad_(False)
        for edit in accepted:
            path = edit["matrix"]
            reconstructed, _ = reduced_weight(factors[path], edit["fraction"])
            restored_model.get_submodule(path).weight.data.copy_(reconstructed)
        if any(
            not torch.equal(left, right)
            for left, right in zip(
                model.state_dict().values(), restored_model.state_dict().values(), strict=True
            )
        ):
            raise RuntimeError("Composed LASER did not exactly reproduce the selected weights")
        reloaded = score(restored_model, tokenizer, validation, args.batch)
        if not math.isclose(reloaded["primary_score"], incumbent, abs_tol=1e-12):
            raise RuntimeError("Recomposed LASER changed the selected validation score")
        publish(
            output / "result.json",
            {
                "method": "laser-compose",
                "trainable_parameters": 0,
                "initial": base,
                "curve": curve,
                "selection": accepted,
                "selected_validation": reloaded,
                "test": score(restored_model, tokenizer, test, args.batch) if test else None,
                "mean_flops_per_candidate": cumulative / len(curve),
                "summed_candidate_seconds": sum(timings),
                "factor_load_seconds": setup_seconds,
                "wall_seconds": time.perf_counter() - started,
                "factor_identity": metadata,
            },
        )


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--method", choices=(*METHODS, "laser-compose", "prepare"), required=True)
    parser.add_argument("--factors", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lease-root", type=Path)
    parser.add_argument("--host")
    parser.add_argument("--uuid")
    parser.add_argument("--batch", type=positive, default=4)
    parser.add_argument("--steps", type=positive, default=200)
    parser.add_argument("--workers", type=positive, default=1)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--early-stop", action="store_true")
    parser.add_argument("--placement-seed", type=int, choices=(4101, 4102, 4103))
    args = parser.parse_args()
    draw = None
    if args.early_stop and (
        args.smoke
        or args.method not in ("independent", "lora-r1")
        or file_digest(args.manifest) != FULL_FEVER_SPLIT_SHA256
    ):
        parser.error("early stopping requires full FEVER and independent or rank-1 LoRA")
    if args.placement_seed is not None:
        if args.method != "lora-r1" or file_digest(args.manifest) != FULL_FEVER_SPLIT_SHA256:
            parser.error("random placements require rank-1 LoRA and the byte-exact 039 FEVER split")
        draw = placement(args.placement_seed)
    manifest, pool, rows = split_manifest(args.source)
    if args.method == "prepare":
        publish(args.manifest, manifest)
        return
    if manifest != read(args.manifest):
        raise ValueError("Frozen FEVER split does not reproduce")
    if not all((args.factors, args.output, args.lease_root, args.host, args.uuid)):
        parser.error("runs require factors, output, GPU host and UUID, and shared lease root")
    if (
        args.host not in ("bumbershoot1", "bumbershoot2")
        or not 0 <= args.worker < args.workers <= 7
    ):
        parser.error("run must use a declared BS1/BS2 device and valid worker assignment")
    if args.smoke != (args.steps == 2):
        parser.error("qualification uses exactly two fitting steps and only its subset")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    device = {"host": args.host, "uuid": args.uuid}
    job = (
        f"041/{output.parent.name}/{args.method}"
        if args.early_stop and draw is None
        else f"039/{output.parent.name}/{args.method}/{args.worker}"
        if draw is None
        else f"041/{output.parent.name}/placement-{args.placement_seed}"
    )
    with lease(args.lease_root, device, job):
        try:
            details = hardware(device)
            publish(output / f"hardware-{args.worker}.json", details)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            set_seed(11)
            validation = data_for(manifest, pool, rows, "selection_validation", smoke=args.smoke)
            test = None if args.smoke else data_for(manifest, pool, rows, "assessment")
            model, tokenizer = qg.load_pretrained()
            model.to("cuda:0").eval().requires_grad_(False)
            if args.method == "laser-compose":
                laser(model, tokenizer, validation, test, args, output)
            else:
                fit = data_for(manifest, pool, rows, "fitting", smoke=args.smoke)
                learn(args.method, model, tokenizer, fit, validation, test, args, output, draw)
        except BaseException as error:
            publish(
                output / f"failure-{args.worker}.json",
                {"type": type(error).__name__, "message": str(error)},
            )
            raise


if __name__ == "__main__":
    main()
