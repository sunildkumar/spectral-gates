"""Ticket 005: controlled recovery of known spectral gate targets.

Two controlled constructions validate the ticket-002 machinery:

- Independent gates: replace a weight ``W_ref = U diag(s) V.T`` with
  ``U diag(2 s g) V.T`` so the known target ``g_i = 0.5`` reproduces ``W_ref``.
- Cutoff gates: choose a known interior cutoff and temperature, generate
  frozen reference outputs with that gate, and recover the cutoff from a
  different initialization.

Each construction runs first on a synthetic well-conditioned full-rank fixture
and then inside the ticket-004 MNIST reference MLP (``fc1`` replaced). Gate
optimization uses either a layer-output reconstruction loss or the full
model's classification cross-entropy. The reference model's 10,000-image
validation split is halved into a 5,000-image fit partition (optimization
data) and a 5,000-image held-out partition (evaluation). The official MNIST
test set is never touched.

All metrics and recovery curves go to W&B (project ``mnist-gate-recovery``,
group ``gate-recovery``). Local artifacts under the run directory are limited
to the protocol configuration, per-run gate checkpoints, and a small
``report.json`` verification copy of final metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mnist_reference import (
    ReferenceMLP,
    evaluate,
    layer_io,
    load_reference,
    make_loader,
    training_data,
)
from spectral_gating import SpectralLinear

WANDB_PROJECT = "mnist-gate-recovery"
WANDB_GROUP = "gate-recovery"
_DEFINED_METRIC_NAMESPACES: set[str] = set()

CONFIG = {
    "format_version": 1,
    "experiment": "ticket-005-controlled-gate-recovery",
    "reference": {
        "run_dir": "results/mnist-reference",
        "target_layer": "fc1",
        "spectrum_scale": 2.0,
        "target_gates": 0.5,
    },
    "partition": {
        "source": "reference validation split (10,000 images)",
        "fit_size": 5000,
        "heldout_size": 5000,
        "seed": 20261024,
        "official_test_accessed": False,
    },
    "synthetic": {
        "out_features": 24,
        "in_features": 32,
        "n_inputs": 4096,
        "dtype": "float64",
        "seeds": [0, 1],
        "initializations": {"gates": [0.2, 0.8], "cutoff_fraction": [0.15, 0.9]},
    },
    "mnist": {
        "seeds": [0],
        "initializations": {"gates": [0.2, 0.8], "cutoff_fraction": [0.15, 0.9]},
        "temperature": 2.0,
    },
    "optimization": {
        "optimizer": "Adam",
        "reconstruction_lr": 0.05,
        "cutoff_lr": 0.02,
        "cross_entropy_lr": 0.01,
        "max_steps": 1500,
        "log_every": 25,
        "convergence_window": 50,
        "convergence_rtol": 1e-9,
        "gate_recovery_atol": 1e-3,
        "cutoff_recovery_atol": 0.05,
        "output_recovery_rtol": 1e-6,
    },
    "device": "cpu",
    "threads": 1,
}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)


def partition_validation(splits: dict, config: dict) -> dict:
    """Halve the reference validation split into fit/held-out partitions."""
    validation = splits["validation"]
    sizes = config["partition"]
    if len(validation) != sizes["fit_size"] + sizes["heldout_size"]:
        raise ValueError("Reference validation split does not match the ticket-005 protocol")
    generator = torch.Generator().manual_seed(sizes["seed"])
    order = torch.randperm(len(validation), generator=generator)
    return {
        "fit": validation[order[: sizes["fit_size"]]],
        "heldout": validation[order[sizes["fit_size"] :]],
    }


def synthetic_fixture(config: dict, seed: int):
    """Well-conditioned full-rank matrix with bias, as reduced SVD factors."""
    set_seed(seed)
    spec = config["synthetic"]
    dtype = getattr(torch, spec["dtype"])
    weight = torch.randn(spec["out_features"], spec["in_features"], dtype=dtype)
    bias = torch.randn(spec["out_features"], dtype=dtype)
    with torch.no_grad():
        U, s, Vh = torch.linalg.svd(weight, full_matrices=False)
    if (s <= 0).any():
        raise ValueError("Synthetic fixture must be full rank")
    return U, s, Vh, bias


def layer_outputs(U, s, Vh, bias, inputs):
    return F.linear(inputs, (U * s) @ Vh, bias)


def doubled_module(U, s, Vh, bias, initial_gates, dtype):
    """Frozen ``U diag(2 s g) V.T``; ``g = 0.5`` reproduces the reference layer."""
    return SpectralLinear.from_factors(
        U.to(dtype),
        (2.0 * s).to(dtype),
        Vh.to(dtype),
        bias.to(dtype),
        formulation="independent",
        initial_gates=initial_gates,
    )


def cutoff_module(U, s, Vh, bias, initial_cutoff, temperature, dtype):
    return SpectralLinear.from_factors(
        U.to(dtype),
        s.to(dtype),
        Vh.to(dtype),
        bias.to(dtype),
        formulation="cutoff",
        initial_cutoff=initial_cutoff,
        temperature=temperature,
    )


def cutoff_target_gates(rank: int, cutoff: float, temperature: float, dtype) -> torch.Tensor:
    indices = torch.arange(1, rank + 1, dtype=dtype)
    return torch.sigmoid((torch.as_tensor(cutoff, dtype=dtype) - indices) / temperature)


def build_gated_model(model: ReferenceMLP, module: SpectralLinear) -> ReferenceMLP:
    """Copy the reference MLP, replacing fc1 with the spectral module."""
    gated = ReferenceMLP()
    gated.load_state_dict(model.state_dict())
    gated.fc1 = module
    gated.eval().requires_grad_(False)
    module.requires_grad_(True)
    return gated


def frozen_snapshot(module: SpectralLinear) -> dict:
    return {name: tensor.clone() for name, tensor in module.named_buffers()}


def frozen_unchanged(module: SpectralLinear, snapshot: dict) -> bool:
    return all(torch.equal(tensor, snapshot[name]) for name, tensor in module.named_buffers())


def backbone_snapshot(model: nn.Module, trainable: str = "fc1.gate_logits") -> dict:
    """Frozen state of the whole model, excluding the trainable gate parameter."""
    return {
        name: tensor.clone() for name, tensor in model.state_dict().items() if name != trainable
    }


def backbone_unchanged(
    model: nn.Module, snapshot: dict, trainable: str = "fc1.gate_logits"
) -> bool:
    state = model.state_dict()
    return all(
        torch.equal(state[name], tensor) for name, tensor in snapshot.items() if name != trainable
    )


def log_record(run, run_name: str, record: dict) -> None:
    """Log one recovery record against the run's own optimizer-step axis."""
    if run_name not in _DEFINED_METRIC_NAMESPACES:
        run.define_metric(f"{run_name}/step", hidden=True)
        run.define_metric(f"{run_name}/*", step_metric=f"{run_name}/step")
        _DEFINED_METRIC_NAMESPACES.add(run_name)
    metrics = {f"{run_name}/step": record["step"], f"{run_name}/loss": record["loss"]}
    metrics.update(
        {f"{run_name}/gate/{index}": gate for index, gate in enumerate(record["gates"].tolist())}
    )
    if "gate_error_inf" in record:
        metrics[f"{run_name}/gate_error_inf"] = record["gate_error_inf"]
    if "cutoff" in record:
        metrics[f"{run_name}/cutoff"] = record["cutoff"].item()
    run.log(metrics)


def optimize(
    module: SpectralLinear,
    loss_fn,
    *,
    lr: float,
    max_steps: int,
    log_every: int,
    convergence_window: int,
    convergence_rtol: float,
    target_gates: torch.Tensor | None = None,
    run=None,
    run_name: str = "",
) -> list[dict]:
    """Full-batch Adam on gate parameters only; return the recovery history.

    Every record pairs one optimizer state with the loss evaluated at those
    same parameters: the loss and gate snapshot are taken before each update,
    so the final record matches the saved checkpoint.
    """
    optimizer = torch.optim.Adam(module.parameters(), lr=lr)
    history: list[dict] = []
    best = float("inf")
    stale = 0
    last_logged = -1
    for step in range(max_steps + 1):
        loss = loss_fn()
        current = {
            "step": step,
            "loss": loss.item(),
            "gates": module.gates.detach().clone(),
        }
        if target_gates is not None:
            current["gate_error_inf"] = (current["gates"] - target_gates).abs().max().item()
        if module.formulation == "cutoff":
            current["cutoff"] = module.cutoff.detach().clone()
        history.append(current)
        if run is not None and step % log_every == 0:
            log_record(run, run_name, current)
            last_logged = step
        value = current["loss"]
        if value < best * (1 - convergence_rtol):
            best, stale = value, 0
        else:
            stale += 1
            if stale >= convergence_window and step >= convergence_window:
                break
        if step < max_steps:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    # The last in-loop record already pairs the final parameters with their
    # own loss; if the loop broke between log intervals, log it now so W&B
    # always holds the converged gate vector.
    if run is not None and last_logged != history[-1]["step"]:
        log_record(run, run_name, history[-1])
    return history


def relative_error(reconstructed: torch.Tensor, target: torch.Tensor) -> float:
    return ((reconstructed - target).norm() / target.norm().clamp_min(1e-30)).item()


def start_run(name: str, config: dict, job_type: str):
    import wandb

    if not os.environ.get("WANDB_API_KEY") or not os.environ.get("WANDB_ENTITY"):
        raise ValueError("W&B logging requires WANDB_API_KEY and WANDB_ENTITY in the environment")
    local_logs = Path(__file__).resolve().parents[2] / ".build" / "wandb"
    local_logs.mkdir(parents=True, exist_ok=True)
    return wandb.init(
        project=WANDB_PROJECT,
        entity=os.environ["WANDB_ENTITY"],
        name=name,
        group=WANDB_GROUP,
        job_type=job_type,
        config=config,
        mode="online",
        dir=str(local_logs),
        settings=wandb.Settings(disable_code=True),
    )


def software_context() -> dict:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "wandb": version("wandb"),
        "platform": platform.platform(),
        "cpu": platform.processor(),
    }


def run_independent_synthetic(config: dict, run_dir: Path, run=None) -> list[dict]:
    """Recover g = 0.5 for a doubled-spectrum synthetic fixture."""
    spec = config["synthetic"]
    opt = config["optimization"]
    results = []
    for seed in spec["seeds"]:
        U, s, Vh, bias = synthetic_fixture(config, seed)
        inputs = torch.randn(spec["n_inputs"], spec["in_features"], dtype=U.dtype)
        target = layer_outputs(U, s, Vh, bias, inputs)
        for initial in spec["initializations"]["gates"]:
            name = f"independent-synthetic-seed{seed}-init{initial}"
            module = doubled_module(U, s, Vh, bias, initial, U.dtype)
            snapshot = frozen_snapshot(module)
            history = optimize(
                module,
                lambda m=module, x=inputs, t=target: F.mse_loss(m(x), t),
                lr=opt["reconstruction_lr"],
                max_steps=opt["max_steps"],
                log_every=opt["log_every"],
                convergence_window=opt["convergence_window"],
                convergence_rtol=opt["convergence_rtol"],
                target_gates=torch.full_like(module.gates, 0.5),
                run=run,
                run_name=name,
            )
            final = history[-1]
            result = {
                "experiment": "independent-synthetic",
                "seed": seed,
                "initial_gates": initial,
                "steps": final["step"],
                "final_loss": final["loss"],
                "gate_error_inf": (final["gates"] - 0.5).abs().max().item(),
                "output_rel_error": relative_error(module(inputs), target),
                "frozen_unchanged": frozen_unchanged(module, snapshot),
                "target": 0.5,
                "final_gates_mean": final["gates"].mean().item(),
                "history": {
                    "step": [h["step"] for h in history[::10]],
                    "loss": [h["loss"] for h in history[::10]],
                    "gate_error": [(h["gates"] - 0.5).abs().max().item() for h in history[::10]],
                },
            }
            results.append(result)
            save_gate_checkpoint(run_dir, name, module, config, result)
    return results


def run_cutoff_synthetic(config: dict, run_dir: Path, run=None) -> list[dict]:
    """Recover a known interior cutoff on a synthetic fixture."""
    spec = config["synthetic"]
    opt = config["optimization"]
    temperature = config["mnist"]["temperature"]
    rank = min(spec["out_features"], spec["in_features"])
    target_cutoff = 0.6 * (rank + 1)
    results = []
    for seed in spec["seeds"]:
        U, s, Vh, bias = synthetic_fixture(config, seed)
        inputs = torch.randn(spec["n_inputs"], spec["in_features"], dtype=U.dtype)
        target_gates = cutoff_target_gates(rank, target_cutoff, temperature, U.dtype)
        target = F.linear(inputs, (U * (s * target_gates)) @ Vh, bias)
        for fraction in spec["initializations"]["cutoff_fraction"]:
            initial_cutoff = fraction * (rank + 1)
            name = f"cutoff-synthetic-seed{seed}-init{fraction}"
            module = cutoff_module(U, s, Vh, bias, initial_cutoff, temperature, U.dtype)
            snapshot = frozen_snapshot(module)
            history = optimize(
                module,
                lambda m=module, x=inputs, t=target: F.mse_loss(m(x), t),
                lr=opt["cutoff_lr"],
                max_steps=opt["max_steps"],
                log_every=opt["log_every"],
                convergence_window=opt["convergence_window"],
                convergence_rtol=opt["convergence_rtol"],
                target_gates=target_gates,
                run=run,
                run_name=name,
            )
            final = history[-1]
            result = {
                "experiment": "cutoff-synthetic",
                "seed": seed,
                "initial_cutoff": initial_cutoff,
                "target_cutoff": target_cutoff,
                "temperature": temperature,
                "steps": final["step"],
                "final_loss": final["loss"],
                "cutoff_error": abs(final["cutoff"].item() - target_cutoff),
                "gate_error_inf": (final["gates"] - target_gates).abs().max().item(),
                "output_rel_error": relative_error(module(inputs), target),
                "frozen_unchanged": frozen_unchanged(module, snapshot),
                "final_cutoff": final["cutoff"].item(),
                "history": {
                    "step": [h["step"] for h in history[::10]],
                    "loss": [h["loss"] for h in history[::10]],
                    "cutoff": [h["cutoff"].item() for h in history[::10]],
                },
            }
            results.append(result)
            save_gate_checkpoint(run_dir, name, module, config, result)
    return results


def mnist_context(config: dict, data_dir: Path, reference_dir: Path):
    """Load the reference model and build fit/held-out loaders."""
    model, ref_config, splits = load_reference(reference_dir)
    dataset = training_data(data_dir, ref_config["normalization"])
    partitions = partition_validation(splits, config)
    loaders = {
        name: make_loader(dataset, indices, ref_config) for name, indices in partitions.items()
    }
    return model, ref_config, dataset, partitions, loaders


def fc1_factors(model: ReferenceMLP, dtype):
    with torch.no_grad():
        U, s, Vh = torch.linalg.svd(model.fc1.weight.to(dtype), full_matrices=False)
    return U, s, Vh, model.fc1.bias.to(dtype)


def run_independent_mnist(
    config: dict, data_dir: Path, reference_dir: Path, run_dir: Path, run=None
) -> list[dict]:
    """Recover g = 0.5 for the doubled-spectrum fc1 inside the MNIST MLP."""
    opt = config["optimization"]
    dtype = torch.float32
    model, _ref_config, dataset, partitions, loaders = mnist_context(
        config, data_dir, reference_dir
    )
    U, s, Vh, bias = fc1_factors(model, dtype)
    fit_inputs, fit_targets = layer_io(model, dataset.tensors[0][partitions["fit"]])
    small = s < 1e-3 * s.max()
    base_metrics = evaluate(model, loaders["heldout"])
    results = []
    for seed in config["mnist"]["seeds"]:
        for initial in config["mnist"]["initializations"]["gates"]:
            set_seed(seed)
            name = f"independent-mnist-seed{seed}-init{initial}"
            module = doubled_module(U, s, Vh, bias, initial, dtype)
            gated = build_gated_model(model, module)
            snapshot = backbone_snapshot(gated)
            history = optimize(
                module,
                lambda m=module, x=fit_inputs, t=fit_targets: F.mse_loss(m(x), t),
                lr=opt["reconstruction_lr"],
                max_steps=opt["max_steps"],
                log_every=opt["log_every"],
                convergence_window=opt["convergence_window"],
                convergence_rtol=opt["convergence_rtol"],
                target_gates=torch.full_like(module.gates, 0.5),
                run=run,
                run_name=name,
            )
            final = history[-1]
            with torch.inference_mode():
                held_inputs, held_targets = layer_io(
                    model, dataset.tensors[0][partitions["heldout"]]
                )
                heldout_rel = relative_error(module(held_inputs), held_targets)
            gated_metrics = evaluate(gated, loaders["heldout"])
            results.append(
                {
                    "experiment": "independent-mnist-reconstruction",
                    "seed": seed,
                    "initial_gates": initial,
                    "steps": final["step"],
                    "final_loss": final["loss"],
                    "gate_error_inf": (final["gates"] - 0.5).abs().max().item(),
                    "gate_error_inf_identifiable": (
                        (final["gates"] - 0.5)[~small].abs().max().item()
                        if (~small).any()
                        else None
                    ),
                    "low_energy_components": int(small.sum()),
                    "heldout_output_rel_error": heldout_rel,
                    "heldout_accuracy": gated_metrics["accuracy"],
                    "heldout_loss": gated_metrics["loss"],
                    "base_heldout_accuracy": base_metrics["accuracy"],
                    "base_heldout_loss": base_metrics["loss"],
                    "frozen_unchanged": backbone_unchanged(gated, snapshot),
                    "identifiability_note": (
                        "MNIST inputs are lower-dimensional and collinear; gate recovery "
                        "can be nonunique even when outputs recover. Report, don't conceal."
                    ),
                    "history": {
                        "step": [h["step"] for h in history[::10]],
                        "loss": [h["loss"] for h in history[::10]],
                        "gate_error": [
                            (h["gates"] - 0.5).abs().max().item() for h in history[::10]
                        ],
                    },
                }
            )
            save_gate_checkpoint(run_dir, name, module, config, results[-1])
    return results


def run_independent_mnist_ce(
    config: dict, data_dir: Path, reference_dir: Path, run_dir: Path, run=None
) -> list[dict]:
    """Behavior recovery: optimize classification CE through the gated fc1."""
    opt = config["optimization"]
    dtype = torch.float32
    model, _ref_config, dataset, partitions, loaders = mnist_context(
        config, data_dir, reference_dir
    )
    U, s, Vh, bias = fc1_factors(model, dtype)
    fit_inputs, _ = layer_io(model, dataset.tensors[0][partitions["fit"]])
    fit_labels = dataset.tensors[1][partitions["fit"]]
    base_metrics = evaluate(model, loaders["heldout"])
    results = []
    for seed in config["mnist"]["seeds"]:
        for initial in config["mnist"]["initializations"]["gates"]:
            set_seed(seed)
            name = f"independent-mnist-ce-seed{seed}-init{initial}"
            module = doubled_module(U, s, Vh, bias, initial, dtype)
            gated = build_gated_model(model, module)
            snapshot = backbone_snapshot(gated)
            history = optimize(
                module,
                lambda m=module, g=gated, x=fit_inputs, y=fit_labels: F.cross_entropy(
                    g.fc2(g.relu(m(x))), y
                ),
                lr=opt["cross_entropy_lr"],
                max_steps=opt["max_steps"],
                log_every=opt["log_every"],
                convergence_window=opt["convergence_window"],
                convergence_rtol=opt["convergence_rtol"],
                target_gates=torch.full_like(module.gates, 0.5),
                run=run,
                run_name=name,
            )
            final = history[-1]
            gated_metrics = evaluate(gated, loaders["heldout"])
            results.append(
                {
                    "experiment": "independent-mnist-cross-entropy",
                    "seed": seed,
                    "initial_gates": initial,
                    "steps": final["step"],
                    "final_loss": final["loss"],
                    "final_gates_mean": final["gates"].mean().item(),
                    "heldout_accuracy": gated_metrics["accuracy"],
                    "heldout_loss": gated_metrics["loss"],
                    "base_heldout_accuracy": base_metrics["accuracy"],
                    "base_heldout_loss": base_metrics["loss"],
                    "frozen_unchanged": backbone_unchanged(gated, snapshot),
                    "history": {
                        "step": [h["step"] for h in history[::10]],
                        "loss": [h["loss"] for h in history[::10]],
                    },
                }
            )
            save_gate_checkpoint(run_dir, name, module, config, results[-1])
    return results


def run_cutoff_mnist(
    config: dict, data_dir: Path, reference_dir: Path, run_dir: Path, run=None
) -> list[dict]:
    """Recover a known interior fc1 cutoff from a different initialization."""
    opt = config["optimization"]
    dtype = torch.float32
    temperature = config["mnist"]["temperature"]
    model, _ref_config, dataset, partitions, loaders = mnist_context(
        config, data_dir, reference_dir
    )
    U, s, Vh, bias = fc1_factors(model, dtype)
    rank = s.numel()
    target_cutoff = 0.6 * (rank + 1)
    fit_inputs, _ = layer_io(model, dataset.tensors[0][partitions["fit"]])
    target_gates = cutoff_target_gates(rank, target_cutoff, temperature, dtype)
    fit_targets = F.linear(fit_inputs, (U * (s * target_gates)) @ Vh, bias)
    base_metrics = evaluate(model, loaders["heldout"])
    results = []
    for seed in config["mnist"]["seeds"]:
        for fraction in config["mnist"]["initializations"]["cutoff_fraction"]:
            initial_cutoff = fraction * (rank + 1)
            set_seed(seed)
            name = f"cutoff-mnist-seed{seed}-init{fraction}"
            module = cutoff_module(U, s, Vh, bias, initial_cutoff, temperature, dtype)
            gated = build_gated_model(model, module)
            snapshot = backbone_snapshot(gated)
            history = optimize(
                module,
                lambda m=module, x=fit_inputs, t=fit_targets: F.mse_loss(m(x), t),
                lr=opt["cutoff_lr"],
                max_steps=opt["max_steps"],
                log_every=opt["log_every"],
                convergence_window=opt["convergence_window"],
                convergence_rtol=opt["convergence_rtol"],
                target_gates=target_gates,
                run=run,
                run_name=name,
            )
            final = history[-1]
            gated_metrics = evaluate(gated, loaders["heldout"])
            with torch.inference_mode():
                held_inputs, _ = layer_io(model, dataset.tensors[0][partitions["heldout"]])
                held_targets = F.linear(held_inputs, (U * (s * target_gates)) @ Vh, bias)
                heldout_rel = relative_error(module(held_inputs), held_targets)
            results.append(
                {
                    "experiment": "cutoff-mnist-reconstruction",
                    "seed": seed,
                    "initial_cutoff": initial_cutoff,
                    "target_cutoff": target_cutoff,
                    "temperature": temperature,
                    "steps": final["step"],
                    "final_loss": final["loss"],
                    "cutoff_error": abs(final["cutoff"].item() - target_cutoff),
                    "final_cutoff": final["cutoff"].item(),
                    "heldout_output_rel_error": heldout_rel,
                    "heldout_accuracy": gated_metrics["accuracy"],
                    "base_heldout_accuracy": base_metrics["accuracy"],
                    "frozen_unchanged": backbone_unchanged(gated, snapshot),
                    "note": (
                        "Target is the known cutoff-modified network, not the original "
                        "accuracy; the cutoff construction intentionally perturbs predictions."
                    ),
                    "history": {
                        "step": [h["step"] for h in history[::10]],
                        "loss": [h["loss"] for h in history[::10]],
                        "cutoff": [h["cutoff"].item() for h in history[::10]],
                    },
                }
            )
            save_gate_checkpoint(run_dir, name, module, config, results[-1])
    return results


def save_gate_checkpoint(
    run_dir: Path, name: str, module: SpectralLinear, config: dict, result: dict
) -> None:
    checkpoint = module.checkpoint()
    checkpoint["protocol"] = {
        "name": name,
        "config": config,
        "result": {k: v for k, v in result.items() if k != "history"},
    }
    torch.save(checkpoint, run_dir / f"{name}.pt")


EXPERIMENTS = {
    "independent-synthetic": lambda c, d, r, rd, run: run_independent_synthetic(c, rd, run),
    "cutoff-synthetic": lambda c, d, r, rd, run: run_cutoff_synthetic(c, rd, run),
    "independent-mnist": run_independent_mnist,
    "independent-mnist-ce": run_independent_mnist_ce,
    "cutoff-mnist": run_cutoff_mnist,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        choices=[*EXPERIMENTS, "all"],
        default="all",
        help="Which recovery experiment to run.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".cache" / "nyu" / "mnist",
        help="MNIST training-file cache (two gzip files, downloaded if missing).",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=Path(__file__).parent / "results" / "mnist-reference",
        help="Ticket-004 reference checkpoint directory.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).parent / "results" / "gate-recovery",
        help="Local gate-checkpoint directory (metrics live in W&B).",
    )
    args = parser.parse_args()

    config = {**CONFIG, "software": software_context()}
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.run_dir / "config.json", config)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)

    selected = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    run = start_run(
        f"ticket-005-{args.experiment}",
        config,
        job_type="gate-recovery",
    )
    started = time.perf_counter()
    try:
        all_results = {}
        for name in selected:
            all_results[name] = EXPERIMENTS[name](
                config, args.data_dir, args.reference_dir, args.run_dir, run
            )
        report = {
            "experiments": all_results,
            "reference_dir": str(args.reference_dir),
            "run_dir": str(args.run_dir),
            "official_test_accessed": False,
            "seconds": time.perf_counter() - started,
        }
        write_json(args.run_dir / "report.json", report)
        for name, results in all_results.items():
            run.summary[f"{name}/count"] = len(results)
            for key in results[0]:
                if key not in ("history", "identifiability_note", "note"):
                    values = [r[key] for r in results]
                    if all(isinstance(v, (int, float, bool)) for v in values):
                        run.summary[f"{name}/{key}"] = values
    finally:
        run.finish()


if __name__ == "__main__":
    main()
