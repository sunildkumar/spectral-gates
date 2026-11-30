"""Fit known spectral targets using cached projection outputs and Qwen logits.

A document-separated FineWeb prefix sample exercises two reachable constructions:
doubled-spectrum independent gates targeting .5, and an interior cutoff teacher.
Fresh students fit each objective and initialization through the shared Trainer.
Only fitting metrics form intermediate curves; check documents are measured at
initial and final states. Per-document CPU caches bound target storage, while
same-basis repeat errors and original-weight SVD errors remain separate.
See QWEN_RECOVERY.md for budgets, numerical criteria and invocation.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch
from transformers import TrainerCallback, set_seed

from fineweb_recovery import (
    CacheCollator,
    cache_teacher,
    digest,
    json_digest,
    measure,
    memory_plan,
    write_json,
)
from gate_training import (
    FullModelOutputMSE,
    GateTrainer,
    LayerOutputMSE,
    RunConfig,
    load_pretrained,
)
from qwen_gates import (
    DIAGNOSTIC_TOLERANCES,
    MODEL,
    REVISION,
    GateTarget,
    apply_gates,
    load_gates,
    scale_factor_artifact,
)

MODULE_PATH = "model.layers.0.mlp.gate_proj"
PROTOCOL = {
    "version": 3,
    "model": MODEL,
    "revision": REVISION,
    "module_path": MODULE_PATH,
    "fitting_documents": 32,
    "check_documents": 8,
    "max_tokens": 64,
    "independent_initializations": [0.2, 0.8],
    "independent_target": 0.5,
    "spectrum_scale": 2.0,
    "cutoff_initialization_fractions": [0.3, 0.85],
    "cutoff_teacher_fraction": 0.6,
    "temperature": 2.0,
    "layer_steps": 400,
    "full_steps": 200,
    "learning_rate": 0.01,
    "optimizer": "adam",
    "scheduler": "constant",
    "microbatch_size": 1,
    "accumulation_steps": 8,
    "initialization_seed": 11,
    "training_seed": 13,
    "shuffle_seed": 17,
    "layer_final_nmse": 1e-4,
    "full_final_nmse": 1e-3,
    "initial_error_ratio_required": False,
    "success_scope": "at least one passing initialization per gate family and objective",
    "gpu_seconds": 3600,
    "reconstruction": {
        "policy": "fitting-dense-svd-nmse",
        "nmse_floor_margin": 10.0,
        "hard_nmse_ceiling": 1e-8,
        "minimum_floor": float(torch.finfo(torch.float32).eps) ** 2,
    },
    "checkpoint_selection": "final fixed-budget state; no check-driven selection",
}


class Budget(TrainerCallback):
    """Persist attempted updates and stop at the shared finite wall-time budget."""

    def __init__(self, output, seconds=3600):
        if not 0 < seconds <= PROTOCOL["gpu_seconds"]:
            raise ValueError("Budget must be within 0..3600 seconds")
        self.output, self.seconds = Path(output), seconds
        self.started, self.attempted = time.monotonic(), 0

    def check(self, *args):
        if time.monotonic() - self.started >= self.seconds:
            raise RuntimeError("Recovery wall-time budget exhausted")

    def on_step_begin(self, args, state, control, **kwargs):
        self.check()
        if self.attempted >= 2400:
            raise RuntimeError("Recovery 2400-update budget exhausted")
        self.attempted += 1
        write_json(
            self.output / "budget.json",
            {
                "attempted_updates": self.attempted,
                "elapsed_seconds": time.monotonic() - self.started,
                "cap_seconds": self.seconds,
            },
        )


def frozen_digest(model):
    """Hash frozen tensors in small CPU slices, without a second backbone snapshot."""
    import hashlib

    result = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.endswith(("gate_logits", "gate_values")):
            continue
        result.update(f"{name}:{tensor.dtype}:{list(tensor.shape)}".encode())
        flat = tensor.detach().reshape(-1)
        for start in range(0, flat.numel(), 262144):
            result.update(flat[start : start + 262144].cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def target(formulation, value, rank):
    if formulation == "independent":
        return GateTarget(0, "gate_proj", formulation, initial_gates=value)
    return GateTarget(
        0,
        "gate_proj",
        formulation,
        initial_cutoff=value * (rank + 1),
        temperature=PROTOCOL["temperature"],
    )


def recovery_diagnostics(module, teacher_gates):
    gates = module.gates.detach()
    difference = gates - teacher_gates.to(gates.device)
    weighted = module.s * difference
    target_spectrum = module.s * teacher_gates.to(gates.device)
    result = {
        "gate_max_abs_error": float(difference.abs().max()),
        "gate_mean_abs_error": float(difference.abs().mean()),
        "spectrum_weighted_matrix_relative_error": float(
            weighted.norm() / target_spectrum.norm().clamp_min(1e-30)
        ),
        "gate_min": float(gates.min()),
        "gate_max": float(gates.max()),
        "gate_mean": float(gates.mean()),
    }
    energy = module.s.square()
    strong = energy >= energy.max() * 1e-6
    result["weak_components"] = int((~strong).sum())
    result["strong_component_gate_mean_abs_error"] = (
        float(difference[strong].abs().mean()) if strong.any() else None
    )
    if module.formulation == "cutoff":
        result["cutoff"] = float(module.cutoff.detach())
        result["cutoff_absolute_error"] = abs(
            result["cutoff"] - PROTOCOL["cutoff_teacher_fraction"] * (len(gates) + 1)
        )
    return result


def acceptance(initial, final, objective_name, *, protocol_version=None):
    """Assess absolute output error; retain version-2 ratios for historical reports."""
    legacy = (PROTOCOL["version"] if protocol_version is None else protocol_version) <= 2
    threshold = PROTOCOL[f"{objective_name}_final_nmse"]
    return {
        partition: {
            "nmse_threshold": threshold,
            "reduction_factor": (
                initial[partition]["nmse"] / final[partition]["nmse"]
                if final[partition]["nmse"] > 0
                else None
            ),
            "passed": (
                math.isfinite(final[partition]["nmse"])
                and 0 <= final[partition]["nmse"] <= threshold
                and (
                    not legacy
                    or (
                        initial[partition]["nmse"] > 0
                        and final[partition]["nmse"] <= initial[partition]["nmse"] / 100
                    )
                )
            ),
        }
        for partition in ("fitting", "check")
    }


def assess_learnability(recoveries):
    """Require an absolute-error success for each family/objective combination.

    This assesses existence of a successful fit, not robustness across starts.
    Missing combinations fail; failed starts remain visible in the assessment.
    Input cases must contain final fitting/check measurements, not probe curves.
    """
    groups, evaluated = {}, {}
    for family in ("independent", "cutoff"):
        for objective in ("layer", "full"):
            group = f"{family}-{objective}"
            cases = {}
            for key, result in recoveries.items():
                if not key.startswith(group + "-"):
                    continue
                final = result.get("final", result)
                threshold = PROTOCOL[f"{objective}_final_nmse"]
                cases[key] = all(
                    part in final
                    and math.isfinite(final[part]["nmse"])
                    and 0 <= final[part]["nmse"] <= threshold
                    for part in ("fitting", "check")
                )
            passing = [key for key, passed in cases.items() if passed]
            groups[group] = {
                "nmse_threshold": PROTOCOL[f"{objective}_final_nmse"],
                "passing_cases": passing,
                "failed_cases": [key for key, passed in cases.items() if not passed],
                "passed": bool(passing),
            }
            evaluated.update(cases)
    return {
        "scope": PROTOCOL["success_scope"],
        "initial_error_ratio_required": False,
        "parameter_identification_required": False,
        "groups": groups,
        "passed": all(group["passed"] for group in groups.values()),
        "all_evaluated_cases_passed": bool(evaluated) and all(evaluated.values()),
    }


def train_student(
    handle,
    descriptors,
    output,
    objective_name,
    teacher_gates,
    budget,
    *,
    cpu=False,
    steps=None,
    repeat_floor=None,
):
    """Fit a fresh student, measure separate inputs, and save its final gate state."""
    objective = LayerOutputMSE(MODULE_PATH) if objective_name == "layer" else FullModelOutputMSE()
    collator = CacheCollator(objective_name)
    partitions = {
        part: [row for row in descriptors if row["partition"] == part]
        for part in ("fitting", "check")
    }
    initial = {
        part: measure(handle.model, rows, objective, collator) for part, rows in partitions.items()
    }
    floor = (repeat_floor or {}).get(objective_name, {}).get("nmse", 0)
    perturbation = {
        part: {
            "nmse": metrics["nmse"],
            "repeat_floor_nmse": floor,
            "above_100x_repeat_floor": metrics["nmse"] > 100 * floor,
            "below_1e_minus_3": metrics["nmse"] < 1e-3,
        }
        for part, metrics in initial.items()
    }
    if not all(row["above_100x_repeat_floor"] for row in perturbation.values()):
        raise RuntimeError(
            f"Initial perturbation is not measurable above repeat floor: {perturbation}"
        )
    frozen_before = frozen_digest(handle.model)
    module = handle.gated_modules()[MODULE_PATH]
    diagnostics_before = recovery_diagnostics(module, teacher_gates)
    config = RunConfig(
        initialization_seed=11,
        training_seed=13,
        shuffle_seed=17,
        learning_rate=PROTOCOL["learning_rate"],
        scheduler="constant",
        microbatch_size=1,
        accumulation_steps=8,
        max_steps=steps if steps is not None else PROTOCOL[f"{objective_name}_steps"],
        save_steps=100,
        logging_steps=10,
        validation_steps=50,
    )

    def fitting_curve(model, step):
        values = measure(model, partitions["fitting"], objective, collator)
        return {f"recovery/fitting_{key}": val for key, val in values.items()}

    trainer = GateTrainer(
        handle=handle,
        run_config=config,
        train_dataset=partitions["fitting"],
        data_collator=collator,
        output_dir=output,
        objective=objective,
        validation_hook=fitting_curve,
        callbacks=[budget],
        cpu=cpu,
        metadata={
            "protocol": PROTOCOL,
            "target_cache": json_digest(descriptors),
            "known_target_gates_sha256": digest(teacher_gates.cpu().numpy().tobytes()),
        },
    )
    trainer.train()
    budget.check()
    final = {
        part: measure(handle.model, rows, objective, collator) for part, rows in partitions.items()
    }
    frozen_after = frozen_digest(handle.model)
    if frozen_before != frozen_after:
        raise RuntimeError("Frozen backbone, factors or bias changed")
    trainer.save_model(Path(output) / "final")
    result = {
        "initial": initial,
        "final": final,
        "initial_perturbation": perturbation,
        "initial_parameters": diagnostics_before,
        "final_parameters": recovery_diagnostics(module, teacher_gates),
        "frozen_sha256_before": frozen_before,
        "frozen_sha256_after": frozen_after,
        "acceptance": acceptance(initial, final, objective_name),
        "steps": trainer.state.global_step,
    }
    if not cpu:
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
    write_json(Path(output) / "recovery.json", result)
    return result


def load_tokens(data_dir):
    """Reject altered tokens, partitions, revisions, or the approved exposure budget."""
    from fineweb_recovery import tokenize_documents

    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    payload = json.loads((data_dir / "tokens.json").read_text())
    if (
        payload["manifest_sha256"] != json_digest(manifest)
        or payload["rows_sha256"] != json_digest(payload["rows"])
        or manifest["tokenization"]["revision"] != REVISION
        or manifest["partition_sizes"] != {"fitting": 32, "check": 8}
        or manifest["tokenization"]["max_tokens"] != 64
    ):
        raise ValueError("Recovery data identity or approved budget disagrees")
    # Re-tokenize the persisted source using the cached pinned tokenizer instead
    # of trusting a self-consistent edited pair of token payload and digest.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    actual = tokenize_documents(
        json.loads((data_dir / "documents.json").read_text()), manifest, tokenizer
    )
    if actual != payload["rows"]:
        raise ValueError("Token prefixes disagree with pinned source/tokenizer")
    return manifest, payload


def load_factor_checkpoint(model, path):
    """Validate a gate checkpoint and copy its original-spectrum factors onto CPU."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    source = load_gates(model, checkpoint)
    try:
        if source.module_paths != [MODULE_PATH]:
            raise ValueError("Factor checkpoint must select only layer 0 gate_proj")
        factors = source.factor_artifacts()
        if factors[MODULE_PATH]["provenance"]["spectrum_scale"] != 1:
            raise ValueError("Source checkpoint must contain the original unscaled spectrum")
        for artifact in factors.values():
            artifact["state_dict"] = {
                name: tensor.cpu() if tensor is not None else None
                for name, tensor in artifact["state_dict"].items()
            }
        return factors
    finally:
        source.restore()


def numerical_comparison(actual, reference):
    """Measure an unpadded tensor pair, retaining the original elementwise test."""
    if not (torch.isfinite(actual).all() and torch.isfinite(reference).all()):
        raise RuntimeError("Nonfinite reconstruction diagnostic")
    difference = actual.double() - reference.double()
    squared_error = float(difference.square().sum())
    energy = float(reference.double().square().sum())
    nmse = squared_error / max(energy, 1e-30)
    tolerance = DIAGNOSTIC_TOLERANCES
    return {
        "max_abs_diff": float(difference.abs().max()),
        "relative_error": math.sqrt(nmse),
        "mse": squared_error / actual.numel(),
        "nmse": nmse,
        "strict_passed": bool(
            (
                difference.abs()
                <= (tolerance["output_atol"] + tolerance["output_rtol"] * reference.double().abs())
            ).all()
        ),
    }


def calibrate_reconstruction(documents, fitting_ids):
    """Set a numerical allowance from fitting-only dense-SVD/repeat errors.

    The fixed ceiling prevents a large reconstruction defect from legitimizing
    itself through calibration. Check-document errors never choose the allowance.
    """
    policy = PROTOCOL["reconstruction"]
    floor = max(
        policy["minimum_floor"],
        *(
            documents[key][comparison]["nmse"]
            for key in fitting_ids
            for comparison in ("dense_vs_original", "original_repeat")
        ),
    )
    allowance = policy["nmse_floor_margin"] * floor
    calibration_valid = math.isfinite(allowance) and allowance <= policy["hard_nmse_ceiling"]
    return {
        "policy": dict(policy),
        "calibration_document_ids": list(fitting_ids),
        "measured_floor_nmse": floor,
        "nmse_allowance": allowance,
        "calibration_valid": calibration_valid,
        "documents_passed": {
            key: calibration_valid
            and value["weight_passed"]
            and value["layer_factorized_vs_original"]["strict_passed"]
            and value["factorized_vs_original"]["nmse"] <= allowance
            and value["factorized_vs_dense"]["nmse"] <= allowance
            for key, value in documents.items()
        },
    }


@torch.no_grad()
def reconstruction_diagnostic(handle, rows, budget, output, report):
    """Separate original repeatability, dense-SVD error and factorized arithmetic.

    Four unpadded forwards per document reuse one backbone and one saved basis.
    Only current-document outputs remain resident. A fitting-only calibration
    controls numerical reconstruction acceptance; strict elementwise comparisons
    remain diagnostic and the subsequent recovery criteria are independent.
    """
    model = handle.model
    factorized = handle.gated_modules()[MODULE_PATH]
    original = handle.originals[MODULE_PATH]
    parent_path, attribute = MODULE_PATH.rsplit(".", 1)
    parent = model.get_submodule(parent_path)
    device = next(model.parameters()).device
    dense = torch.nn.Linear(
        factorized.in_features,
        factorized.out_features,
        bias=factorized.bias is not None,
        device=device,
        dtype=torch.float32,
    ).requires_grad_(False)
    dense.weight.copy_((factorized.U * factorized.s) @ factorized.Vh)
    if factorized.bias is not None:
        dense.bias.copy_(factorized.bias)
    weight_error = float(
        (dense.weight - original.weight).norm() / original.weight.norm().clamp_min(1e-30)
    )
    modes = {module: module.training for module in model.modules()}
    modes[original] = original.training
    result = {"documents": {}, "passed": False, "strict_passed": False}
    report["all_open"] = result

    def forward(module, ids):
        captured = {}
        setattr(parent, attribute, module)
        hook = module.register_forward_hook(
            lambda current, args, value: captured.update(output=value.detach())
        )
        try:
            logits = model(
                input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
            ).logits.detach()
            return logits, captured["output"]
        finally:
            hook.remove()
            setattr(parent, attribute, factorized)

    try:
        model.eval()
        original.eval()
        dense.eval()
        for row in rows:
            budget.check()
            ids = torch.tensor([row["input_ids"]], device=device)
            baseline, baseline_layer = forward(original, ids)
            repeated, _ = forward(original, ids)
            reconstructed, _ = forward(dense, ids)
            with factorized.all_open():
                actual, actual_layer = forward(factorized, ids)
            result["documents"][row["example_id"]] = {
                "partition": row["partition"],
                "weight_relative_error": weight_error,
                "weight_passed": math.isfinite(weight_error)
                and weight_error <= DIAGNOSTIC_TOLERANCES["weight_relative"],
                "original_repeat": numerical_comparison(repeated, baseline),
                "dense_vs_original": numerical_comparison(reconstructed, baseline),
                "factorized_vs_original": numerical_comparison(actual, baseline),
                "factorized_vs_dense": numerical_comparison(actual, reconstructed),
                "layer_factorized_vs_original": numerical_comparison(actual_layer, baseline_layer),
            }
            del baseline, baseline_layer, repeated, reconstructed, actual, actual_layer
            write_json(output / "report.json", report)
        fitting_ids = [row["example_id"] for row in rows if row["partition"] == "fitting"]
        result["calibration"] = calibrate_reconstruction(result["documents"], fitting_ids)
        result["passed"] = all(result["calibration"]["documents_passed"].values())
        result["strict_passed"] = all(
            value["weight_passed"]
            and value["layer_factorized_vs_original"]["strict_passed"]
            and value["factorized_vs_original"]["strict_passed"]
            for value in result["documents"].values()
        )
        write_json(output / "report.json", report)
        return result
    finally:
        setattr(parent, attribute, factorized)
        for module, training in modes.items():
            module.training = training


def run(model, rows, output, budget, report, *, cpu=False, factor_artifacts=None):
    """Construct teachers sequentially and fit eight fresh students in one saved basis."""
    rank = min(model.get_submodule(MODULE_PATH).weight.shape)
    original_hash = frozen_digest(model)
    setup = apply_gates(
        model, [target("independent", 0.8, rank)], factor_artifacts=factor_artifacts
    )
    try:
        result = reconstruction_diagnostic(setup, rows, budget, output, report)
        if not result["passed"]:
            raise RuntimeError("Layer-0 reconstruction exceeded calibrated numerical allowance")
        artifacts = setup.factor_artifacts()
        for artifact in artifacts.values():
            artifact["state_dict"] = {
                name: tensor.cpu() if tensor is not None else None
                for name, tensor in artifact["state_dict"].items()
            }
        torch.save(artifacts, output / "factors.pt")
    finally:
        setup.restore()
    del setup
    module = model.get_submodule(MODULE_PATH)
    report["memory_plan"] = memory_plan(
        documents=len(rows),
        tokens=64,
        vocabulary=model.config.vocab_size,
        input_width=module.in_features,
        output_width=module.out_features,
    )
    report["recoveries"] = {}
    if not cpu:
        report["setup_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
        report["setup_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
    write_json(output / "report.json", report)
    for formulation in ("independent", "cutoff"):
        budget.check()
        factors = (
            {path: scale_factor_artifact(value, 2) for path, value in artifacts.items()}
            if formulation == "independent"
            else artifacts
        )
        teacher_value = 0.5 if formulation == "independent" else 0.6
        teacher = apply_gates(
            model, [target(formulation, teacher_value, rank)], factor_artifacts=factors
        )
        try:
            teacher_gates = teacher.gated_modules()[MODULE_PATH].gates.detach().cpu().clone()
            index = cache_teacher(
                model,
                MODULE_PATH,
                rows,
                output / f"{formulation}-teacher",
                identity={
                    "protocol": PROTOCOL,
                    "formulation": formulation,
                    "teacher_gates": teacher_gates.tolist(),
                },
            )
            floors = {
                name: measure(model, index["documents"], objective, CacheCollator(name))
                for name, objective in (
                    ("layer", LayerOutputMSE(MODULE_PATH)),
                    ("full", FullModelOutputMSE()),
                )
            }
            report[f"{formulation}_same_basis_repeat_floor"] = floors
        finally:
            teacher.restore()
        del teacher
        if formulation == "independent":
            report["independent_original_weight_svd_floor"] = {
                name: measure(model, index["documents"], objective, CacheCollator(name))
                for name, objective in (
                    ("layer", LayerOutputMSE(MODULE_PATH)),
                    ("full", FullModelOutputMSE()),
                )
            }
        for objective_name in ("layer", "full"):
            initials = (
                PROTOCOL["independent_initializations"]
                if formulation == "independent"
                else PROTOCOL["cutoff_initialization_fractions"]
            )
            for initial in initials:
                budget.check()
                set_seed(PROTOCOL["initialization_seed"])
                student = apply_gates(
                    model, [target(formulation, initial, rank)], factor_artifacts=factors
                )
                key = f"{formulation}-{objective_name}-{initial}"
                hook = student.gated_modules()[MODULE_PATH].register_forward_pre_hook(budget.check)
                try:
                    report["recoveries"][key] = train_student(
                        student,
                        index["documents"],
                        output / key,
                        objective_name,
                        teacher_gates,
                        budget,
                        cpu=cpu,
                        repeat_floor=floors,
                    )
                    write_json(output / "report.json", report)
                finally:
                    hook.remove()
                    student.restore()
                del student
                gc.collect()
        if original_hash != frozen_digest(model):
            raise RuntimeError("Original backbone changed across recovery constructions")
    report["learnability"] = assess_learnability(report["recoveries"])
    report["passed"] = report["learnability"]["passed"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--factor-checkpoint",
        type=Path,
        required=True,
        help="006 gate checkpoint for layer 0 gate_proj, with original spectrum",
    )
    parser.add_argument("--gpu-seconds", type=int, default=3600)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise SystemExit("Expose only explicitly assigned physical GPU 1")
    output = args.output.resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Large recovery artifacts must live outside the repository")
    output.mkdir(parents=True, exist_ok=False)
    manifest, payload = load_tokens(args.data_dir)
    budget = Budget(output, args.gpu_seconds)
    report = {
        "status": "started",
        "protocol": PROTOCOL,
        "data_manifest": manifest,
        "tokens_sha256": payload["rows_sha256"],
        "source_sha256": {
            name: digest((Path(__file__).parent / name).read_bytes())
            for name in (
                "qwen_recovery.py",
                "fineweb_recovery.py",
                "gate_training.py",
                "qwen_gates.py",
                "spectral_gating.py",
            )
        },
        "software": {name: version(name) for name in ("torch", "transformers", "accelerate")},
        "numerics": {
            "dtype": "float32",
            "attention": "eager",
            "tf32": False,
            "gradient_checkpointing": False,
            "use_cache": False,
            "deterministic_algorithms": True,
            "physical_gpu": 1,
        },
        "runtime_difference": (
            "General 008 runtime; original LASER retains torch 2.8.0 / transformers 4.57.6. "
            "Both use FP32, eager attention and disabled TF32; environments are separate."
        ),
    }
    write_json(output / "report.json", report)
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, _ = load_pretrained()
        model.to("cuda:0").eval()
        factors = load_factor_checkpoint(model, args.factor_checkpoint)
        report["factor_checkpoint_sha256"] = digest(args.factor_checkpoint.read_bytes())
        report["factor_provenance"] = factors[MODULE_PATH]["provenance"]
        hook = model.register_forward_pre_hook(budget.check)
        try:
            run(model, payload["rows"], output, budget, report, factor_artifacts=factors)
        finally:
            hook.remove()
        report["status"] = "completed"
        budget.check()
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - budget.started
        report["attempted_updates"] = budget.attempted
        if torch.cuda.is_initialized():
            for kind in ("allocated", "reserved"):
                key = f"peak_{kind}_bytes"
                report[key] = max(
                    getattr(torch.cuda, f"max_memory_{kind}")(0),
                    report.get(f"setup_{key}", 0),
                    *(item.get(key, 0) for item in report.get("recoveries", {}).values()),
                )
        write_json(output / "report.json", report)


if __name__ == "__main__":
    main()
