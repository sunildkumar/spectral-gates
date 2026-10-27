"""Separate SVD factor-construction error from FP32 forward-rounding error.

Reuse the failed layer-26 fitting-input check and its saved FP32 factors. Compare
their reconstruction using FP64 products with a fresh FP64 gesvd decomposition
of the same original weight. Cast the fresh factors to FP32, then repeat the
original output checks on all 24 inputs with an entirely FP32 model.
This is a diagnostic alternative, not a change to the production SVD protocol;
no optimizer updates or test evaluations occur.
"""

import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_partition
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, TARGET_PATH, build_proposal, measure_fidelity


def weight_error(weight, original):
    return float((weight - original).norm() / original.norm().clamp_min(1e-30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--original-report", type=Path, required=True)
    parser.add_argument("--factor-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("Expose physical GPU 0 only")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting")
    proposal = build_proposal(args.manifest)
    original_report = json.loads(args.original_report.read_text())
    if original_report["data"] != proposal["data"]:
        raise ValueError("Original verification must use exactly these diagnostic inputs")
    examples = load_partition(args.manifest, args.dataset, "diagnostics")
    if [item["example_id"] for item in examples] != proposal["data"]["example_ids"]:
        raise ValueError("Diagnostic IDs/order mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {
        "diagnostic_only": True,
        "production_protocol_changed": False,
        "production_fidelity_passed": original_report["passed"],
        "original_report_sha256": ge.file_digest(args.original_report),
        "factor_checkpoint_sha256": ge.file_digest(args.factor_checkpoint),
        "entry_sha256": ge.file_digest(__file__),
        "model": proposal["model"],
        "data": proposal["data"],
        "runtime": original_report["runtime"],
        "software": original_report["software"],
        "svd_driver": "gesvd",
        "diagnostic_svd_compute_dtype": "float64",
        "diagnostic_factor_storage_dtype": "float32",
        "physical_gpu": 0,
        "optimization_steps": 0,
        "test_evaluated": False,
        "cases": [],
        "status": "running",
        "diagnostic_passed": False,
    }

    def check_budget():
        if time.monotonic() - started >= 600:
            raise RuntimeError("600-second precision-diagnostic limit exhausted")

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        if torch.cuda.is_initialized():
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        ge.write_json(args.output / "precision-diagnostic.json", report)

    handle = None
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(11)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one CUDA device must be visible")
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").eval().requires_grad_(False)
        source_digest = frozen_digest(model)
        handle = qg.load_gates(
            model, torch.load(args.factor_checkpoint, weights_only=True, map_location="cpu")
        )
        if handle.module_paths != [TARGET_PATH]:
            raise ValueError("Expected only layer-26 down_proj")
        old_artifact = handle.factor_artifacts()[TARGET_PATH]
        if old_artifact["provenance"]["spectrum_scale"] != 1:
            raise ValueError("Expected original, unscaled singular values")
        handle.restore()
        handle = None
        original = model.get_submodule(TARGET_PATH)
        old = old_artifact["state_dict"]
        with torch.no_grad():
            report["original_fp32_factor_relative_error"] = weight_error(
                (old["U"] * old["s"]) @ old["Vh"], original.weight
            )
            report["original_fp32_factors_recomposed_in_fp64_relative_error"] = weight_error(
                ((old["U"].double() * old["s"].double()) @ old["Vh"].double()).float(),
                original.weight,
            )
            check_budget()
            torch.cuda.synchronize()
            svd_started = time.monotonic()
            u, s, vh = torch.linalg.svd(
                original.weight.detach().double(), full_matrices=False, driver="gesvd"
            )
            torch.cuda.synchronize()
            report["fp64_svd_seconds"] = time.monotonic() - svd_started
            report["fp64_reconstruction_cast_to_fp32_relative_error"] = weight_error(
                ((u * s) @ vh).float(), original.weight
            )
            state = {
                "U": u.float(),
                "s": s.float(),
                "Vh": vh.float(),
                "bias": original.bias,
            }
            del u, s, vh
            error = weight_error((state["U"] * state["s"]) @ state["Vh"], original.weight)
            provenance = deepcopy(old_artifact["provenance"])
            provenance.update(
                relative_error=error,
                diagnostic_only=True,
                svd_compute_dtype="float64",
                factor_storage_dtype="float32",
                factor_sha256=qg._factor_digests(state),
            )
        report["diagnostic_factor_provenance"] = provenance
        handle = qg.apply_gates(
            model,
            [qg.GateTarget(26, "down_proj", "independent", initial_gates=0.9)],
            factor_artifacts={TARGET_PATH: {"state_dict": state, "provenance": provenance}},
        )
        collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
        for index, example in enumerate(examples):
            check_budget()
            batch = collator([example])
            batch = {
                key: value.to("cuda:0") if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            measured = measure_fidelity(handle, [batch])
            report["tolerances"] = measured["tolerances"]
            report["weights"] = measured["weights"]
            report["cases"].append({"passed": measured["passed"], **measured["cases"][0]})
            save()
            print(f"FP64-factor diagnostic: {index + 1}/{len(examples)}", flush=True)
        handle.restore()
        handle = None
        report["source_frozen_unchanged"] = frozen_digest(model) == source_digest
        check_budget()
        report["diagnostic_passed"] = report["source_frozen_unchanged"] and all(
            case["passed"] for case in report["cases"]
        )
        report["status"] = "passed" if report["diagnostic_passed"] else "failed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if handle is not None:
            handle.restore()
        save()
    print(json.dumps({"status": report["status"], "diagnostic_only": True}))
    if not report["diagnostic_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
