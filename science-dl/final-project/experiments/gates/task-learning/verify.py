"""Check layer-26 reconstruction and CounterFact scoring on the saved fitting IDs.

Fidelity mode compares original weights, dense SVD reconstruction, and open
factorized gates for each formulation on all 24 diagnostic examples. Reference
mode checks base and fixed 60%-rank LASER scores against the original evaluator
under the training runtime. Each process uses one explicit GPU, cached pretrained
files, no test examples, and no optimizer updates. Reports and local gate factors
are written to a new output directory; failed checks exit nonzero.
"""

import argparse
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_partition
from qwen_recovery import frozen_digest
from task_learning import MANIFEST, TARGET_PATH, build_proposal, measure_fidelity


def run_fidelity(model, tokenizer, examples, proposal, output, report, save, check_budget):
    collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
    report["tokenization"] = collator.tokenization_metadata()
    if min(model.get_submodule(TARGET_PATH).weight.shape) != 1024:
        raise ValueError("The selected matrix does not have the declared rank 1024")
    artifacts = None
    report["formulations"] = {}
    for run in proposal["runs"]:
        name = run["formulation"]
        check_budget()
        handle = qg.apply_gates(
            model,
            [qg.GateTarget(**entry) for entry in run["targets"]],
            factor_artifacts=artifacts,
        )
        try:
            if any(
                entry["provenance"]["spectrum_scale"] != 1 for entry in handle.manifest["targets"]
            ):
                raise ValueError("Task gates must use original singular values")
            artifacts = handle.factor_artifacts()
            handle.save(output / f"{name}-initial-gates.pt")
            frozen_before = frozen_digest(model)
            result = report["formulations"][name] = {
                "target_manifest": handle.manifest,
                "cases": [],
            }
            for index, example in enumerate(examples):
                check_budget()
                batch = collator([example])
                batch = {
                    key: value.to("cuda:0") if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
                measured = measure_fidelity(handle, [batch])
                if index == 0:
                    result["tolerances"] = measured["tolerances"]
                    result["weights"] = measured["weights"]
                result["cases"].append({"passed": measured["passed"], **measured["cases"][0]})
                save()
                print(f"fidelity {name}: {index + 1}/{len(examples)}", flush=True)
            result["frozen_sha256_before"] = frozen_before
            result["frozen_sha256_after"] = frozen_digest(model)
            result["frozen_unchanged"] = (
                result["frozen_sha256_before"] == result["frozen_sha256_after"]
            )
            result["passed"] = result["frozen_unchanged"] and all(
                case["passed"] for case in result["cases"]
            )
        finally:
            handle.restore()
        save()
    return all(result["passed"] for result in report["formulations"].values())


def run_references(model, tokenizer, examples, args, report, save, check_budget):
    report["references"] = {}
    fixed = {"layer": 26, "projection": "down_proj", "fraction": 0.6}
    for name in ("base", "laser"):
        check_budget()
        shared = ge.evaluate_partition(
            model,
            tokenizer,
            manifest_path=args.manifest,
            dataset_path=args.dataset,
            partition="diagnostics",
            output_dir=args.output / name,
            method=name,
            laser=fixed if name == "laser" else None,
            batch_size=1,
        )
        if shared["metadata"]["example_ids"] != [row["example_id"] for row in examples]:
            raise RuntimeError("Evaluation changed the exact diagnostic IDs/order")

        def compare_original(label, shared_result):
            path = args.output / f"{label}-original.jsonl"
            metrics = ge.laser_evaluate(model, tokenizer, examples, path, 1)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            return rows == shared_result["rows"] and all(
                shared_result["metrics"][key] == value
                for key, value in metrics.items()
                if key != "seconds"
            )

        check_budget()
        if name == "laser":
            adapter = ge.Qwen3SVD(model, 26, "down_proj")
            with adapter.candidate(0.6):
                exact = compare_original(name, shared)
            del adapter
        else:
            exact = compare_original(name, shared)
        report["references"][name] = {
            "metrics": shared["metrics"],
            "original_evaluator_exact": exact,
        }
        save()
        print(f"{name}: original evaluator exact={exact}", flush=True)
    return all(item["original_evaluator_exact"] for item in report["references"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fidelity", "references"), required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        parser.error("Expose only the explicitly selected physical GPU")
    if not 1 <= args.seconds <= 600:
        parser.error("The verification limit must be between 1 and 600 seconds")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting")
    proposal = build_proposal(args.manifest)
    examples = load_partition(args.manifest, args.dataset, "diagnostics")
    if [example["example_id"] for example in examples] != proposal["data"]["example_ids"]:
        raise ValueError("The evaluated IDs disagree with the saved proposal")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {
        "mode": args.mode,
        "physical_gpu": args.physical_gpu,
        "model": proposal["model"],
        "data": proposal["data"],
        "runtime": proposal["runtime"],
        "software": {
            name: version(name)
            for name in ("torch", "transformers", "tokenizers", "accelerate", "huggingface-hub")
        }
        | {"python": platform.python_version(), "cuda": torch.version.cuda},
        "source_sha256": {
            name: ge.file_digest(Path(qg.__file__).with_name(name))
            for name in (
                "qwen_gates.py",
                "spectral_gating.py",
                "gate_evaluation.py",
                "task_learning.py",
            )
        }
        | {"verification_entry": ge.file_digest(__file__)},
        "optimization_steps": 0,
        "test_evaluated": False,
        "budget_seconds": args.seconds,
        "passed": False,
        "status": "running",
    }

    def check_budget():
        if time.monotonic() - started >= args.seconds:
            raise RuntimeError("Bounded verification time budget exhausted")

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        if torch.cuda.is_initialized():
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        ge.write_json(args.output / "verification.json", report)

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(11)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one CUDA device must be visible")
        report["gpu"] = torch.cuda.get_device_name()
        model, tokenizer = qg.load_pretrained()
        check_budget()
        model.to("cuda:0").eval().requires_grad_(False)
        original_digest = frozen_digest(model)
        if args.mode == "fidelity":
            passed = run_fidelity(
                model, tokenizer, examples, proposal, args.output, report, save, check_budget
            )
        else:
            passed = run_references(model, tokenizer, examples, args, report, save, check_budget)
        report["source_frozen_unchanged"] = frozen_digest(model) == original_digest
        check_budget()
        report["passed"] = bool(passed and report["source_frozen_unchanged"])
        report["status"] = "passed" if report["passed"] else "failed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save()
    print(json.dumps({"status": report["status"], "output": str(args.output.resolve())}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
