"""Compare source, reconstructed-dense and factorized Qwen outputs on fixed rows.

The model and original factors come from a verified preparation manifest. Input
fixtures must explicitly list fitting examples; this command performs no fitting,
selection or assessment. The maintained task_learning fidelity helper retains
strict numerical flags, valid-token layer/logit errors and answer losses.
Scientific acceptance is recorded separately from strict elementwise flags.

This initial FP32/eager control retains source and reconstructed MLP matrices
alongside factors. It is intended for configurations that fit that allocation;
larger models need a reviewed phased control rather than silently changing dtype.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

import torch

import qwen_gates as qg
from gate_data import AnswerOnlyCollator
from prepare_scaling_models import content_digest, digest_file, write_json
from qwen_recovery import frozen_digest
from task_learning import measure_fidelity


def acceptance_summary(raw):
    """Keep strict flags while applying the previously declared roundoff policy."""
    cases = raw["cases"]
    summaries = {}
    for name in cases[0]["comparisons"]:
        entries = [
            value["valid_tokens"]
            for case in cases
            for value in (
                case["comparisons"][name]["logits"],
                *case["comparisons"][name]["layers"].values(),
            )
        ]
        summaries[name] = {
            "max_abs_diff": max(v["max_abs_diff"] for v in entries),
            "max_relative_error": max(v["relative_error"] for v in entries),
            "strict_failures": sum(not v["passed"] for v in entries),
        }
    maximum_ce = max(
        abs(case["answer_loss"][name]["token_mean"] - case["answer_loss"]["source"]["token_mean"])
        for case in cases
        for name in ("dense", "factorized")
    )
    checks = {
        "source_repeat_exact": summaries["repeated_source_vs_source"]["max_abs_diff"] == 0,
        "weight_reconstruction": all(value["passed"] for value in raw["weights"].values()),
        "CE_effect_below_1e-4": maximum_ce < 1e-4,
        "source_relative_error_below_1e-4": all(
            summaries[name]["max_relative_error"] < 1e-4
            for name in ("dense_vs_source", "factorized_vs_source")
        ),
        "factorized_dense_relative_error_below_1e-5": (
            summaries["factorized_vs_dense"]["max_relative_error"] < 1e-5
        ),
    }
    # Prediction equivalence, near-open controls and learning/replay checks belong
    # to the shared qualification runner and are required before final acceptance.
    return {
        "strict_passed": raw["passed"],
        "summaries": summaries,
        "max_answer_CE_error": maximum_ce,
        "checks": checks,
        "numerical_floor_checks_passed": all(checks.values()),
        "accepted_roundoff": False,
        "acceptance_status": "pending prediction controls and independent review",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("Declare the allocated GPU UUID in CUDA_VISIBLE_DEVICES")
    # The reviewed generalized integration is supplied in the executed snapshot.
    from model_spec import load_spec

    spec = load_spec(args.model_manifest)
    fixtures = json.loads(args.fixtures.read_text())
    if fixtures["role"] != "fitting" or not fixtures["examples"]:
        raise ValueError("Explicit fitting-only fixtures are required")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = qg.load_pretrained(spec=spec)
    source_hashes = {
        str(Path(module.__file__).name): digest_file(module.__file__)
        for module in (
            qg,
            sys.modules["task_learning"],
            sys.modules["prepare_scaling_models"],
            sys.modules["model_spec"],
            sys.modules["spectral_gating"],
            sys.modules["gate_data"],
            sys.modules["qwen_recovery"],
        )
    }
    source_hashes[Path(__file__).name] = digest_file(__file__)
    write_json(
        args.output / "declaration.json",
        {
            "model_identity_sha256": spec["identity_sha256"],
            "model_manifest": {
                "path": str(args.model_manifest.resolve()),
                "sha256": digest_file(args.model_manifest),
            },
            "fixtures": {
                "path": str(args.fixtures.resolve()),
                "sha256": digest_file(args.fixtures),
                "identity_sha256": content_digest(fixtures),
            },
            "source_sha256": source_hashes,
            "command": sys.argv,
            "host": socket.gethostname(),
            "visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "precision": {
                "factor_storage": "float32",
                "factor_compute": "float32",
                "backbone_execution": "float32",
                "attention": "eager",
                "tf32": False,
            },
            "tolerances": qg.DIAGNOSTIC_TOLERANCES,
            "roundoff_policy": {
                "CE_effect": 1e-4,
                "source_relative": 1e-4,
                "factorized_dense_relative": 1e-5,
                "repeat_exact": True,
            },
        },
    )
    artifacts = {}
    targets = []
    for target in spec["targets"]:
        path = target["module_path"]
        source = torch.load(spec["factors"][path]["path"], map_location="cpu", weights_only=True)
        artifacts[path] = {
            "state_dict": source["targets"][path]["state_dict"],
            "provenance": source["manifest"]["targets"][0]["provenance"],
        }
        targets.append(
            qg.GateTarget(
                int(path.split(".")[2]), path.split(".")[-1], "independent", initial_gates=0.99
            )
        )
    handle = qg.apply_gates(
        model, targets, model_revision=spec["model"]["revision"], factor_artifacts=artifacts
    )
    del artifacts
    model.to("cuda:0").eval()
    for original in handle.originals.values():
        original.to("cuda:0")
    collator = AnswerOnlyCollator(
        tokenizer, revision=spec["tokenizer"]["revision"], max_length=2048
    )
    fixture_batches = [[example] for example in fixtures["examples"]]
    if len(fixtures["examples"]) > 1:
        fixture_batches.append(fixtures["examples"])
    batches = [
        {
            key: value.to("cuda:0") if torch.is_tensor(value) else value
            for key, value in collator(examples).items()
        }
        for examples in fixture_batches
    ]
    before = frozen_digest(model)
    torch.cuda.reset_peak_memory_stats()
    raw = measure_fidelity(handle, batches)
    torch.cuda.synchronize()
    write_json(args.output / "fidelity.json", raw)
    summary = acceptance_summary(raw)
    summary["checks"]["installed_frozen_state_unchanged"] = before == frozen_digest(model)
    original_provenance = {
        entry["module_path"]: entry["provenance"] for entry in handle.manifest["targets"]
    }
    summary["checks"]["source_originals_unchanged"] = all(
        qg._digest(original.weight) == original_provenance[path]["source_weight_sha256"]
        and qg._digest(original.bias) == original_provenance[path]["source_bias_sha256"]
        for path, original in handle.originals.items()
    )
    summary["numerical_floor_checks_passed"] = all(summary["checks"].values())
    summary.update(
        {
            "factor_sources": spec["factors"],
            "raw_sha256": digest_file(args.output / "fidelity.json"),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
    )
    write_json(args.output / "numerical-floor.json", summary)
    if not summary["numerical_floor_checks_passed"]:
        raise RuntimeError("Numerical floor checks failed; preserve evidence and diagnose")
    print(
        json.dumps(
            {
                "status": "floor checks passed; final acceptance pending",
                "output": str(args.output.resolve()),
            }
        )
    )


if __name__ == "__main__":
    main()
