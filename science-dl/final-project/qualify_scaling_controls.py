"""Freeze and execute bounded fitting/selection controls without optimizer updates.

``freeze`` resolves the existing declared rows/groups, records actual pinned
tokenizer encodings and hashes a portable fixture bundle on CPU. ``run`` verifies
that bundle and a sealed implementation snapshot, then uses the existing GPU
lease/hardware checks and phased control helper. It emits raw numerical/scorer
evidence for independent review, never scientific acceptance or fitting jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import torch

import qwen_gates as qg
from prepare_scaling_models import digest_file, write_json
from scaling_control_helpers import (
    FORMS,
    artifacts_unchanged,
    audit_records,
    collator_for,
    load_artifacts,
    numerical_batches,
    resolve_fixture_bundle,
    run_control_forms,
    validate_bundle,
)
from supervised_tasks import load_contract


def checked(path, expected):
    path = Path(path).resolve()
    if digest_file(path) != expected:
        raise ValueError(f"Reviewed input bytes changed: {path}")
    return path


def verify_source(path, expected):
    path = checked(path, expected)
    if path.parent != Path(__file__).resolve().parent:
        raise ValueError("Execute the sealed source snapshot beside its manifest")
    source = json.loads(path.read_text())
    for name, digest in source["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid source manifest path")
        checked(path.parent / relative, digest)
    if (
        Path(__file__).name not in source["files"]
        or "scaling_control_helpers.py" not in source["files"]
    ):
        raise ValueError("Control sources missing from the execution seal")
    return source


def freeze(args, spec):
    numerical = json.loads(args.fixtures.read_text())
    declaration = json.loads(args.task_fixtures.read_text())
    contract = checked(declaration["contract"]["path"], declaration["contract"]["sha256"])
    manifest, pools = load_contract(contract)
    bundle = resolve_fixture_bundle(spec, numerical, declaration, manifest, pools)
    tokenizer = qg.load_tokenizer(spec=spec)
    collator = collator_for(tokenizer, spec)
    batches = numerical_batches(collator, bundle["numerical_examples"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "fixture-bundle.json", bundle)
    with (args.output / "token-audit.jsonl").open("x") as stream:
        count = 0
        maximum = 0
        for row in audit_records(collator, bundle, spec):
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            count += 1
            maximum = max(maximum, len(row["input_ids"]))
    torch.save(batches, args.output / "numerical-batches.pt")
    positions = sum(batch["input_ids"].numel() for batch in batches)
    per_form_bytes = (
        4
        * positions
        * (spec["config"]["vocab_size"] + sum(target["shape"][0] for target in spec["targets"]))
    )
    result = {
        "model_identity_sha256": spec["identity_sha256"],
        "bundle_identity_sha256": bundle["identity_sha256"],
        "bundle_sha256": digest_file(args.output / "fixture-bundle.json"),
        "inputs": {
            "numerical": {
                "path": str(args.fixtures.resolve()),
                "sha256": digest_file(args.fixtures),
            },
            "task_declaration": {
                "path": str(args.task_fixtures.resolve()),
                "sha256": digest_file(args.task_fixtures),
            },
            "contract": declaration["contract"],
        },
        "collator_reported_metadata": collator.tokenization_metadata(),
        "actual_pinned_tokenizer": spec["tokenizer"],
        "audit_continuations": count,
        "maximum_audited_tokens": maximum,
        "numerical_shapes": [list(batch["input_ids"].shape) for batch in batches],
        "numerical_target_counts": [sum(batch["answer_lengths"]) for batch in batches],
        "raw_capture_tensor_bytes_per_form": per_form_bytes,
        "raw_capture_tensor_bytes_all_forms": per_form_bytes * len(FORMS),
        "cpu_peak_admission_estimate_bytes": 64 * 2**30,
        "output_admission_estimate_bytes": 8 * 2**30,
        "optimizer_steps": 0,
        "qualified": False,
    }
    write_json(args.output / "fixture-manifest.json", result)
    for path in args.output.iterdir():
        path.chmod(0o444)
    args.output.chmod(0o555)
    print(json.dumps(result), flush=True)


def run(args, spec):
    if args.bundle is None or args.bundle_sha256 is None:
        raise ValueError("Run requires an explicitly hashed frozen fixture bundle")
    if args.source_manifest is None or args.source_manifest_sha256 is None:
        raise ValueError("Run requires an explicitly hashed sealed source manifest")
    source = verify_source(args.source_manifest, args.source_manifest_sha256)
    bundle = json.loads(checked(args.bundle, args.bundle_sha256).read_text())
    validate_bundle(bundle, spec)
    if args.output.exists():
        raise FileExistsError("Control output must be unique; failed evidence is never overwritten")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output.parent).free < 18 * 2**30:
        raise RuntimeError("Control output needs 8 GiB admission plus a 10 GiB NFS reserve")
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    context = nullcontext()
    device = None
    if args.device.startswith("cuda"):
        if not args.host or not args.gpu_uuid or args.lease_root is None:
            raise ValueError("GPU execution requires reviewed host, UUID and shared lease root")
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise ValueError("Declare the reviewed deterministic CUBLAS_WORKSPACE_CONFIG")
        from supervised_campaign import lease

        device = {"host": args.host, "uuid": args.gpu_uuid}
        context = lease(args.lease_root, device, args.output.name)
    elif args.device != "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("CPU controls require hidden CUDA devices")
    with context:
        hardware = {"device": "cpu"}
        if device is not None:
            from supervised_campaign import hardware as check_hardware

            hardware = check_hardware(device)
        model, tokenizer = qg.load_pretrained(spec=spec)
        model.eval().requires_grad_(False)
        # Reject historical metadata before loading the large CPU factor cache.
        collator_for(tokenizer, spec, require_metadata=True)
        artifacts = load_artifacts(model, spec)
        declaration = {
            "model_manifest": {
                "path": str(args.model_manifest.resolve()),
                "sha256": args.model_manifest_sha256,
                "identity_sha256": spec["identity_sha256"],
            },
            "fixture_bundle": {
                "path": str(args.bundle.resolve()),
                "sha256": args.bundle_sha256,
                "identity_sha256": bundle["identity_sha256"],
            },
            "source_manifest": {
                "path": str(args.source_manifest.resolve()),
                "sha256": args.source_manifest_sha256,
                "heads": {key: value for key, value in source.items() if key != "files"},
            },
            "hardware": hardware,
            "command": sys.argv,
            "python": platform.python_version(),
            "packages": {
                name: version(name) for name in ("torch", "transformers", "peft", "safetensors")
            },
            "forms": list(FORMS),
            "optimizer_steps": 0,
            "initialization_seed": 11,
            "threads": 8,
            "precision": {
                "backbone_execution": "float32",
                "factors": "float32",
                "attention": "eager",
                "tf32": False,
                "comparison_reductions": "CPU float32",
                "dense_reconstruction": "execution-device FP32, one matrix at a time",
            },
            "strict_tolerances": qg.DIAGNOSTIC_TOLERANCES,
            "floor_policy": {
                "source_repeat_and_lora": "exact outputs and task scores",
                "dense_or_factorized_vs_source_relative": 1e-4,
                "factorized_vs_dense_relative": 1e-5,
                "per_example_token_mean_CE": 1e-4,
                "per_group_primary_score": 1e-4,
                "predictions_and_counts": "exact",
                "near_open": "intentional effects; unchanged finite attenuation-only state",
            },
            "accepted_roundoff": False,
            "collect_ce_violations": args.collect_ce_violations,
        }
        try:
            run_control_forms(
                model,
                tokenizer,
                spec,
                artifacts,
                bundle,
                args.output,
                device=args.device,
                declaration=declaration,
                collect_ce_violations=args.collect_ce_violations,
            )
        except BaseException as error:
            args.output.mkdir(parents=True, exist_ok=True)
            write_json(
                args.output / "failure.json",
                {
                    "exception": type(error).__name__,
                    "message": str(error),
                    "original_cpu_factors_unchanged": artifacts_unchanged(artifacts),
                    "optimizer_steps": 0,
                    "accepted_roundoff": False,
                },
            )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run"))
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--model-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--task-fixtures", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--bundle-sha256")
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--source-manifest-sha256")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--lease-root", type=Path)
    parser.add_argument(
        "--collect-ce-violations",
        action="store_true",
        help="Diagnostic-only collection past CE-floor failures; retain failed flags and no acceptance",
    )
    args = parser.parse_args()
    checked(args.model_manifest, args.model_manifest_sha256)
    from model_spec import load_spec

    spec = load_spec(args.model_manifest)
    if args.mode == "freeze":
        if os.environ.get("CUDA_VISIBLE_DEVICES"):
            parser.error("Fixture freezing is CPU-only; hide CUDA devices")
        if args.fixtures is None or args.task_fixtures is None:
            parser.error("Freeze requires the existing numerical and task fixture declarations")
        freeze(args, spec)
    else:
        run(args, spec)


if __name__ == "__main__":
    main()
