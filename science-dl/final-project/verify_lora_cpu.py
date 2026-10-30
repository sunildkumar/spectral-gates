"""Verify rank-one LoRA placement and zero-update behavior on the cached base.

This CPU-only, offline check loads the pinned FP32 checkpoint, compares synthetic
token logits before/after installation, audits all module shapes and trainable
tensors, and exercises an adapter-only round trip. It never loads benchmark
data, computes assessment scores, creates an optimizer or performs an update.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import set_seed

import qwen_gates as qg
from lora_adapters import LoRACheckpoints, backbone_digest, install_lora
from supervised_campaign import write_json


def verify():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Set CUDA_VISIBLE_DEVICES='' for this CPU-only verification")
    model, _ = qg.load_pretrained()
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("CPU model required")
    model.eval()
    inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "use_cache": False}
    with torch.inference_mode():
        original = model(**inputs).logits
    frozen = backbone_digest(model)
    set_seed(11)
    handle = install_lora(model)
    codec = LoRACheckpoints()
    shapes = [
        {"module_path": e["module_path"], "shape": e["shape"]} for e in handle.manifest["targets"]
    ]
    declared = {id(p) for _, p in handle.adapter_parameters()}
    initial_only = declared == {id(p) for p in model.parameters() if p.requires_grad}
    with torch.inference_mode():
        initial = model(**inputs).logits
    snapshot = codec.snapshot(handle)
    handle.restore()
    loaded = codec.load(model, snapshot)
    with torch.inference_mode():
        reloaded = model(**inputs).logits
    report = {
        "model": {"name": qg.MODEL, "revision": qg.REVISION},
        "runtime": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "peft": __import__("peft").__version__,
        },
        "device": "cpu",
        "benchmark_data_loaded": False,
        "optimizer_updates": 0,
        "targets": shapes,
        "adaptation_identity": snapshot["manifest"]["adaptation_identity"],
        "expected_counts": {"lora": 344064, "independent_gates": 86016, "cutoffs": 84},
        "actual_counts": {
            "lora": sum(p.numel() for _, p in loaded.adapter_parameters()),
            "independent_gates": sum(min(e["shape"]) for e in shapes),
            "cutoffs": len(shapes),
        },
        "checks": {
            "all_84_targets": len(shapes) == 84,
            "exact_zero_update_logits": torch.equal(initial, original),
            "exact_reload_logits": torch.equal(reloaded, original),
            "initial_adapter_only_trainability": initial_only and len(declared) == 168,
            "reload_adapter_only_trainability": {
                id(p) for p in model.parameters() if p.requires_grad
            }
            == {id(p) for _, p in loaded.adapter_parameters()},
            "frozen_hash": backbone_digest(model) == frozen,
        },
    }
    loaded.restore()
    report["checks"]["restored_hash"] = backbone_digest(model) == frozen
    report["checks"]["parameter_counts"] = report["actual_counts"] == report["expected_counts"]
    report["passed"] = all(report["checks"].values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify()
    write_json(args.output, report)
    print(json.dumps({"passed": report["passed"], "checks": report["checks"]}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
