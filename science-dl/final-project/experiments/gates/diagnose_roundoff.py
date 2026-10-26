"""Measure how SVD precision affects Qwen reconstruction, answer loss and predictions.

Compare original layer-27 gate_proj with dense and factorized reconstructions
from CUDA gesvd in FP32 and FP64. All model forwards remain FP32; higher precision
is a diagnostic, not a change to the training procedure. Use existing CounterFact
diagnostic examples, report the original elementwise checks and token predictions,
and verify frozen state and checkpoint roundtrips. No optimization or generation
evaluation is performed. Requires physical GPU 0 alone; see the verification report.
"""

import argparse
import hashlib
import io
import json
import os
import signal
import sys
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

STARTED = time.monotonic()
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

import qwen_gates as qg
from gate_data import AnswerOnlyCollator, answer_loss, load_partition
from spectral_gating import SpectralLinear


def prediction_metrics(actual, reference, batch):
    """Compare teacher-forced answer predictions and NLL at the collator's causal shift."""
    loss = answer_loss(actual, batch)
    base = answer_loss(reference, batch)
    answer_mask = batch["labels"][:, 1:].ne(-100)
    current = actual[:, :-1][answer_mask]
    original = reference[:, :-1][answer_mask]
    top = original.topk(2, dim=-1)
    changed = current.argmax(-1).ne(original.argmax(-1))
    valid = batch["attention_mask"].bool()
    delta = actual[valid].double() - reference[valid].double()
    return {
        "answer_nll": loss["per_example_sum"].tolist(),
        "reference_answer_nll": base["per_example_sum"].tolist(),
        "answer_tokens": int(loss["answer_lengths"].sum()),
        "answer_argmax_changes": int(changed.sum()),
        "minimum_reference_answer_margin": float((top.values[:, 0] - top.values[:, 1]).min()),
        "valid_argmax_changes": int(actual[valid].argmax(-1).ne(reference[valid].argmax(-1)).sum()),
        "valid_max_abs": float(delta.abs().max()),
        "valid_squared_error": float(delta.square().sum()),
        "reference_valid_squared_norm": float(reference[valid].double().square().sum()),
    }


def frozen_digest(model):
    """Fingerprint all model tensors without retaining another backbone copy."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(qg._digest(value).encode())
    return digest.hexdigest()


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("Expose only assigned physical GPU 0: CUDA_VISIBLE_DEVICES=0")
    if args.output.exists():
        raise ValueError("Use a new output directory")
    args.output.mkdir(parents=True)
    report = {
        "status": "running",
        "model": qg.MODEL,
        "revision": qg.REVISION,
        "physical_gpu": 0,
        "device": "cuda:0",
        "target": "model.layers.27.mlp.gate_proj",
        "model_dtype": "float32",
        "svd_driver": "gesvd",
        "seed": 11,
        "max_seconds": 600,
        "forward_calls": 0,
        "optimizer_updates": 0,
        "software": {name: version(name) for name in ("torch", "transformers", "accelerate")},
        "source_sha256": {
            str(path.name): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(qg.__file__), Path("spectral_gating.py"))
        },
        "variants": {},
    }

    def check():
        if time.monotonic() - STARTED >= 600:
            raise TimeoutError("600-second diagnostic budget exhausted")

    def stop(_signum, _frame):
        raise TimeoutError("Outer diagnostic timeout")

    def save():
        report["elapsed_seconds"] = time.monotonic() - STARTED
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    signal.signal(signal.SIGTERM, stop)
    model = original = None
    path = report["target"]
    try:
        torch.manual_seed(11)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        examples = load_partition(args.manifest, args.dataset, "diagnostics")[:16]
        if len(examples) != 16:
            raise ValueError("Expected the fixed first 16 diagnostic examples")
        report["example_ids"] = [row["example_id"] for row in examples]
        report["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        model, tokenizer = qg.load_pretrained()
        check()
        model = model.to("cuda:0").eval().requires_grad_(False)
        before = frozen_digest(model)
        original = model.get_submodule(path)
        weight = original.weight.detach()
        report["source_weight_sha256"] = qg._digest(weight)
        old = json.loads(args.previous_report.read_text())
        source = old["factor_manifest"]["targets"][0]["provenance"]
        if report["source_weight_sha256"] != source["source_weight_sha256"]:
            raise ValueError("Source matrix differs from the failed diagnostic")
        collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=64)
        right = collator(examples[:2])
        cases = {
            "right": {key: right[key] for key in ("input_ids", "attention_mask")},
            "ordinary": {
                key: right[key][:1, : int(right["attention_mask"][0].sum())]
                for key in ("input_ids", "attention_mask")
            },
        }
        left = {key: torch.zeros_like(value) for key, value in cases["right"].items()}
        for row in range(2):
            length = int(right["attention_mask"][row].sum())
            for key, value in left.items():
                value[row, -length:] = right[key][row, :length]
        cases["left"] = left
        if (
            cases["ordinary"]["input_ids"].tolist() != old["input_ids"]
            or cases["ordinary"]["attention_mask"].tolist() != old["attention_mask"]
        ):
            raise ValueError("Tokenized ordinary input differs from the original diagnostic")
        batches = [collator(examples[start : start + 4]) for start in range(0, 16, 4)]
        report["inputs"] = {
            name: {k: v.tolist() for k, v in case.items()} for name, case in cases.items()
        }

        def forward(inputs):
            check()
            if report["forward_calls"] >= 45:
                raise RuntimeError("45-forward diagnostic budget exhausted")
            report["forward_calls"] += 1
            observed = {}
            hook = model.get_submodule(path).register_forward_hook(
                lambda _module, _args, output: observed.update(projection=output.detach().cpu())
            )
            try:
                with torch.inference_mode():
                    logits = model(
                        **{key: value.to("cuda:0") for key, value in inputs.items()},
                        use_cache=False,
                    ).logits.cpu()
            finally:
                hook.remove()
            check()
            return logits, observed["projection"]

        def inputs(batch):
            return {key: batch[key] for key in ("input_ids", "attention_mask")}

        reference_cases = {name: forward(case) for name, case in cases.items()}
        reference_batches = [forward(inputs(batch))[0] for batch in batches]
        report["reference_repeat_exact"] = all(
            torch.equal(forward(case)[0], reference_cases[name][0]) for name, case in cases.items()
        )
        if not report["reference_repeat_exact"]:
            raise RuntimeError("Original-model forwards are not repeatable")

        handle = qg.apply_gates(
            model, [qg.GateTarget(27, "gate_proj", "independent", initial_gates=0.8)]
        )
        factor32 = handle.gated_modules()[path]
        report["original_factor_hashes_reproduced"] = (
            handle.manifest["targets"][0]["provenance"]["factor_sha256"] == source["factor_sha256"]
        )
        handle.restore()
        frozen_factors = factor32.checkpoint()
        buffer = io.BytesIO()
        torch.save(frozen_factors, buffer)
        buffer.seek(0)
        restored = SpectralLinear.from_checkpoint(torch.load(buffer, weights_only=True))
        report["factor_checkpoint_exact"] = all(
            torch.equal(value, restored.state_dict()[name])
            for name, value in factor32.state_dict().items()
        )
        if not report["factor_checkpoint_exact"]:
            raise RuntimeError("Factor checkpoint changed tensor values")
        check()
        with torch.no_grad():
            u64, s64, vh64 = torch.linalg.svd(weight.double(), full_matrices=False, driver="gesvd")
            factor64 = SpectralLinear.from_factors(
                u64.float(),
                s64.float(),
                vh64.float(),
                bias=original.bias,
                formulation="independent",
                initial_gates=0.8,
            )

            def dense(value):
                layer = nn.Linear(
                    weight.shape[1],
                    weight.shape[0],
                    bias=original.bias is not None,
                    device="cuda:0",
                    dtype=torch.float32,
                )
                layer.weight.copy_(value.float())
                if original.bias is not None:
                    layer.bias.copy_(original.bias)
                return layer.requires_grad_(False)

            with factor32.all_open(), factor64.all_open():
                variants = {
                    "svd32_dense": dense(factor32.effective_weight()),
                    "svd32_factorized": factor32,
                    "svd64_factors32_dense": dense(factor64.effective_weight()),
                    "svd64_factors32_factorized": factor64,
                    "svd64_reconstruct64_weight32": dense((u64 * s64) @ vh64),
                }
            weights = {
                "svd32_reconstruct64": (factor32.U.double() * factor32.s.double())
                @ factor32.Vh.double(),
                "svd64_reconstruct64": (u64 * s64) @ vh64,
                "svd64_factors32_reconstruct64": (factor64.U.double() * factor64.s.double())
                @ factor64.Vh.double(),
            }
            report["precision_weight_errors"] = {
                name: float((value - weight.double()).norm() / weight.double().norm())
                for name, value in weights.items()
            }
        save()
        for name, module in variants.items():
            check()
            if any(
                value.is_floating_point() and value.dtype != torch.float32
                for value in module.state_dict().values()
            ):
                raise ValueError("Diagnostic model module must remain FP32")
            qg._replace_module(model, path, module)
            try:
                with module.all_open() if isinstance(module, SpectralLinear) else nullcontext():
                    effective = (
                        module.effective_weight()
                        if isinstance(module, SpectralLinear)
                        else module.weight
                    )
                    result = {
                        "weight_relative_error": float(
                            (effective.double() - weight.double()).norm() / weight.double().norm()
                        ),
                        "cases": {},
                    }
                    for case_name, case in cases.items():
                        logits, projection = forward(case)
                        base_logits, base_projection = reference_cases[case_name]
                        mask = case["attention_mask"]
                        result["cases"][case_name] = {
                            "all_logits": qg._output_comparison(logits, base_logits, None),
                            "valid_logits": qg._output_comparison(logits, base_logits, mask),
                            "projection": qg._output_comparison(projection, base_projection, None),
                        }
                    records = [
                        prediction_metrics(forward(inputs(batch))[0], reference, batch)
                        for batch, reference in zip(batches, reference_batches, strict=True)
                    ]
                    losses = [x for record in records for x in record["answer_nll"]]
                    base_losses = [x for record in records for x in record["reference_answer_nll"]]
                    tokens = sum(record["answer_tokens"] for record in records)
                    result["impact"] = {
                        "answer_nll_delta": [
                            a - b for a, b in zip(losses, base_losses, strict=True)
                        ],
                        "token_mean_nll": sum(losses) / tokens,
                        "reference_token_mean_nll": sum(base_losses) / tokens,
                        "answer_tokens": tokens,
                        "answer_argmax_changes": sum(
                            record["answer_argmax_changes"] for record in records
                        ),
                        "valid_argmax_changes": sum(
                            record["valid_argmax_changes"] for record in records
                        ),
                        "minimum_reference_answer_margin": min(
                            record["minimum_reference_answer_margin"] for record in records
                        ),
                        "valid_max_abs": max(record["valid_max_abs"] for record in records),
                        "valid_relative_l2": (
                            sum(record["valid_squared_error"] for record in records)
                            / sum(record["reference_valid_squared_norm"] for record in records)
                        )
                        ** 0.5,
                    }
                    report["variants"][name] = result
                    save()
            finally:
                qg._replace_module(model, path, original)
        report["frozen_model_unchanged"] = before == frozen_digest(model)
        report["factors_unchanged"] = all(
            torch.equal(value, factor32.state_dict()[name])
            for name, value in frozen_factors["state_dict"].items()
        )
        report["original_module_restored"] = model.get_submodule(path) is original
        if not (report["frozen_model_unchanged"] and report["factors_unchanged"]):
            raise RuntimeError("Frozen state changed")
        report["status"] = "completed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if model is not None and original is not None:
            qg._replace_module(model, path, original)
        if torch.cuda.is_initialized():
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--previous-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
