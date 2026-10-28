"""Measure document-isolated next-token CE with exact token-weighted aggregation.

The prepared FineWeb chunks supply unshifted labels and positional masks. This
evaluator shifts logits/labels once, retains each chunk's CE sum and target count,
and verifies full ordered coverage. The callable accepts a caller-owned model
and optional learned-gate handle for reuse by training diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F

from fineweb_lm import NextTokenCollator, load_prepared
from gate_evaluation import (
    _intervention,
    _validate_identity,
    content_digest,
    file_digest,
    write_json,
)
from suite_scoring import MODEL_IDENTITY
from validation_monitor import preserve_evaluation_state


def causal_chunk_sums(logits, labels):
    """Return each chunk's FP64-accumulated sum of FP32 token CE and target count."""
    shifted = labels[:, 1:]
    losses = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        shifted.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(shifted.shape)
    counts = (shifted != -100).sum(dim=1)
    sums = losses.double().sum(dim=1)
    if bool((counts <= 0).any()) or not bool(torch.isfinite(sums).all()):
        raise ValueError("Nonfinite loss or empty target chunk")
    return sums, counts


@torch.inference_mode()
def check_lm_prefix(model, dataset):
    """Compare explicit shifted CE to the model's native causal loss and repeat."""
    rows = [dataset[i] for i in range(min(3, len(dataset)))]
    collator = NextTokenCollator(dataset.manifest["tokenization"]["pad_token_id"])
    batch = collator(rows)
    device = next(model.parameters()).device
    inputs = {key: batch[key].to(device) for key in ("input_ids", "attention_mask", "labels")}
    with preserve_evaluation_state(model):
        native = model(**inputs, use_cache=False)
        sums, counts = causal_chunk_sums(native.logits, inputs["labels"])
        native_loss = float(native.loss)
        del native
        repeat = model(**inputs, use_cache=False)
        repeat_sums, repeat_counts = causal_chunk_sums(repeat.logits, inputs["labels"])
    explicit_loss = float(sums.sum() / counts.sum())
    error = abs(native_loss - explicit_loss)
    exact = torch.equal(sums, repeat_sums) and torch.equal(counts, repeat_counts)
    if error > 1e-5 or not exact:
        raise ValueError("Native causal CE or deterministic LM prefix comparison failed")
    return {
        "example_ids": [row["example_id"] for row in rows],
        "valid_targets": counts.tolist(),
        "nll_sums": sums.tolist(),
        "native_token_mean_ce": native_loss,
        "explicit_token_mean_ce": explicit_loss,
        "absolute_error": error,
        "tolerance": 1e-5,
        "exact_repeat": exact,
    }


@torch.inference_mode()
def score_lm(model, dataset, *, batch_size=4, output):
    """Write all chunk sums/counts; preserve caller modes and RNG on every exit."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    collator = NextTokenCollator(dataset.manifest["tokenization"]["pad_token_id"])
    device = next(model.parameters()).device
    ids, sums, counts, groups = [], [], [], set()
    with Path(output).open("x") as stream, preserve_evaluation_state(model):
        for start in range(0, len(dataset), batch_size):
            rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            batch = collator(rows)
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                use_cache=False,
            ).logits
            chunk_sums, chunk_counts = causal_chunk_sums(logits, batch["labels"].to(device))
            del logits
            if int(chunk_counts.sum()) != int(batch["valid_token_count"]):
                raise ValueError("Collator target count changed")
            for row, nll, count in zip(
                rows, chunk_sums.tolist(), chunk_counts.tolist(), strict=True
            ):
                if count != row["valid_token_count"]:
                    raise ValueError("Chunk target coverage changed")
                record = {
                    "example_id": row["example_id"],
                    "group_id": row["group_id"],
                    "document_index": row["document_index"],
                    "document_offset": row["document_offset"],
                    "input_tokens": len(row["input_ids"]),
                    "nll_sum": nll,
                    "valid_targets": count,
                }
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                ids.append(row["example_id"])
                sums.append(nll)
                counts.append(count)
                groups.add(row["group_id"])
            if start % (batch_size * 100) == 0:
                print(f"LM chunks {start + len(rows)}/{len(dataset)}", flush=True)
    totals = dataset.manifest["totals"][dataset.partition]
    if (
        len(ids) != totals["chunks"]
        or len(set(ids)) != len(ids)
        or len(groups) != totals["documents"]
        or sum(counts) != totals["targets"]
    ):
        raise ValueError("Full LM coverage/count failed")
    nll, count = math.fsum(sums), sum(counts)
    loss = nll / count
    return {
        "chunks": len(ids),
        "documents": len(groups),
        "valid_targets": count,
        "nll_sum": nll,
        "token_mean_ce": loss,
        "perplexity": math.exp(loss) if loss <= math.log(sys.float_info.max) else None,
        "ordered_ids_sha256": content_digest(ids),
        "coverage": 1.0,
    }


def evaluate_lm(
    model,
    tokenizer,
    *,
    prepared,
    output_dir,
    batch_size=4,
    method="base",
    handle=None,
    laser=None,
    checkpoint=None,
):
    """Validate inputs and evaluate every held-out target for base or gated models."""
    _validate_identity(model, tokenizer, {"model": MODEL_IDENTITY})
    dataset = load_prepared(prepared, partition="validation")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    cuda = next(model.parameters()).is_cuda
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.monotonic()
    with _intervention(
        model, method=method, handle=handle, laser=laser, checkpoint=checkpoint
    ) as intervention:
        metrics = score_lm(model, dataset, batch_size=batch_size, output=output / "chunks.jsonl")
    if cuda:
        torch.cuda.synchronize()
    result = {
        "schema_version": 1,
        "metadata": {
            "model": MODEL_IDENTITY,
            "intervention": intervention,
            "prepared_manifest": str(Path(prepared).resolve() / "manifest.json"),
            "prepared_manifest_sha256": file_digest(Path(prepared) / "manifest.json"),
            "partition": "validation",
            "batch_size": batch_size,
            "tokenization": dataset.manifest["tokenization"],
            "implementation_sha256": file_digest(__file__),
            "collator_sha256": file_digest(Path(__file__).parent / "fineweb_lm.py"),
            "loss": "FP32 causal token CE, shift once; FP64 chunk sums; math.fsum aggregation",
            "numerics": {
                "dtype": "float32",
                "attention": "eager",
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "tf32_cudnn": torch.backends.cudnn.allow_tf32,
                "device": str(next(model.parameters()).device),
            },
            "software": {name: version(name) for name in ("torch", "transformers", "numpy")}
            | {"python": platform.python_version(), "cuda": torch.version.cuda},
        },
        "metrics": metrics,
        "cost": {
            "elapsed_seconds": time.monotonic() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None,
        },
    }
    write_json(output / "result.json", result)
    return result


def main():
    from base_evaluation import initialize_model, read_suite, state_digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    suite = read_suite(args.suite)
    manifest = Path(suite["fineweb"]["prepared_manifest"])
    if file_digest(manifest) != suite["fineweb"]["prepared_manifest_sha256"]:
        raise ValueError("Frozen LM manifest changed")
    model, tokenizer = initialize_model()
    before = state_digest(model)
    dataset = load_prepared(manifest.parent, partition="validation")
    prefix = check_lm_prefix(model, dataset)
    result = evaluate_lm(
        model,
        tokenizer,
        prepared=manifest.parent,
        output_dir=args.output,
        batch_size=args.batch_size,
    )
    after = state_digest(model)
    if before != after:
        raise ValueError("LM evaluation changed base model")
    write_json(args.output / "prefix-verification.json", prefix)
    write_json(
        args.output / "integrity.json",
        {
            "suite_sha256": file_digest(args.suite),
            "original_model_state_sha256": before,
            "final_model_state_sha256": after,
            "model_unchanged": True,
        },
    )
    print(json.dumps(result["metrics"]), flush=True)


if __name__ == "__main__":
    main()
