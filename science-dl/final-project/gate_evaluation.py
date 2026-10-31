"""Evaluate explicit CounterFact partitions through the original LASER scorer.

Base, one fixed LASER intervention and saved/in-memory gates share row and result
schemas. The validation callable returns scalars to the training runner, which
owns checkpoint selection and resume state. See GATE_EVALUATION.md.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import platform
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import torch

from gate_data import (
    AnswerOnlyCollator,
    load_manifest,
    load_partition,
)
from qwen_gates import MODEL, REVISION, load_gates
from spectral_gating import SpectralLinear

# gate_data adds the vendored source directory before these shared imports.
# isort: split
from intervention_qwen3_counterfact import evaluate as laser_evaluate
from laser.qwen3_laser import Qwen3SVD

EVALUATOR_SOURCE = Path(inspect.getsourcefile(laser_evaluate))
SCHEMA_VERSION = 1
SCORING = {
    "primary": "matches(completion, answer): strip/lower substring",
    "diagnostic": "matches(decoded prompt + completion, answer)",
    "do_sample": False,
    "max_new_tokens": 10,
    "min_new_tokens": 1,
    "add_special_tokens": False,
    "generation_padding": "left, EOS",
    "loss_padding": "right, EOS; crop to real sequence length",
    "answer_loss": "shared answer_nll; summed CE over shifted answer tokens",
    "generation_use_cache": True,
    "loss_use_cache": False,
}


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def content_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def checkpoint_selection_key(metrics, step):
    """Stateless accuracy/loss/earliest-step ordering; the runner owns selection."""
    accuracy = metrics["primary_accuracy"]
    loss = metrics["token_mean_answer_loss"]
    if not math.isfinite(accuracy) or not 0 <= accuracy <= 1 or not math.isfinite(loss):
        raise ValueError("Selection requires finite accuracy in [0, 1] and finite loss")
    if type(step) is not int or step < 0:
        raise ValueError("Optimizer step must be a nonnegative integer")
    return -accuracy, loss, step


def load_pretrained(*, allow_download=False):
    """Verify immutable cached paths before loading the baseline FP32/eager pair."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils.hub import cached_file, extract_commit_hash

    options = {"revision": REVISION, "local_files_only": not allow_download}
    for filename in ("config.json", "tokenizer_config.json"):
        resolved = cached_file(MODEL, filename, **options)
        if extract_commit_hash(resolved, None) != REVISION:
            raise ValueError(f"Resolved {filename} does not match immutable revision")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True, **options)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager", **options
    )
    # Preserve verified provenance when a Transformers version omits these markers.
    model.config._commit_hash = REVISION
    tokenizer.init_kwargs["_commit_hash"] = REVISION
    return model, tokenizer


def _validate_identity(model, tokenizer, manifest):
    from transformers.utils.hub import extract_commit_hash

    expected = {"name": MODEL, "revision": REVISION, "tokenizer_revision": REVISION}
    if manifest["model"] != expected:
        raise ValueError("Manifest model/tokenizer identity or revision mismatch")
    config = model.config
    if (
        config._name_or_path != MODEL
        or config._commit_hash != REVISION
        or config.model_type != "qwen3"
        or config._attn_implementation != "eager"
    ):
        raise ValueError("Evaluation requires the pinned Qwen FP32/eager checkpoint")
    tokenizer_revision = tokenizer.init_kwargs.get("_commit_hash")
    if tokenizer_revision is None:
        # Some Transformers versions omit the commit marker but retain the
        # actual resolved immutable vocabulary paths in the tokenizer settings.
        revisions = {
            extract_commit_hash(tokenizer.init_kwargs[name], None)
            for name in ("vocab_file", "merges_file", "tokenizer_file")
            if tokenizer.init_kwargs.get(name) is not None
        }
        if revisions == {REVISION}:
            tokenizer_revision = REVISION
    if (
        tokenizer.name_or_path != MODEL
        or tokenizer_revision != REVISION
        or tokenizer.eos_token_id is None
    ):
        raise ValueError("Tokenizer must carry the verified immutable revision")
    tensors = list(model.parameters()) + list(model.buffers())
    if not tensors or any(
        t.is_complex() or (t.is_floating_point() and t.dtype != torch.float32) for t in tensors
    ):
        raise ValueError("Evaluation requires uniformly FP32 parameters and buffers")
    if len({t.device for t in tensors}) != 1:
        raise ValueError("Evaluation supports one device only")
    if next(model.parameters()).is_cuda and (
        torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
    ):
        raise ValueError("Disable TF32 for LASER parity")


@contextmanager
def _intervention(model, *, method, laser, checkpoint, handle):
    """Apply only the requested intervention, restoring owned edits on every exit."""
    has_gates = any(isinstance(m, SpectralLinear) for m in model.modules())
    if method == "base":
        if laser is not None or checkpoint is not None or handle is not None or has_gates:
            raise ValueError("Base evaluation requires an unmodified model and no intervention")
        yield {"kind": "base"}
    elif method == "laser":
        if laser is None or checkpoint is not None or handle is not None or has_gates:
            raise ValueError("LASER requires one explicit configuration on an unmodified model")
        if set(laser) != {"layer", "projection", "fraction"}:
            raise ValueError("LASER configuration requires layer, projection, fraction")
        if (
            type(laser["layer"]) is not int
            or isinstance(laser["fraction"], bool)
            or not isinstance(laser["fraction"], (int, float))
            or not math.isfinite(laser["fraction"])
            or not 0 < laser["fraction"] <= 1
        ):
            raise ValueError("Invalid LASER layer or fraction")
        adapter = Qwen3SVD(model, laser["layer"], laser["projection"])
        with adapter.candidate(laser["fraction"]) as rank:
            yield {
                "kind": "laser",
                **laser,
                "matrix": adapter.name,
                "retained_rank": rank,
                "svd_driver": adapter.driver,
                "svd_relative_error": adapter.relative_error,
                "svd_seconds": adapter.seconds,
                "selection_provenance": "caller-specified fixed intervention; no search",
            }
    elif method == "learned":
        if laser is not None or (checkpoint is None) == (handle is None):
            raise ValueError("Learned evaluation requires exactly one checkpoint or active handle")
        owned = None
        try:
            artifact = None
            if checkpoint is not None:
                path = Path(checkpoint)
                if path.is_dir():
                    path = path / "gates.pt"
                artifact = {"file": str(path.resolve()), "sha256": file_digest(path)}
                owned = handle = load_gates(
                    model, torch.load(path, weights_only=True, map_location="cpu")
                )
            if handle.model is not model:
                raise ValueError("Gate handle does not own the evaluated model")
            summaries = {}
            with torch.no_grad():
                for path, module in handle.gated_modules().items():
                    gates = module.gates
                    summary = {
                        "formulation": module.formulation,
                        "components": gates.numel(),
                        "minimum": gates.min().item(),
                        "maximum": gates.max().item(),
                        "mean": gates.mean().item(),
                        "sum": gates.sum().item(),
                    }
                    if module.formulation == "cutoff":
                        summary.update(
                            cutoff=module.cutoff.item(), temperature=module.temperature.item()
                        )
                    summaries[path] = summary
            yield {
                "kind": "learned",
                "checkpoint": artifact,
                "target_manifest": handle.manifest,
                "gate_state_sha256": {
                    name: hashlib.sha256(
                        parameter.detach().cpu().contiguous().numpy().tobytes()
                    ).hexdigest()
                    for name, parameter in handle.gate_parameters()
                },
                "gate_summaries": summaries,
            }
        finally:
            if owned is not None:
                owned.restore()
    else:
        raise ValueError(f"Unknown method: {method}")


def evaluate_partition(
    model,
    tokenizer,
    *,
    manifest_path,
    dataset_path,
    partition,
    output_dir,
    method,
    laser=None,
    checkpoint=None,
    handle=None,
    batch_size=1,
    max_length=2048,
    limit=None,
    allow_test=False,
):
    """Evaluate an exact named partition (or its explicitly recorded first N IDs).

    No caller-supplied example list can bypass dataset/manifest validation. Test
    requires a separate explicit opt-in. The scorer releases full-vocabulary
    logits each batch; this function returns only JSON-compatible rows/scalars.
    """
    if partition == "test" and not allow_test:
        raise ValueError("Test evaluation requires explicit allow_test=True")
    if allow_test and partition != "test":
        raise ValueError("allow_test is only valid for the test partition")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    examples = load_partition(manifest_path, dataset_path, partition)
    manifest = load_manifest(manifest_path)
    _validate_identity(model, tokenizer, manifest)
    available = len(examples)
    if limit is not None:
        if limit > available:
            raise ValueError("Requested limit exceeds partition size")
        examples = examples[:limit]
    if not examples:
        raise ValueError("Cannot evaluate an empty partition")
    collator = AnswerOnlyCollator(tokenizer, max_length=max_length, revision=REVISION)
    context = getattr(model.config, "max_position_embeddings", max_length)
    for example in examples:
        prompt, _, _ = collator.encode(example)
        if len(prompt) + SCORING["max_new_tokens"] > context:
            raise ValueError(f"Generation exceeds model context: {example['example_id']}")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    modes = [(module, module.training) for module in model.modules()]
    try:
        with _intervention(
            model, method=method, laser=laser, checkpoint=checkpoint, handle=handle
        ) as intervention:
            model.eval()
            metrics = laser_evaluate(
                model, tokenizer, examples, destination / "examples.jsonl", batch_size
            )
            rows = [
                json.loads(line)
                for line in (destination / "examples.jsonl").read_text().splitlines()
            ]
            if [row["example_id"] for row in rows] != [ex["example_id"] for ex in examples]:
                raise RuntimeError("Scorer returned different example IDs/order")
            metrics["answer_tokens"] = sum(row["answer_tokens"] for row in rows)
            metrics["correct_count"] = sum(row["correct"] for row in rows)
            metrics["coverage"] = len(rows) / available
            metrics["primary_accuracy"] = metrics["accuracy"]
            metrics["token_mean_answer_loss"] = metrics["answer_cross_entropy_token_mean"]
            checkpoint_selection_key(metrics, 0)  # Reject nonfinite primary loss/accuracy.
            if any(not math.isfinite(row["answer_nll"]) for row in rows):
                raise ValueError("Nonfinite answer loss")
            metadata = {
                "model": manifest["model"],
                "intervention": intervention,
                "dataset_sha256": manifest["dataset"]["sha256"],
                "manifest_sha256": file_digest(manifest_path),
                "partition": partition,
                "partition_examples": available,
                "limit": limit,
                "example_ids": [row["example_id"] for row in rows],
                "example_ids_sha256": content_digest([row["example_id"] for row in rows]),
                "scoring": SCORING,
                "evaluator_sha256": file_digest(EVALUATOR_SOURCE),
                "evaluation_entry_sha256": file_digest(__file__),
                "tokenization": collator.tokenization_metadata(),
                "batch_size": batch_size,
                "numerics": {
                    "dtype": "float32",
                    "attention": "eager",
                    "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                    "tf32_cudnn": torch.backends.cudnn.allow_tf32,
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                    "device": str(next(model.parameters()).device),
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                },
                "software": {
                    name: version(name)
                    for name in ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")
                }
                | {"python": platform.python_version(), "cuda_runtime": torch.version.cuda},
                "test_evaluated": partition == "test",
            }
            result = {"schema_version": SCHEMA_VERSION, "metadata": metadata, "metrics": metrics}
            write_json(destination / "result.json", result)
            return result | {"rows": rows}
    finally:
        for module, training in modes:
            module.training = training


class ValidationEvaluator:
    """Ticket-008 hook: callable(model, optimizer_step) -> finite scalar metrics.

    Uses only validation. Construction never evaluates, selects, or saves a
    checkpoint. Supply the current active handle, including after trainer resume.
    """

    def __init__(self, tokenizer, *, handle, manifest_path, dataset_path, output_dir, **settings):
        if set(settings) - {"batch_size", "max_length", "limit"}:
            raise ValueError("Validation accepts only batch_size, max_length, limit settings")
        self.tokenizer = tokenizer
        self.handle = handle
        self.manifest_path = manifest_path
        self.dataset_path = dataset_path
        self.output_dir = Path(output_dir)
        self.settings = settings

    def __call__(self, model, optimizer_step):
        checkpoint_selection_key(
            {"primary_accuracy": 0, "token_mean_answer_loss": 0}, optimizer_step
        )
        handle = self.handle() if callable(self.handle) else self.handle
        step_dir = self.output_dir / f"step-{optimizer_step}"
        step_dir.mkdir(parents=True, exist_ok=True)
        attempt = 0
        destination = step_dir / f"attempt-{attempt:03d}"
        while destination.exists():
            attempt += 1
            destination = step_dir / f"attempt-{attempt:03d}"
        result = evaluate_partition(
            model,
            self.tokenizer,
            manifest_path=self.manifest_path,
            dataset_path=self.dataset_path,
            partition="validation",
            output_dir=destination,
            method="learned",
            handle=handle,
            **self.settings,
        )
        self.last_result_path = destination / "result.json"
        return result["metrics"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("evaluate", "test"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--partition", choices=("fitting", "diagnostics", "validation", "test"), required=True
    )
    parser.add_argument("--method", choices=("base", "laser", "learned"), required=True)
    parser.add_argument("--layer", type=int)
    parser.add_argument("--projection", choices=("gate_proj", "up_proj", "down_proj"))
    parser.add_argument("--fraction", type=float)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args(argv)
    if (args.command == "test") != (args.partition == "test"):
        parser.error("Test partition requires the separate test command")
    laser = None
    if args.method == "laser":
        if any(value is None for value in (args.layer, args.projection, args.fraction)):
            parser.error("LASER requires --layer, --projection, --fraction")
        laser = {"layer": args.layer, "projection": args.projection, "fraction": args.fraction}
    elif any(value is not None for value in (args.layer, args.projection, args.fraction)):
        parser.error("LASER arguments require --method laser")
    if (args.method == "learned") != (args.checkpoint is not None):
        parser.error("--method learned requires --checkpoint; other methods reject it")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("Expose physical GPU 0 only: CUDA_VISIBLE_DEVICES=0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Exactly one visible CUDA device is required")
    model, tokenizer = load_pretrained(allow_download=args.allow_download)
    model.to("cuda:0").eval().requires_grad_(False)
    result = evaluate_partition(
        model,
        tokenizer,
        manifest_path=args.manifest,
        dataset_path=args.dataset,
        partition=args.partition,
        output_dir=args.output,
        method=args.method,
        laser=laser,
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        max_length=args.max_length,
        limit=args.limit,
        allow_test=args.command == "test",
    )
    print(json.dumps(result["metrics"], allow_nan=False))


if __name__ == "__main__":
    main()
