"""Prepare shared original factors and measure all-MLP feasibility before fitting.

Reuse known single-matrix factors verbatim, decompose only missing matrices with
the shared FP32 CUDA gesvd implementation, then profile full-stack backward and
generation. Fixed fitting diagnostics compare initialization perturbations and
retain source/dense/factorized numerical controls before either optimizer runs.
"""

import argparse
import json
import math
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from combine_interventions import compare_rows, diagnostic_score, numerical_controls
from full_fitting import (
    data_identity,
    install_configured,
    runtime,
    source_hashes,
    write_json,
)

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, load_manifest
from gate_training import AnswerCrossEntropy
from qwen_recovery import frozen_digest
from task_learning import MANIFEST


def require_disk(root, minimum_gib=18):
    available = shutil.disk_usage(root).free
    if available < minimum_gib * 2**30:
        raise RuntimeError(f"Only {available / 2**30:.2f} GiB free; need {minimum_gib} GiB")
    return {"free_bytes": available, "required_bytes": minimum_gib * 2**30}


def snapshot(destination, additional_sources=()):
    """Copy the actual executable sources without altering historical snapshots."""
    project = Path(qg.__file__).parent
    hashes = source_hashes()
    hashes[str(Path(__file__).relative_to(project))] = ge.file_digest(__file__)
    for relative in additional_sources:
        hashes[relative] = ge.file_digest(project / relative)
    destination.mkdir(parents=True, exist_ok=False)
    for relative, digest in hashes.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project / relative, target)
        if ge.file_digest(target) != digest:
            raise RuntimeError("Executed-source snapshot digest mismatch")
    write_json(destination / "source-manifest.json", hashes)
    return hashes


def initialization_diagnostics(handle, tokenizer, examples, output):
    """Compare finite near-open starts using only the fixed fitting diagnostics."""
    model, modules = handle.model, handle.gated_modules()
    collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
    objective = AnswerCrossEntropy()
    records = {}
    reference_rows = [
        json.loads(line) for line in (output / "open-source.jsonl").read_text().splitlines()
    ]
    for value in (0.99, 0.999):
        with torch.no_grad():
            for module in modules.values():
                module.gate_logits.fill_(math.log(value / (1 - value)))
        score, rows = diagnostic_score(model, tokenizer, examples, output, f"initial-{value}")
        model.zero_grad(set_to_none=True)
        total_tokens = sum(collator([example])["answer_lengths"][0] for example in examples)
        for start in range(0, len(examples), 4):
            batch = collator(examples[start : start + 4])
            live = {
                key: tensor.to("cuda:0") if torch.is_tensor(tensor) else tensor
                for key, tensor in batch.items()
            }
            (objective.loss_sum(model, live) / total_tokens).backward()
        gradients = {
            path: float(module.gate_logits.grad.norm()) for path, module in modules.items()
        }
        if not all(math.isfinite(norm) for norm in gradients.values()):
            raise RuntimeError("Nonfinite initialization gradient")
        differences = []
        with torch.no_grad():
            for example in examples:
                batch = collator([example])
                live = AnswerOnlyCollator.model_inputs(batch)
                live.pop("labels")
                live = {key: value.to("cuda:0") for key, value in live.items()}
                initial = model(**live, use_cache=False).logits
                try:
                    for path, module in handle.originals.items():
                        qg._replace_module(model, path, module)
                    source = model(**live, use_cache=False).logits
                finally:
                    for path, module in modules.items():
                        qg._replace_module(model, path, module)
                differences.append(qg._output_comparison(initial, source, live["attention_mask"]))
        records[str(value)] = {
            "score": score,
            "effects": compare_rows(rows, reference_rows),
            "gradient_norms": gradients,
            "gradient_norm": math.sqrt(sum(norm**2 for norm in gradients.values())),
            "logit_comparisons": differences,
            "relative_weight_perturbation_each_target": 1 - value,
        }
        model.zero_grad(set_to_none=True)
    source_ce = sum(row["answer_nll"] for row in reference_rows) / sum(
        row["answer_tokens"] for row in reference_rows
    )
    ce99 = records["0.99"]["score"]["metrics"]["answer_cross_entropy_token_mean"]
    ce999 = records["0.999"]["score"]["metrics"]["answer_cross_entropy_token_mean"]
    chosen = 0.999 if ce99 - source_ce > 0.1 and ce999 < ce99 else 0.99
    return {
        "source_CE": source_ce,
        "candidates": records,
        "chosen": chosen,
        "decision_rule": "Prefer .99 unless diagnostic CE exceeds base by >.1 nat and .999 is better",
        "selection_partition": "fixed fitting diagnostics; no validation access",
    }


def profile(handle, tokenizer, examples, output):
    """Measure worst-length fitting backward and generation without optimizer updates."""
    model = handle.model
    collator = AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048)
    ordered = sorted(
        examples,
        key=lambda row: sum(len(x) for x in collator.encode(row)[:2]),
        reverse=True,
    )
    records = []
    for microbatch in (8, 4, 2, 1):
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            batch = collator(ordered[:microbatch])
            live = {
                key: value.to("cuda:0") if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            loss = AnswerCrossEntropy().loss_sum(model, live) / sum(batch["answer_lengths"])
            loss.backward()
            torch.cuda.synchronize()
            gradients = {
                path: float(module.gate_logits.grad.norm())
                for path, module in handle.gated_modules().items()
            }
            if not all(math.isfinite(value) for value in gradients.values()):
                raise RuntimeError("Nonfinite gate gradient in all-target profile")
            records.append(
                {
                    "microbatch_size": microbatch,
                    "status": "passed",
                    "forward_backward_seconds": time.perf_counter() - started,
                    "allocated_bytes": torch.cuda.max_memory_allocated(),
                    "reserved_bytes": torch.cuda.max_memory_reserved(),
                    "max_length": batch["input_ids"].shape[1],
                    "loss": float(loss.detach()),
                    "gradient_norms": gradients,
                }
            )
            model.zero_grad(set_to_none=True)
            del loss, batch, live
            break
        except torch.OutOfMemoryError:
            records.append({"microbatch_size": microbatch, "status": "out_of_memory"})
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    else:
        raise RuntimeError("All-target FP32 backward cannot fit microbatch 1")
    torch.cuda.reset_peak_memory_stats()
    evaluation = ge.laser_evaluate(
        model,
        tokenizer,
        ordered[:16],
        output / "profile-evaluation.jsonl",
        16,
    )
    return {
        "updates": records,
        "chosen_microbatch_size": records[-1]["microbatch_size"],
        "effective_batch_size": 128,
        "precision": "float32/eager; no autocast/checkpointing",
        "evaluation": evaluation,
        "evaluation_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "evaluation_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "factor_bytes": sum(
            tensor.numel() * tensor.element_size()
            for module in handle.gated_modules().values()
            for tensor in (module.U, module.s, module.Vh)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    runtime()
    started = time.perf_counter()
    args.root.mkdir(parents=True, exist_ok=True)
    output = args.root / f"preflight-v{args.attempt}"
    output.mkdir(exist_ok=False)
    report = {
        "status": "running",
        "disk_before_generation": require_disk(args.root),
        "source_sha256": snapshot(args.root / f"preflight-executed-source-v{args.attempt}"),
        "initialization_decision_rule": (
            "Prefer .99 unless diagnostic CE exceeds base by >.1 nat and .999 is better"
        ),
    }
    write_json(output / "report.json", report)
    model, tokenizer = qg.load_pretrained()
    model.to("cuda:0").eval().requires_grad_(False)
    before = frozen_digest(model)
    examples, data = data_identity(args.dataset)
    report["data"] = data
    manifest = load_manifest(MANIFEST)
    by_id = {row["example_id"]: row for row in examples}
    diagnostic = [by_id[key] for key in manifest["diagnostics_example_ids"]]
    known = {
        "model.layers.26.mlp.down_proj": Path(
            "/millcreek/home/sunil/nyu-artifacts/science-dl/ticket013/upstream-ticket011/layer26-independent-selected.pt"
        ),
        "model.layers.27.mlp.up_proj": Path(
            "/millcreek/home/sunil/nyu-artifacts/science-dl/ticket013/fidelity-v1/independent-initial-gates.pt"
        ),
    }
    factor_directory = args.root / "original-factors-v1"
    factor_directory.mkdir(exist_ok=True)
    targets, sources = [], []
    for layer in range(model.config.num_hidden_layers):
        for projection in qg.PROJECTIONS:
            target = qg.GateTarget(layer, projection, "independent", initial_gates=0.99)
            path = f"model.layers.{layer}.mlp.{projection}"
            if path in known:
                checkpoint = known[path]
            else:
                checkpoint = factor_directory / f"layer{layer:02d}-{projection}.pt"
                if not checkpoint.exists():
                    handle = qg.apply_gates(model, [target])
                    temporary = checkpoint.with_suffix(".tmp")
                    handle.save(temporary)
                    temporary.replace(checkpoint)
                    handle.restore()
            sources.append((path, checkpoint))
            targets.append(target)
            print(f"Original factors ready: {path}", flush=True)
    report["factor_sources"] = {
        path: {"path": str(checkpoint.resolve()), "sha256": ge.file_digest(checkpoint)}
        for path, checkpoint in sources
    }
    report["factor_generation_seconds"] = time.perf_counter() - started
    handle = install_configured(model, targets, sources)
    report["target_manifest"] = handle.manifest
    report["profile"] = profile(handle, tokenizer, examples, output)
    write_json(output / "report.json", report)
    controls = numerical_controls(handle, tokenizer, diagnostic, output)
    controls["factor_sources"] = report["factor_sources"]
    write_json(output / "numerical-acceptance.json", controls)
    report["numerical_acceptance"] = controls
    write_json(output / "report.json", report)
    if not controls["accepted_roundoff"]:
        raise RuntimeError("All-target numerical controls require investigation; DO NOT MERGE")
    report["initialization"] = initialization_diagnostics(handle, tokenizer, diagnostic, output)
    report["initialization"]["decision_rule_recorded_before_execution"] = True
    for formulation in ("independent", "cutoff"):
        entries = []
        for target, (path, checkpoint) in zip(targets, sources, strict=True):
            rank = min(handle.originals[path].weight.shape)
            settings = (
                {"initial_gates": report["initialization"]["chosen"]}
                if formulation == "independent"
                else {
                    "initial_cutoff": rank + 32 * math.log(99),
                    "temperature": 32,
                    "cutoff_bound": rank + 64 * math.log(99),
                }
            )
            configured = qg.GateTarget(target.layer, target.projection, formulation, **settings)
            fields = asdict(configured)
            fields.pop("layer")
            fields.pop("projection")
            entries.append({"module_path": path, "factor_checkpoint": str(checkpoint), **fields})
        write_json(args.root / f"{formulation}-targets.json", entries)
    handle.restore()
    report["source_frozen_unchanged"] = before == frozen_digest(model)
    if not report["source_frozen_unchanged"]:
        raise RuntimeError("Frozen backbone changed in preflight")
    report["status"] = "completed"
    report["elapsed_seconds"] = time.perf_counter() - started
    report["disk_after_preflight"] = require_disk(args.root)
    write_json(output / "report.json", report)


if __name__ == "__main__":
    main()
