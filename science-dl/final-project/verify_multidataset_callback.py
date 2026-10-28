"""Compare callback and standalone evaluation on deterministic pretrained subsets.

This machinery check derives small, separately identified pools from the frozen
monitoring suite and three original LM validation documents. It measures its own
subset baseline, installs one spectral target without optimization, and compares
all callback metrics against standalone learned-handle scoring. These subsets
are not the full benchmark or the baseline used for scientific training.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from base_evaluation import PRIMARY, aggregate_tasks, initialize_model, read_suite, state_digest
from evaluate_lm import evaluate_lm
from experiment_tracking import start_tracking
from fineweb_lm import load_tokenizer, prepare_documents, split_documents
from gate_data import AnswerOnlyCollator
from gate_evaluation import content_digest, file_digest
from gate_training import GateTrainer, RunConfig
from multidataset_evaluation import SuiteEvaluator
from qwen_gates import GateTarget, apply_gates
from suite_scoring import evaluate_manifest, load_pool, prepare_pool
from validation_monitor import ValidationMonitor


def write(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def subset_inputs(original, output):
    """Keep first two complete monitoring groups and three complete LM documents."""
    suite = read_suite(original["suite"]["path"])
    manifests = {}
    for task, entry in suite["tasks"].items():
        manifest, rows = load_pool(entry["manifest"])
        groups = list(dict.fromkeys(row["group_id"] for row in rows))[:2]
        selected = [row for row in rows if row["group_id"] in groups]
        pool = output / "inputs" / task
        prepare_pool(
            pool,
            # CounterFact's full route requires the historical entire partition.
            # Its subset here uses the same shared generation/answer scorer.
            task=f"smoke_{task}",
            protocol=manifest["protocol"],
            records=selected,
            source={
                "scope": "deterministic machinery smoke, not full baseline",
                "original_manifest": entry["manifest"],
                "original_manifest_sha256": entry["manifest_sha256"],
                "original_ordered_ids_sha256": entry["ordered_ids_sha256"],
                "selection": "first two complete monitoring groups in source order",
            },
        )
        manifests[task] = pool / "manifest.json"
    prepared = Path(suite["fineweb"]["prepared_manifest"])
    lm_manifest = json.loads(prepared.read_text())
    ids = [
        row["document_id"] for row in lm_manifest["documents"] if row["partition"] == "validation"
    ][:3]
    source = Path(lm_manifest["source"]["root"]) / "documents.jsonl"
    documents = {}
    with source.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["document_id"] in ids:
                documents[row["document_id"]] = row
            if len(documents) == len(ids):
                break
    rows = [documents[identity] for identity in ids]
    assignments, _ = split_documents(rows, train=1, validation=2)
    rows = [row | {"partition": part} for row, part in zip(rows, assignments, strict=True)]
    lm_output = output / "inputs" / "fineweb"
    prepare_documents(
        lm_output,
        rows,
        load_tokenizer(),
        context_length=512,
        source={
            "scope": "smoke only; seeded 1/2 split of three original validation documents",
            "original_prepared_manifest": str(prepared),
            "original_prepared_manifest_sha256": file_digest(prepared),
            "original_source_sha256": file_digest(source),
        },
    )
    return suite, manifests, lm_output


def measure_subset_baseline(output, model, tokenizer, original_suite, manifests, prepared):
    """Write a separate content-addressed smoke baseline, preserving original bindings."""
    suite = {
        key: original_suite[key]
        for key in ("primary_tasks", "secondary_variants", "subset", "numerics", "model")
    }
    suite["scope"] = "partial deterministic smoke; never substitute for ticket018 baseline"
    tasks, baseline_tasks, results = {}, {}, {}
    for task, path in manifests.items():
        manifest, rows = load_pool(path)
        tasks[task] = {
            "manifest": str(path.resolve()),
            "manifest_sha256": file_digest(path),
            "protocol_sha256": manifest["protocol_sha256"],
            "primary_metric": manifest["protocol"]["primary_metric"],
            "rows": len(rows),
            "groups": len({row["group_id"] for row in rows}),
            "ordered_ids_sha256": content_digest([row["example_id"] for row in rows]),
            "weight": 1 / 8 if task in PRIMARY else 0,
        }
        result = evaluate_manifest(
            model,
            tokenizer,
            manifest_path=path,
            output_dir=output / "subset-base" / task,
            batch_size=4,
        )
        results[task] = result
        baseline_tasks[task] = {"metrics": result["metrics"], "identity": result["metadata"]}
    lm = evaluate_lm(
        model, tokenizer, prepared=prepared, output_dir=output / "subset-base/lm", batch_size=4
    )
    manifest = prepared / "manifest.json"
    suite["tasks"] = tasks
    suite["fineweb"] = {
        "prepared_manifest": str(manifest.resolve()),
        "prepared_manifest_sha256": file_digest(manifest),
        "tokenization": json.loads(manifest.read_text())["tokenization"],
    }
    suite["identity_sha256"] = content_digest(suite)
    suite_path = output / "smoke-suite.json"
    write(suite_path, suite)
    baseline = {
        "scope": suite["scope"],
        "tasks": baseline_tasks,
        "lm": lm,
        "aggregate": aggregate_tasks(suite, results),
        "model_state_sha256": state_digest(model),
        "suite": {"sha256": file_digest(suite_path), "identity_sha256": suite["identity_sha256"]},
        "verification": {"status": "passed"},
    }
    baseline["artifact_id"] = "base-evaluation-" + content_digest(baseline)
    path = output / "smoke-baseline.json"
    write(path, baseline)
    return {
        "suite_path": suite_path,
        "baseline_path": path,
        "baseline_sha256": file_digest(path),
        "artifact_id": baseline["artifact_id"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--artifacts", type=Path, default=Path("experiments/base-evaluation/artifacts.json")
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = output / "executed-sources"
    sources.mkdir()
    for name in (
        "verify_multidataset_callback.py",
        "multidataset_evaluation.py",
        "validation_monitor.py",
        "experiment_tracking.py",
        "evaluate_lm.py",
        "suite_scoring.py",
        "gate_training.py",
        "qwen_gates.py",
        "spectral_gating.py",
        "fineweb_lm.py",
        "gate_data.py",
        "gate_evaluation.py",
    ):
        shutil.copy2(Path(__file__).parent / name, sources / name)
    started = time.perf_counter()
    original = json.loads(args.artifacts.read_text())
    for name in ("suite", "baseline_index"):
        if file_digest(original[name]["path"]) != original[name]["sha256"]:
            raise ValueError(f"Original {name} hash mismatch")
    source_suite, manifests, prepared = subset_inputs(original, output)
    model, tokenizer = initialize_model()
    binding = measure_subset_baseline(output, model, tokenizer, source_suite, manifests, prepared)
    handle = apply_gates(model, [GateTarget(0, "down_proj", "independent", initial_gates=0.99)])
    # Check full production baseline compatibility, without executing the full suite.
    production = SuiteEvaluator(
        tokenizer,
        suite_path=original["suite"]["path"],
        baseline_path=original["baseline_index"]["path"],
        baseline_sha256=original["baseline_index"]["sha256"],
        artifact_id=original["artifact_id"],
        output_dir=output / "unused-production-output",
    )
    production.validate_inputs(model, handle)
    evaluator = SuiteEvaluator(tokenizer, **binding, output_dir=output / "callback")
    run = start_tracking(
        {"scope": "callback smoke; no optimization", "baseline": original["artifact_id"]},
        output,
        project="sdl-spectral-gates",
        name="ticket019-callback-smoke",
        group="machinery-verification",
        mode="offline",
    )
    try:
        cfg = RunConfig(
            initialization_seed=17,
            training_seed=17,
            shuffle_seed=17,
            learning_rate=0.1,
            scheduler="constant",
            microbatch_size=1,
            accumulation_steps=1,
            max_steps=1,
            validation_steps=0,
        )
        trainer = GateTrainer(
            handle=handle,
            run_config=cfg,
            train_dataset=[{"example_id": "unused-smoke-input", "question": "q", "answer": " a"}],
            data_collator=AnswerOnlyCollator(tokenizer),
            output_dir=output / "trainer",
            metric_sink=run.log,
        )
        monitor = ValidationMonitor(evaluator, history_path=output / "history.jsonl").bind(trainer)
        before, position = state_digest(model), trainer.data_position()
        model.train()
        model.model.layers[0].eval()
        modes, rng = [module.training for module in model.modules()], torch.get_rng_state()
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        cuda_rng = torch.cuda.get_rng_state_all()
        callback_started = time.perf_counter()
        events = monitor.measure()
        callback_call_seconds = time.perf_counter() - callback_started
        comparisons = {}
        for task, path in manifests.items():
            with evaluator.numerical_context():
                result = evaluate_manifest(
                    model,
                    tokenizer,
                    manifest_path=path,
                    output_dir=output / "standalone" / task,
                    batch_size=4,
                    method="learned",
                    handle=trainer.handle,
                )
            callback_metrics = events["downstream"]["result"]["tasks"][task]["metrics"]
            comparisons[task] = {
                "exact_metrics": result["metrics"] == callback_metrics,
                "callback_metrics": callback_metrics,
                "standalone_metrics": result["metrics"],
            }
        with evaluator.numerical_context():
            lm = evaluate_lm(
                model,
                tokenizer,
                prepared=prepared,
                output_dir=output / "standalone/lm",
                batch_size=4,
                method="learned",
                handle=trainer.handle,
            )
        callback_lm = dict(events["lm"]["result"]["metrics"])
        callback_lm.pop("token_mean_ce_delta")
        comparisons["lm"] = {
            "exact_metrics": lm["metrics"] == callback_lm,
            "callback_metrics": callback_lm,
            "standalone_metrics": lm["metrics"],
        }
        duplicate_started = time.perf_counter()
        duplicate = monitor.measure()
        duplicate_call_seconds = time.perf_counter() - duplicate_started
        verification = {
            "all_metrics_exact": all(item["exact_metrics"] for item in comparisons.values()),
            "source_production_binding_verified": True,
            "parameters_buffers_unchanged": state_digest(model) == before,
            "data_position_unchanged": trainer.data_position() == position,
            "modes_unchanged": modes == [module.training for module in model.modules()],
            "cpu_rng_unchanged": torch.equal(rng, torch.get_rng_state()),
            "python_rng_unchanged": random.getstate() == python_rng,
            "numpy_rng_unchanged": (
                numpy_rng[0] == np.random.get_state()[0]
                and np.array_equal(numpy_rng[1], np.random.get_state()[1])
                and numpy_rng[2:] == np.random.get_state()[2:]
            ),
            "cuda_rng_unchanged": all(
                torch.equal(before, after)
                for before, after in zip(cuda_rng, torch.cuda.get_rng_state_all(), strict=True)
            ),
            "training_determinism_restored": torch.are_deterministic_algorithms_enabled(),
            "baseline_determinism_applied": all(
                json.loads(
                    (Path(events["downstream"]["output_dir"]) / task / "result.json").read_text()
                )["metadata"]["numerics"]["deterministic_algorithms"]
                == evaluator.deterministic
                for task in manifests
            ),
            "duplicate_reused": all(events[k] == duplicate[k] for k in events),
            "optimizer_updates": trainer.state.global_step,
        }
        report = {
            "scope": "partial deterministic pretrained machinery smoke, not full baseline",
            "dependency_head": "e69a25a744bd9b39227a7aba1362582f67672205",
            "original_artifacts": original,
            "subset_binding": {k: str(v) for k, v in binding.items()},
            "verification": verification,
            "comparisons": comparisons,
            "cost_seconds": {
                "callback_lm": events["lm"]["duration_seconds"],
                "callback_downstream": events["downstream"]["duration_seconds"],
                "callback_call_including_preflight": callback_call_seconds,
                "duplicate_call_including_preflight": duplicate_call_seconds,
                "full_smoke": time.perf_counter() - started,
            },
            "full_base_cost_reference_seconds": {
                "downstream": sum(
                    task["cost"]["elapsed_seconds"]
                    for task in production.baseline["tasks"].values()
                ),
                "lm": production.baseline["lm"]["cost"]["elapsed_seconds"],
                "limit": "018 untouched-model reference, not a measured all-MLP callback cost",
            },
            "source_sha256": {p.name: file_digest(p) for p in sorted(sources.iterdir())},
            "wandb_offline_directory": str(Path(run.dir).resolve()),
            "physical_gpu": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
        }
        write(output / "verification.json", report)
        if (
            not all(value for key, value in verification.items() if key != "optimizer_updates")
            or verification["optimizer_updates"] != 0
        ):
            raise ValueError("Required smoke verification failed; see verification.json")
        print(
            json.dumps({"verification": verification, "cost": report["cost_seconds"]}), flush=True
        )
    finally:
        run.finish()


if __name__ == "__main__":
    main()
