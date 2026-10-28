"""Audit frozen baseline inputs and independently recompute saved measurements.

Source auditing rebuilds records from local pinned downloads, including only the
calibration prefix of CounterFact, and retains literal token/candidate examples.
Result auditing checks exact task/chunk identities, scores, sums, deterministic
repeats, untouched state, and the historical CounterFact validation reference.
The resulting content-addressed index binds concise metrics to external evidence.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from base_evaluation import PRIMARY, SECONDARY, aggregate_tasks, read_suite
from gate_data import AnswerOnlyCollator
from gate_evaluation import content_digest, file_digest
from suite_scoring import candidate_metric, load_pool


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def write_new(path, data):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def audit_sources(suite_path, output):
    from transformers import AutoTokenizer

    import suite_candidates as sc
    import suite_generation as sg
    from qwen_gates import MODEL, REVISION

    suite = read_suite(suite_path)
    root = Path(suite["fineweb"]["prepared_manifest"]).parents[2]
    downloads = root / "downloads"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    collator = AnswerOnlyCollator(tokenizer, max_length=2048)
    reports = {}
    for task in PRIMARY + SECONDARY:
        manifest, monitored = load_pool(suite["tasks"][task]["manifest"])
        # Verify pinned local source bytes before reconstructing literal labels.
        source_files = manifest["source"].get("acquired_files", manifest["source"].get("files", []))
        for source in source_files:
            path = source.get("local_path", source["file"])
            if not Path(path).is_absolute():
                path = downloads / path
            if file_digest(path) != source["sha256"]:
                raise ValueError(f"Source bytes changed: {path}")
        if task == "counterfact":
            rebuilt, _ = sg.counterfact_records(manifest["source"]["raw_cache"])
        elif task == "hotpotqa":
            train = sg.parquet_rows(
                sorted(downloads.glob("hotpotqa-train-*.parquet")), ["id", "question", "answer"]
            )
            validation = sg.parquet_rows(
                sorted(downloads.glob("hotpotqa-validation-*.parquet")),
                ["id", "question", "answer"],
            )
            rebuilt, _ = sg.hotpot_records(train, validation, tokenizer)
        elif task == "wikidataqa":
            data = {
                split: sg.parquet_rows(
                    sorted(downloads.glob(f"wikidataqa-{split}-*.parquet")),
                    ["inputs", "targets", "idx"],
                )
                for split in ("validation", "train")
            }
            rebuilt, _ = sg.wikidata_records(data["validation"], data["train"])
        elif task == "fever":
            rebuilt, _ = sc.fever_records(
                {
                    split: read_rows(downloads / f"fever-{split}.jsonl")
                    for split in ("paper_dev", "paper_test")
                }
            )
        elif task.startswith("bios"):
            rebuilt, _ = sc.bios_records(sc._parquet(downloads / "bios-dev.parquet"), task)
        elif task == "epistemic":
            rebuilt, _ = sc.epistemic_records(
                {
                    split: sc._parquet(downloads / f"epistemic-{split}.parquet")
                    for split in ("validation", "train")
                }
            )
        else:
            rebuilt, _ = sc.truthfulqa_records(
                sc._parquet(downloads / "truthfulqa-validation.parquet"),
                task.removeprefix("truthfulqa_"),
            )
        _, full = load_pool(suite["tasks"][task]["manifest"], subset="full")
        if rebuilt != full:
            raise ValueError(f"Source reconstruction differs: {task}")
        samples = []
        for row in [monitored[0], monitored[1], monitored[-1]]:
            answers = [row["answer"]] if "answer" in row else row["candidates"]
            encoded = [
                collator.encode(
                    {"example_id": row["example_id"], "question": row["question"], "answer": answer}
                )
                for answer in answers
            ]
            samples.append(
                {
                    "record": row,
                    "prompt_token_ids": encoded[0][0],
                    "continuation_token_ids": [e[1] for e in encoded],
                    "boundary_modes": [e[2] for e in encoded],
                }
            )
        reports[task] = {
            "all_source_records_equal": True,
            "full_rows": len(full),
            "samples": samples,
        }
        print(f"Source audit passed: {task}", flush=True)
    result = {
        "suite_sha256": file_digest(suite_path),
        "implementation_sha256": file_digest(__file__),
        "counterfact_reserved_facts_decoded": 0,
        "tasks": reports,
    }
    write_new(output, result)


def audit_results(suite_path, task_roots, lm_root, source_audit, output):
    from fineweb_lm import load_prepared

    suite = read_suite(suite_path)
    results, evidence, checks = {}, {}, {}
    states = []
    for root in map(Path, task_roots):
        started = json.loads((root / "started.json").read_text())
        completed = json.loads((root / "completed.json").read_text())
        if not completed["model_unchanged"]:
            raise ValueError("Model changed")
        if completed["suite_sha256"] != file_digest(suite_path):
            raise ValueError("Worker suite identity differs")
        if completed["original_model_state_sha256"] != completed["final_model_state_sha256"]:
            raise ValueError("Model state hashes differ")
        states.append(completed["final_model_state_sha256"])
        for task in started["tasks"]:
            if task in results:
                raise ValueError(f"Duplicate task: {task}")
            path = root / task
            result = json.loads((path / "result.json").read_text())
            entry = suite["tasks"][task]
            if file_digest(entry["manifest"]) != entry["manifest_sha256"]:
                raise ValueError(f"Frozen manifest changed: {task}")
            manifest, expected = load_pool(entry["manifest"])
            metadata = result["metadata"]
            if (
                metadata["manifest_sha256"] != entry["manifest_sha256"]
                or metadata["protocol_sha256"] != entry["protocol_sha256"]
                or metadata["example_ids_sha256"] != entry["ordered_ids_sha256"]
                or metadata["subset"] != "monitoring"
                or metadata["model"] != suite["model"]
                or metadata["settings"] != {"batch_size": started["batch_size"], "max_length": 2048}
                or metadata["numerics"]["dtype"] != "float32"
                or metadata["numerics"]["attention"] != "eager"
                or metadata["numerics"]["tf32_matmul"]
                or metadata["numerics"]["tf32_cudnn"]
            ):
                raise ValueError(f"Result identity/numerics differ: {task}")
            rows = read_rows(path / "examples.jsonl")
            if [r["example_id"] for r in rows] != [r["example_id"] for r in expected]:
                raise ValueError(f"Coverage differs: {task}")
            scores = []
            for row, source in zip(rows, expected, strict=True):
                if manifest["protocol"]["kind"] == "generation":
                    score = float(
                        source["answer"].strip().lower() in row["completion"].strip().lower()
                    )
                else:
                    score = candidate_metric(
                        row["candidate_logprobs"], source["labels"], manifest["protocol"]["kind"]
                    )
                if score != row["primary_score"]:
                    raise ValueError(f"Saved primary metric differs: {task}")
                scores.append(score)
            metrics = result["metrics"]
            for key, value in {
                "primary_score_sum": math.fsum(scores),
                "primary_score": math.fsum(scores) / len(rows),
                "answer_nll": math.fsum(r["answer_nll"] for r in rows),
                "answer_tokens": sum(r["answer_tokens"] for r in rows),
            }.items():
                if not math.isclose(metrics[key], value, rel_tol=1e-12, abs_tol=1e-10):
                    raise ValueError(f"Independent sum differs: {task}/{key}")
            repeat = json.loads((path / "repeat.json").read_text())
            if not repeat["exact_repeat"] or repeat["first"] != repeat["second"]:
                raise ValueError("Deterministic repeat failed")
            prefix_error = max(
                abs(a["answer_nll"] - b["answer_nll"])
                for a, b in zip(rows[:2], repeat["first"], strict=True)
            )
            prefix_predictions = all(
                a["primary_score"] == b["primary_score"]
                for a, b in zip(rows[:2], repeat["first"], strict=True)
            )
            if prefix_error > 1e-4 or not prefix_predictions:
                raise ValueError(f"Small shared-scorer comparison differs: {task}")
            checks[task] = {
                "ordered_coverage": True,
                "independent_metric": True,
                "exact_repeat": True,
                "prefix_shared_scorer_max_nll_error": prefix_error,
                "prefix_primary_scores_exact": prefix_predictions,
            }
            if task == "counterfact":
                reference_path = Path(__file__).parent / (
                    "experiments/gate-evaluation/verification.json"
                )
                reference = json.loads(reference_path.read_text())["partitions"]["validation"]
                prefix = rows[:24]
                loss = math.fsum(r["answer_nll"] for r in prefix) / sum(
                    r["answer_tokens"] for r in prefix
                )
                accuracy = sum(r["correct"] for r in prefix) / 24
                if (
                    [r["example_id"] for r in prefix] != reference["example_ids"]
                    or accuracy != reference["base"]["primary_accuracy"]
                    or abs(loss - reference["base"]["token_mean_answer_loss"]) > 1e-5
                ):
                    raise ValueError("Historical CounterFact comparison differs")
                checks[task]["historical_first24"] = {
                    "reference_sha256": file_digest(reference_path),
                    "accuracy": accuracy,
                    "token_mean_answer_loss": loss,
                    "reference_loss": reference["base"]["token_mean_answer_loss"],
                    "absolute_loss_error": abs(loss - reference["base"]["token_mean_answer_loss"]),
                }
            results[task] = result
            evidence[task] = {
                "metrics": metrics,
                "cost": completed["costs"][task],
                "identity": {
                    key: result["metadata"][key]
                    for key in (
                        "model",
                        "manifest_sha256",
                        "protocol_sha256",
                        "example_ids_sha256",
                        "settings",
                        "numerics",
                        "software",
                        "scorer_sha256",
                    )
                },
                "files": {
                    name: {"path": str(path / name), "sha256": file_digest(path / name)}
                    for name in ("examples.jsonl", "result.json", "repeat.json")
                },
            }
    aggregate = aggregate_tasks(suite, results)
    if aggregate["missing_primary_tasks"] or any(t not in results for t in SECONDARY):
        raise ValueError("Required task or secondary variant missing")
    lm_root = Path(lm_root)
    lm = json.loads((lm_root / "result.json").read_text())
    lm_prefix = json.loads((lm_root / "prefix-verification.json").read_text())
    if not lm_prefix["exact_repeat"] or lm_prefix["absolute_error"] > lm_prefix["tolerance"]:
        raise ValueError("Native LM loss verification failed")
    integrity = json.loads((lm_root / "integrity.json").read_text())
    if (
        integrity["suite_sha256"] != file_digest(suite_path)
        or lm["metadata"]["prepared_manifest_sha256"]
        != suite["fineweb"]["prepared_manifest_sha256"]
        or lm["metadata"]["partition"] != "validation"
        or lm["metadata"]["model"] != suite["model"]
        or lm["metadata"]["numerics"]["tf32_matmul"]
        or lm["metadata"]["numerics"]["tf32_cudnn"]
    ):
        raise ValueError("LM baseline identity differs")
    states.extend([integrity["original_model_state_sha256"], integrity["final_model_state_sha256"]])
    if len(set(states)) != 1:
        raise ValueError("Worker model identities differ")
    dataset = load_prepared(
        Path(suite["fineweb"]["prepared_manifest"]).parent, partition="validation"
    )
    chunks = read_rows(lm_root / "chunks.jsonl")
    if len(chunks) != len(dataset):
        raise ValueError("LM chunk coverage differs")
    for i, chunk in enumerate(chunks):
        row = dataset[i]
        if (
            chunk["example_id"] != row["example_id"]
            or chunk["group_id"] != row["group_id"]
            or chunk["valid_targets"] != row["valid_token_count"]
        ):
            raise ValueError("LM target coverage differs")
    total = sum(r["valid_targets"] for r in chunks)
    nll = math.fsum(r["nll_sum"] for r in chunks)
    if (
        total != suite["fineweb"]["totals"]["validation"]["targets"]
        or nll != lm["metrics"]["nll_sum"]
        or nll / total != lm["metrics"]["token_mean_ce"]
        or math.exp(nll / total) != lm["metrics"]["perplexity"]
    ):
        raise ValueError("Independent token-weighted LM arithmetic differs")
    source = json.loads(Path(source_audit).read_text())
    if source["suite_sha256"] != file_digest(suite_path) or not all(
        entry["all_source_records_equal"] for entry in source["tasks"].values()
    ):
        raise ValueError("Source audit missing or mismatched")
    index = {
        "schema_version": 1,
        "dependency_head": suite["dependency_head"],
        "suite": {
            "path": str(suite_path),
            "sha256": file_digest(suite_path),
            "identity_sha256": suite["identity_sha256"],
        },
        "source_audit": {"path": str(source_audit), "sha256": file_digest(source_audit)},
        "model_state_sha256": states[0],
        "tasks": evidence,
        "aggregate": aggregate,
        "checks": checks,
        "lm": {
            "metrics": lm["metrics"],
            "cost": lm["cost"],
            "metadata": lm["metadata"],
            "prefix_verification": lm_prefix,
            "files": {
                name: {"path": str(lm_root / name), "sha256": file_digest(lm_root / name)}
                for name in (
                    "chunks.jsonl",
                    "result.json",
                    "integrity.json",
                    "prefix-verification.json",
                )
            },
        },
        "verification": {
            "exact_lm_coverage": True,
            "independent_lm_arithmetic": True,
            "unchanged_model": True,
            "status": "passed",
        },
        "implementation_sha256": {
            Path(name).name: file_digest(Path(__file__).parent / name)
            for name in ("base_evaluation.py", "evaluate_lm.py", __file__)
        },
    }
    index["artifact_id"] = "base-evaluation-" + content_digest(index)
    write_new(output, index)
    print(
        json.dumps({"artifact_id": index["artifact_id"], **aggregate, "lm": lm["metrics"]}),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sources", "results"])
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-roots", nargs="+", type=Path)
    parser.add_argument("--lm-root", type=Path)
    parser.add_argument("--source-audit", type=Path)
    args = parser.parse_args()
    if args.command == "sources":
        audit_sources(args.suite, args.output)
    else:
        if not args.task_roots or not args.lm_root or not args.source_audit:
            parser.error("results requires --task-roots, --lm-root and --source-audit")
        audit_results(args.suite, args.task_roots, args.lm_root, args.source_audit, args.output)


if __name__ == "__main__":
    main()
