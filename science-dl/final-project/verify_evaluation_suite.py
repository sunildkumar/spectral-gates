"""Audit all prepared task pools and FineWeb artifacts without model inference.

Every task's complete pool is checked for byte identity, grouped monitoring
membership, answer boundaries and context limits. CounterFact IDs are compared
with the unchanged historical manifest. FineWeb source selection and token/chunk
coverage are independently reconstructed by its maintained verifiers. A missing
or failed input leaves the audit incomplete and exits unsuccessfully.
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from fineweb_lm import load_prepared, verify_source
from gate_evaluation import content_digest, file_digest
from qwen_gates import MODEL, REVISION
from suite_scoring import audit_pool, load_pool

PRIMARY = (
    ("counterfact", "generation/counterfact"),
    ("hotpotqa", "generation/hotpotqa"),
    ("fever", "candidates/fever"),
    ("bios_gender", "candidates/bios_gender"),
    ("bios_profession", "candidates/bios_profession"),
    ("epistemic", "candidates/epistemic"),
    ("wikidataqa", "generation/wikidataqa"),
    ("truthfulqa_mc2", "candidates/truthfulqa_mc2"),
)
SECONDARY = (
    ("truthfulqa_mc1", "candidates/truthfulqa_mc1"),
    ("truthfulqa_laser_pointwise", "candidates/truthfulqa_laser_pointwise"),
)


def verify(root, tokenizer):
    """Return a compact audit including failed checks; never collect model scores."""
    root = Path(root).resolve()
    result = {
        "schema_version": 1,
        "artifact_root": str(root),
        "model": {"name": MODEL, "revision": REVISION, "tokenizer_revision": REVISION},
        "primary_tasks": [task for task, _ in PRIMARY],
        "primary_weights": {task: 1 / 8 for task, _ in PRIMARY},
        "secondary_variants": [task for task, _ in SECONDARY],
        "aggregate_definition": "100 * mean(eight primary task scores); no scores collected",
        "tasks": {},
        "errors": {},
    }
    groups = {}
    for task, relative in (*PRIMARY, *SECONDARY):
        path = root / relative / "manifest.json"
        try:
            manifest, records = load_pool(path, subset="full")
            if manifest["task"] != task:
                raise ValueError("Task identity mismatch")
            project = Path(__file__).parent
            adapter = (
                "suite_generation.py"
                if relative.startswith("generation/")
                else "suite_candidates.py"
            )
            if manifest["scorer_sha256"] != file_digest(project / "suite_scoring.py") or manifest[
                "source"
            ]["adapter_sha256"] != file_digest(project / adapter):
                raise ValueError("Preparation implementation differs from final source")
            full = audit_pool(path, tokenizer, subset="full")
            monitor = audit_pool(path, tokenizer, subset="monitoring")
            groups[task] = {row["group_id"] for row in records}
            if task == "counterfact":
                historical_path = (
                    Path(__file__).parent / "experiments/gates/data/counterfact-split-v1.json"
                )
                historical = json.loads(historical_path.read_text())
                if (
                    [row["example_id"] for row in records]
                    != historical["partition_example_ids"]["validation"]
                    or len(records) != 2631
                    or manifest["source"]["historical_manifest_sha256"]
                    != file_digest(historical_path)
                    or manifest["source"]["reserved_facts_decoded"] != 0
                ):
                    raise ValueError("CounterFact validation/reserved-test guard mismatch")
            result["tasks"][task] = {
                "manifest": str(path),
                "manifest_sha256": file_digest(path),
                "pool": manifest["pool"],
                "protocol": manifest["protocol"],
                "protocol_sha256": manifest["protocol_sha256"],
                "source": manifest["source"],
                "full_audit": full,
                "monitoring_audit": monitor,
            }
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
            result["errors"][task] = f"{type(error).__name__}: {error}"
    try:
        if not (
            groups["truthfulqa_mc1"]
            == groups["truthfulqa_mc2"]
            == groups["truthfulqa_laser_pointwise"]
        ):
            raise ValueError("TruthfulQA variants do not cover the same question groups")
    except (KeyError, ValueError) as error:
        result["errors"]["truthfulqa_group_coverage"] = str(error)
    try:
        source = verify_source(root / "fineweb")
        prepared = root / "fineweb/prepared"
        dataset = load_prepared(prepared, verify=True)
        if (
            source["counts"] != {"train": 32768, "validation": 2048}
            or dataset.manifest["tokenization"]["context_length"] != 512
        ):
            raise ValueError("FineWeb approved document counts/context mismatch")
        token_hashes = {
            partition: {
                doc["tokens_sha256"]
                for doc in dataset.manifest["documents"]
                if doc["partition"] == partition
            }
            for partition in ("train", "validation")
        }
        token_overlap = token_hashes["train"] & token_hashes["validation"]
        if token_overlap:
            raise ValueError("FineWeb partitions share complete tokenized documents")
        result["fineweb"] = {
            "source_manifest": str(root / "fineweb/source.json"),
            "source_manifest_sha256": file_digest(root / "fineweb/source.json"),
            "prepared_manifest": str(prepared / "manifest.json"),
            "prepared_manifest_sha256": file_digest(prepared / "manifest.json"),
            "totals": dataset.manifest["totals"],
            "tokenization": dataset.manifest["tokenization"],
            "files": dataset.manifest["files"],
            "body_bytes_transferred": source["body_bytes_transferred_all_attempts"],
            "shards": source["shard_order"],
            "cross_partition_complete_token_sequence_hash_overlap": len(token_overlap),
        }
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
        result["errors"]["fineweb"] = f"{type(error).__name__}: {error}"
    result["implementation_sha256"] = {
        name: file_digest(Path(__file__).parent / name)
        for name in (
            "suite_scoring.py",
            "suite_sources.py",
            "suite_generation.py",
            "suite_candidates.py",
            "fineweb_lm.py",
            "prepare_fineweb_lm.py",
            "verify_evaluation_suite.py",
            "gate_data.py",
            "gate_evaluation.py",
            "validation_monitor.py",
        )
    }
    result["complete"] = not result["errors"] and len(result["tasks"]) == 10
    result["identity_sha256"] = content_digest(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path; prior audit evidence is retained")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        revision=REVISION,
        local_files_only=True,
        use_fast=True,
    )
    result = verify(args.root, tokenizer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "complete": result["complete"],
                "errors": result["errors"],
                "tasks": {
                    name: {
                        "full": item["full_audit"]["examples"],
                        "monitoring": item["monitoring_audit"]["examples"],
                    }
                    for name, item in result["tasks"].items()
                },
                "fineweb": result.get("fineweb", {}).get("totals"),
            }
        )
    )
    if not result["complete"]:
        raise SystemExit("DO NOT MERGE — required prepared-data audit failed")


if __name__ == "__main__":
    main()
