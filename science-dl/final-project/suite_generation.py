"""Prepare closed-book QA pools and the historical CounterFact validation pool.

HotpotQA follows LASER's bounded training prefix and punctuation template, using
answer-only Qwen token counts without special tokens. WikidataQA retains exactly
one target in validation/train order. Both retain full processed pools and freeze
whole-group monitoring membership through suite_scoring. CounterFact decodes only
complete calibration facts from a byte-verified local cache and reuses the original
preprocessor and evaluator; reserved facts are never JSON-decoded.

Run ``python suite_generation.py --help`` for CPU-only acquisition/preparation.
No command loads pretrained model weights or collects baseline scores.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from gate_evaluation import content_digest, file_digest
from suite_scoring import SCORING_CONVENTIONS, load_pool, prepare_pool
from suite_sources import fetch_file

PROJECT = Path(__file__).resolve().parent
TOKENIZER_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
TOKENIZER_CACHE = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base"
    / "snapshots"
    / TOKENIZER_REVISION
)
HISTORICAL_MANIFEST = PROJECT / "experiments/gates/data/counterfact-split-v1.json"
HOTPOT_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
WIKIDATA_REVISION = "b8ee34693560a13a9feac6aa5540449e18b7eddb"
SOURCES = {
    "hotpotqa": {
        "dataset": "hotpotqa/hotpot_qa",
        "revision": HOTPOT_REVISION,
        "config": "fullwiki",
        "files": {
            "train": ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
            "validation": ["validation-00000-of-00001.parquet"],
        },
    },
    "wikidataqa": {
        "dataset": "tasksource/bigbench",
        "revision": WIKIDATA_REVISION,
        "config": "qa_wikidata",
        "files": {
            "validation": ["validation-00000-of-00001.parquet"],
            "train": ["train-00000-of-00001.parquet"],
        },
    },
}


def generation_protocol(task):
    """Declare exact generation, matching, answer-boundary and prompt settings."""
    if task not in (*SOURCES, "counterfact"):
        raise ValueError("Unknown generation task")
    return {
        "kind": "generation",
        "primary_metric": "generation_accuracy",
        "max_new_tokens": 15 if task == "hotpotqa" else 10,
        "answer_prefix": " ",
        "answer_eos": False,
        "prompt_template": {
            "hotpotqa": "strip question; append '? The answer is' unless ending '?' or '.', "
            "then append ' The answer is'",
            "wikidataqa": "raw inputs, unchanged",
            "counterfact": "historical original prompt and two paraphrases, unchanged",
        }[task],
        "evaluator": (
            "suite_generation.evaluate_counterfact -> "
            "vendor/laser/src/intervention_qwen3_counterfact.evaluate"
            if task == "counterfact"
            else "suite_scoring.score_records"
        ),
    }


def _normalized_question(question):
    return " ".join(question.casefold().split())


def group_questions(records):
    """Group identical source IDs or case/whitespace-equivalent raw questions.

    Connected components are formed before monitoring selection, including
    transitive links between repeated IDs and repeated questions. This does not
    infer semantic paraphrases or entity relations absent from the source.
    """
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(records):
        keys = [("question", _normalized_question(row["raw_question"]))]
        if row.get("source_id") is not None:
            keys.append(("id", str(row["source_id"])))
        for key in keys:
            if key in seen:
                a, b = find(i), find(seen[key])
                parent[max(a, b)] = min(a, b)
            else:
                seen[key] = i
    members = {}
    for i, row in enumerate(records):
        members.setdefault(find(i), []).append(row["example_id"])
    for i, row in enumerate(records):
        row["group_id"] = "qa:" + content_digest(members[find(i)])
    return records


def hotpot_records(train, validation, tokenizer):
    """Bound the training prefix before filtering; retain source order and IDs."""
    validation = list(validation)
    counts = {
        "validation_rows": len(validation),
        "train_prefix_rows": 0,
        "considered": 0,
        "excluded_answer_over_15": 0,
        "kept_train": 0,
        "kept_validation": 0,
    }
    rows = []
    for split, source in (
        ("train", itertools.islice(train, len(validation))),
        ("validation", validation),
    ):
        for index, raw in enumerate(source):
            counts["considered"] += 1
            if split == "train":
                counts["train_prefix_rows"] += 1
            question, answer = raw["question"].strip(), raw["answer"].strip()
            if not question or not answer:
                raise ValueError("Empty Hotpot question or answer")
            tokens = tokenizer.encode(answer, add_special_tokens=False)
            if len(tokens) > 15:
                counts["excluded_answer_over_15"] += 1
                continue
            prompt = question + (
                " The answer is" if question.endswith(("?", ".")) else "? The answer is"
            )
            rows.append(
                {
                    "example_id": f"hotpotqa:{split}:{index}:{raw['id']}",
                    "source_split": split,
                    "source_index": index,
                    "source_id": raw["id"],
                    "raw_question": question,
                    "question": prompt,
                    "answer": " " + answer,
                    "answer_filter_tokens": len(tokens),
                }
            )
            counts["kept_" + split] += 1
    return group_questions(rows), counts


def wikidata_records(validation, train):
    """Retain raw input prompts and exactly one target in validation/train order."""
    counts = {
        "considered": 0,
        "excluded_not_single_target": 0,
        "kept_validation": 0,
        "kept_train": 0,
    }
    rows = []
    for split, source in (("validation", validation), ("train", train)):
        for index, raw in enumerate(source):
            counts["considered"] += 1
            if len(raw["targets"]) != 1:
                counts["excluded_not_single_target"] += 1
                continue
            answer = raw["targets"][0].strip()
            if not raw["inputs"].strip() or not answer:
                raise ValueError("Empty Wikidata question or answer")
            rows.append(
                {
                    "example_id": f"wikidataqa:{split}:{index}",
                    "source_split": split,
                    "source_index": index,
                    "source_id": f"{split}:{raw.get('idx', index)}",
                    "source_idx": raw.get("idx", index),
                    "raw_question": raw["inputs"],
                    "question": raw["inputs"],
                    "answer": " " + answer,
                }
            )
            counts["kept_" + split] += 1
    return group_questions(rows), counts


def read_json_prefix(path, count):
    """Decode only the first count JSON-array objects, incrementally.

    Later bytes can enter the text buffer but are never decoded as JSON objects.
    A full raw-byte digest must be checked by the caller before using this reader.
    """
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8") as stream:
        buffer = ""

        def skip_whitespace():
            nonlocal buffer
            while True:
                buffer = buffer.lstrip()
                if buffer:
                    return
                chunk = stream.read(65536)
                if not chunk:
                    raise ValueError("Incomplete JSON calibration prefix")
                buffer += chunk

        skip_whitespace()
        if not buffer.startswith("["):
            raise ValueError("CounterFact cache must be a JSON array")
        buffer = buffer[1:]
        for index in range(count):
            skip_whitespace()
            if index:
                if not buffer.startswith(","):
                    raise ValueError("Invalid JSON array separator")
                buffer = buffer[1:]
                skip_whitespace()
            while True:
                try:
                    value, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError:
                    chunk = stream.read(65536)
                    if not chunk:
                        raise ValueError("Incomplete JSON calibration fact") from None
                    buffer += chunk
            if not isinstance(value, dict):
                raise TypeError("Expected a CounterFact fact object")
            buffer = buffer[end:]
            yield value


def counterfact_records(raw_cache, manifest_path=HISTORICAL_MANIFEST):
    """Materialize the exact historical validation IDs without parsing tests."""
    from gate_data import preprocess, preprocessing_source_digest

    manifest = json.loads(Path(manifest_path).read_text())
    if file_digest(raw_cache) != manifest["dataset"]["sha256"]:
        raise ValueError("CounterFact raw-byte SHA256 mismatch")
    vendor = PROJECT / "vendor/laser/src/intervention_qwen3_counterfact.py"
    if (
        preprocessing_source_digest(vendor.read_text())
        != manifest["preprocessing"]["source_sha256"]
    ):
        raise ValueError("Historical CounterFact preprocessor changed")
    boundary = manifest["baseline_split"]["calibration_range"]
    if boundary[0] != 0:
        raise ValueError("Expected a calibration prefix")
    # Never decode the boundary-crossing fact, even its calibration variants.
    complete_facts = boundary[1] // 3
    prefix = list(read_json_prefix(raw_cache, complete_facts))
    if [fact["case_id"] for fact in prefix] != manifest["ordered_fact_ids"][:complete_facts]:
        raise ValueError("Calibration fact order mismatch")
    allowed = manifest["partition_example_ids"]["validation"]
    if len(set(allowed)) != len(allowed):
        raise ValueError("Duplicate historical validation IDs")
    selected = set(allowed)
    rows = []
    for row in preprocess(prefix):
        if row["example_id"] in selected:
            if manifest["assignments"][str(row["fact_id"])] != "validation":
                raise ValueError("Non-validation fact selected")
            if row["fact_id"] in manifest["baseline_split"]["boundary_crossing_fact_ids"]:
                raise ValueError("Boundary-crossing fact selected")
            rows.append({**row, "group_id": f"counterfact:{row['fact_id']}"})
    if [row["example_id"] for row in rows] != allowed:
        raise ValueError("Historical validation membership/order mismatch")
    return rows, {
        "historical_manifest": str(Path(manifest_path).resolve()),
        "historical_manifest_sha256": file_digest(manifest_path),
        "raw_cache": str(Path(raw_cache).resolve()),
        "raw_sha256": manifest["dataset"]["sha256"],
        "decoded_complete_calibration_facts": complete_facts,
        "reserved_facts_decoded": 0,
        "validation_examples": len(rows),
        "validation_ids_sha256": content_digest(allowed),
        "preprocessing": manifest["preprocessing"],
    }


def evaluate_counterfact(model, tokenizer, *, manifest_path, output, batch_size=1):
    """Use the unchanged historical evaluator on a prepared validation-only pool.

    This deliberately avoids gate_evaluation.evaluate_partition, whose generic
    loader JSON-parses the complete raw cache including reserved facts.
    """
    from gate_evaluation import _validate_identity

    # isort: split
    from intervention_qwen3_counterfact import evaluate

    manifest, rows = load_pool(manifest_path, subset="full")
    historical = json.loads(HISTORICAL_MANIFEST.read_text())
    if (
        manifest["task"] != "counterfact"
        or manifest["source"]["historical_manifest_sha256"] != file_digest(HISTORICAL_MANIFEST)
        or [row["example_id"] for row in rows] != historical["partition_example_ids"]["validation"]
        or manifest["protocol"] != SCORING_CONVENTIONS | generation_protocol("counterfact")
    ):
        raise ValueError("Expected the unchanged historical CounterFact validation pool")
    _validate_identity(model, tokenizer, historical)
    if Path(output).exists():
        raise FileExistsError(output)
    from gate_data import AnswerOnlyCollator

    collator = AnswerOnlyCollator(tokenizer, max_length=SCORING_CONVENTIONS["max_length"])
    context = min(
        SCORING_CONVENTIONS["max_length"],
        getattr(model.config, "max_position_embeddings", SCORING_CONVENTIONS["max_length"]),
    )
    for row in rows:
        prompt, target, _ = collator.encode(row)
        if max(len(prompt) + 10, len(prompt) + len(target)) > context:
            raise ValueError("CounterFact example exceeds model context")
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        return evaluate(model, tokenizer, rows, output, batch_size=batch_size)
    finally:
        for module, training in modes:
            module.training = training


def acquire(task, downloads):
    """Fetch only explicitly pinned source files through the shared fetch lock."""
    spec = SOURCES[task]
    paths, provenance = {}, []
    for split, names in spec["files"].items():
        paths[split] = []
        for name in names:
            url = (
                f"https://huggingface.co/datasets/{spec['dataset']}/resolve/"
                f"{spec['revision']}/{spec['config']}/{name}"
            )
            path, source = fetch_file(downloads, url, f"{task}-{name}")
            paths[split].append(path)
            provenance.append({**source, "split": split, "file": str(path.resolve())})
    return paths, {**spec, "acquired_files": provenance}


def parquet_rows(paths, columns):
    """Read source shards in file/row order, projecting only adapter columns."""
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
            yield from batch.to_pylist()


def prepare(
    task,
    output,
    *,
    downloads=None,
    tokenizer_path=TOKENIZER_CACHE,
    raw_cache=None,
    seed=17,
    max_groups=1000,
):
    """Acquire sources and persist an immutable processed pool and provenance."""
    if Path(output).exists():
        raise FileExistsError(output)
    if task == "counterfact":
        if raw_cache is None:
            raise ValueError(
                "CounterFact requires an existing local --counterfact-cache; no download"
            )
        rows, source = counterfact_records(raw_cache)
        # All historical validation groups are retained, regardless of cap.
        max_groups = len({row["group_id"] for row in rows})
        source["monitoring"] = "all 2631 historical validation prompts; no resampling"
    else:
        if downloads is None:
            raise ValueError("Declare the shared downloads root")
        paths, source = acquire(task, downloads)
        if task == "hotpotqa":
            from transformers import AutoTokenizer

            if Path(tokenizer_path).resolve() != TOKENIZER_CACHE.resolve():
                raise ValueError("Use the pinned cached Qwen tokenizer snapshot")
            tokenizer = AutoTokenizer.from_pretrained(
                str(tokenizer_path),
                local_files_only=True,
            )
            columns = ["id", "question", "answer"]
            rows, counts = hotpot_records(
                parquet_rows(paths["train"], columns),
                parquet_rows(paths["validation"], columns),
                tokenizer,
            )
            source["tokenizer_files"] = {
                name: file_digest(Path(tokenizer_path) / name)
                for name in ("tokenizer.json", "tokenizer_config.json")
            }
            source["filters"] = (
                "first len(source validation) training rows BEFORE filtering, then validation; "
                "strip answer; Qwen.encode(answer, add_special_tokens=False) length <=15"
            )
            source["protocol_departures"] = [
                (
                    "Qwen answer-only tokenizer without special tokens replaces Llama2 filtering "
                    "with its default special tokens; filtered membership/count may differ."
                ),
                (
                    "Appendix E says combine train and validation; vendor limits training to "
                    "the validation-length prefix before filtering; follow vendor."
                ),
            ]
        else:
            columns = ["inputs", "targets", "idx"]
            rows, counts = wikidata_records(
                parquet_rows(paths["validation"], columns),
                parquet_rows(paths["train"], columns),
            )
            source["filters"] = "validation then train; exactly one target; strip target"
            source["protocol_departures"] = [
                (
                    "Raw input retained unchanged as specified; vendor intervention strips "
                    "outer prompt whitespace."
                ),
                (
                    "Appendix E reports 20321 filtered examples; the pinned source has "
                    "20321 total rows before filtering, of which 18812 have exactly one "
                    "target. Retain the exactly-one-target filter and report actual counts."
                ),
            ]
        source["filter_counts"] = counts
        source["grouping"] = (
            "connected components of repeated source IDs and case/whitespace-normalized "
            "raw questions, before selection; no inferred semantic/entity grouping"
        )
        source["monitoring_departure"] = (
            "fixed model-independent <=1000 whole groups, not LASER's 20% tuning split"
        )
    source["adapter_sha256"] = file_digest(__file__)
    source["evidence_sha256"] = {
        name: file_digest(PROJECT / name)
        for name in (
            "vendor/laser/src/dataset_utils/hotpot.py",
            "vendor/laser/src/dataset_utils/bigbench.py",
            "vendor/laser/src/intervention_llama2_hotpot.py",
            "vendor/laser/src/intervention_llama2_bbh_qa.py",
            "vendor/laser/src/intervention_qwen3_counterfact.py",
            "papers/laser/laser-arxiv-2312.13558v1.txt",
        )
    }
    return prepare_pool(
        output,
        task=task,
        protocol=generation_protocol(task),
        records=rows,
        source=source,
        seed=seed,
        max_groups=max_groups,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*SOURCES, "counterfact"])
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New task pool directory under the persistent generation root",
    )
    parser.add_argument(
        "--downloads", type=Path, help="Shared ticket017/downloads root, with shared .download.lock"
    )
    parser.add_argument("--tokenizer-path", type=Path, default=TOKENIZER_CACHE)
    parser.add_argument(
        "--counterfact-cache",
        type=Path,
        help="Existing raw cache; hash bytes, decode calibration prefix only",
    )
    args = parser.parse_args(argv)
    result = prepare(
        args.task,
        args.output,
        downloads=args.downloads,
        tokenizer_path=args.tokenizer_path,
        raw_cache=args.counterfact_cache,
    )
    print(
        json.dumps(
            {
                "task": result["task"],
                "pool": result["pool"],
                "monitoring_examples": len(result["monitoring"]["example_ids"]),
                "source": result["source"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
