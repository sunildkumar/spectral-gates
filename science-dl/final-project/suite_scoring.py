"""Score frozen downstream examples with shared causal answer likelihoods.

Adapters supply plain records and explicit protocols. This module binds complete
processed pools and grouped monitoring selections to hashes, then scores exact
ordered coverage using the CounterFact answer boundary and loss implementation.
It does not choose interventions, train models, or select protocols from scores.
"""

from __future__ import annotations

import json
import math
import platform
from importlib.metadata import version
from pathlib import Path

import torch
from transformers import GenerationConfig

from gate_data import AnswerOnlyCollator, answer_loss
from gate_evaluation import (
    _intervention,
    _validate_identity,
    content_digest,
    file_digest,
    write_json,
)
from qwen_gates import MODEL, REVISION
from validation_monitor import preserve_evaluation_state

# gate_data installs the existing vendored implementation's import path.
# isort: split
from intervention_qwen3_counterfact import matches, padded_inputs

MODEL_IDENTITY = {"name": MODEL, "revision": REVISION, "tokenizer_revision": REVISION}
SEED = 17
SCORING_CONVENTIONS = {
    "max_length": 2048,
    "add_special_tokens": False,
    "chat_template": None,
    "truncation": "reject",
    "answer_boundary": "CounterFact answer_tokens; exact text round trip",
    "candidate_score": "sum conditional token logprobs; no length normalization or EOS",
    "candidate_ties": "first candidate in source order; MC1 ties are incorrect",
    "generation_match": "completion only; stripped/lowercase substring",
    "do_sample": False,
    "min_new_tokens": 1,
    "generation_use_cache": True,
    "loss_use_cache": False,
    "padding": "generation left EOS; teacher forcing right EOS; masks by position",
}


def validate_records(records, protocol):
    """Reject ambiguous IDs, invalid labels and incomplete candidate groups."""
    if not records:
        raise ValueError("Empty processed pool")
    if protocol["kind"] == "generation" and (
        type(protocol.get("max_new_tokens")) is not int or protocol["max_new_tokens"] < 1
    ):
        raise ValueError("Generation requires a positive max_new_tokens")
    ids = [row["example_id"] for row in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate example IDs")
    for row in records:
        if not all(
            isinstance(row[k], str) and row[k] for k in ("example_id", "group_id", "question")
        ):
            raise ValueError("IDs and prompts must be nonempty strings")
        if protocol["kind"] == "generation":
            if not isinstance(row["answer"], str) or not row["answer"].strip():
                raise ValueError("Empty gold answer")
        else:
            choices, labels = row["candidates"], row["labels"]
            if (
                len(choices) < 2
                or len(set(choices)) != len(choices)
                or any(not isinstance(c, str) or not c.strip() for c in choices)
                or len(labels) != len(choices)
                or any(type(label) is not int or label not in (0, 1) for label in labels)
                or sum(labels) < 1
            ):
                raise ValueError("Invalid candidates/labels")
            if protocol["kind"] != "mc2" and sum(labels) != 1:
                raise ValueError("Single-gold protocol requires exactly one label")
    if protocol["kind"] not in ("generation", "candidate", "mc1", "mc2"):
        raise ValueError("Unknown scoring kind")


def monitoring_ids(records, *, seed=SEED, max_groups=1000):
    """Select groups by seeded SHA256 order, retaining original example order."""
    if type(max_groups) is not int or max_groups < 1:
        raise ValueError("max_groups must be positive")
    groups = {row["group_id"] for row in records}
    selected = set(
        sorted(groups, key=lambda group: (content_digest([seed, group]), group))[:max_groups]
    )
    return [row["example_id"] for row in records if row["group_id"] in selected]


def prepare_pool(output, *, task, protocol, records, source, seed=SEED, max_groups=1000):
    """Write a complete pool plus immutable monitoring membership and provenance.

    Records: generation uses question/answer; candidate, mc1 and mc2 use question,
    candidates (literal continuation strings), labels (0/1). Every record has
    example_id and group_id. Protocol requires kind and primary_metric; generation
    additionally requires max_new_tokens. Source contains pinned upstream identity,
    input hashes and adapter/filter evidence. Existing destinations are refused.
    """
    for key, value in SCORING_CONVENTIONS.items():
        if key in protocol and protocol[key] != value:
            raise ValueError(f"Adapter conflicts with shared scoring convention: {key}")
    protocol = SCORING_CONVENTIONS | protocol
    validate_records(records, protocol)
    if not protocol.get("primary_metric"):
        raise ValueError("Declare primary_metric before scoring")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pool = output / "pool.jsonl"
    with pool.open("w") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    manifest = {
        "schema_version": 1,
        "task": task,
        "model": MODEL_IDENTITY,
        "protocol": protocol,
        "source": source,
        "pool": {"file": pool.name, "sha256": file_digest(pool), "examples": len(records)},
        "pool_ids_sha256": content_digest([r["example_id"] for r in records]),
        "monitoring": {
            "procedure": "lowest SHA256(canonical JSON [seed, group_id]); retain pool row order",
            "seed": seed,
            "max_groups": max_groups,
            "example_ids": monitoring_ids(records, seed=seed, max_groups=max_groups),
        },
        "scorer_sha256": file_digest(__file__),
    }
    manifest["protocol_sha256"] = content_digest(protocol)
    write_json(output / "manifest.json", manifest)
    return manifest


def load_pool(manifest_path, *, subset="monitoring"):
    """Validate complete pool bytes and recompute selection before returning rows."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    if manifest["schema_version"] != 1 or manifest["model"] != MODEL_IDENTITY:
        raise ValueError("Manifest schema/model identity mismatch")
    if content_digest(manifest["protocol"]) != manifest["protocol_sha256"]:
        raise ValueError("Protocol digest mismatch")
    pool = path.parent / manifest["pool"]["file"]
    if file_digest(pool) != manifest["pool"]["sha256"]:
        raise ValueError("Pool digest mismatch")
    with pool.open() as stream:
        rows = [json.loads(line) for line in stream]
    validate_records(rows, manifest["protocol"])
    if (
        len(rows) != manifest["pool"]["examples"]
        or content_digest([r["example_id"] for r in rows]) != manifest["pool_ids_sha256"]
    ):
        raise ValueError("Pool coverage mismatch")
    selection = manifest["monitoring"]
    expected = monitoring_ids(rows, seed=selection["seed"], max_groups=selection["max_groups"])
    if expected != selection["example_ids"]:
        raise ValueError("Monitoring selection mismatch")
    if subset == "monitoring":
        selected = set(expected)
        rows = [row for row in rows if row["example_id"] in selected]
    elif subset != "full":
        raise ValueError("Subset must be monitoring or full")
    return manifest, rows


def candidate_metric(logprobs, labels, kind):
    """Compute MC2 normalized true probability mass or single-gold accuracy.

    Log probabilities are summed over each complete continuation, without length
    normalization or an appended EOS. Candidate ties choose the first source
    choice; official MC1 treats ties with a false choice as incorrect.
    """
    if (
        len(logprobs) != len(labels)
        or not logprobs
        or not all(map(math.isfinite, logprobs))
        or any(type(label) is not int or label not in (0, 1) for label in labels)
        or not 0 < sum(labels) < len(labels)
        or kind not in ("candidate", "mc1", "mc2")
    ):
        raise ValueError("Invalid/nonfinite candidate scores")
    if kind == "mc2":
        maximum = max(logprobs)
        masses = [math.exp(value - maximum) for value in logprobs]
        return sum(p for p, label in zip(masses, labels) if label) / sum(masses)
    if kind == "mc1":
        # Official MC1 requires the best true answer to strictly beat every false
        # answer. Unlike general candidate argmax, a tie is incorrect.
        gold = [value for value, label in zip(logprobs, labels) if label]
        false = [value for value, label in zip(logprobs, labels) if not label]
        if len(gold) != 1 or not false:
            raise ValueError("MC1 requires one best answer and false choices")
        return float(gold[0] > max(false))
    return float(labels[max(range(len(logprobs)), key=logprobs.__getitem__)] == 1)


def audit_pool(manifest_path, tokenizer, *, subset="full"):
    """Check every prepared continuation's boundary/context without model scoring."""
    manifest, records = load_pool(manifest_path, subset=subset)
    collator = AnswerOnlyCollator(tokenizer, max_length=manifest["protocol"]["max_length"])
    continuations = tokens = fallbacks = max_sequence = 0
    for row in records:
        answers = (
            [row["answer"]] if manifest["protocol"]["kind"] == "generation" else row["candidates"]
        )
        for answer in answers:
            prompt, target, mode = collator.encode(
                {
                    "example_id": row["example_id"],
                    "question": row["question"],
                    "answer": answer,
                }
            )
            if manifest["protocol"]["kind"] == "generation" and (
                len(prompt) + manifest["protocol"]["max_new_tokens"] > collator.max_length
            ):
                raise ValueError(f"Generation exceeds protocol context: {row['example_id']}")
            continuations += 1
            tokens += len(target)
            fallbacks += mode != "joint-prefix"
            max_sequence = max(max_sequence, len(prompt) + len(target))
    return {
        "examples": len(records),
        "groups": len({r["group_id"] for r in records}),
        "continuations": continuations,
        "continuation_tokens": tokens,
        "boundary_fallbacks": fallbacks,
        "max_sequence_tokens": max_sequence,
        "ordered_ids_sha256": content_digest([r["example_id"] for r in records]),
        "manifest_sha256": file_digest(manifest_path),
    }


def _likelihoods(model, collator, records):
    batch = collator(records)
    device = next(model.parameters()).device
    batch = {
        key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()
    }
    logits = model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).logits
    loss = answer_loss(logits, batch)
    return loss["per_example_sum"].tolist(), loss["answer_lengths"].tolist()


@torch.inference_mode()
def score_records(model, tokenizer, records, protocol, *, batch_size=1, max_length=2048):
    """Score records without loading weights; callers must validate model identity."""
    validate_records(records, protocol)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Positive batch_size required")
    collator = AnswerOnlyCollator(tokenizer, max_length=max_length)
    rows = []
    with preserve_evaluation_state(model):
        for start in range(0, len(records), batch_size):
            examples = records[start : start + batch_size]
            if protocol["kind"] == "generation":
                encoded = [collator.encode(row) for row in examples]
                limit = protocol["max_new_tokens"]
                context = min(max_length, model.config.max_position_embeddings)
                if any(len(prompt) + limit > context for prompt, _, _ in encoded):
                    raise ValueError("Generation would exceed declared context")
                device = next(model.parameters()).device
                ids, mask = padded_inputs(
                    [p for p, _, _ in encoded], tokenizer.eos_token_id, device, left=True
                )
                generated = model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    generation_config=GenerationConfig(
                        do_sample=False,
                        max_new_tokens=limit,
                        min_new_tokens=1,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    ),
                )
                nlls, counts = _likelihoods(model, collator, examples)
                for ex, tokens, nll, count, (_, _, boundary) in zip(
                    examples, generated[:, ids.shape[1] :].tolist(), nlls, counts, encoded
                ):
                    if tokenizer.eos_token_id in tokens:
                        tokens = tokens[: tokens.index(tokenizer.eos_token_id) + 1]
                    text = tokenizer.decode(
                        tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                    rows.append(
                        {
                            "example_id": ex["example_id"],
                            "group_id": ex["group_id"],
                            "completion": text,
                            "correct": matches(text, ex["answer"]),
                            "primary_score": float(matches(text, ex["answer"])),
                            "answer_nll": nll,
                            "answer_tokens": count,
                            "boundary_encoding": boundary,
                            "generated_tokens": len(tokens),
                        }
                    )
            else:
                for ex in examples:
                    candidates = [
                        {
                            "example_id": f"{ex['example_id']}:{i}",
                            "question": ex["question"],
                            "answer": c,
                        }
                        for i, c in enumerate(ex["candidates"])
                    ]
                    nlls, counts, boundaries = [], [], []
                    for index in range(0, len(candidates), batch_size):
                        part = candidates[index : index + batch_size]
                        # Validate context before any forward, including candidate tails.
                        encoding = [collator.encode(row) for row in part]
                        if any(
                            len(p) + len(t) > model.config.max_position_embeddings
                            for p, t, _ in encoding
                        ):
                            raise ValueError("Candidate exceeds model context")
                        sums, lengths = _likelihoods(model, collator, part)
                        nlls.extend(sums)
                        counts.extend(lengths)
                        boundaries.extend(mode for _, _, mode in encoding)
                    logprobs = [-value for value in nlls]
                    gold = [i for i, label in enumerate(ex["labels"]) if label]
                    rows.append(
                        {
                            "example_id": ex["example_id"],
                            "group_id": ex["group_id"],
                            "candidate_logprobs": logprobs,
                            "candidate_tokens": counts,
                            "boundary_encoding": boundaries,
                            "prediction_index": max(range(len(nlls)), key=logprobs.__getitem__),
                            "primary_score": candidate_metric(
                                logprobs, ex["labels"], protocol["kind"]
                            ),
                            "answer_nll": sum(nlls[i] for i in gold),
                            "answer_tokens": sum(counts[i] for i in gold),
                        }
                    )
        if [r["example_id"] for r in rows] != [r["example_id"] for r in records]:
            raise ValueError("Exact ordered coverage failed")
        if any(not math.isfinite(r["answer_nll"]) for r in rows):
            raise ValueError("Nonfinite gold loss")
        return rows


def evaluate_manifest(
    model,
    tokenizer,
    *,
    manifest_path,
    output_dir,
    subset="monitoring",
    method="base",
    laser=None,
    checkpoint=None,
    handle=None,
    **settings,
):
    """Evaluate a validated pool and write immutable per-example and result files."""
    manifest, records = load_pool(manifest_path, subset=subset)
    _validate_identity(model, tokenizer, manifest)
    settings = {"batch_size": 1, "max_length": 2048} | settings
    if settings.get("max_length", 2048) != manifest["protocol"]["max_length"]:
        raise ValueError("Context limit differs from frozen protocol")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    with _intervention(
        model, method=method, laser=laser, checkpoint=checkpoint, handle=handle
    ) as intervention:
        if manifest["task"] == "counterfact":
            from suite_generation import evaluate_counterfact

            with preserve_evaluation_state(model):
                evaluate_counterfact(
                    model,
                    tokenizer,
                    manifest_path=manifest_path,
                    output=output / "examples.jsonl",
                    batch_size=settings["batch_size"],
                )
            with (output / "examples.jsonl").open() as stream:
                rows = [json.loads(line) for line in stream]
            for row in rows:
                row["primary_score"] = float(row["correct"])
            if [row["example_id"] for row in rows] != [row["example_id"] for row in records]:
                raise ValueError("CounterFact exact ordered coverage failed")
        else:
            rows = score_records(model, tokenizer, records, manifest["protocol"], **settings)
    loss = sum(r["answer_nll"] for r in rows)
    count = sum(r["answer_tokens"] for r in rows)
    result = {
        "schema_version": 1,
        "metadata": {
            "model": MODEL_IDENTITY,
            "intervention": intervention,
            "manifest_sha256": file_digest(manifest_path),
            "protocol_sha256": manifest["protocol_sha256"],
            "subset": subset,
            "primary_metric": manifest["protocol"]["primary_metric"],
            "example_ids": [r["example_id"] for r in rows],
            "example_ids_sha256": content_digest([r["example_id"] for r in rows]),
            "scorer_sha256": file_digest(__file__),
            "settings": settings,
            "gold_loss_scope": "all true candidates for MC2; sole gold otherwise",
            "answer_implementation_sha256": file_digest(
                Path(__file__).parent / "vendor/laser/src/intervention_qwen3_counterfact.py"
            ),
            "collator_implementation_sha256": file_digest(Path(__file__).parent / "gate_data.py"),
            "state_preservation_sha256": file_digest(
                Path(__file__).parent / "validation_monitor.py"
            ),
            "numerics": {
                "dtype": "float32",
                "attention": "eager",
                "device": str(next(model.parameters()).device),
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "tf32_cudnn": torch.backends.cudnn.allow_tf32,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            },
            "software": {
                name: version(name)
                for name in ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")
            }
            | {"python": platform.python_version(), "cuda_runtime": torch.version.cuda},
        },
        "metrics": {
            "examples": len(rows),
            "groups": len({r["group_id"] for r in rows}),
            "coverage": 1.0,
            "pool_coverage": len(rows) / manifest["pool"]["examples"],
            "primary_score_sum": sum(r["primary_score"] for r in rows),
            "primary_score": sum(r["primary_score"] for r in rows) / len(rows),
            "answer_nll": loss,
            "answer_tokens": count,
            "token_mean_answer_loss": loss / count,
        },
    }
    if manifest["protocol"]["kind"] != "mc2":
        result["metrics"]["correct_count"] = sum(int(r["primary_score"]) for r in rows)
    with (output / "examples.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(output / "result.json", result)
    return result
