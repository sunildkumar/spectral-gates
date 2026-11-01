"""Reproducible CounterFact fitting/validation partitions and answer-only batches.

Ticket 007. Every compared method loads the same persisted manifest so that
data assignments cannot drift with training seeds, batch sizes, or method
execution order. The historical LASER baseline's ordered 20%/80%
calibration/test split is preserved untouched; new fitting/validation
partitions are defined inside the calibration-only portion, grouped by fact.
"""

import argparse
import ast
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import torch

# Share the vendored baseline's preprocessing, tokenization, padding, and
# answer-loss code so the gate-training batches cannot drift from the
# evaluator's semantics (ticket 007: shared code, not a second implementation).
_VENDOR_SRC = Path(__file__).resolve().parent / "vendor/laser/src"
if str(_VENDOR_SRC) not in sys.path:
    sys.path.insert(0, str(_VENDOR_SRC))
from intervention_qwen3_counterfact import (
    DATA_URL,
    MODEL,
    UPSTREAM,
    answer_nll,
    answer_tokens,
    preprocess,
    split_manifest,
)

MANIFEST_VERSION = 1
SPLIT_SEED = 7  # Dataset-split seed; never reuse for training or shuffle seeds.
FITTING_FRACTION = 0.8
VALIDATION_FRACTION = 0.2
DIAGNOSTICS_SIZE = 24
PREPROCESSING_VERSION = "counterfact-ordered-three-prompts-v1"
PREPROCESSING_FUNCTIONS = ("preprocess", "split_manifest")
# Immutable Qwen3-0.6B Base revision recorded for the LASER runs
# (experiments/laser/*/config.json). Explicit configuration value: never
# silently substitute the latest revision.
MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"

FITTING = "fitting"
VALIDATION = "validation"
EXCLUDED_TEST = "excluded_test_fact"
EXCLUDED_CROSSING = "excluded_boundary_crossing"
ASSIGNMENTS = (FITTING, VALIDATION, EXCLUDED_TEST, EXCLUDED_CROSSING)


def assign_partitions(
    fact_ids,
    test_fact_ids,
    crossing_fact_ids,
    *,
    seed=SPLIT_SEED,
    fitting_fraction=FITTING_FRACTION,
):
    """Assign each fact to fitting/validation or record its exclusion.

    Only facts entirely inside the baseline calibration range are eligible;
    facts represented in the test partition (including the single fact that
    can straddle the contiguous calibration/test boundary) are excluded and
    recorded, never silently rewritten. Eligible facts are shuffled once with
    a dedicated seeded RNG, then split contiguously: fitting receives
    ``int(fitting_fraction * n)`` facts (round toward zero, deterministic),
    validation receives the remainder. The same seed and inputs always
    reproduce the same assignment; training and shuffle seeds play no role.
    """
    if not 0.0 <= fitting_fraction <= 1.0:
        raise ValueError("fitting_fraction must be within [0, 1]")
    fact_ids = [str(f) for f in fact_ids]
    if len(set(fact_ids)) != len(fact_ids):
        raise ValueError("Fact IDs must be unique")
    test_fact_ids = {str(f) for f in test_fact_ids}
    crossing_fact_ids = {str(f) for f in crossing_fact_ids}
    if test_fact_ids - set(fact_ids):
        raise ValueError("Test facts must belong to the dataset")
    if crossing_fact_ids - test_fact_ids:
        raise ValueError("Boundary-crossing facts must be recorded as test facts")
    eligible = [f for f in fact_ids if f not in test_fact_ids]
    shuffled = list(eligible)
    random.Random(seed).shuffle(shuffled)
    n_fitting = int(fitting_fraction * len(shuffled))
    return {
        **{f: FITTING for f in shuffled[:n_fitting]},
        **{f: VALIDATION for f in shuffled[n_fitting:]},
        **{f: EXCLUDED_CROSSING for f in sorted(crossing_fact_ids)},
        **{f: EXCLUDED_TEST for f in sorted(test_fact_ids - crossing_fact_ids)},
    }


def partition_example_ids(examples, assignments):
    """Ordered example IDs per partition, preserving baseline example order."""
    partitions = {name: [] for name in (FITTING, VALIDATION)}
    for example in examples:
        assignment = assignments[str(example["fact_id"])]
        if assignment in partitions:
            partitions[assignment].append(example["example_id"])
    return partitions


def build_manifest(
    raw,
    digest,
    *,
    revision=MODEL_REVISION,
    seed=SPLIT_SEED,
    fitting_fraction=FITTING_FRACTION,
    diagnostics_size=DIAGNOSTICS_SIZE,
):
    """Build the versioned split manifest from the raw CounterFact JSON.

    Persisted assignments (not just the seed), the dataset digest, the
    preprocessing version, the model/tokenizer revision, and the split
    settings are all recorded so any method can reconstruct and verify the
    exact partitions.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Model/tokenizer revision must be an immutable commit SHA")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Dataset digest must be a SHA-256 hex digest")
    if diagnostics_size < 1:
        raise ValueError("Diagnostics subset must be non-empty")
    examples = preprocess(raw)
    baseline = split_manifest(raw, examples, digest)
    boundary = baseline["calibration_range"][1]
    test_fact_ids = {x["fact_id"] for x in examples[boundary:]}
    assignments = assign_partitions(
        baseline["ordered_fact_ids"],
        test_fact_ids,
        baseline["boundary_crossing_fact_ids"],
        seed=seed,
        fitting_fraction=fitting_fraction,
    )
    partitions = partition_example_ids(examples, assignments)
    diagnostics_ids = partitions[FITTING][:diagnostics_size]
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset": {
            "url": DATA_URL,
            "sha256": digest,
            "canonical_json_sha256": canonical_dataset_digest(raw),
            "facts": len(raw),
            "processed_examples": len(examples),
        },
        "preprocessing": {
            "module": "vendor/laser/src/intervention_qwen3_counterfact.py",
            "upstream_commit": UPSTREAM,
            "version": PREPROCESSING_VERSION,
            "source_scope": list(PREPROCESSING_FUNCTIONS),
            "source_hash_method": "ast.dump(include_attributes=False)",
            "source_sha256": preprocessing_source_digest(
                (_VENDOR_SRC / "intervention_qwen3_counterfact.py").read_text()
            ),
            "example_id_rule": baseline["example_id_rule"],
            "ordering": baseline["ordering"],
        },
        "model": {"name": MODEL, "revision": revision, "tokenizer_revision": revision},
        "baseline_split": {
            "calibration_range": baseline["calibration_range"],
            "test_range": baseline["test_range"],
            "range_convention": baseline["range_convention"],
            "boundary_crossing_fact_ids": baseline["boundary_crossing_fact_ids"],
        },
        "split_settings": {
            "split_seed": seed,
            "fitting_fraction": fitting_fraction,
            "validation_fraction": round(1.0 - fitting_fraction, 10),
            "rounding": "fitting = int(fraction * eligible_facts); "
            "validation receives the remainder",
            "grouping": "assignments are per fact; all three "
            "variants of a fact share its assignment",
            "diagnostics_size": diagnostics_size,
        },
        "ordered_fact_ids": baseline["ordered_fact_ids"],
        "ordered_example_ids": [x["example_id"] for x in examples],
        "assignments": assignments,
        "partition_example_ids": partitions,
        "diagnostics_example_ids": diagnostics_ids,
    }


def save_manifest(manifest, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, allow_nan=False) + "\n")


def load_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(f"Unsupported manifest version: {manifest.get('manifest_version')}")
    return manifest


def load_manifest_and_validate(path, raw, digest):
    """Load a manifest and verify it against the supplied dataset contents."""
    manifest = load_manifest(path)
    validate_manifest(raw, digest, manifest)
    return manifest


def validate_manifest(raw, digest, manifest):
    """Rebuild every assignment from the supplied dataset and verify the manifest.

    The digest argument alone is not trusted: assignments, partition IDs, and
    the diagnostics subset are recomputed from the raw data and compared, and
    fact-level overlap with the baseline test partition is asserted.
    """
    expected = build_manifest(
        raw,
        digest,
        revision=manifest["model"]["revision"],
        seed=manifest["split_settings"]["split_seed"],
        fitting_fraction=manifest["split_settings"]["fitting_fraction"],
        diagnostics_size=manifest["split_settings"]["diagnostics_size"],
    )
    mismatched = [key for key in expected if expected[key] != manifest.get(key)]
    if mismatched:
        raise ValueError(f"Manifest does not match dataset contents/settings: {mismatched}")
    return True


def preprocessing_source_digest(source):
    """Hash only the preprocessing/split ASTs, ignoring comments and other evaluator code.

    These two functions currently depend only on builtins and their arguments.
    If preprocessing gains module-level constants or helpers, extend this scope
    and increment PREPROCESSING_VERSION in the same reviewed change.
    """
    definitions = {
        node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
    }
    if any(name not in definitions for name in PREPROCESSING_FUNCTIONS):
        raise ValueError("Missing expected preprocessing/split function")
    tree = ast.Module(body=[definitions[name] for name in PREPROCESSING_FUNCTIONS], type_ignores=[])
    return raw_dataset_digest(ast.dump(tree, include_attributes=False).encode("utf-8"))


def canonical_dataset_digest(raw):
    """Bind every JSON value, including text, independently of caller-supplied digests."""
    return raw_dataset_digest(
        json.dumps(
            raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    )


def read_dataset(path):
    """Read raw JSON and compute its byte digest together (no trusted digest argument)."""
    data = Path(path).read_bytes()
    return json.loads(data), raw_dataset_digest(data)


def load_partition(path, dataset_path, partition):
    """Validated named examples, in original order; test access is explicitly named."""
    if partition not in (FITTING, VALIDATION, "diagnostics", "test"):
        raise ValueError(f"Unknown partition: {partition}")
    raw, digest = read_dataset(dataset_path)
    manifest = load_manifest_and_validate(path, raw, digest)
    examples = preprocess(raw)
    if partition == "test":
        start, end = manifest["baseline_split"]["test_range"]
        return examples[start:end]
    ids = (
        manifest["diagnostics_example_ids"]
        if partition == "diagnostics"
        else manifest["partition_example_ids"][partition]
    )
    by_id = {x["example_id"]: x for x in examples}
    return [by_id[i] for i in ids]


def raw_dataset_digest(raw_bytes):
    return hashlib.sha256(raw_bytes).hexdigest()


class AnswerOnlyCollator:
    """Right-padded answer-only batches with prompt/padding labels set to -100.

    Tokenization reuses the vendored ``answer_tokens`` boundary handling, so
    joint-prefix encodings and separate-continuation fallbacks match the
    evaluator exactly. Padding is masked by position (attention mask and
    labels), never by token identity, because the pad token may equal EOS.
    Examples whose complete prompt-plus-answer exceeds ``max_length`` are
    rejected rather than silently truncated; an answer is never cut.
    Identity defaults to the verified loader's tokenizer marker when present;
    otherwise legacy 0.6B defaults apply. Other direct loaders must supply both
    ``model_name`` and immutable ``revision`` explicitly.

    ``model_inputs(batch)`` returns only the tensors a causal LM forward
    accepts, so metadata (lengths, example IDs) is retained for metrics
    without being forwarded as unsupported arguments to the model.
    """

    def __init__(self, tokenizer, *, max_length=2048, pad_id=None, revision=None, model_name=None):
        identity = getattr(tokenizer, "_nyu_model_identity", None)
        if revision is None:
            revision = identity["revision"] if identity else MODEL_REVISION
        if model_name is None:
            model_name = identity["name"] if identity else MODEL
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("Tokenizer model name must be nonempty")
        if identity and (revision != identity["revision"] or model_name != identity["name"]):
            raise ValueError("Collator identity disagrees with the verified tokenizer")
        if not isinstance(max_length, int) or max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Tokenizer revision must be an immutable commit SHA")
        self.revision = revision
        self.model_name = model_name
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_id = pad_id if pad_id is not None else tokenizer.eos_token_id

        if self.pad_id is None:
            raise ValueError("An explicit pad token or tokenizer EOS token is required")

    def tokenization_metadata(self):
        """Persist this with any downstream tokenized cache, never just token IDs."""
        return {
            "model": self.model_name,
            "tokenizer_revision": self.revision,
            "max_length": self.max_length,
            "pad_id": self.pad_id,
            "padding_side": "right",
            "add_special_tokens": False,
            "truncation": "reject",
            "boundary": "shared answer_tokens",
        }

    def encode(self, example):
        prompt, target, mode = answer_tokens(self.tokenizer, example["question"], example["answer"])
        if self.max_length is not None and len(prompt) + len(target) > self.max_length:
            raise ValueError(
                f"Example {example.get('example_id')!r} needs "
                f"{len(prompt) + len(target)} tokens > max_length={self.max_length}; "
                "refusing to truncate prompt or answer"
            )
        return prompt, target, mode

    def __call__(self, examples):
        if not examples:
            raise ValueError("Cannot collate an empty batch")
        encoded = [self.encode(ex) for ex in examples]
        sequences = [p + t for p, t, _ in encoded]
        width = max(map(len, sequences))
        input_ids, attention_mask, labels = [], [], []
        for prompt, target, _ in encoded:
            padding = width - len(prompt) - len(target)
            input_ids.append(prompt + target + [self.pad_id] * padding)
            attention_mask.append([1] * (len(prompt) + len(target)) + [0] * padding)
            labels.append([-100] * len(prompt) + target + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "example_ids": [ex["example_id"] for ex in examples],
            "prompt_lengths": [len(p) for p, _, _ in encoded],
            "answer_lengths": [len(t) for _, t, _ in encoded],
        }

    @staticmethod
    def model_inputs(batch):
        """The tensor subset accepted by the model forward (no metadata)."""
        return {
            key: value
            for key, value in batch.items()
            if key in ("input_ids", "attention_mask", "labels")
        }


def answer_loss(logits, batch):
    """Per-example summed answer NLL consistent with the LASER evaluator.

    Returns per-example sums and token counts. Documented reduction semantics
    for the training runner (ticket 008 owns accumulation normalization):
    token-weighted mean is ``sum(per_example_sum) / sum(answer_lengths)``;
    example-weighted mean is ``mean(per_example_sum / answer_lengths)``.
    """
    prompt_lengths = batch["prompt_lengths"]
    answer_lengths = batch["answer_lengths"]
    if logits.shape[0] != len(prompt_lengths):
        raise ValueError("Logits batch does not match collator metadata")
    per_example_sum = []
    for index, (prompt_length, answer_length) in enumerate(zip(prompt_lengths, answer_lengths)):
        length = prompt_length + answer_length
        if (
            not 1
            <= answer_length
            == int(batch["labels"][index][prompt_length:length].ne(-100).sum())
        ):
            raise ValueError(f"Row {index}: labels/answer-length metadata mismatch")
        per_example_sum.append(
            answer_nll(
                logits[index : index + 1, :length],
                batch["input_ids"][index : index + 1, :length],
                prompt_length,
            )
        )
    return {
        "per_example_sum": torch.stack(per_example_sum),
        "answer_lengths": torch.tensor(answer_lengths, device=logits.device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Existing CounterFact JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Immutable LASER model/tokenizer SHA")
    args = parser.parse_args()
    raw, digest = read_dataset(args.dataset)
    manifest = build_manifest(raw, digest, revision=args.revision)
    if len(manifest["diagnostics_example_ids"]) != DIAGNOSTICS_SIZE:
        raise ValueError("Dataset too small for the required 24-example diagnostic subset")
    save_manifest(manifest, args.output)
    load_manifest_and_validate(args.output, raw, digest)
    print(
        json.dumps(
            {
                "manifest": str(args.output),
                "sha256": digest,
                "counts": {p: len(ids) for p, ids in manifest["partition_example_ids"].items()},
                "diagnostics": len(manifest["diagnostics_example_ids"]),
            }
        )
    )


if __name__ == "__main__":
    main()
