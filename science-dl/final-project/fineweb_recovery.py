"""Prepare document-separated text and bounded teacher caches for gate recovery.

Manifests bind a small, ordered FineWeb sample to immutable source rows and text
hashes before tokenization. Each document contributes one plain-text prefix.
Teacher caches store projection inputs, projection outputs, and full-vocabulary
logits separately per document on CPU. Training datasets contain only file
descriptors; the collator loads the current microbatch, allowing the shared gate
runner to prefetch an accumulation window without retaining the whole corpus.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import urllib.request
from pathlib import Path

import torch

from qwen_gates import MODEL, REVISION

DATASET = "HuggingFaceFW/fineweb"
MAX_DOCUMENTS = 256
MAX_TRANSFER = 1 << 30


def digest(value):
    return hashlib.sha256(value).hexdigest()


def json_digest(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class RangeReader(io.RawIOBase):
    """Read Parquet byte ranges with a hard body-transfer ceiling and no retries."""

    def __init__(self, url, *, limit=MAX_TRANSFER):
        self.url, self.limit, self.transferred, self.position = url, limit, 0, 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def read(self, size=-1):
        size = min(self.size - self.position, size if size >= 0 else self.size)
        if size <= 0:
            return b""
        if self.transferred + size > self.limit:
            raise RuntimeError("FineWeb transfer ceiling would be exceeded")
        start, end = self.position, self.position + size - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206 or response.headers.get("Content-Range") != (
                f"bytes {start}-{end}/{self.size}"
            ):
                raise RuntimeError("Server did not honor the exact byte range")
            body = response.read(size)
            self.transferred += len(body)
            if len(body) != size:
                raise RuntimeError("Incomplete byte range")
        self.position += size
        return body

    def readinto(self, buffer):
        body = self.read(len(buffer))
        buffer[: len(body)] = body
        return len(body)


def sample_parquet(revision, shard, *, count=40):
    """Take the first distinct nonempty documents in one pinned shard.

    At most 256 rows are inspected. This is a bounded prefix convenience sample,
    not a uniform sample of FineWeb. The split seed later shuffles assignments.
    PyArrow is an optional acquisition-only dependency.
    """
    import pyarrow.parquet as pq

    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("FineWeb requires an immutable revision")
    if not 1 <= count <= MAX_DOCUMENTS:
        raise ValueError("Document count must be within 1..256")
    if not re.fullmatch(r"sample/10BT/[0-9_]+\.parquet", shard):
        raise ValueError("Expected a FineWeb 10BT sample shard")
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{shard}"
    reader = RangeReader(url)
    parquet = pq.ParquetFile(reader)
    documents, ids, hashes = [], set(), set()
    inspected = 0
    for batch in parquet.iter_batches(batch_size=MAX_DOCUMENTS, columns=["id", "text"]):
        for row in batch.to_pylist():
            inspected += 1
            text_hash = digest(row["text"].encode())
            if row["text"].strip() and row["id"] not in ids and text_hash not in hashes:
                documents.append(
                    {
                        "document_id": row["id"],
                        "source_row": inspected - 1,
                        "text": row["text"],
                        "text_sha256": text_hash,
                    }
                )
                ids.add(row["id"])
                hashes.add(text_hash)
            if len(documents) == count or inspected == MAX_DOCUMENTS:
                break
        if len(documents) == count or inspected == MAX_DOCUMENTS:
            break
    if len(documents) != count:
        raise RuntimeError("Insufficient distinct documents within the 256-row acquisition cap")
    return documents, {
        "dataset": DATASET,
        "revision": revision,
        "shard": shard,
        "selection": "first distinct nonempty text/id pairs in shard prefix; no replacement",
        "rows_inspected": inspected,
        "body_bytes_transferred": reader.transferred,
        "transfer_cap_bytes": MAX_TRANSFER,
    }


def make_manifest(documents, source, *, seed=7, fitting=32, check=8, max_tokens=64):
    """Assign whole source documents before tokenization; persist the assignments."""
    if not 1 <= len(documents) <= MAX_DOCUMENTS:
        raise ValueError("Expected 1..256 documents")
    if fitting < 1 or check < 1 or fitting + check != len(documents):
        raise ValueError("Partition sizes must exhaust the document sample")
    if not 1 <= max_tokens <= 64:
        raise ValueError("Context limit must be within 1..64")
    ids = [row["document_id"] for row in documents]
    hashes = [digest(row["text"].encode()) for row in documents]
    if len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
        raise ValueError("Repeated document ID or content")
    order = list(range(len(documents)))
    random.Random(seed).shuffle(order)
    fit_indices = set(order[:fitting])
    manifest = {
        "version": 1,
        "source": source,
        "split_seed": seed,
        "partition_sizes": {"fitting": fitting, "check": check},
        "tokenization": {
            "model": MODEL,
            "revision": REVISION,
            "max_tokens": max_tokens,
            "add_special_tokens": False,
            "prefix_only": True,
            "instruction_formatting": False,
            "chunks_per_document": 1,
        },
        "documents": [
            {
                "document_id": row["document_id"],
                "source_row": row["source_row"],
                "text_sha256": hashes[i],
                "partition": "fitting" if i in fit_indices else "check",
            }
            for i, row in enumerate(documents)
        ],
        "partition_order": {
            "fitting": [ids[i] for i in order[:fitting]],
            "check": [ids[i] for i in order[fitting:]],
        },
    }
    return manifest


def tokenize_documents(documents, manifest, tokenizer):
    """Verify source contents and tokenize exactly one bounded prefix per document."""
    expected = make_manifest(
        documents,
        manifest["source"],
        seed=manifest["split_seed"],
        fitting=manifest["partition_sizes"]["fitting"],
        check=manifest["partition_sizes"]["check"],
        max_tokens=manifest["tokenization"]["max_tokens"],
    )
    if manifest != expected:
        raise ValueError("Manifest assignments or tokenization settings changed")
    indexed = {row["document_id"]: row for row in documents}
    if len(indexed) != len(documents) or set(indexed) != {
        row["document_id"] for row in manifest["documents"]
    }:
        raise ValueError("Manifest/document IDs disagree")
    rows = []
    for entry in manifest["documents"]:
        original = indexed[entry["document_id"]]
        if (
            digest(original["text"].encode()) != entry["text_sha256"]
            or original["source_row"] != entry["source_row"]
        ):
            raise ValueError("Source document changed")
        ids = tokenizer(
            original["text"],
            add_special_tokens=False,
            truncation=True,
            max_length=manifest["tokenization"]["max_tokens"],
        )["input_ids"]
        if not ids:
            raise ValueError("Empty tokenized document; do not silently replace it")
        rows.append(
            {"example_id": entry["document_id"], "input_ids": ids, "partition": entry["partition"]}
        )
    return rows


def memory_plan(*, documents, tokens, vocabulary, input_width, output_width, accumulation=8):
    """Conservative tensor payload bounds, excluding model/autograd and IO buffers."""
    logits = tokens * vocabulary * 4
    layer = tokens * (input_width + output_width) * 4
    return {
        "fp32_logit_bytes_per_document": logits,
        "fp32_layer_bytes_per_document": layer,
        "teacher_tensor_bytes_on_disk": documents * (logits + layer),
        # One loaded source + a padded output copy; Trainer keeps a window.
        "cpu_prefetch_tensor_bytes_bound": (accumulation + 2) * (logits + layer),
        "microbatch_size": 1,
        "accumulation_steps": accumulation,
        "excludes": "model, autograd, allocator overhead, serialized-file overhead and IO buffers",
    }


def cache_teacher(model, module_path, rows, output_dir, *, identity):
    """Stream a single teacher's detached targets to one hashed CPU file/document."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    device = next(model.parameters()).device
    modes = {module: module.training for module in model.modules()}
    captured = {}

    def capture(module, args, output):
        captured["layer_inputs"] = args[0].detach().cpu().squeeze(0).clone()
        captured["target_outputs"] = output.detach().cpu().squeeze(0).clone()

    hook = model.get_submodule(module_path).register_forward_hook(capture)
    descriptors = []
    try:
        model.eval()
        with torch.no_grad():
            for i, row in enumerate(rows):
                captured.clear()
                ids = torch.tensor([row["input_ids"]], device=device)
                logits = model(
                    input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
                ).logits
                tensors = {
                    **captured,
                    "input_ids": ids.cpu().squeeze(0),
                    "target_logits": logits.detach().cpu().squeeze(0).clone(),
                }
                if not all(torch.isfinite(value).all() for value in tensors.values()):
                    raise RuntimeError("Nonfinite teacher cache")
                paths, hashes = {}, {}
                for objective, keys in (
                    ("layer", ("layer_inputs", "target_outputs")),
                    ("full", ("input_ids", "target_logits")),
                ):
                    path = output_dir / f"{i:03d}-{objective}.pt"
                    torch.save({key: tensors[key] for key in keys}, path)
                    paths[objective] = str(path.resolve())
                    hashes[objective] = digest(path.read_bytes())
                descriptors.append(
                    {
                        "example_id": row["example_id"],
                        "partition": row["partition"],
                        "cache_paths": paths,
                        "cache_sha256": hashes,
                        "tokens": len(row["input_ids"]),
                    }
                )
                del logits, tensors
        index = {"version": 1, "identity": identity, "documents": descriptors}
        write_json(output_dir / "index.json", index)
        return index
    finally:
        hook.remove()
        for module, training in modes.items():
            module.training = training


class CacheCollator:
    """Load only this microbatch, verify hashes, and pad with an explicit loss mask."""

    def __init__(self, objective):
        if objective not in ("layer", "full"):
            raise ValueError("Expected layer or full objective")
        self.objective = objective

    def __call__(self, descriptors):
        tensors = []
        for descriptor in descriptors:
            path = Path(descriptor["cache_paths"][self.objective])
            if digest(path.read_bytes()) != descriptor["cache_sha256"][self.objective]:
                raise ValueError("Teacher cache content changed")
            values = torch.load(path, map_location="cpu", weights_only=True)
            keys = (
                ("layer_inputs", "target_outputs")
                if self.objective == "layer"
                else ("input_ids", "target_logits")
            )
            tensors.append({key: values[key] for key in keys})
        lengths = [len(row[keys[0]]) for row in tensors]
        if lengths != [row["tokens"] for row in descriptors]:
            raise ValueError("Cache token count disagrees with its descriptor")
        if any(
            len(row[key]) != length
            for row, length in zip(tensors, lengths, strict=True)
            for key in keys
        ):
            raise ValueError("Teacher cache tensors have different token counts")
        mask = torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]
        result = {
            key: torch.nn.utils.rnn.pad_sequence(
                [row[key] for row in tensors], batch_first=True, padding_value=0
            )
            for key in keys
        }
        result["valid_mask" if self.objective == "layer" else "attention_mask"] = mask.long()
        result["example_ids"] = [row["example_id"] for row in descriptors]
        return result


@torch.no_grad()
def measure(model, descriptors, objective, collator, *, batch_size=1):
    """Stream valid-position MSE and teacher-normalized MSE without retaining logits."""
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Measurement batch size must be a positive integer")
    device = next(model.parameters()).device
    modes = {module: module.training for module in model.modules()}
    error, energy, count = 0.0, 0.0, 0
    model.eval()
    try:
        for start in range(0, len(descriptors), batch_size):
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in collator(descriptors[start : start + batch_size]).items()
            }
            error += float(objective.loss_sum(model, batch))
            target_key, mask_key = (
                ("target_outputs", "valid_mask")
                if collator.objective == "layer"
                else ("target_logits", "attention_mask")
            )
            energy += float(batch[target_key][batch[mask_key].bool()].double().square().sum())
            count += objective.count(batch)
        if count == 0 or energy <= 0:
            raise ValueError("Recovery requires nonzero teacher energy and valid elements")
        return {"mse": error / count, "nmse": error / energy, "elements": count}
    finally:
        for module, training in modes.items():
            module.training = training
