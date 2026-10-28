"""Acquire pinned FineWeb prefixes and prepare document-isolated causal LM data.

Acquisition reads only Parquet id/text column ranges, retaining range digests,
row-group metadata, scanned identities and exact selected text. Whole identity
groups are deduplicated before a seeded train/validation split. Preparation
encodes full documents without a chat template and writes mmap-able uint32
tokens and a compact chunk index. No teacher outputs or model weights are used.

Chunks overlap by one token within a document. Labels are unshifted token IDs
with the first position and right padding masked; a causal LM must shift once.
Thus positions 1..N-1 of each EOS-terminated document are targets exactly once.
The overlap restores the boundary target, not the full preceding context.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

import numpy as np
import torch

DATASET = "HuggingFaceFW/fineweb"
DATASET_REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"
MODEL = "Qwen/Qwen3-0.6B-Base"
TOKENIZER_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SHARDS = tuple(f"sample/10BT/{i:03d}_00000.parquet" for i in range(4))
CHUNK_DTYPE = np.dtype(
    [("document", "<u4"), ("offset", "<u8"), ("length", "<u4"), ("targets", "<u4")]
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


class RangeReader(io.RawIOBase):
    """Validate bounded HTTP ranges and cache complete responses on persistent disk.

    Individual requests are at most 8 MiB; there is no scientific total-byte
    ceiling. Each complete response has a SHA256 and exact Content-Range. Failed
    response bytes remain accounted for in the journal. A cached range is hashed
    again before reuse. The caller holds the shared acquisition lock throughout.
    """

    def __init__(self, url, cache, *, block_bytes=8 << 20):
        super().__init__()
        if not url.startswith("https://") or block_bytes < 1:
            raise ValueError("Require HTTPS and a positive range bound")
        self.url, self.cache, self.block_bytes = url, Path(cache), block_bytes
        self.cache.mkdir(parents=True, exist_ok=True)
        self.position, self.transferred = 0, 0
        self.ranges = []
        self.journal = self.cache / "requests.jsonl"
        request = urllib.request.Request(
            url, method="HEAD", headers={"Accept-Encoding": "identity"}
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag")
            self.linked_etag = response.headers.get("x-linked-etag")
        identity = {"url": url, "size": self.size, "etag": self.etag}
        identity_path = self.cache / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError("Cached source identity changed")
        write_json(identity_path, identity)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek mode")
        position = (0, self.position, self.size)[whence] + offset
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def _range(self, start, end):
        name = f"{start}-{end}"
        path, metadata = self.cache / name, self.cache / (name + ".json")
        if path.exists() and metadata.exists():
            record = json.loads(metadata.read_text())
            body = path.read_bytes()
            if len(body) != end - start + 1 or sha256(body) != record["sha256"]:
                raise ValueError("Cached byte range integrity failure")
            self.ranges.append(record | {"cache_hit": True})
            return body
        # Distinct query keys avoid intermediary caches serving another range.
        request = urllib.request.Request(
            self.url + f"?download=true&range={start}-{end}",
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        )
        record = {"start": start, "end": end, "bytes": 0, "complete": False}
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                expected = f"bytes {start}-{end}/{self.size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Server did not honor exact byte range")
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("Encoded byte range")
                body = response.read(end - start + 2)
                record["bytes"] = len(body)
                self.transferred += len(body)
                if len(body) != end - start + 1:
                    raise ValueError("Incomplete or excessive byte range")
                record |= {
                    "complete": True,
                    "sha256": sha256(body),
                    "content_range": expected,
                    "etag": response.headers.get("ETag"),
                }
                temporary = path.with_name(path.name + ".partial")
                temporary.write_bytes(body)
                temporary.replace(path)
                write_json(metadata, record)
        finally:
            with self.journal.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        self.ranges.append(record | {"cache_hit": False})
        return body

    def read(self, size=-1):
        size = min(max(0, self.size - self.position), size if size >= 0 else self.size)
        blocks = []
        while size:
            count = min(size, self.block_bytes)
            blocks.append(self._range(self.position, self.position + count - 1))
            self.position += count
            size -= count
        return b"".join(blocks)

    def readinto(self, buffer):
        body = self.read(len(buffer))
        buffer[: len(body)] = body
        return len(body)


def identity_representatives(rows):
    """Union all scanned source-ID or exact-content matches, including bridges.

    Return each component's first nonempty representative in original row order.
    Both identities are registered even on rejected/duplicate/empty rows, so a
    later row can bridge two otherwise distinct identities.
    """
    parent = list(range(len(rows)))
    ids, hashes = {}, {}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, row in enumerate(rows):
        for mapping, key in ((ids, row["document_id"]), (hashes, row["text_sha256"])):
            if key in mapping:
                a, b = find(i), find(mapping[key])
                parent[max(a, b)] = min(a, b)
            else:
                mapping[key] = i
    selected = {}
    for i, row in enumerate(rows):
        if row.get("nonempty", bool(row.get("text", "").strip())):
            selected.setdefault(find(i), i)
    return sorted(selected.values())


def split_documents(rows, *, train=32768, validation=2048, seed=17):
    """Reject duplicate identities and freeze whole-document assignments."""
    if train < 1 or validation < 1 or train + validation != len(rows):
        raise ValueError("Exact positive train/validation document counts required")
    if identity_representatives(rows) != list(range(len(rows))):
        raise ValueError("Duplicate or empty document identity")
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    training = set(order[:train])
    return ["train" if i in training else "validation" for i in range(len(rows))], order


def acquire(output):
    """Acquire 34,816 unique documents from four explicit Parquet prefixes.

    Read complete row groups until at least 12,288 rows per shard have been
    scanned. Select the first 8,704 group representatives from each shard after
    global ID/content union. This is a convenience sample, not uniform FineWeb.
    """
    import pyarrow.parquet as pq

    executed_source = Path(__file__).read_bytes()
    output = Path(output).resolve()
    _outside_repository(output)
    output.mkdir(parents=True, exist_ok=True)
    downloads = output.parent / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    with (downloads / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (output / "source.json").exists():
            return verify_source(output)
        (output / "acquisition-source.py").write_bytes(executed_source)
        tree_path = output / "upstream-tree.json"
        tree_url = (
            f"https://huggingface.co/api/datasets/{DATASET}/tree/{DATASET_REVISION}/sample/10BT"
        )
        metadata_transferred = 0
        if not tree_path.exists():
            with urllib.request.urlopen(tree_url, timeout=90) as response:
                body = response.read(4 << 20)
                metadata_transferred = len(body)
                if len(body) == 4 << 20 or response.headers.get("Link"):
                    raise ValueError("Unexpected oversized/paginated source tree")
            json.loads(body)
            tree_path.write_bytes(body)
        upstream = {entry["path"]: entry for entry in json.loads(tree_path.read_text())}
        if any(shard not in upstream for shard in SHARDS):
            raise ValueError("Pinned upstream tree lacks requested shards")
        rows, sources = [], []
        for shard in SHARDS:
            print(f"Reading {shard} prefix", flush=True)
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/{shard}"
            with RangeReader(url, output / "ranges" / Path(shard).stem) as reader:
                if reader.size != upstream[shard]["size"]:
                    raise ValueError("Shard size disagrees with pinned upstream metadata")
                parquet = pq.ParquetFile(reader, pre_buffer=False)
                groups, source_row = [], 0
                for group_index in range(parquet.num_row_groups):
                    group = parquet.metadata.row_group(group_index)
                    columns = []
                    for j in range(group.num_columns):
                        column = group.column(j)
                        if column.path_in_schema in ("text", "id"):
                            columns.append(
                                {
                                    "name": column.path_in_schema,
                                    "file_offset": column.file_offset,
                                    "dictionary_page_offset": column.dictionary_page_offset,
                                    "data_page_offset": column.data_page_offset,
                                    "compressed_bytes": column.total_compressed_size,
                                    "uncompressed_bytes": column.total_uncompressed_size,
                                    "compression": column.compression,
                                }
                            )
                    table = parquet.read_row_group(
                        group_index, columns=["id", "text"], use_threads=False
                    )
                    for row in table.to_pylist():
                        if not isinstance(row["id"], str) or not isinstance(row["text"], str):
                            raise TypeError("Unexpected null/non-string FineWeb identity/text")
                        rows.append(
                            {
                                "document_id": row["id"],
                                "text": row["text"],
                                "text_sha256": sha256(row["text"].encode()),
                                "nonempty": bool(row["text"].strip()),
                                "shard": shard,
                                "source_row": source_row,
                                "row_group": group_index,
                            }
                        )
                        source_row += 1
                    groups.append(
                        {"index": group_index, "rows": group.num_rows, "columns": columns}
                    )
                    if source_row >= 12288:
                        break
                if source_row < 12288:
                    raise ValueError(
                        "Insufficient rows for the declared shard prefix; no replacement"
                    )
                metadata_buffer = io.BytesIO()
                parquet.metadata.write_metadata_file(metadata_buffer)
                sources.append(
                    {
                        "shard": shard,
                        "url": url,
                        "source_bytes": reader.size,
                        "etag": reader.etag,
                        "linked_etag": reader.linked_etag,
                        "upstream_lfs": upstream[shard].get("lfs"),
                        "full_shard_sha256": upstream[shard].get("lfs", {}).get("oid"),
                        "full_shard_hash_origin": "pinned HF tree LFS oid; not a local full-shard digest",
                        "full_shard_hash_verified_locally": False,
                        "rows_scanned": source_row,
                        "row_groups": groups,
                        "reserialized_parquet_metadata_sha256": sha256(metadata_buffer.getvalue()),
                        "requested_ranges": reader.ranges,
                        "range_ledger_sha256": sha256(canonical(reader.ranges)),
                        "body_bytes_transferred_this_run": reader.transferred,
                    }
                )
            print(
                f"Scanned {source_row} rows; transferred {sources[-1]['body_bytes_transferred_this_run']} bytes",
                flush=True,
            )
        representatives = identity_representatives(rows)
        quotas = dict.fromkeys(SHARDS, 0)
        selected = []
        for i in representatives:
            row = rows[i]
            if quotas[row["shard"]] < 8704:
                selected.append(row)
                quotas[row["shard"]] += 1
        if any(value != 8704 for value in quotas.values()):
            raise ValueError(f"Insufficient unique prefix documents; no replacement: {quotas}")
        partitions, split_order = split_documents(selected)
        for row, partition in zip(selected, partitions, strict=True):
            row["partition"] = partition
        scanned_path, documents_path = output / "scanned.jsonl", output / "documents.jsonl"
        for path, records in (
            (
                scanned_path,
                ({k: v for k, v in row.items() if k not in ("text", "partition")} for row in rows),
            ),
            (documents_path, selected),
        ):
            with path.with_name(path.name + ".partial").open("w") as stream:
                for row in records:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            path.with_name(path.name + ".partial").replace(path)
        manifest = {
            "version": 1,
            "dataset": DATASET,
            "revision": DATASET_REVISION,
            "config": "sample-10BT",
            "source_split": "train",
            "sources": sources,
            "selection": "first 8704 global identity representatives per shard in complete-row-group prefixes",
            "minimum_prefix_rows_per_shard": 12288,
            "shard_order": list(SHARDS),
            "within_shard_order": "ascending original row",
            "uniform_global_sample": False,
            "deduplication": "transitive union of source id OR exact UTF-8 text SHA256 across ALL scanned rows",
            "overlap_limits": "exact id/content only; no near-duplicate, downstream overlap or Qwen pretraining purity claim",
            "split_seed": 17,
            "split_algorithm": "Python random.Random(17).shuffle source-order indices; first train",
            "split_order": split_order,
            "counts": {"train": 32768, "validation": 2048},
            "selected_documents": len(selected),
            "scanned_documents": len(rows),
            "identity_groups": len(representatives),
            "selected_per_shard": quotas,
            "files": {
                p.name: {"sha256": file_hash(p), "bytes": p.stat().st_size}
                for p in (scanned_path, documents_path, tree_path, output / "acquisition-source.py")
            },
            "body_bytes_transferred": sum(
                source["body_bytes_transferred_this_run"] for source in sources
            ),
            "tree_metadata_url": tree_url,
            "tree_metadata_bytes_transferred_this_run": metadata_transferred,
            "acquisition_source_sha256": sha256(executed_source),
        }
        # Journal totals include earlier interrupted attempts as well as this run.
        manifest["body_bytes_transferred_all_attempts"] = sum(
            json.loads(line)["bytes"]
            for path in (output / "ranges").glob("*/requests.jsonl")
            for line in path.read_text().splitlines()
        )
        write_json(output / "source.json", manifest)
        return verify_source(output)


def _outside_repository(path):
    repository = Path(__file__).resolve().parents[2]
    if path.is_relative_to(repository):
        raise ValueError("Raw/prepared data must live outside the repository")


def _verify_files(root, files):
    for name, record in files.items():
        if Path(name).name != name:
            raise ValueError("Invalid manifest file path")
        path = root / name
        if path.stat().st_size != record["bytes"] or file_hash(path) != record["sha256"]:
            raise ValueError(f"Artifact integrity failure: {name}")


def verify_source(output):
    """Recompute scanned identity grouping, exact selection and seeded splits."""
    output = Path(output)
    manifest = json.loads((output / "source.json").read_text())
    if (
        manifest["dataset"],
        manifest["revision"],
        manifest["shard_order"],
        manifest["split_seed"],
    ) != (DATASET, DATASET_REVISION, list(SHARDS), 17):
        raise ValueError("Source protocol mismatch")
    _verify_files(output, manifest["files"])
    scanned = [json.loads(line) for line in (output / "scanned.jsonl").open()]
    documents = [json.loads(line) for line in (output / "documents.jsonl").open()]
    representatives = identity_representatives(scanned)
    if (
        len(scanned) != manifest["scanned_documents"]
        or len(representatives) != manifest["identity_groups"]
        or manifest["selected_documents"] != len(documents)
        or manifest["selected_per_shard"] != dict.fromkeys(SHARDS, 8704)
    ):
        raise ValueError("Scanned identity/count mismatch")
    upstream = {
        entry["path"]: entry for entry in json.loads((output / "upstream-tree.json").read_text())
    }
    if [source["shard"] for source in manifest["sources"]] != list(SHARDS):
        raise ValueError("Source shard order changed")
    for source in manifest["sources"]:
        shard = source["shard"]
        scanned_shard = [row for row in scanned if row["shard"] == shard]
        if (
            source["source_bytes"] != upstream[shard]["size"]
            or source["full_shard_sha256"] != upstream[shard]["lfs"]["oid"]
            or source["rows_scanned"] < 12288
            or source["rows_scanned"] != len(scanned_shard)
            or [row["source_row"] for row in scanned_shard] != list(range(len(scanned_shard)))
            or sum(group["rows"] for group in source["row_groups"]) != len(scanned_shard)
        ):
            raise ValueError("Shard prefix/source identity mismatch")
        ranges = source["requested_ranges"]
        if (
            "range_ledger_sha256" in source
            and sha256(canonical(ranges)) != source["range_ledger_sha256"]
        ):
            raise ValueError("Range ledger digest mismatch")
        if (
            sum(record["bytes"] for record in ranges if not record["cache_hit"])
            != source["body_bytes_transferred_this_run"]
        ):
            raise ValueError("Range transfer count mismatch")
        for record in ranges:
            start, end = record["start"], record["end"]
            path = output / "ranges" / Path(shard).stem / f"{start}-{end}"
            if (
                not 0 <= start <= end < source["source_bytes"]
                or not record["complete"]
                or end - start + 1 != record["bytes"]
                or path.stat().st_size != record["bytes"]
                or file_hash(path) != record["sha256"]
            ):
                raise ValueError("Range artifact integrity failure")
    if (
        sum(s["body_bytes_transferred_this_run"] for s in manifest["sources"])
        != manifest["body_bytes_transferred"]
    ):
        raise ValueError("Total range transfer count mismatch")
    expected, quotas = [], dict.fromkeys(SHARDS, 0)
    for i in representatives:
        row = scanned[i]
        if quotas[row["shard"]] < 8704:
            expected.append(row)
            quotas[row["shard"]] += 1
    if any(n != 8704 for n in quotas.values()) or len(documents) != 34816:
        raise ValueError("Incorrect stratified source counts")
    partitions, order = split_documents(documents)
    if order != manifest["split_order"] or manifest["counts"] != {
        "train": 32768,
        "validation": 2048,
    }:
        raise ValueError("Source split order/count mismatch")
    for actual, source, partition in zip(documents, expected, partitions, strict=True):
        if (
            {k: v for k, v in actual.items() if k not in ("text", "partition")}
            != {k: v for k, v in source.items() if k != "partition"}
            or sha256(actual["text"].encode()) != actual["text_sha256"]
            or actual["partition"] != partition
        ):
            raise ValueError("Selected source document mismatch")
    return manifest


def chunk_spans(length, context_length=512):
    """Yield (document offset, length); every post-first token is a target once."""
    if context_length < 2 or length < 2:
        raise ValueError("Need context >=2 and at least two tokens per document")
    offset = 0
    while offset < length - 1:
        count = min(context_length, length - offset)
        yield offset, count
        offset += count - 1


def load_tokenizer():
    """Resolve the exact cached HF snapshot without any tokenizer/weight download."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snapshot = snapshot_download(MODEL, revision=TOKENIZER_REVISION, local_files_only=True)
    return AutoTokenizer.from_pretrained(snapshot, local_files_only=True)


def tokenizer_identity(tokenizer):
    """Bind tokenizer files to the immutable model-specific HF cache snapshot."""
    snapshot = Path(tokenizer.name_or_path)
    if (
        snapshot.name == TOKENIZER_REVISION
        and snapshot.parent.name == "snapshots"
        and snapshot.parent.parent.name == "models--Qwen--Qwen3-0.6B-Base"
    ):
        names = (
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "added_tokens.json",
            "special_tokens_map.json",
        )
        files = {
            name: {"sha256": file_hash(snapshot / name), "bytes": (snapshot / name).stat().st_size}
            for name in names
            if (snapshot / name).is_file()
        }
        if "tokenizer.json" not in files or "tokenizer_config.json" not in files:
            raise ValueError("Incomplete pinned tokenizer snapshot")
        return {"snapshot": str(snapshot), "files": files}
    # Useful for small deterministic tokenizer implementations in CPU fixtures.
    if (
        tokenizer.name_or_path == MODEL
        and tokenizer.init_kwargs.get("_commit_hash") == TOKENIZER_REVISION
    ):
        return {"declared_model": MODEL, "declared_revision": TOKENIZER_REVISION}
    raise ValueError("Require the pinned tokenizer revision and model snapshot")


def prepare_documents(output, documents, tokenizer, *, source, context_length=512):
    """Write complete plain-text encodings, appending one EOS even after natural EOS.

    Natural EOS tokens are preserved, including a natural final EOS; one
    additional delimiter EOS is appended exactly once to every document.
    """
    executed_source = Path(__file__).read_bytes()
    output = Path(output).resolve()
    _outside_repository(output)
    if context_length < 2:
        raise ValueError("Context must be >=2")
    if tokenizer.eos_token_id is None or tokenizer.eos_token_id < 0:
        raise ValueError("Tokenizer must define EOS")
    tokenizer_source = tokenizer_identity(tokenizer)
    documents = list(documents)
    counts = {
        part: sum(row["partition"] == part for row in documents) for part in ("train", "validation")
    }
    assignments, _ = split_documents(
        documents, train=counts["train"], validation=counts["validation"]
    )
    if assignments != [row["partition"] for row in documents]:
        raise ValueError("Document partitions disagree with seeded whole-document split")
    output.mkdir(parents=True, exist_ok=False)
    (output / "preparation-source.py").write_bytes(executed_source)
    entries, chunks = [], []
    totals = {
        part: {"documents": 0, "tokens": 0, "targets": 0, "chunks": 0, "chunk_input_tokens": 0}
        for part in counts
    }
    cursor, natural_eos, terminal_eos = 0, 0, 0
    with (output / "tokens.u32").open("xb") as stream:
        for i, row in enumerate(documents):
            if sha256(row["text"].encode()) != row["text_sha256"]:
                raise ValueError("Document text hash changed")
            ids = tokenizer.encode(row["text"], add_special_tokens=False, truncation=False)
            if not ids or min(ids) < 0 or max(ids) >= 2**32:
                raise ValueError("Empty or invalid full-document tokenization; no replacement")
            natural_eos += ids.count(tokenizer.eos_token_id)
            terminal_eos += int(ids[-1] == tokenizer.eos_token_id)
            tokens = np.asarray(ids + [tokenizer.eos_token_id], dtype="<u4")
            tokens.tofile(stream)
            spans = list(chunk_spans(len(tokens), context_length))
            entries.append(
                {
                    **{k: v for k, v in row.items() if k not in ("text", "nonempty")},
                    "token_offset": cursor,
                    "token_count": len(tokens),
                    "tokens_sha256": sha256(tokens.tobytes()),
                    "target_count": len(tokens) - 1,
                    "chunk_start": len(chunks),
                    "chunk_count": len(spans),
                }
            )
            for offset, count in spans:
                chunks.append((i, offset, count, count - 1))
            part = totals[row["partition"]]
            for key, value in {
                "documents": 1,
                "tokens": len(tokens),
                "targets": len(tokens) - 1,
                "chunks": len(spans),
                "chunk_input_tokens": sum(n for _, n in spans),
            }.items():
                part[key] += value
            cursor += len(tokens)
            if (i + 1) % 2048 == 0:
                print(f"Encoded {i + 1}/{len(documents)} documents; {cursor} tokens", flush=True)
    np.save(output / "chunks.npy", np.asarray(chunks, dtype=CHUNK_DTYPE), allow_pickle=False)
    manifest = {
        "version": 1,
        "source": source,
        "documents": entries,
        "totals": totals,
        "tokenization": {
            "model": MODEL,
            "revision": TOKENIZER_REVISION,
            "context_length": context_length,
            "artifacts": tokenizer_source,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.eos_token_id,
            "add_special_tokens": False,
            "truncation": False,
            "chat_template": False,
            "eos_policy": "preserve all natural EOS; append exactly one extra delimiter EOS",
            "natural_eos_count": natural_eos,
            "documents_ending_in_natural_eos": terminal_eos,
            "packing": "none; document-only chunks with one-token overlap; keep final short chunk",
            "labels": "unshifted; first position and right padding -100; causal LM shifts exactly once",
            "targets": "each document token position 1..N-1 exactly once, including appended EOS",
            "cross_document_attention": False,
            "cross_document_targets": False,
            "context_boundary_limit": "overlap preserves the boundary target but only one preceding context token",
        },
        "split_seed": 17,
        "token_dtype": "<u4",
        "document_order": "selected source order",
        "files": {
            name: {"sha256": file_hash(output / name), "bytes": (output / name).stat().st_size}
            for name in ("tokens.u32", "chunks.npy", "preparation-source.py")
        },
        "preparation_source_sha256": sha256(executed_source),
    }
    write_json(output / "manifest.json", manifest)
    load_prepared(output, verify=True)
    return manifest


class FineWebLMDataset:
    """Map compact document/chunk metadata to CPU next-token examples."""

    def __init__(self, root, manifest, partition):
        if partition not in ("train", "validation"):
            raise ValueError("Unknown partition")
        self.manifest, self.partition = manifest, partition
        self.tokens = np.memmap(Path(root) / "tokens.u32", mode="r", dtype="<u4")
        self.chunks = np.load(Path(root) / "chunks.npy", mmap_mode="r", allow_pickle=False)
        self.indices = np.asarray(
            [
                i
                for i, chunk in enumerate(self.chunks)
                if manifest["documents"][int(chunk["document"])]["partition"] == partition
            ],
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        chunk = self.chunks[self.indices[index]]
        document = self.manifest["documents"][int(chunk["document"])]
        offset, length = int(chunk["offset"]), int(chunk["length"])
        begin = document["token_offset"] + offset
        return {
            "example_id": f"{document['document_id']}:{offset}",
            "group_id": document["document_id"],
            "document_index": int(chunk["document"]),
            "document_offset": offset,
            "input_ids": self.tokens[begin : begin + length].astype(np.int64),
            "valid_token_count": int(chunk["targets"]),
        }


def load_prepared(output, *, partition="train", verify=True):
    """Load mmap arrays and, by default, verify hashes and every target span/count."""
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    if (
        manifest["tokenization"]["revision"] != TOKENIZER_REVISION
        or manifest["tokenization"]["model"] != MODEL
    ):
        raise ValueError("Tokenizer identity changed")
    if verify:
        policy = manifest["tokenization"]
        if (
            manifest["token_dtype"] != "<u4"
            or manifest["split_seed"] != 17
            or policy["cross_document_attention"]
            or policy["cross_document_targets"]
            or policy["truncation"]
            or policy["chat_template"]
            or policy["add_special_tokens"]
            or policy["eos_token_id"] != policy["pad_token_id"]
            or policy["packing"]
            != "none; document-only chunks with one-token overlap; keep final short chunk"
            or policy["labels"]
            != "unshifted; first position and right padding -100; causal LM shifts exactly once"
        ):
            raise ValueError("Causal LM protocol integrity failure")
        _verify_files(output, manifest["files"])
        tokens = np.memmap(output / "tokens.u32", mode="r", dtype="<u4")
        chunks = np.load(output / "chunks.npy", mmap_mode="r", allow_pickle=False)
        if chunks.dtype != CHUNK_DTYPE:
            raise ValueError("Chunk dtype mismatch")
        totals = {
            part: dict.fromkeys(
                ("documents", "tokens", "targets", "chunks", "chunk_input_tokens"), 0
            )
            for part in ("train", "validation")
        }
        cursor, chunk_cursor, identities = 0, 0, []
        for i, doc in enumerate(manifest["documents"]):
            identities.append({**doc, "nonempty": True})
            count = doc["token_count"]
            spans = list(chunk_spans(count, manifest["tokenization"]["context_length"]))
            actual = chunks[chunk_cursor : chunk_cursor + len(spans)]
            expected = np.asarray([(i, offset, n, n - 1) for offset, n in spans], dtype=CHUNK_DTYPE)
            body = tokens[cursor : cursor + count]
            if (
                doc["token_offset"] != cursor
                or doc["chunk_start"] != chunk_cursor
                or doc["chunk_count"] != len(spans)
                or doc["target_count"] != count - 1
                or not np.array_equal(actual, expected)
                or len(body) != count
                or body[-1] != manifest["tokenization"]["eos_token_id"]
                or sha256(body.tobytes()) != doc["tokens_sha256"]
            ):
                raise ValueError("Document/chunk coverage integrity failure")
            part = totals[doc["partition"]]
            for key, value in {
                "documents": 1,
                "tokens": count,
                "targets": count - 1,
                "chunks": len(spans),
                "chunk_input_tokens": sum(n for _, n in spans),
            }.items():
                part[key] += value
            cursor += count
            chunk_cursor += len(spans)
        if cursor != len(tokens) or chunk_cursor != len(chunks) or totals != manifest["totals"]:
            raise ValueError("Prepared totals/array coverage mismatch")
        assignments, _ = split_documents(
            identities,
            train=totals["train"]["documents"],
            validation=totals["validation"]["documents"],
        )
        if assignments != [doc["partition"] for doc in identities]:
            raise ValueError("Prepared split changed")
        source = manifest["source"]
        if "root" in source:
            source_root = Path(source["root"])
            if file_hash(source_root / "source.json") != source["manifest_sha256"]:
                raise ValueError("Acquisition manifest changed")
            verify_source(source_root)
            originals = [json.loads(line) for line in (source_root / "documents.jsonl").open()]
            for doc, original in zip(manifest["documents"], originals, strict=True):
                if any(
                    doc[key] != value
                    for key, value in original.items()
                    if key not in ("text", "nonempty")
                ):
                    raise ValueError("Prepared source identity mismatch")
    return FineWebLMDataset(output, manifest, partition)


class NextTokenCollator:
    """Right-pad by position; return unshifted labels and scored target count.

    Pass only input_ids/attention_mask/labels to a Hugging Face causal LM.
    valid_token_count is the scalar denominator for loss-sum aggregation across
    microbatches; it excludes first positions, overlap context and padding.
    """

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, rows):
        if not rows:
            raise ValueError("Empty batch")
        lengths = torch.tensor([len(row["input_ids"]) for row in rows])
        if bool((lengths < 2).any()):
            raise ValueError("Each chunk must contain a next-token target")
        ids = torch.full((len(rows), int(lengths.max())), self.pad_token_id, dtype=torch.long)
        for i, row in enumerate(rows):
            if row["valid_token_count"] != len(row["input_ids"]) - 1:
                raise ValueError("Declared target count mismatch")
            ids[i, : lengths[i]] = torch.as_tensor(row["input_ids"], dtype=torch.long)
        mask = torch.arange(ids.shape[1])[None, :] < lengths[:, None]
        labels = ids.clone()
        labels[~mask] = -100
        labels[:, 0] = -100
        return {
            "input_ids": ids,
            "attention_mask": mask.long(),
            "labels": labels,
            "valid_token_count": (labels[:, 1:] != -100).sum(),
        }
