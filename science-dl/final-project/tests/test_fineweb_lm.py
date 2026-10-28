"""Exercise identity groups, mmap integrity and exact causal targets without data downloads."""

import copy
import io
import json
from urllib.parse import urlsplit

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import fineweb_lm as lm


class Tokenizer:
    name_or_path = lm.MODEL
    eos_token_id = 0

    def __init__(self):
        self.init_kwargs = {"_commit_hash": lm.TOKENIZER_REVISION}

    def encode(self, text, *, add_special_tokens, truncation):
        assert not add_special_tokens and not truncation
        return [ord(char) % 7 for char in text]


def documents():
    rows = [
        {
            "document_id": str(i),
            "text": text,
            "text_sha256": lm.sha256(text.encode()),
            "source_row": i,
            "shard": "fixture",
        }
        for i, text in enumerate(("abcde", "seven00", "A", "a longer document", "natural#"))
    ]
    parts, _ = lm.split_documents(rows, train=3, validation=2)
    return [row | {"partition": part} for row, part in zip(rows, parts, strict=True)]


def prepared(tmp_path, context=4):
    root = tmp_path / "prepared"
    lm.prepare_documents(
        root, documents(), Tokenizer(), source={"fixture": True}, context_length=context
    )
    return root


def test_transitive_grouping_includes_rejected_duplicate_bridge():
    rows = [
        {"document_id": "A", "text": "x", "text_sha256": "x"},
        {"document_id": "B", "text": "y", "text_sha256": "y"},
        {"document_id": "A", "text": "y", "text_sha256": "y"},
        {"document_id": "C", "text": "z", "text_sha256": "z"},
    ]
    assert lm.identity_representatives(rows) == [0, 3]
    with pytest.raises(ValueError, match="Duplicate"):
        lm.split_documents(rows, train=3, validation=1)
    assert lm.split_documents(documents(), train=3, validation=2) == lm.split_documents(
        documents(), train=3, validation=2
    )
    for duplicate in ({"document_id": "0"}, {"text_sha256": documents()[0]["text_sha256"]}):
        rows = copy.deepcopy(documents())
        rows[1].update(duplicate)
        with pytest.raises(ValueError, match="Duplicate"):
            lm.split_documents(rows, train=3, validation=2)


@pytest.mark.parametrize("context", [2, 3, 4, 8, 512])
def test_all_document_targets_covered_once_with_remainders_and_no_cross_attention(
    tmp_path, context
):
    root = prepared(tmp_path, context)
    train = lm.load_prepared(root)
    validation = lm.load_prepared(root, partition="validation")
    assert isinstance(train.tokens, np.memmap)
    assert not {r["group_id"] for r in train} & {r["group_id"] for r in validation}
    for i, doc in enumerate(documents()):
        rows = [
            row for dataset in (train, validation) for row in dataset if row["document_index"] == i
        ]
        actual = [
            position
            for row in rows
            for position in range(
                row["document_offset"] + 1, row["document_offset"] + len(row["input_ids"])
            )
        ]
        ids = Tokenizer().encode(doc["text"], add_special_tokens=False, truncation=False) + [0]
        assert actual == list(range(1, len(ids)))
        assert rows[-1]["input_ids"][-1] == 0
        assert all(len(row["input_ids"]) <= context for row in rows)
    assert sum(r["valid_token_count"] for d in (train, validation) for r in d) == sum(
        len(row["text"]) for row in documents()
    )


def test_position_padding_preserves_real_eos_and_exact_cpu_ce(tmp_path):
    root = prepared(tmp_path)
    datasets = [lm.load_prepared(root, partition=part) for part in ("train", "validation")]
    rows = [row for dataset in datasets for row in dataset]
    batch = lm.NextTokenCollator(pad_token_id=0)(rows)
    expected_count = sum(len(row["input_ids"]) - 1 for row in rows)
    assert batch["valid_token_count"].item() == expected_count
    assert (batch["labels"][:, 0] == -100).all()
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()
    real_eos = (batch["input_ids"] == 0) & batch["attention_mask"].bool()
    real_eos[:, 0] = False
    assert real_eos.any()
    assert (batch["labels"][real_eos] == 0).all()
    # Position-defined fake logits permit direct full-document CE comparison.
    generator = torch.Generator().manual_seed(42)
    full_logits = [torch.randn(len(doc["text"]) + 1, 7, generator=generator) for doc in documents()]
    logits = torch.zeros((*batch["input_ids"].shape, 7))
    for i, row in enumerate(rows):
        begin = row["document_offset"]
        logits[i, : len(row["input_ids"])] = full_logits[row["document_index"]][
            begin : begin + len(row["input_ids"])
        ]
    actual = F.cross_entropy(
        logits[:, :-1].reshape(-1, 7), batch["labels"][:, 1:].reshape(-1), reduction="sum"
    )
    direct = sum(
        F.cross_entropy(
            scores[:-1],
            torch.tensor(
                Tokenizer().encode(doc["text"], add_special_tokens=False, truncation=False)[1:]
                + [0]
            ),
            reduction="sum",
        )
        for scores, doc in zip(full_logits, documents(), strict=True)
    )
    torch.testing.assert_close(actual, direct)
    # Token-weighted partial microbatches reproduce the unsplit loss sum/count.
    losses, counts = [], []
    for begin in range(0, len(rows), 3):
        micro = lm.NextTokenCollator(0)(rows[begin : begin + 3])
        size = micro["input_ids"].shape[1]
        losses.append(
            F.cross_entropy(
                logits[begin : begin + 3, : size - 1].reshape(-1, 7),
                micro["labels"][:, 1:].reshape(-1),
                reduction="sum",
            )
        )
        counts.append(micro["valid_token_count"])
    torch.testing.assert_close(sum(losses) / sum(counts), actual / expected_count)


def test_preserve_natural_eos_append_one_and_reproducible_arrays(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    for path in (first, second):
        lm.prepare_documents(
            path, documents(), Tokenizer(), source={"fixture": True}, context_length=4
        )
    assert (first / "manifest.json").read_bytes() == (second / "manifest.json").read_bytes()
    for name in ("tokens.u32", "chunks.npy"):
        assert lm.file_hash(first / name) == lm.file_hash(second / name)
    dataset = lm.load_prepared(first)
    tokenization = dataset.manifest["tokenization"]
    assert tokenization["documents_ending_in_natural_eos"] >= 1
    assert tokenization["natural_eos_count"] >= 1
    for doc in dataset.manifest["documents"]:
        start, count = doc["token_offset"], doc["token_count"]
        assert count == len(documents()[int(doc["document_id"])]["text"]) + 1
        assert dataset.tokens[start + count - 1] == 0


@pytest.mark.parametrize(
    "mode", ["token", "count", "chunk", "split", "identity", "totals", "policy"]
)
def test_integrity_rejects_mutated_arrays_metadata_and_grouping(tmp_path, mode):
    root = prepared(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if mode == "token":
        with (root / "tokens.u32").open("r+b") as stream:
            stream.write(b"\xff")
    elif mode == "chunk":
        chunks = np.load(root / "chunks.npy")
        chunks[0]["offset"] = 1
        np.save(root / "chunks.npy", chunks, allow_pickle=False)
        manifest["files"]["chunks.npy"]["sha256"] = lm.file_hash(root / "chunks.npy")
    elif mode == "count":
        manifest["documents"][0]["target_count"] += 1
    elif mode == "split":
        manifest["documents"][0]["partition"] = (
            "validation" if manifest["documents"][0]["partition"] == "train" else "train"
        )
    elif mode == "identity":
        manifest["documents"][1]["document_id"] = manifest["documents"][0]["document_id"]
    elif mode == "policy":
        manifest["tokenization"]["cross_document_attention"] = True
    else:
        manifest["totals"]["train"]["tokens"] += 1
    lm.write_json(manifest_path, manifest)
    with pytest.raises(ValueError):
        lm.load_prepared(root)


def test_http_ranges_are_bounded_hashed_reused_and_exact(monkeypatch, tmp_path):
    calls = []

    class Response(io.BytesIO):
        def __init__(self, request, ignored=False):
            calls.append(request)
            if request.get_method() == "HEAD":
                super().__init__(b"")
                self.headers, self.status = {"Content-Length": "10", "ETag": "etag"}, 200
            else:
                start, end = map(int, request.headers["Range"].split("=")[1].split("-"))
                super().__init__(b"0123456789"[start : end + 1])
                self.headers = {"Content-Range": f"bytes {start}-{end}/10", "ETag": "etag"}
                self.status = 200 if ignored else 206

    monkeypatch.setattr(lm.urllib.request, "urlopen", lambda req, **kw: Response(req))
    reader = lm.RangeReader("https://fixture.invalid/data", tmp_path / "cache", block_bytes=3)
    assert reader.read(8) == b"01234567"
    assert reader.transferred == 8 and len(reader.ranges) == 3
    assert all(record["end"] - record["start"] + 1 <= 3 for record in reader.ranges)
    reader.seek(0)
    assert reader.read(8) == b"01234567"
    assert reader.transferred == 8
    assert len(calls) == 4
    (tmp_path / "cache" / "0-2").write_bytes(b"xxx")
    reader.seek(0)
    with pytest.raises(ValueError, match="integrity"):
        reader.read(3)
    monkeypatch.setattr(lm.urllib.request, "urlopen", lambda req, **kw: Response(req, ignored=True))
    with pytest.raises(ValueError, match="exact byte range"):
        lm.RangeReader("https://fixture.invalid/data", tmp_path / "ignored").read(3)


def test_fail_visible_insufficient_counts_wrong_revision_and_invalid_context(tmp_path):
    with pytest.raises(ValueError, match="counts"):
        lm.split_documents(documents()[:-1])
    with pytest.raises(ValueError, match="context"):
        list(lm.chunk_spans(5, 1))
    wrong = Tokenizer()
    wrong.init_kwargs = {"_commit_hash": "wrong"}
    with pytest.raises(ValueError, match="pinned"):
        lm.prepare_documents(tmp_path / "wrong", documents(), wrong, source={})


def test_four_shard_acquisition_exact_selection_split_provenance_and_reuse(monkeypatch, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    blobs, tree = {}, []
    for shard_index, shard in enumerate(lm.SHARDS):
        table = pa.table(
            {
                "id": ["shared"] + [f"{shard_index}-{i}" for i in range(1, 12288)],
                "text": ["shared text"] + [f"Document {shard_index}/{i}" for i in range(1, 12288)],
            }
        )
        stream = io.BytesIO()
        pq.write_table(table, stream, row_group_size=4096)
        blobs[shard] = stream.getvalue()
        tree.append(
            {
                "path": shard,
                "size": len(blobs[shard]),
                "lfs": {"oid": lm.sha256(blobs[shard]), "size": len(blobs[shard])},
            }
        )
    calls = []

    class Response(io.BytesIO):
        def __init__(self, request):
            if isinstance(request, str):
                request = lm.urllib.request.Request(request)
            calls.append(request)
            if "/api/datasets/" in request.full_url:
                body = json.dumps(tree).encode()
                self.status, self.headers = 200, {"Content-Length": str(len(body))}
            else:
                shard = next(s for s in lm.SHARDS if urlsplit(request.full_url).path.endswith(s))
                blob = blobs[shard]
                self.headers = {"Content-Length": str(len(blob)), "ETag": lm.sha256(blob)}
                if request.get_method() == "HEAD":
                    body, self.status = b"", 200
                else:
                    start, end = map(int, request.headers["Range"].split("=")[1].split("-"))
                    body, self.status = blob[start : end + 1], 206
                    self.headers["Content-Range"] = f"bytes {start}-{end}/{len(blob)}"
            super().__init__(body)

    monkeypatch.setattr(lm.urllib.request, "urlopen", lambda req, **kw: Response(req))
    root = tmp_path / "fineweb"
    manifest = lm.acquire(root)
    assert manifest["counts"] == {"train": 32768, "validation": 2048}
    assert manifest["selected_per_shard"] == dict.fromkeys(lm.SHARDS, 8704)
    assert manifest["scanned_documents"] == 49152
    assert manifest["identity_groups"] == 49149
    assert manifest["body_bytes_transferred"] > 0
    assert not manifest["uniform_global_sample"]
    assert all(
        source["full_shard_sha256"] == tree[i]["lfs"]["oid"]
        for i, source in enumerate(manifest["sources"])
    )
    before = len(calls)
    assert lm.acquire(root) == manifest
    assert len(calls) == before
    record = manifest["sources"][0]["requested_ranges"][0]
    cached_range = root / "ranges" / "000_00000" / f"{record['start']}-{record['end']}"
    original_range = cached_range.read_bytes()
    cached_range.write_bytes(b"x" * len(original_range))
    with pytest.raises(ValueError, match="Range artifact"):
        lm.verify_source(root)
    cached_range.write_bytes(original_range)
    selected = [json.loads(line) for line in (root / "documents.jsonl").open()]
    assert sum(row["document_id"] == "shared" for row in selected) == 1
    assert selected[8704]["source_row"] == 1
    # A changed source text must not be accepted even if its file hash is updated.
    selected[0]["text"] += " altered"
    with (root / "documents.jsonl").open("w") as stream:
        for row in selected:
            stream.write(json.dumps(row) + "\n")
    manifest["files"]["documents.jsonl"] = {
        "sha256": lm.file_hash(root / "documents.jsonl"),
        "bytes": (root / "documents.jsonl").stat().st_size,
    }
    lm.write_json(root / "source.json", manifest)
    with pytest.raises(ValueError, match="mismatch"):
        lm.verify_source(root)
