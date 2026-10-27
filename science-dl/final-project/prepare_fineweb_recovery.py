"""Save a bounded FineWeb prefix sample, document split, and pinned token prefixes.

Byte-range Parquet reads avoid downloading the corpus. The output directory
contains raw text and token IDs for local reproduction and must live outside the
repository. Only the small manifest and token digest are intended for Git.
Teacher activations and logits are generated separately by qwen_recovery.py.
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from fineweb_recovery import (
    json_digest,
    make_manifest,
    sample_parquet,
    tokenize_documents,
    write_json,
)
from qwen_gates import MODEL, REVISION


def prepare(output, revision, shard, *, allow_tokenizer_download=False):
    output = Path(output).resolve()
    root = Path(__file__).resolve().parents[2]
    if output.is_relative_to(root):
        raise ValueError("Raw FineWeb data must live outside the repository")
    output.mkdir(parents=True, exist_ok=False)
    documents, source = sample_parquet(revision, shard)
    # Persist acquisition before tokenizer access; a tokenizer failure never
    # requires another raw-data transfer.
    write_json(output / "documents.json", documents)
    manifest = make_manifest(documents, source)
    write_json(output / "manifest.json", manifest)
    return tokenize_saved(output, allow_download=allow_tokenizer_download)


def tokenize_saved(output, *, allow_download=False):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    documents = json.loads((output / "documents.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, local_files_only=not allow_download
    )
    rows = tokenize_documents(documents, manifest, tokenizer)
    payload = {
        "manifest_sha256": json_digest(manifest),
        "rows": rows,
        "rows_sha256": json_digest(rows),
        "partition_token_counts": {
            part: sum(len(row["input_ids"]) for row in rows if row["partition"] == part)
            for part in ("fitting", "check")
        },
    }
    write_json(output / "tokens.json", payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--shard", default="sample/10BT/000_00000.parquet")
    parser.add_argument("--allow-tokenizer-download", action="store_true")
    parser.add_argument(
        "--tokenize-saved",
        action="store_true",
        help="Reuse existing raw documents after an interrupted tokenizer setup",
    )
    args = parser.parse_args()
    payload = (
        tokenize_saved(args.output, allow_download=args.allow_tokenizer_download)
        if args.tokenize_saved
        else prepare(
            args.output,
            args.dataset_revision,
            args.shard,
            allow_tokenizer_download=args.allow_tokenizer_download,
        )
    )
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
