"""Acquire, tokenize or verify the pinned document-isolated FineWeb LM sample.

Run acquire before prepare; acquisition can be reused without another transfer.
All output, range caches and large intermediate files live under --output outside
Git. Tokenization loads only the already cached pinned Qwen tokenizer, never
weights. No environment installation or model evaluation is performed.
"""

import argparse
import json
from pathlib import Path

from fineweb_lm import (
    acquire,
    file_hash,
    load_prepared,
    load_tokenizer,
    prepare_documents,
    verify_source,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "prepare", "verify"))
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Persistent external FineWeb root; prepare writes its prepared/ child",
    )
    parser.add_argument("--context-length", type=int, default=512)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.action == "acquire":
        result = acquire(root)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in ("sources", "split_order")}, indent=2
            )
        )
    elif args.action == "prepare":
        verify_source(root)
        tokenizer = load_tokenizer()
        documents = [json.loads(line) for line in (root / "documents.jsonl").open()]
        result = prepare_documents(
            root / "prepared",
            documents,
            tokenizer,
            context_length=args.context_length,
            source={"root": str(root), "manifest_sha256": file_hash(root / "source.json")},
        )
        print(
            json.dumps(
                {
                    "totals": result["totals"],
                    "files": result["files"],
                    "tokenization": result["tokenization"],
                },
                indent=2,
            )
        )
    else:
        dataset = load_prepared(root / "prepared", verify=True)
        print(
            json.dumps(
                {
                    "verified": True,
                    "totals": dataset.manifest["totals"],
                    "manifest_sha256": file_hash(root / "prepared" / "manifest.json"),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
