"""Validate a frozen task pool or score it with the pinned base checkpoint.

Validation needs only prepared data. Scoring loads the immutable local checkpoint
and writes per-example evidence; use it for separately authorized baseline work,
not during dataset preparation.
"""

import argparse
import json
from pathlib import Path

from gate_evaluation import load_pretrained
from qwen_gates import MODEL, REVISION
from suite_scoring import audit_pool, evaluate_manifest, load_pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "audit", "score"])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--subset", choices=["monitoring", "full"], default="monitoring")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args()
    if args.command == "validate":
        manifest, rows = load_pool(args.manifest, subset=args.subset)
        print(
            json.dumps(
                {
                    "task": manifest["task"],
                    "subset": args.subset,
                    "examples": len(rows),
                    "groups": len({r["group_id"] for r in rows}),
                    "protocol_sha256": manifest["protocol_sha256"],
                }
            )
        )
        return
    if args.command == "audit":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL,
            revision=REVISION,
            local_files_only=True,
            use_fast=True,
        )
        print(json.dumps(audit_pool(args.manifest, tokenizer, subset=args.subset)))
        return
    if args.output is None:
        parser.error("score requires --output")
    model, tokenizer = load_pretrained()
    result = evaluate_manifest(
        model,
        tokenizer,
        manifest_path=args.manifest,
        subset=args.subset,
        output_dir=args.output,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    print(json.dumps(result["metrics"]))


if __name__ == "__main__":
    main()
