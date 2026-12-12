"""Audit a size's FineWeb summary directly against archived chunk losses.

Rehash each raw file, rebuild ordered masks and document losses, and verify
the published loss and paired point estimates for each of the 17 scores.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

MASK_FIELDS = (
    "example_id",
    "group_id",
    "document_index",
    "document_offset",
    "input_tokens",
    "valid_targets",
)
EXPECTED_MASK = "2537a48ffb8bbe8ba2d9ac60d10ddf2fcd46cad6d6ee9a87d749716a787abcac"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def checked(ref):
    data = Path(ref["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError(f"Archive digest mismatch: {ref['path']}")
    return data


def verify_arm(record, corpus):
    chunks = [json.loads(line) for line in checked(record["chunk_losses"]).splitlines()]
    documents = [json.loads(line) for line in checked(record["document_losses"]).splitlines()]
    result = json.loads(checked(record["result"]))
    if (
        not result["dense_restored"]
        or (result["arm"] != "base" and not result["exact_reload"])
        or result["metrics"] != record["metrics"]
    ):
        raise ValueError(f"Scorer checks failed: {result['arm']}")
    ordered_ids = [chunk["example_id"] for chunk in chunks]
    masks = [[row[field] for field in MASK_FIELDS] for row in chunks]
    if (
        len(chunks) != len(set(ordered_ids))
        or len(chunks) != corpus["chunks"]
        or digest(ordered_ids) != corpus["ordered_ids_sha256"]
        or digest(masks) != record["mask_sha256"]
        or record["mask_sha256"] != EXPECTED_MASK
    ):
        raise ValueError(f"Ordered FineWeb mask drift: {result['arm']}")
    counts = defaultdict(int)
    document_nll = defaultdict(list)
    for row in chunks:
        counts[row["group_id"]] += row["valid_targets"]
        document_nll[row["group_id"]].append(row["nll_sum"])
    expected = [
        {
            "document": key,
            "valid_targets": count,
            "nll_sum": math.fsum(document_nll[key]),
        }
        for key, count in counts.items()
    ]
    token_count = sum(counts.values())
    nll = math.fsum(row["nll_sum"] for row in chunks)
    if (
        documents != expected
        or len(documents) != corpus["documents"]
        or token_count != corpus["valid_targets"]
        or digest(counts) != corpus["document_target_counts_sha256"]
        or nll != record["metrics"]["nll_sum"]
        or nll / token_count != record["metrics"]["token_mean_ce"]
    ):
        raise ValueError(f"Raw aggregation mismatch: {result['arm']}")
    return documents


def verify(path):
    encoded = path.read_bytes()
    summary = json.loads(encoded)
    corpus = summary["corpus"]
    if len(summary["tasks"]) != 8:
        raise ValueError("Expected eight complete tasks")
    base = verify_arm(summary["base"], corpus)
    keys = [(d["document"], d["valid_targets"]) for d in base]
    max_delta_error = 0.0
    for row in summary["tasks"].values():
        gate, lora = (verify_arm(row[k], corpus) for k in ("independent", "lora"))
        if any([(d["document"], d["valid_targets"]) for d in arm] != keys for arm in (gate, lora)):
            raise ValueError("Cross-arm document pairing drift")
        for before, after, metric in (
            (base, gate, "gate_minus_dense"),
            (base, lora, "lora_minus_dense"),
            (lora, gate, "gate_minus_lora"),
        ):
            delta = (
                math.fsum(b["nll_sum"] - a["nll_sum"] for a, b in zip(before, after, strict=True))
                / corpus["valid_targets"]
            )
            max_delta_error = max(max_delta_error, abs(delta - row[metric]["delta_ce"]))
    if max_delta_error > 1e-12:
        raise ValueError("Raw paired loss differs from summary")
    return {
        "size": summary["size"],
        "summary_sha256": hashlib.sha256(encoded).hexdigest(),
        "verified_full_arms": 17,
        "mask_sha256": EXPECTED_MASK,
        "maximum_paired_delta_absolute_error": max_delta_error,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.summary), indent=2))
