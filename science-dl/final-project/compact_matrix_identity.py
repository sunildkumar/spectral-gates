"""Losslessly group published neighbor statistics while preserving original bytes.

Save the original flat JSONL files outside Git, group their statistics by point,
and verify exact parsed-record equality plus a canonical digest after flattening.
No distances, coordinates, labels or floating-point measurements are recomputed.
"""

import argparse
import json
import shutil
from pathlib import Path

from matrix_identity_geometry import content_digest, dump, jsonl, pack_neighbors, reference


def compact(publication, backup):
    publication, backup = Path(publication), Path(backup)
    backup.mkdir(parents=True, exist_ok=False)
    evidence = {}
    for view in ("raw", "pattern"):
        name = f"neighbors-{view}.jsonl"
        source = publication / name
        original = [json.loads(line) for line in source.read_text().splitlines()]
        assert len(original) == 4704 and "outcomes" not in original[0]
        shutil.copyfile(source, backup / name)
        packed = pack_neighbors(original)
        jsonl(source, packed)
        reread = [json.loads(line) for line in source.read_text().splitlines()]
        flat = [{"id": group["id"], **row} for group in reread for row in group["outcomes"]]
        assert flat == original and content_digest(flat) == content_digest(original)
        evidence[name] = {
            "original": reference(backup / name),
            "grouped": reference(source),
            "original_records": len(original),
            "grouped_records": len(packed),
            "parsed_records_identical_after_flattening": True,
            "canonical_flat_records_digest": content_digest(flat),
        }
    dump(
        publication / "archive-formatting.json",
        {
            "files": evidence,
            "canonical_serialization": "Existing transfer content_digest: sorted-key compact JSON "
            "of the original ordered flat record list, without rounding.",
            "source": reference(__file__),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication")
    parser.add_argument("--backup", required=True)
    args = parser.parse_args()
    compact(args.publication, args.backup)
