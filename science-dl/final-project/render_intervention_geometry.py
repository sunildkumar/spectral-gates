"""Render a complete figure revision from frozen gate-geometry records.

The input archive already contains gates, PCA transforms and exact distances.
This script verifies and plots those records without recomputing geometry or
loading checkpoints, so presentation revisions preserve the numerical analysis.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

from intervention_geometry import content_digest, dump, jsonl, plot_record, reference


def render(source, output):
    start, cpu = time.perf_counter(), time.process_time()
    source, output = Path(source), Path(output)
    input_ref = reference(source / "geometry.jsonl")
    records = [json.loads(line) for line in (source / "geometry.jsonl").read_text().splitlines()]
    expected = [json.loads(line) for line in (source / "plot-audit.jsonl").read_text().splitlines()]
    assert len(records) == len(expected) == 168
    assert [content_digest(r) for r in records] == [r["record_digest"] for r in expected]
    output.mkdir(parents=True, exist_ok=False)
    (output / "figures").mkdir()
    (output / "sources").mkdir()
    for name in ("intervention_geometry.py", "render_intervention_geometry.py"):
        shutil.copyfile(Path(__file__).parent / name, output / "sources" / name)
    audits = [plot_record(r, output / "figures" / (r["id"] + ".png")) for r in records]
    jsonl(output / "plot-audit.jsonl", audits)
    assert input_ref == reference(source / "geometry.jsonl")
    dump(
        output / "render.json",
        {
            "numerical_archive": input_ref,
            "unchanged_record_digests": True,
            "figures": 168,
            "views": 336,
            "sources": {p.name: reference(p) for p in (output / "sources").iterdir()},
            "wall_seconds": time.perf_counter() - start,
            "process_cpu_seconds": time.process_time() - cpu,
            "annotation": "Heatmap data remain exact RMSE; cell annotations use the displayed "
            "common scale with two decimals. Positive values below .005 scaled units show <.01.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    render(args.source, args.output)
