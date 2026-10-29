"""Audit individual-vector preservation and joint gate-geometry publication.

Compare every archived intervention directly with its original fixed-matrix
record, independently recompute complete RMSE matrices using CPU Torch, and
bind static/browser plot coordinates to the numerical archive. These checks
detect dropped/averaged observations, component reordering and plotting drift.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from matrix_identity_geometry import (
    TASKS,
    content_digest,
    dump,
    embedding_diagnostics,
    jsonl,
    reference,
)


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def audit(publication):
    publication = Path(publication)
    summary = json.loads((publication / "summary.json").read_text())
    archive = Path(summary["archive"])
    source_ref = summary["config"]["input"]
    assert reference(source_ref["path"]) == source_ref
    original = {r["id"]: r for r in records(source_ref["path"]) if r["family"] == "independent"}
    points = records(archive / "points.jsonl")
    metadata = records(publication / "points.jsonl")
    assert len(points) == len(metadata) == 672
    assert len({p["id"] for p in points}) == 672
    for point, meta in zip(points, metadata):
        assert {k: v for k, v in point.items() if k not in ("gates", "pattern")} == meta
        original_point = original[point["source_record"]]["raw"]["points"][
            TASKS.index(point["task"])
        ]
        np.testing.assert_array_equal(point["gates"], original_point)
        assert content_digest(point["gates"]) == point["gate_vector_digest"]
        if point["no_op"]:
            assert point["pattern"] is None
        else:
            initial = original[point["source_record"]]["initial"]
            np.testing.assert_array_equal(
                point["pattern"], (np.array(original_point) - initial) / point["change_rms"]
            )
    torch.set_num_threads(2)
    distance_matrices = {}
    for view, field in (("raw", "gates"), ("pattern", "pattern")):
        selected = [p for p in points if view == "raw" or not p["no_op"]]
        x = torch.tensor([p[field] for p in selected], dtype=torch.float64)
        distance_records = records(archive / f"distances-{view}.jsonl")
        assert [p["id"] for p in selected] == [r["id"] for r in distance_records]
        independently_computed = (
            torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist").numpy() / 32
        )
        np.testing.assert_allclose(
            [r["rmse"] for r in distance_records], independently_computed, rtol=1e-12, atol=3e-14
        )
        distance_matrices[view] = independently_computed
    embeddings = records(archive / "embeddings.jsonl")
    plotted = records(publication / "embeddings.jsonl")
    plot_audits = records(publication / "plot-audit.jsonl")
    assert len(embeddings) == len(plotted) == len(plot_audits) == 14
    active_diagnostics = []
    active = np.array([not p["no_op"] for p in points])
    active_rows = [r for r in metadata if not r["no_op"]]
    formatting_path = publication / "archive-formatting.json"
    formatting = json.loads(formatting_path.read_text()) if formatting_path.exists() else None
    for view in ("raw", "pattern"):
        name = f"neighbors-{view}.jsonl"
        grouped = records(publication / name)
        assert [r["id"] for r in grouped] == [r["id"] for r in active_rows]
        assert all(len(r["outcomes"]) == 8 for r in grouped)
        flat = [{"id": group["id"], **row} for group in grouped for row in group["outcomes"]]
        if formatting:
            proof = formatting["files"][name]
            assert content_digest(flat) == proof["canonical_flat_records_digest"]
            assert reference(proof["original"]["path"]) == proof["original"]
            assert reference(publication / name)["sha256"] == proof["grouped"]["sha256"]
    for full, small, plot in zip(embeddings, plotted, plot_audits):
        assert {k: v for k, v in full.items() if k not in ("mean", "loadings")} == small
        assert content_digest(full["coordinates"]) == plot["coordinates_digest"]
        assert content_digest(full["point_ids"]) == plot["point_ids_digest"]
        expected = [p["id"] for p in points if full["view"] == "raw" or not p["no_op"]]
        assert full["point_ids"] == expected
        published_figure = publication / "figures" / Path(plot["figure"]["path"]).name
        assert reference(published_figure)["sha256"] == plot["figure"]["sha256"]
        xy = np.asarray(full["coordinates"])
        distance = distance_matrices[full["view"]]
        if full["view"] == "raw":
            xy, distance = xy[active], distance[np.ix_(active, active)]
        active_diagnostics.append(
            {
                "view": full["view"],
                "id": full["id"],
                "active_points": len(active_rows),
                **embedding_diagnostics(distance, xy, active_rows),
            }
        )
    browser = (publication / "index.html").read_text()
    embedded = json.loads(browser.split("const DATA=", 1)[1].split(";\nconst select", 1)[0])
    assert embedded["points"] == metadata and embedded["embeddings"] == plotted
    jsonl(publication / "active-embedding-diagnostics.jsonl", active_diagnostics)
    result = {
        "points_preserved_exactly": 672,
        "raw_points": 672,
        "pattern_points": 588,
        "excluded_undefined_directions": sum(p["no_op"] for p in points),
        "complete_distance_matrices_checked_with_torch": 2,
        "figures_and_embedding_coordinate_sets_checked": 14,
        "browser_ids_and_coordinates_match_archive": True,
        "source_archive_unchanged": True,
        "all_9408_neighbor_statistics_retained": True,
        "source": reference(__file__),
    }
    dump(publication / "audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication")
    audit(parser.parse_args().publication)
