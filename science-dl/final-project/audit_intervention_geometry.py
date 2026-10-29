"""Audit published gate figures against full numerical records with CPU Torch.

Validate complete matrix coverage, full-record digests, figure bytes, task labels,
normalized directions and PCA transforms. Independently recompute exact and
projected distances using Torch cdist so a plotting or distance-unit error is
detectable in the actual published data, beyond the small scientific fixtures.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from intervention_geometry import FAMILIES, PROJECTIONS, TASKS, content_digest, dump, reference


def audit(publication):
    publication = Path(publication)
    manifest = json.loads((publication / "publication.json").read_text())
    full_ref = manifest["full_numeric_archive"]
    assert reference(full_ref["path"]) == full_ref
    full = [json.loads(line) for line in Path(full_ref["path"]).read_text().splitlines()]
    compact = [
        json.loads(line) for line in (publication / "geometry-views.jsonl").read_text().splitlines()
    ]
    plots = [
        json.loads(line) for line in (publication / "plot-audit.jsonl").read_text().splitlines()
    ]
    expected = {(f, n, p) for f in FAMILIES for n in range(28) for p in PROJECTIONS}
    assert len(full) == len(compact) == len(plots) == 168
    assert {(r["family"], r["layer"], r["projection"]) for r in full} == expected
    checked_views = 0
    for record, small, plot in zip(full, compact, plots):
        assert record["id"] == small["id"] == plot["id"]
        assert content_digest(record) == small["full_record_digest"] == plot["record_digest"]
        assert (
            reference(publication / "figures" / (record["id"] + ".png"))["sha256"]
            == plot["figure"]["sha256"]
        )
        assert record["raw"]["labels"] == list(TASKS)
        raw = np.asarray(record["raw"]["points"])
        assert raw.shape == (8, 1024)
        delta = raw - np.asarray(record["initial"])
        magnitude = np.sqrt(np.mean(delta**2, axis=1))
        eligible = magnitude > 0
        assert record["pattern"]["labels"] == [t for t, ok in zip(TASKS, eligible) if ok]
        np.testing.assert_array_equal(
            record["pattern"]["points"], delta[eligible] / magnitude[eligible, None]
        )
        for view in ("raw", "pattern"):
            g = record[view]
            x = torch.tensor(g["points"], dtype=torch.float64).reshape(-1, 1024)
            xy = torch.tensor(g["coordinates_rmse"], dtype=torch.float64).reshape(-1, 2)
            exact = torch.cdist(x, x) / 32
            reduced = torch.cdist(xy, xy)
            np.testing.assert_allclose(g["exact_distances_rmse"], exact, atol=5e-14, rtol=1e-10)
            np.testing.assert_allclose(
                g["projected_distances_rmse"], reduced, atol=5e-14, rtol=1e-10
            )
            if len(x):
                np.testing.assert_allclose(g["mean"], x.mean(dim=0), atol=5e-15, rtol=1e-14)
            centered = (
                x
                - torch.tensor(g["centering_anchor"], dtype=torch.float64)
                - torch.tensor(g["mean_offset"], dtype=torch.float64)
            )
            basis = torch.tensor(g["loadings_2d"], dtype=torch.float64)
            np.testing.assert_allclose(xy, centered @ basis.T / 32, atol=5e-14, rtol=1e-10)
            assert g["numerical_rank"] <= max(len(x) - 1, 0)
            for key, value in small[view].items():
                assert g[key] == value
            checked_views += 1
    result = {
        "comparisons": 168,
        "views": checked_views,
        "figures": len(plots),
        "full_numeric_archive": full_ref,
        "checks": {
            "complete_fixed_matrix_coverage": True,
            "record_and_figure_hashes": True,
            "all_plotted_values_match_full_archive": True,
            "torch_independent_full_and_projected_distances": True,
            "coordinate_transform_and_mean": True,
            "per_matrix_normalized_directions": True,
        },
        "source": reference(__file__),
        "torch": torch.__version__,
    }
    dump(publication / "audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication")
    audit(parser.parse_args().publication)
