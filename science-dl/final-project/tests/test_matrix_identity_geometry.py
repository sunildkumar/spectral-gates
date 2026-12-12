"""Scientific fixtures distinguish matrix identity, task identity and tied controls."""

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="Joint geometry fixtures use the geometry-analysis group")
pytest.importorskip("scipy", reason="Joint geometry fixtures use the geometry-analysis group")

# Skip before importing the optional numerical analysis module in base environments.
import matrix_identity_geometry as analysis


def fixture():
    rows = [
        {
            "id": f"{m}/{t}",
            "matrix": f"matrix{m}",
            "projection": "gate_proj",
            "layer": m,
            "task": t,
            "no_op": False,
            "change_rms": 0.1,
            "selected_step": 1,
        }
        for m in range(3)
        for t in analysis.TASKS[:2]
    ]
    return rows


def find(summary, mode, k, label):
    return next(r for r in summary if (r["mode"], r["k"], r["label"]) == (mode, k, label))


def test_full_component_rmse_units():
    x = np.zeros((3, 1024))
    x[1] = 1
    x[2, 0] = 32
    distance = analysis.exact_distances(x)
    assert distance[0, 1] == pytest.approx(1)
    assert distance[0, 2] == pytest.approx(1)
    assert np.array_equal(distance, distance.T)
    assert np.array_equal(np.diag(distance), np.zeros(3))


def test_matrix_coded_vectors_recover_across_task_neighbors():
    rows = fixture()
    x = np.array([[r["layer"] * 4, i % 2 * 0.01] for i, r in enumerate(rows)])
    distance = analysis.exact_distances(x)
    _, summary = analysis.neighborhoods(distance, rows)
    result = find(summary, "across_tasks", 1, "matrix")
    assert result["observed_share"] == 1
    assert result["candidate_baseline"] == pytest.approx(1 / 3)
    assert result["enrichment"] == pytest.approx(3)
    coherence = analysis.matrix_coherence(distance, rows)
    assert all(r["within_to_cross_ratio"] < 0.01 for r in coherence)
    assert all(r["pairs"][0]["matched_comparisons"] == 4 for r in coherence)


def test_task_coded_vectors_recover_task_neighbors():
    rows = fixture()
    x = np.array([[i % 2 * 10, r["layer"] * 0.01] for i, r in enumerate(rows)])
    _, summary = analysis.neighborhoods(analysis.exact_distances(x), rows)
    assert find(summary, "all", 1, "task")["observed_share"] == 1
    assert find(summary, "all", 1, "matrix")["observed_share"] == 0


def test_duplicate_controls_give_chance_enrichment_and_permutation_invariance():
    rows = fixture()
    d = np.zeros((6, 6))
    _, original = analysis.neighborhoods(d, rows)
    for record in original:
        assert record["enrichment"] == pytest.approx(1)
    order = [5, 0, 3, 1, 4, 2]
    _, permuted = analysis.neighborhoods(d[np.ix_(order, order)], [rows[i] for i in order])
    for left, right in zip(original, permuted):
        assert left["observed_share"] == pytest.approx(right["observed_share"])


def test_boundary_ties_preserve_k_weight_without_order_bias():
    distance = np.array([0, 1, 1, 2, 2])
    weights = analysis.neighbor_weights(distance, np.array([False, True, True, True, True]), 1)
    np.testing.assert_array_equal(weights, [0, 0.5, 0.5, 0, 0])
    weights = analysis.neighbor_weights(distance, np.array([False, True, True, True, True]), 3)
    np.testing.assert_array_equal(weights, [0, 1, 1, 0.5, 0.5])


def test_projection_control_changes_candidate_baseline():
    rows = fixture() + [
        {**r, "id": r["id"] + "/up", "matrix": r["matrix"] + "/up", "projection": "up_proj"}
        for r in fixture()
    ]
    _, summary = analysis.neighborhoods(np.zeros((12, 12)), rows)
    assert find(summary, "across_tasks", 1, "matrix")["candidate_baseline"] == pytest.approx(1 / 6)
    assert find(summary, "across_tasks_same_projection", 1, "matrix")[
        "candidate_baseline"
    ] == pytest.approx(1 / 3)


def test_scatter_keeps_each_archived_coordinate_and_id(tmp_path):
    rows = fixture()
    coordinates = [[float(i), i % 2] for i in range(6)]
    embedding = {
        "id": "fixture",
        "view": "raw",
        "algorithm": "tsne",
        "point_ids": [r["id"] for r in rows],
        "coordinates": coordinates,
        "diagnostics": {"tie_aware_neighbor_overlap_k5": 0.5, "trustworthiness_k5": 0.7},
    }
    audit = analysis.scatter(embedding, rows, tmp_path / "scatter.png")
    assert audit["points"] == 6
    assert audit["coordinates_digest"] == analysis.content_digest(coordinates)
    assert audit["point_ids_digest"] == analysis.content_digest(embedding["point_ids"])
