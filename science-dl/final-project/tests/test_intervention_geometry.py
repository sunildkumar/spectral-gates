"""Scientific invariants for fixed-matrix PCA and normalized gate directions."""

import numpy as np
import pytest

import intervention_geometry as analysis
from supervised_tasks import TASKS


def test_known_pca_variance_reconstruction_and_rmse_units():
    # Orthogonal axes with known singular values and a discarded third axis.
    points = np.array(
        [[3, 0, 0], [-3, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 1], [0, 0, -1]], dtype=float
    )
    result = analysis.geometry(points, list("abcdef"), np.zeros(3))
    assert result["numerical_rank"] == 3
    assert result["singular_values"] == pytest.approx(np.sqrt([18, 8, 2]))
    assert result["pc12_fraction"] == pytest.approx(26 / 28)
    assert result["residual_variance_fraction"] == pytest.approx(2 / 28)
    assert result["exact_distances_rmse"][0][1] == pytest.approx(6 / np.sqrt(3))
    assert result["projected_distances_rmse"][0][1] == pytest.approx(6 / np.sqrt(3))
    assert result["projected_distances_rmse"][4][5] == 0
    assert np.sum(np.square(result["reconstruction_rmse_by_task"])) * 3 == pytest.approx(2)
    coords = np.array(result["coordinates_rmse"])
    basis = np.array(result["loadings_2d"])
    residual = points - np.array(result["mean"]) - coords @ basis * np.sqrt(3)
    assert np.linalg.norm(residual) ** 2 == pytest.approx(2)


def test_translation_and_rotation_invariant_distance_and_projection():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 17))
    initial = rng.normal(size=17)
    left = analysis.geometry(x, TASKS, initial)
    translated = analysis.geometry(x - initial, TASKS, np.zeros(17))
    rotation, _ = np.linalg.qr(rng.normal(size=(17, 17)))
    rotated = analysis.geometry(x @ rotation, TASKS, initial @ rotation)
    for right in (translated, rotated):
        for key in ("exact_distances_rmse", "projected_distances_rmse", "variance_fractions"):
            np.testing.assert_allclose(left[key], right[key], atol=1e-13)
        # The initial reference is projected using the fitted task mean; it is
        # not included as an extra observation. Orientation may change.
        assert np.linalg.norm(left["initial_coordinates_rmse"]) == pytest.approx(
            np.linalg.norm(right["initial_coordinates_rmse"])
        )


def test_pattern_scaling_and_target_specific_noop():
    initial = np.full(5, 0.9)
    points = np.tile(initial, (8, 1))
    points[0] -= np.array([0.1, 0, 0.1, 0, 0])
    points[1] -= np.array([0.2, 0, 0.2, 0, 0])
    points[3] -= np.array([0, 0.1, 0, 0.1, 0])
    r = analysis.comparison(points, initial, "independent", 0, "gate_proj")
    assert r["no_op_tasks"] == [TASKS[i] for i in (2, 4, 5, 6, 7)]
    assert r["pattern"]["labels"] == [TASKS[i] for i in (0, 1, 3)]
    p = np.array(r["pattern"]["points"])
    np.testing.assert_allclose(np.sqrt(np.mean(p**2, axis=1)), 1)
    np.testing.assert_allclose(p[0], p[1])
    assert not np.isclose(p[0].mean(), 0)  # no per-vector mean subtraction
    # A different target of the same model may be a no-op.
    other = analysis.comparison(np.tile(initial, (8, 1)), initial, "independent", 0, "up_proj")
    assert other["no_op_tasks"] == list(TASKS)
    assert other["pattern"]["labels"] == []


@pytest.mark.parametrize("n", [0, 1, 8])
def test_zero_variance_and_empty_views(n):
    r = analysis.geometry(np.ones((n, 5)), list(TASKS[:n]))
    assert r["numerical_rank"] == 0
    assert r["variance_fractions"] is None
    assert r["pc12_fraction"] is None
    assert r["distance_retention"]["minimum"] is None
    assert all(p["retained_ratio"] is None for p in r["pairs"])


@pytest.mark.parametrize("rank", [1, 2])
def test_low_rank_projection_preserves_full_distances(rank):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(8, rank)) @ rng.normal(size=(rank, 19))
    r = analysis.geometry(x, TASKS)
    assert r["numerical_rank"] == rank
    assert r["pc12_fraction"] == pytest.approx(1)
    np.testing.assert_allclose(r["exact_distances_rmse"], r["projected_distances_rmse"], atol=1e-13)
    assert r["residual_variance_fraction"] < 1e-28


def test_near_degenerate_axis_and_coincident_pair_ratios():
    x = np.zeros((8, 6))
    x[:, 0] = np.arange(8)
    x[:, 1] = [0, 1e-17, 0, 0, 0, 0, 0, 0]
    x[1] = x[0]
    r = analysis.geometry(x, TASKS)
    assert r["numerical_rank"] == 1
    assert r["pairs"][0]["retained_ratio"] is None
    assert r["nearest"][0]["full"] == [TASKS[1]]


def test_archive_plot_agreement_including_all_task_labels(tmp_path):
    rng = np.random.default_rng(7)
    initial = np.ones(1024)
    points = initial - rng.random((8, 1024)) * 0.1
    points[-1] = initial
    record = analysis.comparison(points, initial, "independent", 0, "gate_proj")
    path = tmp_path / "plot.png"
    audit = analysis.plot_record(record, path)
    assert audit["checked_artists"] == 9 + 7 + 128
    assert audit["record_digest"] == analysis.content_digest(record)
    assert path.stat().st_size > 10000
