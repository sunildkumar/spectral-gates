"""Scientific invariants for fixed-matrix PCA and normalized gate directions."""

import numpy as np
import pytest
import torch

import intervention_geometry as analysis
from analyze_transfer_gates import normalized_gates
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


@pytest.mark.parametrize("scale", [1e-6, 1e-15])
def test_nearly_shared_normalized_directions_obey_centered_structural_rank(scale):
    rng = np.random.default_rng(26)
    points = np.ones((7, 1024)) + scale * rng.normal(size=(7, 1024))
    points /= np.sqrt(np.mean(points**2, axis=1))[:, None]
    g = analysis.geometry(points, TASKS[:7])
    assert g["numerical_rank"] == 6
    assert g["uncapped_svd_rank"] == 6
    assert g["near_roundoff_scale"] is (scale == 1e-15)
    np.testing.assert_allclose(
        np.array(g["points"]) - np.array(g["centering_anchor"]) - np.array(g["mean_offset"]),
        (points - points[0]) - (points - points[0]).mean(axis=0),
        atol=0,
    )


def test_summary_retains_fully_undefined_variance_groups():
    initial = np.ones(5)
    records = [
        analysis.comparison(np.tile(initial, (8, 1)), initial, f, 0, p)
        for f in analysis.FAMILIES
        for p in analysis.PROJECTIONS
    ]
    summary = analysis.summarize(records)
    assert len(summary) == 6
    for group in summary:
        for view in ("raw", "pattern"):
            assert group["views"][view]["pc12_fraction_range"] is None
            assert group["views"][view]["variance_defined_comparisons"] == 0
            assert group["views"][view]["variance_undefined_comparisons"] == 1


def test_seven_nearly_identical_saved_cutoff_directions():
    def outputs(logit):
        return normalized_gates(
            {
                "version": 2,
                "formulation": "cutoff",
                "state_dict": {
                    "gate_logits": torch.tensor(logit),
                    "temperature": torch.tensor(16.0),
                    "cutoff_bound": torch.tensor(2048.0),
                },
            },
            1024,
        )

    initial = outputs(0.0)
    changes = np.stack([outputs(-0.001 + i * 1e-6) - initial for i in range(7)])
    patterns = changes / np.sqrt(np.mean(changes**2, axis=1))[:, None]
    assert np.max(analysis.distances(patterns)) < 0.01
    result = analysis.geometry(patterns, TASKS[:7])
    assert result["numerical_rank"] <= 6
    assert len(result["singular_values"]) == 7
    assert result["centered_rms_spread"] > 0


def test_small_distance_colorbar_text_fits_figure(tmp_path):
    rng = np.random.default_rng(26)
    initial = np.ones(1024)
    points = initial - 1e-5 * rng.random((8, 1024))
    points[-1] = initial
    record = analysis.comparison(points, initial, "cutoff", 0, "up_proj")
    # This synthetic geometry exercises formatting only, not cutoff reconstruction.
    analysis.plot_record(record, tmp_path / "small.png")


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


def test_original_coordinate_order_and_factor_identity(tmp_path):
    """A readable checkpoint fixture detects swapped matrices or spectral bases."""
    paths = [f"model.layers.{n}.mlp.{p}" for n in range(28) for p in analysis.PROJECTIONS]
    factors = {p: {"path": f"basis-{i}", "sha256": str(i)} for i, p in enumerate(paths)}
    snapshot = {
        "format": "referenced-original-factors",
        "version": 1,
        "manifest": {
            "module_paths": paths.copy(),
            "targets": [
                {"module_path": p, "shape": [1024, 1024], "provenance": {"spectrum_scale": 1}}
                for p in paths
            ],
        },
        "targets": {
            p: {
                "formulation": "independent",
                "factor_reference": factors[p].copy(),
                "state_dict": {"gate_logits": torch.full((1024,), i / 84)},
            }
            for i, p in enumerate(paths)
        },
    }
    checkpoint_geometry = analysis.target_geometry(
        {"model": {"name": "Qwen/Qwen3-0.6B-Base"}, "factor_references": factors}
    )
    path = tmp_path / "checkpoint.pt"
    torch.save(snapshot, path)
    output = analysis.checkpoint_outputs(
        analysis.reference(path), "independent", factors, checkpoint_geometry
    )
    expected = 1 / (1 + np.exp(-np.arange(84) / 84))
    # Matrix order is the invariant; FP32 sigmoid kernels can differ by one
    # ulp with vector shape, so use an independent float64 formula here.
    np.testing.assert_allclose(output[:, 0], expected, rtol=0, atol=np.finfo(np.float32).eps)
    snapshot["manifest"]["module_paths"][0:2] = paths[1::-1]
    torch.save(snapshot, path)
    with pytest.raises(ValueError, match="ordered"):
        analysis.checkpoint_outputs(
            analysis.reference(path), "independent", factors, checkpoint_geometry
        )
    snapshot["manifest"]["module_paths"] = paths.copy()
    snapshot["targets"][paths[0]]["factor_reference"] = factors[paths[1]]
    torch.save(snapshot, path)
    with pytest.raises(ValueError, match="basis"):
        analysis.checkpoint_outputs(
            analysis.reference(path), "independent", factors, checkpoint_geometry
        )
