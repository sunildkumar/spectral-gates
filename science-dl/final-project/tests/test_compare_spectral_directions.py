"""Check spectral projections against explicitly formed matrix updates."""

import numpy as np
import pytest

from compare_spectral_directions import cosine, laser_overlap, signed_lora_diagonal


@pytest.mark.parametrize("shape", [(4, 4), (5, 3), (3, 5)])
def test_rank_one_matches_dense_projection(shape):
    rng = np.random.default_rng(42)
    u, _, vh = np.linalg.svd(rng.normal(size=shape), full_matrices=False)
    a = rng.normal(size=shape[1])
    b = rng.normal(size=shape[0])
    scaling = 1.25
    dense = scaling * np.outer(b, a)
    expected = np.diag(u.T @ dense @ vh.T)
    diagonal, squared_norm, mixed, complement = signed_lora_diagonal(u, vh, a, b, scaling)
    np.testing.assert_allclose(diagonal, expected)
    np.testing.assert_allclose(squared_norm, np.square(dense).sum())
    reduced = u.T @ dense @ vh.T
    np.testing.assert_allclose(mixed, np.square(reduced - np.diag(expected)).sum())
    np.testing.assert_allclose(complement, np.square(dense - u @ reduced @ vh).sum(), atol=1e-14)


def test_matched_component_and_rectangular_complement():
    u = np.eye(4)[:, :3]
    vh = np.eye(3)
    a = vh[1]
    diagonal, total, mixed, complement = signed_lora_diagonal(u, vh, a, -u[:, 1], 1)
    np.testing.assert_array_equal(diagonal, [0, -1, 0])
    assert total == 1 and mixed == complement == 0

    diagonal, total, mixed, complement = signed_lora_diagonal(u, vh, a, np.eye(4)[:, 3], 1)
    np.testing.assert_array_equal(diagonal, [0, 0, 0])
    assert total == complement == 1 and mixed == 0

    diagonal, total, mixed, complement = signed_lora_diagonal(u, vh, a, np.zeros(4), 1)
    assert total == mixed == complement == 0
    assert cosine(diagonal, np.ones(3)) is None


def test_laser_equal_count_reference_and_ties():
    result = laser_overlap(np.array([1.0, 0.1, 0.05, 0.9]), retained=2)
    assert result["shared_count"] == 1
    assert result["recall"] == result["random_equal_count_recall"] == 0.5
    tied = laser_overlap(np.ones(4), retained=2)
    assert tied["shared_count"] == 0
    assert tied["boundary_tied_components"] == 4
