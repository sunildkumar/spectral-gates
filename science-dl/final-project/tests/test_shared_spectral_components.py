"""Check agreement thresholds, shuffling, tie grouping and held-out isolation."""

import numpy as np

import shared_spectral_components as shared


def test_shared_movement_excludes_noops_and_has_reproducible_null():
    delta = np.zeros((8, 1, 24))
    delta[:6, 0, 0] = -0.2
    delta[:5, 0, 1] = -0.2
    delta[:6, 0, 3] = 0.008
    spectrum = np.arange(24, 0, -1, dtype=float)[None, :]
    result = shared.summarize(delta, spectrum)
    assert result["observed"] == [1, 1]
    assert result == shared.summarize(delta, spectrum)
    assert result["null_mean"][0] < 1
    assert result["null_mean"][1] < 1


def test_grouping_near_ties_collapses_coordinates_and_averages_movement():
    delta = np.zeros((8, 1, 8))
    delta[:6, 0, 0] = -0.06
    spectrum = np.array([[12, 11.99999, 10, 9, 8, 7, 6, 5]])
    assert shared.summarize(delta, spectrum)["observed"] == [1, 0]
    grouped = shared.summarize(delta, spectrum, grouped=True)
    assert grouped["units"] == 7
    assert grouped["observed"] == [0, 0]


def test_held_out_checkpoint_cannot_change_its_fold():
    delta = np.zeros((8, 1, 2))
    delta[:3, 0, 0] = -0.2
    delta[3, 0, 0] = -0.3
    folded = shared.donor_folds(delta)
    delta[-1, 0, :] = -0.5
    updated = shared.donor_folds(delta)
    np.testing.assert_array_equal(folded[-1], updated[-1])
    np.testing.assert_array_equal(updated[-1, 0], [0.2, 0.0])
    assert folded[0, 0, 0] == 0 and updated[0, 0, 0] == 0.2
