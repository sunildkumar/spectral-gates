"""Check the distribution-matched random control and fixed T/F aggregation."""

import numpy as np

from held_out_spectral_transfer import randomized_weights


def test_random_control_preserves_weight_distribution_per_matrix_and_band():
    weights = np.arange(128, dtype=np.float32).reshape(2, 64) / 128
    randomized = randomized_weights(weights, 34001)
    assert not np.array_equal(weights, randomized)
    for original, shuffled in zip(weights, randomized, strict=True):
        for a, b in zip(np.split(original, 4), np.split(shuffled, 4), strict=True):
            np.testing.assert_array_equal(np.sort(a), np.sort(b))
    np.testing.assert_array_equal(randomized, randomized_weights(weights, 34001))
