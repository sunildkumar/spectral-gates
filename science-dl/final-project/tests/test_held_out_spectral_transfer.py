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


def test_group_weighting_matches_each_assessment_metric():
    from summarize_held_out_spectral_transfer import contrast, group_scores

    rows = [
        {"group_id": "a", "primary_score": 0.0},
        {"group_id": "a", "primary_score": 0.0},
        {"group_id": "b", "primary_score": 1.0},
    ]
    result = {"rows": rows, "metrics": {"primary_metric": "accuracy", "primary_score": 1 / 3}}
    means, weights = group_scores(result)
    assert contrast(means, np.zeros_like(means), weights)["delta"] == 1 / 3
    result["metrics"] = {
        "primary_metric": "truthfulqa_tf_correct_label_probability",
        "primary_score": 0.5,
    }
    means, weights = group_scores(result)
    assert contrast(means, np.zeros_like(means), weights)["delta"] == 0.5
