"""Verify that gate analysis separates FP32 initialization offsets from movement."""

import numpy as np

from analyze_fineweb_gate_movement import movement, summarize_gates


def test_initial_fp32_offset_is_not_learning():
    initial = np.full(3, float(np.float32(0.9900000691413879)))
    result = summarize_gates(initial, initial)
    assert 0 < result["delta_from_nominal_099"]["mean"] < 1e-6
    for counts in result["movement_from_actual_initial"]["thresholds"].values():
        assert counts["up"]["count"] == counts["down"]["count"] == 0
        assert counts["within"]["count"] == 3


def test_strict_movement_deadband_and_gate_thresholds():
    result = movement(np.array([2e-4, -2e-4, 1e-4, -1e-4, 5e-8]))
    counts = result["thresholds"]["0.0001"]
    assert [counts[name]["count"] for name in ("up", "down", "within")] == [1, 1, 3]
    gates = np.array([0.9995, 0.8, 0.99005])
    result = summarize_gates(gates, np.full(3, 0.99))
    assert result["below"]["0.9"]["count"] == 1
    assert result["below"]["0.5"]["count"] == result["below"]["0.1"]["count"] == 0
    assert result["near_one"]["0.999"]["count"] == 1
    counts = result["movement_from_actual_initial"]["thresholds"]["0.0001"]
    assert [counts[name]["count"] for name in ("up", "down", "within")] == [1, 1, 1]
