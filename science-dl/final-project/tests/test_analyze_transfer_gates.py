"""Verify gate-output reconstruction, concentration weights and the analysis gate."""

import json

import numpy as np
import pytest
import torch

import analyze_transfer_gates as analysis
from spectral_gating import SpectralLinear
from transfer_campaign import content_digest, reference


@pytest.mark.parametrize(
    "family,extended", [("independent", False), ("cutoff", False), ("cutoff", True)]
)
def test_normalized_outputs_equal_actual_spectral_layer(family, extended):
    options = (
        {"initial_gates": 0.8}
        if family == "independent"
        else {"initial_cutoff": 3.0, "temperature": 0.7}
    )
    if extended:
        options["cutoff_bound"] = 12.0
    module = SpectralLinear.from_factors(
        torch.eye(4), torch.ones(4), torch.eye(4), formulation=family, **options
    )
    with torch.no_grad():
        module.gate_logits.add_(0.31)
    assert np.array_equal(
        analysis.normalized_gates(module.checkpoint(), 4),
        module.gates.detach().double().numpy(),
    )


def test_energy_weights_and_no_op_are_explicit():
    initial = np.ones((84, 1024))
    no_op = analysis.energy_profile(initial, initial)
    assert no_op["no_op"]
    assert no_op["squared_change_energy_share"]["layer"] is None
    selected = initial.copy()
    selected[:3] = 0.5
    profile = analysis.energy_profile(selected, initial)
    assert profile["delta_rms"] == pytest.approx(0.5 / np.sqrt(28))
    assert profile["effective_units_by_entropy"]["layer"] == pytest.approx(1)
    assert profile["effective_units_by_entropy"]["projection"] == pytest.approx(3)
    assert profile["effective_units_by_entropy"]["rank_quartile"] == pytest.approx(4)
    assert profile["squared_change_energy_share"]["layer"] == [1] + [0] * 27


def test_tied_ranks_and_undefined_correlations():
    assert analysis.average_ranks([3, 1, 1, 2]).tolist() == [4, 1.5, 1.5, 3]
    assert analysis.correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert analysis.correlation([], []) is None
    assert analysis.correlation([1, 1, 1], [1, 2, 3]) is None


@pytest.mark.parametrize("selected_cells", [128, 192])
def test_no_learned_gate_analysis_before_complete_audit(tmp_path, selected_cells):
    plan = {"schema_version": 1}
    plan["identity_sha256"] = content_digest(plan)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps({"selected_cells": selected_cells, "plan": reference(plan_path), "reports": {}})
    )
    (tmp_path / "artifacts.json").write_text(json.dumps({"summary.json": reference(summary_path)}))
    with pytest.raises(ValueError, match="three verified|Incomplete"):
        analysis.analyze(plan_path, summary_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()
