"""Check configurable gate-state archives and lossless numeric-vector output."""

import importlib
import json
from pathlib import Path

import pytest
import torch
from test_qwen_gates import TinyModel

import qwen_gates as qg


@pytest.fixture
def full_fitting(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "experiments/gates/task-learning"
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("full_fitting")


@pytest.mark.parametrize("projection", ["up_proj", "down_proj"])
@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_state_uses_configured_target_and_preserves_component_order(
    full_fitting, projection, formulation
):
    model = TinyModel()
    settings = (
        {"initial_gates": 0.9}
        if formulation == "independent"
        else {"initial_cutoff": 3, "temperature": 1}
    )
    handle = qg.apply_gates(model, [qg.GateTarget(1, projection, formulation, **settings)])
    try:
        module = next(iter(handle.gated_modules().values()))
        with torch.no_grad():
            module.gate_logits.copy_(
                torch.arange(module.gate_logits.numel()).reshape_as(module.gate_logits)
            )
        state = full_fitting.gate_state(handle)
        assert state["gate_logits"] == module.gate_logits.detach().tolist()
        assert state["gates"] == module.gates.detach().tolist()
        assert state["cutoff"] == (
            float(module.cutoff.detach()) if formulation == "cutoff" else None
        )
    finally:
        handle.restore()


def test_compact_archive_preserves_precision_order_and_nested_records(full_fitting, tmp_path):
    vector = [0.1, 1.0000000000000002, -1e-28, 1.7976931348623157e308]
    value = {"gates": vector, "records": [{"step": 0, "logits": vector}, {"step": 100}]}
    output = tmp_path / "report.json"
    full_fitting.write_json(output, value)
    assert json.loads(output.read_text()) == value
    assert (
        '"gates": [0.1, 1.0000000000000002, -1e-28, 1.7976931348623157e+308]' in output.read_text()
    )
    assert not output.with_suffix(".json.tmp").exists()


def test_relative_plateau_uses_best_fitting_ce_and_exact_200_update_window(full_fitting):
    history = [
        {"step": 0, "fitting_CE": 8.0},
        {"step": 100, "fitting_CE": 4.0},
        {"step": 200, "fitting_CE": 4.2},
        {"step": 300, "fitting_CE": 3.997},
    ]
    assert full_fitting.plateau_improvement(history[:3], 200) is None
    assert full_fitting.plateau_improvement(history, 300) == pytest.approx(0.00075)
    history.append({"step": 400, "fitting_CE": 3.99})
    assert full_fitting.plateau_improvement(history, 400) == pytest.approx(0.0025)


def fidelity_fixture():
    comparison = lambda error: {
        "logits": {
            "valid_tokens": {
                "max_abs_diff": error,
                "relative_error": error,
                "passed": error == 0,
            }
        },
        "layers": {
            "fixture": {
                "valid_tokens": {
                    "max_abs_diff": error,
                    "relative_error": error,
                    "passed": error == 0,
                }
            }
        },
    }
    case = {
        "comparisons": {
            "repeated_source_vs_source": comparison(0),
            "dense_vs_source": comparison(3e-5),
            "factorized_vs_source": comparison(3e-5),
            "factorized_vs_dense": comparison(6e-6),
        }
    }
    result = {
        "cases": [case],
        "target_manifest": {"targets": [{"provenance": {"factor_sha256": "same"}}]},
    }
    return {
        "formulations": {"independent": result, "cutoff": result},
        "acceptance_checks": {
            "weight_relative_error_within_1e-5": True,
            "frozen_unchanged": True,
        },
        "source_frozen_unchanged": True,
        "max_answer_CE_error": 2.2e-5,
        "prediction_control": {
            "source_dense_answers_equal": True,
            "source_factorized_answers_equal": True,
        },
    }


def test_explained_roundoff_retains_strict_failures(full_fitting):
    assess = importlib.import_module("assess_full_fidelity").assess
    checks, summaries = assess(fidelity_fixture())
    assert all(checks.values())
    assert summaries["factorized_vs_dense"]["logits"]["strict_failures"] == 2


@pytest.mark.parametrize("defect", ["frozen", "prediction", "nonfinite", "loss"])
def test_fidelity_rejects_consequential_or_unexplained_errors(full_fitting, defect):
    raw = fidelity_fixture()
    if defect == "frozen":
        raw["source_frozen_unchanged"] = False
    elif defect == "prediction":
        raw["prediction_control"]["source_factorized_answers_equal"] = False
    elif defect == "nonfinite":
        raw["formulations"]["independent"]["cases"][0]["comparisons"]["factorized_vs_dense"][
            "logits"
        ]["valid_tokens"]["relative_error"] = float("inf")
    else:
        raw["max_answer_CE_error"] = 0.1
    checks, _ = importlib.import_module("assess_full_fidelity").assess(raw)
    assert not all(checks.values())


def test_archive_verifies_bias_free_checkpoint_factors(full_fitting):
    reporter = importlib.import_module("report_full_fitting")
    handle = qg.apply_gates(
        TinyModel(), [qg.GateTarget(1, "up_proj", "independent", initial_gates=0.9)]
    )
    try:
        state = handle.checkpoint()["targets"]["model.layers.1.mlp.up_proj"]["state_dict"]
        assert "bias" not in state
        assert reporter.factors_equal(state, state)
        assert reporter.factors_equal(state | {"bias": None}, state)
        assert not reporter.factors_equal(state | {"s": state["s"] + 1}, state)
        assert not reporter.factors_equal(state | {"bias": torch.zeros(7)}, state)
    finally:
        handle.restore()
