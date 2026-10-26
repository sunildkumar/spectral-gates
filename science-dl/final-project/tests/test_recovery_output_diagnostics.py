"""Verify raw-logit diagnostics distinguish invariant shifts from changed probabilities."""

import importlib.util
from pathlib import Path

import pytest
import torch


def load_diagnostics():
    path = (
        Path(__file__).resolve().parents[1]
        / "experiments/gates/recovery-ticket010/diagnose_outputs.py"
    )
    spec = importlib.util.spec_from_file_location("recovery_output_diagnostics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_common_logit_shift_has_nonzero_mse_but_identical_distribution():
    target = torch.tensor([[[0.0, 1.0, 2.0], [float("nan")] * 3]])
    actual = target + 3
    result = load_diagnostics().comparison_sums(actual, target, torch.tensor([[1, 0]]))
    assert result["squared_error"] == 27
    assert result["shift_squared_error"] == 27
    assert result["centered_squared_error"] == 0
    assert result["teacher_to_student_kl_sum"] == pytest.approx(0, abs=1e-14)
    assert result["top1_matches"] == result["valid_tokens"] == 1


def test_distribution_change_has_positive_kl_and_orthogonal_mse_decomposition():
    target = torch.tensor([[[0.0, 1.0, 2.0]]])
    actual = torch.tensor([[[3.0, 1.0, 0.0]]])
    result = load_diagnostics().comparison_sums(actual, target, torch.ones(1, 1))
    assert result["teacher_to_student_kl_sum"] > 0
    assert result["top1_matches"] == 0
    assert result["squared_error"] == pytest.approx(
        result["shift_squared_error"] + result["centered_squared_error"]
    )
