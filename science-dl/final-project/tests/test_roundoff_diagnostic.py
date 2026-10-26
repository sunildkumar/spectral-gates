"""Check causal answer alignment and padding exclusion in roundoff-impact measurements."""

import importlib.util
from pathlib import Path

import pytest
import torch
from test_gate_data import CharacterTokenizer

from gate_data import AnswerOnlyCollator

spec = importlib.util.spec_from_file_location(
    "roundoff_diagnostic",
    Path(__file__).resolve().parents[1] / "experiments/gates/diagnose_roundoff.py",
)
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def test_prediction_impact_uses_answer_shift_and_ignores_padding():
    batch = AnswerOnlyCollator(CharacterTokenizer())(
        [
            {"example_id": "a", "question": "q", "answer": " a"},
            {"example_id": "b", "question": "qq", "answer": " aa"},
        ]
    )
    reference = torch.zeros(*batch["input_ids"].shape, 128)
    mask = batch["labels"][:, 1:].ne(-100)
    rows, positions = mask.nonzero(as_tuple=True)
    targets = batch["input_ids"][:, 1:][mask]
    reference[rows, positions, targets] = 10
    actual = reference.clone()
    actual[~batch["attention_mask"].bool()] = 1000
    metrics = diagnostic.prediction_metrics(actual, reference, batch)
    assert metrics["answer_tokens"] == 5
    assert metrics["answer_nll"] == metrics["reference_answer_nll"]
    assert metrics["valid_max_abs"] == 0
    assert metrics["answer_argmax_changes"] == 0

    actual[rows[0], positions[0], targets[0]] = -10
    metrics = diagnostic.prediction_metrics(actual, reference, batch)
    assert metrics["answer_argmax_changes"] == 1
    assert metrics["answer_nll"][0] > metrics["reference_answer_nll"][0]
    assert metrics["minimum_reference_answer_margin"] == pytest.approx(10)
