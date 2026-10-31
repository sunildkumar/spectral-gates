"""Reproduce reporting RNG leakage without network or pretrained downloads."""

import datetime
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from wandb.sdk.lib.retry import _RetryLoop

from gate_training import GateTrainer
from reporting_rng import compare_payloads, exact_equal, rng_components, synchronous_observer


def sdk_jitter(_metrics):
    """Execute the installed SDK's real jitter branch with zero sleep/network."""
    loop = _RetryLoop(
        max_retries=1,
        timeout=datetime.timedelta(seconds=1),
        initial_sleep=0,
        max_sleep=0,
        cancel_event=None,
        retry_check=lambda error: True,
    )
    loop.wait_before_retry()


def test_actual_emit_sdk_jitter_consumes_exactly_one_python_draw(tmp_path):
    before = rng_components()
    expected = random.Random()
    expected.setstate(before["python"])
    expected.random()
    trainer = SimpleNamespace(args=SimpleNamespace(output_dir=tmp_path), metric_sink=sdk_jitter)
    GateTrainer.emit(trainer, {"loss": 1})
    after = rng_components()
    assert after["python"] == expected.getstate()
    assert after["python"] != before["python"]
    assert all(exact_equal(before[k], after[k]) for k in ("numpy", "torch", "cuda"))
    assert (tmp_path / "metrics.jsonl").read_text() == '{"loss": 1}\n'


@pytest.mark.parametrize("raises", [False, True])
def test_guard_preserves_all_streams_and_mixed_modes_on_success_or_exception(tmp_path, raises):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout())
    model.train()
    model[0].eval()
    before = rng_components()
    modes = [module.training for module in model.modules()]
    observed = []

    def sink(metrics):
        sdk_jitter(metrics)
        np.random.random()
        torch.rand(3)
        observed.append(metrics)
        assert not model.training
        if raises:
            raise RuntimeError("sink failure")

    trainer = SimpleNamespace(
        args=SimpleNamespace(output_dir=tmp_path), metric_sink=synchronous_observer(model, sink)
    )
    if raises:
        with pytest.raises(RuntimeError, match="sink failure"):
            GateTrainer.emit(trainer, {"loss": 1})
    else:
        GateTrainer.emit(trainer, {"loss": 1})
    assert exact_equal(before, rng_components())
    assert modes == [module.training for module in model.modules()]
    assert observed == [{"loss": 1}]
    assert (tmp_path / "metrics.jsonl").exists()


@pytest.mark.parametrize("field", ["gates", "optimizer", "python", "scheduler", "selection"])
def test_exact_comparison_rejects_changed_or_missing_field(field):
    a = {field: {"value": torch.tensor([1.0])}}
    b = {field: {"value": torch.tensor([1.0 + 1e-7])}}
    assert compare_payloads(a, a) == {field: True}
    assert compare_payloads(a, b) == {field: False}
    assert compare_payloads(a, {}) == {field: False}
