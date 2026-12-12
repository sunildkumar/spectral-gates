"""Check that scaling cutoff coordinates preserves a fractional-rank profile.

The spectral layer consumes absolute one-based component positions. Scaling
both temperature and cutoff bound by rank should preserve gates at matching
fractional positions throughout optimization, not merely at initialization.
"""

import math

import pytest
import torch

from spectral_gating import SpectralLinear


def layer(rank):
    temperature = 32 * rank / 1024
    offset = temperature * math.log(0.99 / 0.01)
    return SpectralLinear(
        torch.eye(rank, dtype=torch.float64),
        torch.ones(rank, dtype=torch.float64),
        torch.eye(rank, dtype=torch.float64),
        formulation="cutoff",
        initial_cutoff=rank + offset,
        cutoff_bound=rank + 2 * offset,
        temperature=temperature,
    )


@pytest.mark.parametrize("logit", [None, -1.0, 0.0, 1.0])
def test_fractional_cutoff_profile_matches_at_initialization_and_after_updates(logit):
    small, large = layer(8), layer(16)
    if logit is not None:
        with torch.no_grad():
            small.gate_logits.fill_(logit)
            large.gate_logits.fill_(logit)
    torch.testing.assert_close(small.gate_logits, large.gate_logits, rtol=0, atol=0)
    # Component i of rank 8 corresponds to component 2*i of rank 16.
    torch.testing.assert_close(small.gates, large.gates[1::2], rtol=0, atol=0)
    assert float(small.temperature) / 8 == float(large.temperature) / 16 == 32 / 1024
    if logit is None:
        assert float(small.gates[-1].detach()) == pytest.approx(0.99, abs=1e-14)
    small.gates.sum().backward()
    large.gates[1::2].sum().backward()
    # Distinct reduction sizes may differ by FP64 roundoff even for equal gates.
    torch.testing.assert_close(
        small.gate_logits.grad, large.gate_logits.grad, rtol=1e-14, atol=1e-14
    )


def test_rank_1024_historical_constants_have_identical_normalized_coordinates():
    temperature = 32 * 1024 / 1024
    cutoff = 1024 + temperature * math.log(99)
    bound = 1024 + 2 * temperature * math.log(99)
    assert temperature == 32
    actual = layer(8)
    assert float(actual.temperature) / 8 == temperature / 1024
    assert float(actual.cutoff.detach()) / 8 == pytest.approx(cutoff / 1024, abs=1e-14)
    assert float(actual.cutoff_bound) / 8 == bound / 1024
