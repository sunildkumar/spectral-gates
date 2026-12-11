"""Check the compute experiment's deterministic cadence and search semantics."""

import pytest
import torch

from fever_compute import (
    MODEL_PATHS,
    RANK_FRACTIONS,
    ForwardCosts,
    choose_reduction,
    reduced_weight,
    validation_steps,
)


def test_published_search_order_and_fit_measurements():
    assert len(MODEL_PATHS) * len(RANK_FRACTIONS) == 588
    assert MODEL_PATHS[0] == "model.layers.27.mlp.gate_proj"
    assert MODEL_PATHS[-1] == "model.layers.0.mlp.down_proj"
    assert validation_steps(2) == [0, 2]
    assert validation_steps(200) == [*range(0, 101, 10), 125, 150, 175, 200]


def test_greedy_ties_and_reconstruction():
    candidates = [{"accuracy": 0.5, "index": 1}, {"accuracy": 0.5, "index": 0}]
    assert choose_reduction(candidates, 0.5) is None
    assert choose_reduction(candidates, 0.4) == candidates[1]

    class Factor:
        U = Vh = torch.eye(3)
        s = torch.tensor([4.0, 2.0, 1.0])

    matrix, flops = reduced_weight(Factor(), 0.8)
    assert torch.equal(matrix, torch.diag(torch.tensor([4.0, 2.0, 0.0])))
    assert flops == 2 * 3 * 3 * 2 + 3 * 2


@pytest.mark.parametrize("input_grad,weight_grad", [(False, True), (True, False), (True, True)])
def test_counted_forward_and_backward_products(input_grad, weight_grad):
    layer = torch.nn.Linear(8, 4, bias=False).requires_grad_(weight_grad)
    data = torch.zeros(2, 3, 8, requires_grad=input_grad)
    counter = ForwardCosts(layer)
    layer(data)
    assert counter.drain() == {"forward": 0, "backward": 0}
    with counter.measure():
        layer(data).sum().backward()
    forward = 2 * 2 * 3 * 8 * 4
    assert counter.drain() == {
        "forward": forward,
        "backward": forward * (int(input_grad) + int(weight_grad)),
    }


def test_parameter_matched_placements_replay():
    from fever_compute import MODEL_PATHS, placement

    samples = []
    for seed in (4101, 4102, 4103):
        paths = placement(seed)["paths"]
        assert len(paths) == len(set(paths)) == 21
        assert set(paths) <= set(MODEL_PATHS)
        assert len(paths) * (1024 + 3072) == 86016
        samples.append(frozenset(paths))
    assert len(set(samples)) == 3
