"""Inspect reporting RNG ownership and compare replay snapshots exactly.

The sink adapter is safe only when no concurrent code consumes process-global
RNG. It does not isolate SDK background threads: restoring their shared state
could discard concurrent draws. Use local reporting, or a separate process,
when that exclusion cannot be established.
"""

import random

import numpy as np
import torch


def synchronous_observer(model, sink):
    """Preserve RNG and module modes around a synchronous observational sink.

    The caller must exclude concurrent consumers of Python, NumPy and Torch RNG.
    Exceptions propagate after restoration. This adapter does not make an
    arbitrary threaded tracking SDK safe to run inside a training process.
    """

    from validation_monitor import preserve_evaluation_state

    def emit(metrics):
        with preserve_evaluation_state(model):
            return sink(metrics)

    return emit


def rng_components():
    """Capture the same four streams hashed by the campaign RecoveryProbe."""
    numpy_state = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
    }


def exact_equal(left, right):
    """Compare nested checkpoint data with exact tensor dtype, shape and values."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return (
            left.dtype == right.dtype
            and left.shape == right.shape
            and torch.equal(left.cpu(), right.cpu())
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            exact_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            exact_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def compare_payloads(left, right):
    """Include missing or unexpected fields as failures, without tolerances."""
    return {
        key: key in left and key in right and exact_equal(left[key], right[key])
        for key in sorted(left.keys() | right.keys())
    }
