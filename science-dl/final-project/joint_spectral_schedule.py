"""Deterministic single-task update windows for the joint-gate experiment."""

import math
import random
from collections.abc import Mapping, Sequence
from itertools import chain


class BalancedTaskSchedule:
    """Visit each task once per update block with an independent example stream.

    Dataset indices refer to task rows concatenated in the supplied mapping's
    order. A task's examples are reshuffled only after that task's pool is
    exhausted, including exhaustion inside an optimizer window.
    """

    def __init__(self, task_sizes: Mapping[str, int], batch_size: int, updates: int, seed: int):
        if len(task_sizes) != 8 or any(
            type(size) is not int or size < 1 for size in task_sizes.values()
        ):
            raise ValueError("Expected eight nonempty fitting pools")
        if (
            type(batch_size) is not int
            or batch_size < 1
            or type(updates) is not int
            or updates < 1
            or updates % len(task_sizes)
        ):
            raise ValueError("Expected positive, complete balanced update blocks")
        if type(seed) is not int or seed < 0:
            raise ValueError("Expected a nonnegative schedule seed")
        self.task_sizes = tuple(task_sizes.items())
        self.batch_size = batch_size
        self.updates = updates
        self.seed = seed

    def windows(self, epoch=0):
        task_order = random.Random(f"{self.seed}/tasks/{epoch}")
        streams = {}
        start = 0
        for task, size in self.task_sizes:
            streams[task] = _examples(start, size, random.Random(f"{self.seed}/{task}/{epoch}"))
            start += size
        for _ in range(self.updates // len(self.task_sizes)):
            tasks = list(streams)
            task_order.shuffle(tasks)
            for task in tasks:
                yield task, tuple(next(streams[task]) for _ in range(self.batch_size))

    def order(self, epoch):
        return list(chain.from_iterable(rows for _, rows in self.windows(epoch)))

    def __len__(self):
        return self.batch_size * self.updates

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        return iter(self.order(getattr(self, "epoch", 0)))


def _examples(start, size, rng):
    pool = list(range(start, start + size))
    while True:
        rng.shuffle(pool)
        yield from pool


def macro_selection(metrics: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Select on equal-task native primary scores and mean answer CE."""
    if len(metrics) != 8:
        raise ValueError("Joint validation requires all eight task results")
    scores = [result["primary_score"] for result in metrics]
    losses = [result["selection_ce"] for result in metrics]
    if any(not 0 <= score <= 1 for score in scores) or any(
        not math.isfinite(loss) or loss < 0 for loss in losses
    ):
        raise ValueError("Invalid joint validation score or answer loss")
    return {
        "primary_score": math.fsum(scores) / len(scores),
        "selection_ce": math.fsum(losses) / len(losses),
    }
