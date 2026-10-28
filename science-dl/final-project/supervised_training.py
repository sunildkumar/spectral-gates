"""Configure supervised tasks and stop on validation-score progress.

Task adapters supply ordinary answer rows, a collator, immutable data identities
and a validation callable; GateTrainer owns optimization and persistence.
Exposure is counted in committed fitting examples, including short epoch-final
windows. CE can break checkpoint ties but cannot prolong a score plateau.
"""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExposurePolicy:
    evaluation_epochs: float = 0.25
    grace_epochs: float = 0.5
    patience_epochs: float = 0.75
    budget_epochs: float = 4.0
    score_min_delta: float = 0.001

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if min(self.evaluation_epochs, self.patience_epochs, self.budget_epochs) <= 0:
            raise ValueError("Cadence, patience and budget must be positive")

    def resolve(self, size, microbatch, accumulation):
        if min(size, microbatch, accumulation) < 1:
            raise ValueError("Dataset and batch sizes must be positive")
        updates = math.ceil(math.ceil(size / microbatch) / accumulation)
        return {
            "updates_per_epoch": updates,
            "validation_steps": max(1, math.ceil(self.evaluation_epochs * updates)),
            "max_steps": max(1, math.ceil(self.budget_epochs * updates)),
            "grace_examples": math.ceil(self.grace_epochs * size),
            "patience_examples": math.ceil(self.patience_epochs * size),
        }


class ScoreProgress:
    """Persist an independent meaningful-score anchor, unaffected by CE ties."""

    def __init__(self, policy, size):
        self.policy, self.size = policy, size
        self.state = {
            "anchor_score": None,
            "anchor_examples": 0,
            "last_step": None,
            "stop_reason": None,
        }

    def observe(self, score, examples, step):
        if not math.isfinite(score):
            raise ValueError("Primary validation score must be finite")
        if self.state["last_step"] is not None and step <= self.state["last_step"]:
            raise ValueError("Selection observations must advance optimizer steps")
        anchor = self.state["anchor_score"]
        if anchor is None or score > anchor + self.policy.score_min_delta:
            self.state.update(anchor_score=score, anchor_examples=examples)
        self.state["last_step"] = step
        if examples >= math.ceil(self.policy.grace_epochs * self.size) and examples - self.state[
            "anchor_examples"
        ] >= math.ceil(self.policy.patience_epochs * self.size):
            self.state["stop_reason"] = "validation_score_plateau"
        return self.state["stop_reason"] is not None


@dataclass
class SupervisedTask:
    """Minimal adapter boundary; metrics are finite scalars, higher score is better.

    Fitting rows have unique example_id and question/answer fields for the
    standard collator, or fields understood by the supplied collator.
    Validation returns primary_score_name and selection_loss_name; its
    closure owns only selection-validation membership, never assessment.
    Identity must bind source, split, tokenizer, response and scorer protocols.
    """

    name: str
    fitting: list
    collator: object
    validation: object
    identity: dict
    primary_score_name: str = "primary_score"
    selection_loss_name: str = "selection_ce"

    def trainer_kwargs(self):
        return {
            "train_dataset": self.fitting,
            "data_collator": self.collator,
            "validation_hook": self.validation,
            "selection_metric": self.primary_score_name,
            "selection_loss_metric": self.selection_loss_name,
            "metadata": {
                "task": self.name,
                "task_identity": self.identity,
                "evaluation_partition": "selection_validation",
            },
        }


def validation_metrics(result):
    """Extract scalar metrics from a task-evaluation envelope without mutation.

    Evaluators retain per-example rows, identity and the primary metric's name
    outside the trainer's numeric logging interface. The caller owns saving that
    complete envelope. GateTrainer validates finiteness and required metric keys.
    """
    metrics = dict(result["metrics"])
    metrics.pop("primary_metric", None)
    return metrics


class PreparedAnswerCollator:
    """Reuse exact standard encodings while padding anew for each microbatch.

    Preparation rejects duplicate IDs and binds cache entries to full row
    contents; it never guesses at response boundaries or strips real EOS.
    """

    def __init__(self, collator, rows):
        from copy import copy

        self.collator = copy(collator)
        self.encoded = {}
        for row in rows:
            key = row["example_id"]
            if key in self.encoded:
                raise ValueError("Prepared example IDs must be unique")
            self.encoded[key] = (dict(row), collator.encode(row))

        def cached(row):
            original, encoded = self.encoded[row["example_id"]]
            if row != original:
                raise ValueError("Prepared row contents changed")
            return encoded

        self.collator.encode = cached

    def __call__(self, rows):
        return self.collator(rows)

    def encode(self, row):
        return self.collator.encode(row)
