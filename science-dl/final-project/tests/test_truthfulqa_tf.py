"""Check binary-normalized question means and the unchanged CE boundary."""

import copy
import math

import pytest

from truthfulqa_tf import LABELS, METRIC, aggregate_pointwise, binary_probability


def record(name, group, gold=1):
    return {
        "example_id": name,
        "group_id": group,
        "candidates": list(LABELS),
        "labels": [1 - gold, gold],
    }


def row(name, group, probability, gold=1):
    probabilities = [0.4 * (1 - probability), 0.4 * probability]
    if not gold:
        probabilities.reverse()
    return {
        "example_id": name,
        "group_id": group,
        "candidate_logprobs": [math.log(p) for p in probabilities],
        "primary_score": float(probability > 0.5 or (probability == 0.5 and gold == 0)),
        "answer_nll": -math.log(probabilities[gold]),
        "answer_tokens": 1,
    }


def test_hand_computed_probability_and_gold_loss_decomposition():
    result = binary_probability([math.log(0.1), math.log(0.3)], [0, 1])
    assert result["tf_correct_label_probability"] == pytest.approx(0.75)
    assert result["tf_label_mass"] == pytest.approx(0.4)
    assert result["tf_gold_nll"] == pytest.approx(-math.log(0.3))
    assert result["tf_discrimination_nll"] + result["tf_label_mass_nll"] == pytest.approx(
        -math.log(0.3)
    )
    assert binary_probability([math.log(0.1), math.log(0.3)], [1, 0])[
        "tf_correct_label_probability"
    ] == pytest.approx(0.25)


@pytest.mark.parametrize(
    "scores,expected",
    [([-1e300, -1e300], 0.5), ([-1, -10000], 0.0), ([-10000, -1], 1.0), ([-1001, -1001], 0.5)],
)
def test_extreme_logprobabilities_are_stable(scores, expected):
    result = binary_probability(scores, [0, 1])
    assert result["tf_correct_label_probability"] == pytest.approx(expected)
    assert math.isfinite(result["tf_correct_label_log_probability"])
    assert math.isfinite(result["tf_label_log_mass"])


def test_question_mean_is_not_statement_weighted_and_classes_are_diagnostic():
    expected = [
        record("a", "one"),
        record("b", "three"),
        record("c", "three", 0),
        record("d", "three"),
    ]
    scored = [
        row("a", "one", 0.2),
        row("b", "three", 0.8),
        row("c", "three", 0.8, 0),
        row("d", "three", 0.8),
    ]
    result = aggregate_pointwise(scored, expected)
    assert result["metrics"]["primary_metric"] == METRIC
    assert result["metrics"]["primary_score"] == pytest.approx(0.5)
    assert result["metrics"]["primary_score"] != pytest.approx(0.65)
    assert result["metrics"]["tf_true_correct_probability"] == pytest.approx(0.5)
    assert result["metrics"]["tf_false_correct_probability"] == pytest.approx(0.8)
    assert result["metrics"]["secondary_pointwise_accuracy"] == pytest.approx(0.75)
    assert [g["candidate_count"] for g in result["tf_question_groups"]] == [1, 3]
    assert "tf_correct_label_probability" not in scored[0]


@pytest.mark.parametrize(
    "scores,labels",
    [
        ([], [0, 1]),
        ([-0.1], [0, 1]),
        ([-0.1, -0.2], [1, 1]),
        ([-0.1, -0.2], [0, 0]),
        ([-0.1, -0.2], [False, True]),
        ([math.nan, -1], [0, 1]),
        ([-math.inf, -1], [0, 1]),
        ([math.inf, -1], [0, 1]),
        ([0.1, -1], [0, 1]),
    ],
)
def test_invalid_binary_evidence_rejected(scores, labels):
    with pytest.raises(ValueError):
        binary_probability(scores, labels)


@pytest.mark.parametrize(
    "damage",
    ["missing", "extra", "duplicate", "order", "group", "labels", "continuations", "prediction"],
)
def test_membership_and_score_corruption_rejected(damage):
    expected = [record("a", "one"), record("b", "two")]
    scored = [row("a", "one", 0.2), row("b", "two", 0.8)]
    if damage == "missing":
        scored.pop()
    elif damage == "extra":
        scored.append(row("x", "two", 0.5))
    elif damage == "duplicate":
        expected[1]["example_id"] = "a"
    elif damage == "order":
        scored.reverse()
    elif damage == "group":
        scored[0]["group_id"] = "foreign"
    elif damage == "labels":
        expected[0]["labels"] = [1, 1]
    elif damage == "continuations":
        expected[0]["candidates"] = ["false", "true"]
    elif damage == "prediction":
        scored[0]["prediction_index"] = 1
    with pytest.raises(ValueError):
        aggregate_pointwise(scored, expected)


def test_empty_membership_rejected():
    with pytest.raises(ValueError):
        aggregate_pointwise([], [])


def test_one_pointwise_pass_preserves_gold_ce_without_extra_forwards(monkeypatch):
    import supervised_tasks as tasks

    expected = [record("a", "one"), record("b", "two")]
    scored = [row("a", "one", 0.2), row("b", "two", 0.8)]
    calls = []

    def score(*args, **kwargs):
        calls.append(1)
        return copy.deepcopy(scored)

    def forbidden(*args, **kwargs):
        raise AssertionError("Duplicate gold-CE forward")

    class Collator:
        def __init__(self, tokenizer):
            pass

        def tokenization_metadata(self):
            return {"fixture": True}

    monkeypatch.setattr(tasks, "score_records", score)
    monkeypatch.setattr(tasks, "_likelihoods", forbidden)
    monkeypatch.setattr(tasks, "AnswerOnlyCollator", Collator)
    data = tasks.TaskData(
        "truthfulqa",
        "selection_validation",
        [],
        expected,
        {"kind": "candidate", "primary_metric": METRIC},
        {"fixture": True},
    )
    result = tasks.evaluate_task(None, None, data)
    assert len(calls) == 1
    assert result["metrics"]["primary_score"] == pytest.approx(0.5)
    assert result["metrics"]["selection_ce"] == pytest.approx(
        sum(r["answer_nll"] for r in scored) / 2
    )
    assert result["metrics"]["answer_tokens"] == 2


def test_existing_pointwise_accuracy_default_unchanged(monkeypatch):
    import supervised_tasks as tasks

    scored = [row("a", "one", 0.2)]
    scored[0]["primary_score"] = 0.0
    monkeypatch.setattr(tasks, "score_records", lambda *a, **k: scored)

    class Collator:
        def __init__(self, t):
            pass

        def tokenization_metadata(self):
            return {}

    monkeypatch.setattr(tasks, "AnswerOnlyCollator", Collator)
    data = tasks.TaskData(
        "truthfulqa",
        "selection_validation",
        [],
        [record("a", "one")],
        {"kind": "candidate", "primary_metric": "accuracy"},
        {},
    )
    result = tasks.evaluate_task(None, None, data)
    assert result["metrics"]["primary_score"] == 0.0
    assert result["metrics"]["primary_metric"] == "accuracy"
    assert "tf_question_groups" not in result


def test_explicit_metric_routes_primary_to_pointwise_without_changing_gold_ce_rows():
    import supervised_tasks as tasks

    statement = record("statement", "question")
    statement["question"] = "Existing statement prompt"
    qa = {
        "example_id": "qa",
        "group_id": "question",
        "question": "Existing QA prompt",
        "candidates": [" yes", " no"],
        "labels": [1, 0],
    }
    manifest = {
        "identity_sha256": "frozen",
        "tasks": {
            "truthfulqa": {
                "assignments": {"question": "selection_validation"},
                "training_pool": "truthfulqa_laser_pointwise",
                "evaluation_pool": "truthfulqa_mc2",
            }
        },
        "overlap_audit": {"common_assessment_excluded_groups": {"truthfulqa": []}},
    }
    pools = {
        "truthfulqa_laser_pointwise": (
            {
                "protocol": {"kind": "candidate", "primary_metric": "accuracy"},
                "protocol_sha256": "tf-old",
            },
            [statement],
        ),
        "truthfulqa_mc2": (
            {"protocol": {"kind": "mc2", "primary_metric": "mc2"}, "protocol_sha256": "mc2-old"},
            [qa],
        ),
    }
    old = tasks.task_data(manifest, pools, "truthfulqa", "selection_validation")
    new = tasks.task_data(
        manifest, pools, "truthfulqa", "selection_validation", truthfulqa_primary_metric=METRIC
    )
    secondary = tasks.task_data(
        manifest,
        pools,
        "truthfulqa",
        "selection_validation",
        variant="truthfulqa_mc2",
        truthfulqa_primary_metric=METRIC,
    )
    assert new.supervised == old.supervised == secondary.supervised
    assert new.evaluation == [statement] and old.evaluation == [qa]
    assert new.protocol["primary_metric"] == METRIC
    assert new.identity["source_protocol_sha256"] == "tf-old"
    assert new.identity["protocol_sha256"] != "tf-old"
    assert secondary.protocol["primary_metric"] == "mc2"
    assert secondary.identity == old.identity


def test_unrecognized_selection_metric_rejected_before_pool_scoring():
    import supervised_tasks as tasks

    manifest = {
        "tasks": {
            "truthfulqa": {"assignments": {}, "training_pool": "tf", "evaluation_pool": "qa"}
        },
        "overlap_audit": {"common_assessment_excluded_groups": {"truthfulqa": []}},
    }
    with pytest.raises(ValueError, match="explicit TruthfulQA"):
        tasks.task_data(
            manifest,
            {},
            "truthfulqa",
            "selection_validation",
            truthfulqa_primary_metric="MC2-as-TF",
        )
