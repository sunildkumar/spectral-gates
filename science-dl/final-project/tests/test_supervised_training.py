"""Verify exposure stopping, generic score selection and resumable control on CPU."""

import json
import shutil

import pytest
import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import Capture, config, examples, gate_vector, make_handle

from gate_data import AnswerOnlyCollator
from gate_training import GateTrainer
from supervised_training import (
    ExposurePolicy,
    PreparedAnswerCollator,
    ScoreProgress,
    SupervisedTask,
    validation_metrics,
)


def test_exposure_resolution_and_score_patience_conflicting_with_ce():
    policy = ExposurePolicy()
    assert policy.resolve(10518, 8, 16) == policy.resolve(10518, 16, 8)
    assert policy.resolve(17, 8, 16)["validation_steps"] == 1
    progress = ScoreProgress(policy, 100)
    assert not progress.observe(0.5, 0, 0)
    assert not progress.observe(0.5005, 25, 1)  # subthreshold gains do not reset
    assert not progress.observe(0.502, 50, 2)
    assert not progress.observe(0.499, 100, 3)
    assert progress.observe(0.502, 125, 4)
    assert progress.state["anchor_examples"] == 50
    with pytest.raises(ValueError, match="advance"):
        progress.observe(0.6, 130, 4)


def test_prepared_inputs_match_uncached_masks_and_reject_changes():
    rows = examples()
    base = AnswerOnlyCollator(CharacterTokenizer())
    cached = PreparedAnswerCollator(base, rows)
    for subset in (rows, rows[:1], rows[1:4]):
        a, b = base(subset), cached(subset)
        for key in a:
            if torch.is_tensor(a[key]):
                assert torch.equal(a[key], b[key])
            else:
                assert a[key] == b[key]
    with pytest.raises(ValueError, match="changed"):
        cached([rows[0] | {"answer": "new"}])


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_score_stopping_resume_and_selected_reload_with_partial_windows(tmp_path, formulation):
    rows = examples(5)  # three then two examples per update
    policy = ExposurePolicy(
        evaluation_epochs=0.5, grace_epochs=0.5, patience_epochs=1, budget_epochs=4
    )
    scores = {0: 0.4, 1: 0.5, 2: 0.5, 3: 0.49, 4: 0.49}

    def build(path, capture=None):
        return GateTrainer(
            handle=make_handle(formulation),
            run_config=config(max_steps=8, save_steps=4),
            train_dataset=rows,
            data_collator=AnswerOnlyCollator(CharacterTokenizer()),
            output_dir=path,
            cpu=True,
            selection_metric="mc2_probability_mass",
            selection_policy=policy,
            callbacks=[capture] if capture else [],
            validation_hook=lambda model, step: {
                "mc2_probability_mass": scores[step],
                "token_mean_answer_loss": 10 - step,
            },
        )

    reference = build(tmp_path / "reference")
    reference.train()
    assert reference.state.global_step == 3
    assert reference.selection["step"] == 2  # CE tie-break improves despite score plateau
    assert reference.score_progress.state["anchor_examples"] == 3
    assert reference.score_progress.state["stop_reason"] == "validation_score_plateau"
    broken = build(tmp_path / "restart", Capture(stop=1))
    broken.train()
    checkpoint = tmp_path / "restart/checkpoint-1"
    state = json.loads((checkpoint / "runner.json").read_text())
    assert state["supervised_control"] == broken.score_progress.state
    resumed = build(tmp_path / "restart")
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.score_progress.state == reference.score_progress.state
    assert resumed.selection == reference.selection
    assert broken.data_trace + resumed.data_trace == reference.data_trace
    torch.testing.assert_close(gate_vector(resumed.handle), gate_vector(reference.handle))
    assert (
        resumed.optimizer.state_dict()["param_groups"]
        == reference.optimizer.state_dict()["param_groups"]
    )
    for a, b in zip(
        resumed.optimizer.state_dict()["state"].values(),
        reference.optimizer.state_dict()["state"].values(),
        strict=True,
    ):
        for key in a:
            torch.testing.assert_close(a[key], b[key])
    with pytest.raises(ValueError, match="stopping criterion"):
        build(tmp_path / "stopped").train(
            resume_from_checkpoint=str(tmp_path / "reference/checkpoint-3")
        )


def test_exact_tie_keeps_earliest_generic_score_and_requires_loss(tmp_path):
    t = GateTrainer(
        handle=make_handle(),
        run_config=config(),
        train_dataset=examples(),
        data_collator=AnswerOnlyCollator(CharacterTokenizer()),
        output_dir=tmp_path,
        cpu=True,
        selection_metric="primary_score",
        selection_policy=ExposurePolicy(),
        validation_hook=lambda model, step: {"primary_score": 0.5, "token_mean_answer_loss": 2},
    )
    t.validate()
    t.state.global_step = 1
    t.validate()
    assert t.selection["step"] == 0
    t.state.global_step = 2
    t.validation_hook = lambda model, step: {"primary_score": 0.5}
    with pytest.raises(ValueError, match="missing"):
        t.validate()


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
@pytest.mark.parametrize("legacy", [False, True])
def test_resume_between_validations_preserves_selection_and_stopping(tmp_path, formulation, legacy):
    policy = ExposurePolicy(grace_epochs=0.5, patience_epochs=1)

    def build(path, observations):
        def validate(model, step):
            observations.append(step)
            return {
                # An off-cadence observation would change selection and patience.
                "primary_accuracy": {0: 0.4, 3: 0.9}.get(step, 0.5),
                "token_mean_answer_loss": 10 - step,
            }

        return GateTrainer(
            handle=make_handle(formulation, dropout=0.2),
            run_config=config(max_steps=8, save_steps=3, validation_steps=2, optimizer="adam"),
            train_dataset=examples(5),
            data_collator=AnswerOnlyCollator(CharacterTokenizer()),
            output_dir=path,
            cpu=True,
            selection_policy=policy,
            validation_hook=validate,
        )

    reference_observations = []
    reference = build(tmp_path / "reference", reference_observations)
    reference.train()
    assert reference_observations == [0, 2, 4]
    checkpoint = tmp_path / "reference/checkpoint-3"
    saved = json.loads((checkpoint / "runner.json").read_text())
    assert saved["supervised_control"]["last_step"] == 2
    if legacy:
        saved.pop("metrics_history")
        (checkpoint / "runner.json").write_text(json.dumps(saved))
        (checkpoint / "metrics-history.jsonl").unlink()
        path = checkpoint.parent / "metrics.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        # This observation was emitted after checkpoint-3 and must not become
        # part of its history, even though its global step equals the boundary.
        index = next(i for i, line in enumerate(lines) if json.loads(line).get("train/step") == 4)
        lines.insert(index, b'{"validation/step": 3, "validation/primary_accuracy": 0.9}\n')
        # An interrupted later write must not prevent resuming the earlier save.
        path.write_bytes(b"".join(lines) + b'{"unfinished')
    resumed_observations = []
    resumed = build(tmp_path / "resumed", resumed_observations)
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed_observations == [4]
    assert [
        row["validation/step"]
        for row in map(json.loads, resumed.metrics_history().splitlines())
        if "validation/step" in row
    ] == [0, 2, 4]
    assert resumed.state.global_step == reference.state.global_step == 4
    assert resumed.score_progress.state == reference.score_progress.state
    assert resumed.selection == reference.selection
    assert (
        resumed.data_trace == reference.data_trace[saved["data_position"]["committed_examples"] :]
    )
    torch.testing.assert_close(gate_vector(resumed.handle), gate_vector(reference.handle))
    assert resumed.lr_scheduler.state_dict() == reference.lr_scheduler.state_dict()
    for a, b in zip(
        resumed.optimizer.state_dict()["state"].values(),
        reference.optimizer.state_dict()["state"].values(),
        strict=True,
    ):
        for key in a:
            torch.testing.assert_close(a[key], b[key])


def test_final_measurement_precedes_checkpoint(tmp_path):
    policy = ExposurePolicy()
    t = GateTrainer(
        handle=make_handle(),
        run_config=config(max_steps=3, validation_steps=2),
        train_dataset=examples(),
        data_collator=AnswerOnlyCollator(CharacterTokenizer()),
        output_dir=tmp_path / "run",
        cpu=True,
        selection_policy=policy,
        validation_hook=lambda model, step: {
            "primary_accuracy": 0.5 + 0.01 * step,
            "token_mean_answer_loss": 3 - 0.1 * step,
        },
    )
    t.train()
    saved = json.loads((tmp_path / "run/checkpoint-3/runner.json").read_text())
    assert saved["selection"]["step"] == 3
    assert saved["supervised_control"] == t.score_progress.state
    records = [
        json.loads(line) for line in (tmp_path / "run/metrics.jsonl").read_text().splitlines()
    ]
    assert [r["validation/step"] for r in records if "validation/step" in r] == [0, 2, 3]


def test_pointwise_selection_ce_stays_separate_from_qa_answer_loss(tmp_path):
    def evaluate(step):
        return {
            "identity": {"task": "truthfulqa-fixture"},
            "rows": [],
            "metrics": {
                "primary_metric": "mc2_probability_mass",
                "primary_score": 0.5,
                "selection_ce": 3 - step,
                "token_mean_answer_loss": 10 + step,
            },
        }

    task = SupervisedTask(
        "truthfulqa-fixture",
        examples(),
        AnswerOnlyCollator(CharacterTokenizer()),
        lambda model, step: validation_metrics(evaluate(step)),
        {"split": "fixture"},
    )
    t = GateTrainer(
        handle=make_handle(),
        run_config=config(),
        output_dir=tmp_path,
        **task.trainer_kwargs(),
        selection_policy=ExposurePolicy(),
        cpu=True,
    )
    t.validate()
    t.state.global_step = 1
    metrics = t.validate()
    assert t.selection == {"step": 1, "primary_score": 0.5, "selection_ce": 2}
    assert metrics["token_mean_answer_loss"] == 11
    assert t.score_progress.state["anchor_examples"] == 0  # CE gain cannot reset score patience
    assert t.identity()["supervised_selection"]["loss_metric"] == "selection_ce"
    envelope = evaluate(1)
    assert validation_metrics(envelope)["selection_ce"] == 2
    assert envelope["metrics"]["primary_metric"] == "mc2_probability_mass"


def test_no_score_gain_can_stop_before_a_full_epoch(tmp_path):
    rows = examples(17)
    trainer = GateTrainer(
        handle=make_handle(),
        run_config=config(max_steps=12, save_steps=6),
        train_dataset=rows,
        data_collator=AnswerOnlyCollator(CharacterTokenizer()),
        output_dir=tmp_path,
        cpu=True,
        selection_policy=ExposurePolicy(),
        validation_hook=lambda model, step: {
            "primary_accuracy": 0.5,
            "token_mean_answer_loss": 3 - 0.1 * step,
        },
    )
    trainer.train()
    assert trainer.state.global_step == 5
    assert trainer.committed_examples == len(set(trainer.data_trace)) == 15
    assert trainer.selection["step"] == 5  # CE tie-break does not prolong the flat score
    assert trainer.score_progress.state["stop_reason"] == "validation_score_plateau"
    assert (tmp_path / "checkpoint-5/runner.json").exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_history_excludes_old_tail_and_survives_checkpoint_only_moves(tmp_path, legacy):
    def build(path, stop=None):
        return GateTrainer(
            handle=make_handle(),
            run_config=config(),
            train_dataset=examples(),
            data_collator=AnswerOnlyCollator(CharacterTokenizer()),
            output_dir=path,
            cpu=True,
            selection_policy=ExposurePolicy(patience_epochs=10),
            callbacks=[Capture(stop=stop)] if stop else [],
            validation_hook=lambda model, step: {
                "primary_accuracy": 0.5,
                "token_mean_answer_loss": 10 - step,
            },
        )

    original = build(tmp_path / "original", stop=3)
    original.train()
    raw = (tmp_path / "original/metrics.jsonl").read_bytes()
    checkpoint = tmp_path / "original/checkpoint-1"
    if legacy:
        runner = json.loads((checkpoint / "runner.json").read_text())
        runner.pop("metrics_history")
        (checkpoint / "runner.json").write_text(json.dumps(runner))
        (checkpoint / "metrics-history.jsonl").unlink()
    resumed = build(tmp_path / "original", stop=2)
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert (tmp_path / "original/metrics.jsonl").read_bytes().startswith(raw)
    assert [
        row["validation/step"]
        for row in map(json.loads, resumed.metrics_history().splitlines())
        if "validation/step" in row
    ] == [0, 1, 2]
    relocated = tmp_path / "checkpoint-only"
    shutil.copytree(tmp_path / "original/checkpoint-2", relocated)
    shutil.rmtree(tmp_path / "original")
    final = build(tmp_path / "final")
    final.train(resume_from_checkpoint=str(relocated))
    assert [
        row["validation/step"]
        for row in map(json.loads, final.metrics_history().splitlines())
        if "validation/step" in row
    ] == [0, 1, 2, 3, 4]
