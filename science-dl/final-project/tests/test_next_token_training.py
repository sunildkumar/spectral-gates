"""Verify causal CE, token accumulation, compact factors and LM-only resume."""

import json

import pytest
import torch
from test_fineweb_lm import prepared
from test_gate_training import Capture, config, gate_vector, make_handle
from test_multidataset_evaluation import fixture as multidataset_fixture

import fineweb_lm as lm
from gate_training import GateTrainer, NextTokenCrossEntropy
from next_token_training import (
    LMSelectionMonitor,
    PreparedTrainingDataset,
    ReferencedFactors,
    TrainingNextTokenCollator,
)


@pytest.fixture
def suite_fixture(tmp_path):
    return multidataset_fixture.__wrapped__(tmp_path)


def rows(n=5):
    return [
        {
            "example_id": str(i),
            "input_ids": [i + 1] * (i + 1) + [0],
            "valid_token_count": i + 1,
        }
        for i in range(n)
    ]


def make_trainer(path, formulation="independent", cfg=None, callbacks=None, codec=None):
    return GateTrainer(
        handle=make_handle(formulation, joint=True),
        run_config=cfg or config(validation_steps=0),
        train_dataset=rows(),
        data_collator=TrainingNextTokenCollator(0),
        objective=NextTokenCrossEntropy(),
        output_dir=path,
        cpu=True,
        callbacks=callbacks,
        checkpoint_io=codec,
    )


def test_direct_causal_ce_counts_real_eos_and_masks_padding():
    handle = make_handle()
    batch = TrainingNextTokenCollator(0)(rows())
    objective = NextTokenCrossEntropy()
    assert objective.count(batch) == 15
    inputs = {k: batch[k] for k in ("input_ids", "attention_mask", "labels")}
    native = handle.model(**inputs, use_cache=False)
    torch.testing.assert_close(objective.loss_sum(handle.model, batch) / 15, native.loss)
    logits = native.logits
    manual = sum(
        -logits[i, j - 1].log_softmax(-1)[token]
        for i, row in enumerate(rows())
        for j, token in enumerate(row["input_ids"])
        if j
    )
    torch.testing.assert_close(objective.loss_sum(handle.model, batch), manual)
    batch["valid_token_count"] += 1
    with pytest.raises(ValueError, match="denominator"):
        objective.count(batch)


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
def test_unequal_accumulation_and_partial_epoch_matches_unsplit(tmp_path, formulation, optimizer):
    trainers, captures = [], []
    for name, micro, accumulation in (("split", 1, 3), ("whole", 3, 1)):
        capture = Capture()
        trainer = make_trainer(
            tmp_path / name,
            formulation,
            config(
                validation_steps=0,
                microbatch_size=micro,
                accumulation_steps=accumulation,
                optimizer=optimizer,
            ),
            [capture],
        )
        before = gate_vector(trainer.handle).clone()
        frozen = {
            k: v.clone()
            for k, v in trainer.model.state_dict().items()
            if not k.endswith("gate_logits")
        }
        trainer.train()
        assert not torch.equal(gate_vector(trainer.handle), before)
        assert all(torch.equal(v, trainer.model.state_dict()[k]) for k, v in frozen.items())
        assert trainer.committed_examples == 10
        assert trainer.answer_tokens == 30
        assert all(torch.isfinite(g).all() and g.norm() > 0 for g in capture.gradients)
        assert {id(p) for group in trainer.optimizer.param_groups for p in group["params"]} == {
            id(p) for _, p in trainer.handle.gate_parameters()
        }
        diagnostics = [
            json.loads(line)
            for line in (tmp_path / name / "metrics.jsonl").read_text().splitlines()
        ]
        for record in diagnostics:
            assert all(f"{path}/gradient_norm" in record for path in trainer.handle.module_paths)
        trainers.append(trainer)
        captures.append(capture)
    assert trainers[0].data_trace == trainers[1].data_trace
    for split, whole in zip(captures[0].gradients, captures[1].gradients, strict=True):
        torch.testing.assert_close(split, whole, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        gate_vector(trainers[0].handle), gate_vector(trainers[1].handle), rtol=1e-4, atol=1e-5
    )


def test_prepared_adapter_keeps_mmaps_and_exact_coverage(tmp_path):
    root = prepared(tmp_path)
    train = lm.load_prepared(root)
    wrapped = PreparedTrainingDataset(train, root / "manifest.json")
    ids, digest = wrapped.training_identity()
    assert ids == [row["example_id"] for row in train]
    assert len(digest) == 64
    assert wrapped.dataset.tokens is train.tokens
    validation = lm.load_prepared(root, partition="validation")
    assert not {row["group_id"] for row in wrapped} & {row["group_id"] for row in validation}
    assert (
        sum(row["valid_token_count"] for row in wrapped)
        == train.manifest["totals"]["train"]["targets"]
    )
    with pytest.raises(ValueError, match="training partition"):
        PreparedTrainingDataset(validation, root / "manifest.json")


class LMFixture:
    channels = ("lm", "downstream")


class JournalFixture:
    def __init__(self, scores):
        self.scores, self.calls = scores, []

    def measure(self, evaluator, trainer, *, phase, step, channels, checkpoint):
        self.calls.append((phase, step, tuple(channels)))
        return {
            channel: {
                "result": {
                    "metrics": {"token_mean_ce": self.scores[step] if channel == "lm" else -step}
                }
            }
            for channel in channels
        }


def bind_monitor(trainer, scores):
    monitor = LMSelectionMonitor(
        LMFixture(),
        history_path=trainer.args.output_dir + "/evaluation.jsonl",
        lm_interval=1,
        downstream_interval=2,
        minimum_steps=3,
        patience=3,
    ).bind(trainer)
    monitor.journal = JournalFixture(scores)
    trainer.add_callback(monitor)
    return monitor


def test_lm_best_and_patience_anchor_are_independent_earliest_ties(tmp_path):
    trainer = make_trainer(tmp_path)
    scores = {0: 3.0, 1: 2.999, 2: 2.998, 3: 2.998, 4: 2.99}
    monitor = bind_monitor(trainer, scores)
    for step in range(4):
        trainer.state.global_step = step
        monitor.measure()
        monitor.measure()
    assert trainer.selection == {"step": 2, "token_mean_ce": 2.998}
    state = trainer.control_state["lm_selection"]
    assert state["anchor"] == 3.0
    assert state["bad_measurements"] == 3
    assert state["stopped"]
    trainer.state.global_step = 4
    monitor.measure()
    assert state["anchor"] == 2.99
    assert not state["stopped"]
    assert state["bad_measurements"] == 0
    trainer.state.global_step = 5
    monitor.measure(channels=("downstream",))
    assert state["last_step"] == 4


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_resume_restores_lm_state_order_and_updates(tmp_path, formulation):
    scores = {0: 3, 1: 2.9, 2: 2.8, 3: 2.8, 4: 2.8}
    reference = make_trainer(tmp_path / "reference", formulation)
    bind_monitor(reference, scores)
    reference.train()
    interrupted = make_trainer(tmp_path / "run", formulation, callbacks=[Capture(stop=2)])
    bind_monitor(interrupted, scores)
    interrupted.train()
    checkpoint = tmp_path / "run/checkpoint-2"
    resumed = make_trainer(tmp_path / "run", formulation)
    monitor = bind_monitor(resumed, scores)
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.selection == reference.selection
    assert resumed.control_state == reference.control_state
    assert interrupted.data_trace + resumed.data_trace == reference.data_trace
    torch.testing.assert_close(gate_vector(resumed.handle), gate_vector(reference.handle))
    assert monitor.journal.calls[0][1] == 2


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_reference_codec_preserves_gate_manifest_and_rejects_changed_factor(tmp_path, formulation):
    from qwen_gates import GateTarget, apply_gates

    handle = make_handle(formulation)
    model = handle.restore()
    source_path = tmp_path / "source.pt"
    original = apply_gates(model, [GateTarget(0, "gate_proj", "independent", initial_gates=0.8)])
    original.save(source_path)
    original.restore()
    # Both formulations reuse the original source basis, with new gate configuration.
    handle = make_handle(formulation)
    codec = ReferencedFactors([(handle.module_paths[0], source_path)])
    snapshot = codec.snapshot(handle)
    assert set(snapshot["targets"][handle.module_paths[0]]["state_dict"]).isdisjoint(
        {"U", "s", "Vh", "bias"}
    )
    before = gate_vector(handle).clone()
    handle.restore()
    reloaded = codec.load(handle.model, snapshot)
    torch.testing.assert_close(gate_vector(reloaded), before)
    assert reloaded.manifest == snapshot["manifest"]
    reloaded.restore()
    source_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="reference changed"):
        codec.load(handle.model, snapshot)


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_real_suite_journal_lm_selection_and_resume(tmp_path, suite_fixture, formulation):
    from multidataset_evaluation import SuiteEvaluator

    binding, tokenizer = suite_fixture

    def setup(path, stop=None):
        trainer = make_trainer(path, formulation, callbacks=[Capture(stop=stop)] if stop else [])
        monitor = LMSelectionMonitor(
            SuiteEvaluator(tokenizer, **binding, output_dir=path / "events"),
            history_path=path / "history.jsonl",
            lm_interval=1,
            downstream_interval=2,
        ).bind(trainer)
        trainer.add_callback(monitor)
        return trainer, monitor

    reference, _ = setup(tmp_path / "reference")
    reference.train()
    interrupted, _ = setup(tmp_path / "resume", stop=2)
    interrupted.train()
    resumed, monitor = setup(tmp_path / "resume")
    resumed.train(resume_from_checkpoint=str(tmp_path / "resume/checkpoint-2"))
    assert resumed.selection == reference.selection
    assert resumed.control_state == reference.control_state
    torch.testing.assert_close(gate_vector(resumed.handle), gate_vector(reference.handle))
    completed = [r for r in monitor.journal.read() if r["status"] == "completed"]
    keys = [json.dumps(r["key"], sort_keys=True) for r in completed]
    assert len(keys) == len(set(keys))  # resumed/final duplicate events reused
    selected = resumed.selection_gates
    resumed.handle.restore()
    resumed.handle = resumed.load_gate_snapshot(selected)
    event = monitor.measure(
        phase="selected_reload", step=resumed.selection["step"], channels=("lm",)
    )
    assert event["lm"]["key"]["step"] == resumed.selection["step"]
    assert event["lm"]["result"]["metrics"]["token_mean_ce"] == resumed.selection["token_mean_ce"]


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_referenced_factor_checkpoint_resumes_complete_trainer_state(tmp_path, formulation):
    from copy import deepcopy

    original = make_handle(formulation, joint=True)
    complete = original.checkpoint()
    sources = []
    for path, envelope in complete["targets"].items():
        manifest = deepcopy(complete["manifest"])
        manifest["module_paths"] = [path]
        manifest["targets"] = [
            entry for entry in manifest["targets"] if entry["module_path"] == path
        ]
        manifest["trainable_gate_parameters"] = manifest["targets"][0]["trainable_gate_parameters"]
        file = tmp_path / (path + ".pt")
        torch.save(
            {"version": complete["version"], "manifest": manifest, "targets": {path: envelope}},
            file,
        )
        sources.append((path, file))
    codec = ReferencedFactors(sources)
    scores = {0: 3, 1: 2.9, 2: 2.8, 3: 2.8, 4: 2.8}
    reference = make_trainer(tmp_path / "reference", formulation, codec=codec)
    bind_monitor(reference, scores)
    reference.train()
    interrupted = make_trainer(
        tmp_path / "run", formulation, callbacks=[Capture(stop=2)], codec=codec
    )
    bind_monitor(interrupted, scores)
    interrupted.train()
    resumed = make_trainer(tmp_path / "run", formulation, codec=codec)
    bind_monitor(resumed, scores)
    resumed.train(resume_from_checkpoint=str(tmp_path / "run/checkpoint-2"))
    assert resumed.selection == reference.selection
    assert resumed.control_state == reference.control_state
    torch.testing.assert_close(gate_vector(resumed.handle), gate_vector(reference.handle))
    saved = torch.load(tmp_path / "run/checkpoint-2/gates.pt", weights_only=True)
    assert saved["format"] == "referenced-original-factors"
    assert all("U" not in envelope["state_dict"] for envelope in saved["targets"].values())
