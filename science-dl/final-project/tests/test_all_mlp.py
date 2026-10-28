"""Exercise extended cutoffs and monitoring on CPU, including interrupted fits."""

import importlib
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_gate_evaluation import Tokenizer, inputs  # noqa: F401
from test_gate_training import Capture, config, gate_vector, make_handle, trainer
from test_qwen_gates import TinyModel

import gate_evaluation as ge
import qwen_gates as qg
from spectral_gating import SpectralLinear
from validation_monitor import ValidationMonitor, preserve_evaluation_state


def test_extended_cutoff_and_legacy_checkpoint_reload():
    rank, temp = 4, 32
    offset = temp * math.log(99)
    model = TinyModel()
    target = qg.GateTarget(
        1,
        "down_proj",
        "cutoff",
        initial_cutoff=rank + offset,
        temperature=temp,
        cutoff_bound=rank + 2 * offset,
    )
    handle = qg.apply_gates(model, [target])
    module = next(iter(handle.gated_modules().values()))
    assert float(module.gates[-1].detach()) == pytest.approx(0.99, abs=1e-7)
    module.gates.sum().backward()
    assert torch.isfinite(module.gate_logits.grad) and module.gate_logits.grad != 0
    with torch.no_grad():
        module.gate_logits.copy_(
            torch.logit(module.gate_logits.new_tensor(rank / 2) / module.cutoff_bound)
        )
    assert float(module.cutoff.detach()) == pytest.approx(rank / 2)
    checkpoint = handle.checkpoint()
    assert checkpoint["targets"][handle.module_paths[0]]["version"] == 2
    expected = module.gates.detach().clone()
    handle.restore()
    loaded = qg.load_gates(model, checkpoint)
    assert torch.equal(next(iter(loaded.gated_modules().values())).gates, expected)
    loaded.restore()
    legacy = qg.apply_gates(model, [replace(target, cutoff_bound=None, initial_cutoff=2.5)])
    envelope = next(iter(legacy.gated_modules().values())).checkpoint()
    assert envelope["version"] == 1 and "cutoff_bound" not in envelope["state_dict"]
    reloaded = SpectralLinear.from_checkpoint(envelope)
    assert torch.equal(reloaded.cutoff, 5 * envelope["state_dict"]["gate_logits"].sigmoid())
    legacy.restore()


def monitor(t, evaluation_inputs, directory):
    evaluator = ge.ValidationEvaluator(
        Tokenizer(),
        handle=lambda: t.handle,
        manifest_path=evaluation_inputs["manifest_path"],
        dataset_path=evaluation_inputs["dataset_path"],
        output_dir=directory / "evaluation",
        batch_size=3,
    )
    original = evaluator.__class__.__call__

    # A wrapper intentionally consumes all three host RNGs during evaluation.
    class NoisyEvaluator(ge.ValidationEvaluator):
        def __call__(self, model, step):
            random.random()
            np.random.rand()
            torch.rand(3)
            return original(self, model, step)

    evaluator.__class__ = NoisyEvaluator
    callback = ValidationMonitor(
        evaluator,
        history_path=directory / "history.jsonl",
        interval=2,
    ).bind(t)
    t.add_callback(callback)
    return callback


def test_monitor_cadence_resume_state_and_no_validation_selection(tmp_path, inputs):  # noqa: F811
    cfg = config(validation_steps=0, save_total_limit=2)
    plain = trainer(tmp_path / "plain", make_handle(dropout=0.2), cfg, hook=None)
    plain.train()
    path = tmp_path / "monitored"
    interrupted = trainer(
        path,
        make_handle(dropout=0.2),
        cfg,
        Capture(stop=2),
        hook=None,
    )
    monitor(interrupted, inputs, path)
    interrupted.train()
    resumed = trainer(path, make_handle(dropout=0.2), cfg, hook=None)
    callback = monitor(resumed, inputs, path)
    resumed.train(resume_from_checkpoint=str(path / "checkpoint-2"))
    assert torch.equal(gate_vector(plain.handle), gate_vector(resumed.handle))
    assert resumed.selection is None
    rows = [json.loads(line) for line in (path / "history.jsonl").read_text().splitlines()]
    completed = [row for row in rows if row["status"] == "completed"]
    assert [row["key"]["step"] for row in completed] == [0, 2, 4]
    assert all(row["metrics"]["coverage"] == 1 for row in completed)
    assert all(row["metrics"]["correct_count"] >= 0 for row in completed)
    before = {name: value.clone() for name, value in resumed.model.state_dict().items()}
    position = resumed.data_position()
    callback.measure()
    assert resumed.data_position() == position
    assert all(
        torch.equal(value, before[name]) for name, value in resumed.model.state_dict().items()
    )
    assert len(list(path.glob("checkpoint-*"))) == 2


def test_evaluation_failure_restores_modes_and_rng(tmp_path):
    model = make_handle().model
    model.train()
    model.model.layers[0].eval()
    modes = [module.training for module in model.modules()]
    state = torch.get_rng_state()
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with pytest.raises(RuntimeError), preserve_evaluation_state(model):
        torch.rand(5)
        random.random()
        np.random.rand()
        raise RuntimeError("interrupted evaluator")
    assert modes == [module.training for module in model.modules()]
    assert torch.equal(state, torch.get_rng_state())
    assert random.getstate() == python_state
    assert np.array_equal(numpy_state[1], np.random.get_state()[1])


def test_monitor_retains_partial_attempt_and_retries_once(tmp_path, inputs, monkeypatch):  # noqa: F811
    t = trainer(tmp_path / "training", make_handle(), config(validation_steps=0), hook=None)
    callback = monitor(t, inputs, tmp_path)
    original = ge.laser_evaluate

    def interrupted(model, tokenizer, examples, output, batch_size):
        output.write_text('{"partial": true}\n')
        raise RuntimeError("interrupted generation")

    monkeypatch.setattr(ge, "laser_evaluate", interrupted)
    with pytest.raises(RuntimeError, match="interrupted generation"):
        callback.measure()
    partial = tmp_path / "evaluation/step-0/attempt-000/examples.jsonl"
    assert partial.read_text() == '{"partial": true}\n'
    monkeypatch.setattr(ge, "laser_evaluate", original)
    callback.measure()
    callback.measure()
    assert partial.read_text() == '{"partial": true}\n'
    assert (tmp_path / "evaluation/step-0/attempt-001/result.json").exists()
    assert not (tmp_path / "evaluation/step-0/attempt-002").exists()
    rows = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert [row["status"] for row in rows] == ["started", "failed", "started", "completed"]


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_every_projection_frozen_factors_and_resume(tmp_path, formulation):
    def all_targets_handle():
        original = make_handle()
        model = original.restore()
        settings = (
            {"initial_gates": 0.99}
            if formulation == "independent"
            else {
                "initial_cutoff": 8 + 32 * math.log(99),
                "temperature": 32,
                "cutoff_bound": 8 + 64 * math.log(99),
            }
        )
        return qg.apply_gates(
            model,
            [
                qg.GateTarget(layer, projection, formulation, **settings)
                for layer in range(2)
                for projection in qg.PROJECTIONS
            ],
        )

    cfg = config(validation_steps=0, max_steps=4, save_total_limit=2, optimizer="adam")
    path = tmp_path / formulation
    first = trainer(path, all_targets_handle(), cfg, Capture(stop=2), hook=None)
    frozen = {
        name: value.clone()
        for name, value in first.model.state_dict().items()
        if not name.endswith("gate_logits")
    }
    first.train()
    second = trainer(path, all_targets_handle(), cfg, hook=None)
    second.train(resume_from_checkpoint=str(path / "checkpoint-2"))
    uninterrupted = trainer(tmp_path / "control", all_targets_handle(), cfg, hook=None)
    uninterrupted.train()
    assert torch.equal(gate_vector(second.handle), gate_vector(uninterrupted.handle))
    assert len(second.handle.module_paths) == 6
    assert all(
        torch.equal(value, frozen[name])
        for name, value in second.model.state_dict().items()
        if name in frozen
    )
    declared = {id(parameter) for _, parameter in second.handle.gate_parameters()}
    assert declared == {
        id(parameter) for group in second.optimizer.param_groups for parameter in group["params"]
    }
    records = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    for target in second.handle.module_paths:
        assert any(row.get(f"{target}/gradient_norm", 0) > 0 for row in records)
        assert any(row.get(f"{target}/update_norm", 0) > 0 for row in records)


def test_fixed_laser_reference_reuses_saved_basis_without_svd(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments/gates/task-learning")
    )
    references = importlib.import_module("rescore_all_mlp_references")
    model = TinyModel()
    source = model.model.layers[1].mlp.up_proj.weight.detach().clone()
    handle = qg.apply_gates(
        model,
        [
            qg.GateTarget(1, "up_proj", "independent", initial_gates=0.99),
        ],
    )
    path = tmp_path / "original-factors.pt"
    handle.save(path)
    handle.restore()
    monkeypatch.setattr(torch.linalg, "svd", lambda *a, **kw: pytest.fail("SVD recomputed"))
    adapter = references.SavedFactorLASER(model, 1, "up_proj", factor_checkpoint=path)
    assert adapter.seconds == 0
    with adapter.candidate(0.8) as rank:
        assert rank == 3
        expected = (adapter.u[:, :rank] * adapter.s[:rank]) @ adapter.vh[:rank]
        assert torch.equal(model.model.layers[1].mlp.up_proj.weight, expected)
    assert torch.equal(model.model.layers[1].mlp.up_proj.weight, source)
