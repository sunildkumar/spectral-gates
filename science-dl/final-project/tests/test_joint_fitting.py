"""Exercise simultaneous gate fitting, exact frozen state and joint persistence.

Small random Qwen fixtures test actual Trainer updates and interrupted resume
for both gate families. No pretrained inputs, downloads or GPUs are needed.
"""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import Capture, batch_inputs, config, examples, make_handle, trainer

import qwen_gates as qg
from experiment_tracking import log_gate_profiles, start_tracking
from gate_data import AnswerOnlyCollator
from gate_training import AnswerCrossEntropy
from qwen_recovery import frozen_digest


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_joint_updates_frozen_state_reload_resume(tmp_path, monkeypatch, formulation):
    handle = make_handle(formulation, joint=True, dropout=0.2)
    before = frozen_digest(handle.model)
    initial = {name: p.detach().clone() for name, p in handle.gate_parameters()}
    c = config(optimizer="adam")
    reference = trainer(tmp_path / "reference", handle, c)
    reference.train()
    assert frozen_digest(handle.model) == before
    declared = {id(p) for _, p in handle.gate_parameters()}
    assert {
        id(p) for group in reference.optimizer.param_groups for p in group["params"]
    } == declared
    records = [
        json.loads(line) for line in (tmp_path / "reference/metrics.jsonl").read_text().splitlines()
    ]
    steps = [record for record in records if "train/step" in record]
    for name, parameter in handle.gate_parameters():
        assert not torch.equal(initial[name], parameter)
        path = name.removesuffix(".gate_logits")
        assert all(
            torch.isfinite(torch.tensor(record[f"{path}/gradient_norm"])) for record in steps
        )
        assert any(record[f"{path}/gradient_norm"] > 0 for record in steps)
        assert any(record[f"{path}/update_norm"] > 0 for record in steps)
    interrupted = trainer(
        tmp_path / "restart",
        make_handle(formulation, joint=True, dropout=0.2),
        c,
        Capture(stop=2),
    )
    interrupted.train()
    resumed = trainer(
        tmp_path / "restart",
        make_handle(formulation, joint=True, dropout=0.2),
        c,
    )
    monkeypatch.setattr(torch.linalg, "svd", lambda *a, **kw: pytest.fail("reload recomputed SVD"))
    resumed.train(resume_from_checkpoint=str(tmp_path / "restart/checkpoint-2"))
    assert interrupted.data_trace + resumed.data_trace == reference.data_trace
    assert resumed.data_position() == reference.data_position()
    assert resumed.lr_scheduler.state_dict() == reference.lr_scheduler.state_dict()
    assert resumed.selection == reference.selection
    for path, module in handle.gated_modules().items():
        other = resumed.handle.gated_modules()[path]
        torch.testing.assert_close(other.gate_logits, module.gate_logits, rtol=1e-4, atol=1e-5)
        for name in ("U", "s", "Vh"):
            assert torch.equal(getattr(module, name), getattr(other, name))
    saved = resumed.handle.checkpoint()
    model = resumed.model
    resumed.handle.restore()
    restored = qg.load_gates(model, saved)
    assert restored.module_paths == handle.module_paths
    assert frozen_digest(restored.model) == before
    batch = AnswerOnlyCollator(CharacterTokenizer())(examples())
    restored.model.eval()
    reference.model.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            restored.model(**batch_inputs(batch)).logits,
            reference.model(**batch_inputs(batch)).logits,
            rtol=1e-4,
            atol=1e-5,
        )
    for left, right in zip(
        reference.optimizer.state_dict()["state"].values(),
        resumed.optimizer.state_dict()["state"].values(),
        strict=True,
    ):
        for key in left:
            torch.testing.assert_close(left[key], right[key], rtol=1e-4, atol=1e-5)


@pytest.fixture
def fitting(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "experiments/gates/task-learning"
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("full_fitting")


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_saved_factors_reinitialized_jointly(fitting, tmp_path, monkeypatch, formulation):
    source = make_handle(formulation, joint=True)
    artifacts = source.factor_artifacts()
    declarations = []
    for i, target in enumerate(source.resolved):
        path = target.module_path
        # Build single-target sources with deliberately different learned logits.
        checkpoint = source.checkpoint()
        checkpoint["targets"] = {path: checkpoint["targets"][path]}
        entry = checkpoint["manifest"]["targets"][i]
        checkpoint["manifest"]["targets"] = [entry]
        checkpoint["manifest"]["module_paths"] = [path]
        checkpoint["manifest"]["trainable_gate_parameters"] = entry["trainable_gate_parameters"]
        checkpoint["targets"][path]["state_dict"]["gate_logits"].fill_(-4)
        filename = tmp_path / f"factor-{i}.pt"
        torch.save(checkpoint, filename)
        declarations.append(
            {
                "module_path": path,
                "factor_checkpoint": str(filename),
                "formulation": formulation,
                **(
                    {"initial_gates": 0.9}
                    if formulation == "independent"
                    else {"initial_cutoff": 8.1, "temperature": 32}
                ),
            }
        )
    source.restore()
    config_path = tmp_path / "targets.json"
    config_path.write_text(json.dumps(declarations))
    targets, sources = fitting.target_configuration(SimpleNamespace(targets=config_path))
    monkeypatch.setattr(torch.linalg, "svd", lambda *a, **kw: pytest.fail("new SVD"))
    handle = fitting.install_configured(source.model, targets, sources)
    assert set(fitting.gate_state(handle)["targets"]) == set(handle.module_paths)
    for path, module in handle.gated_modules().items():
        for name in ("U", "s", "Vh"):
            assert torch.equal(getattr(module, name), artifacts[path]["state_dict"][name])
        if formulation == "independent":
            torch.testing.assert_close(module.gates, torch.full_like(module.gates, 0.9))
        else:
            assert float(module.cutoff.detach()) == pytest.approx(8.1)
            assert float(module.temperature) == 32


def test_tracking_explicit_metadata_and_metric_axes(tmp_path, monkeypatch):
    run = Mock()
    wandb = SimpleNamespace(init=Mock(return_value=run), Settings=Mock())
    monkeypatch.setitem(__import__("sys").modules, "wandb", wandb)
    monkeypatch.setenv("WANDB_API_KEY", "secret-never-log")
    monkeypatch.setenv("WANDB_ENTITY", "test-team")
    config = {"targets": [{"module_path": "model.layers.1.mlp.up_proj"}]}
    assert start_tracking(config, tmp_path, project="p", name="n", group="g") is run
    kwargs = wandb.init.call_args.kwargs
    assert kwargs["config"] == config
    assert "secret-never-log" not in repr(kwargs)
    assert kwargs["save_code"] is False
    run.define_metric.assert_any_call("train/*", step_metric="train/step")
    run.define_metric.assert_any_call("validation/*", step_metric="validation/step")


def test_conditional_controls_open_or_restore_other_target(fitting, tmp_path, monkeypatch):
    handle = make_handle(joint=True)
    modules = handle.gated_modules()
    original_state = {path: module.gate_logits.detach().clone() for path, module in modules.items()}
    before = frozen_digest(handle.model)
    calls = []

    def fake_score(model, tokenizer, dataset, output, method, *, handle):
        paths = list(handle.gated_modules())
        assert handle.manifest["module_paths"] == paths
        if "other-all-open" in str(output):
            assert len(paths) == 2
            assert (
                sum(
                    torch.equal(module.gates, torch.ones_like(module.gates))
                    for module in modules.values()
                )
                == 1
            )
        else:
            assert len(paths) == 1
            for path in modules:
                expected = modules[path] if path in paths else saved_originals[path]
                assert model.get_submodule(path) is expected
            assert [name for name, _ in handle.gate_parameters()] == [f"{paths[0]}.gate_logits"]
        calls.append(output)
        return {"fitting": {}, "validation": {}}

    saved_originals = dict(handle.originals)
    monkeypatch.setattr(fitting, "score", fake_score)
    result = fitting.score_conditional(handle, None, None, tmp_path)
    assert len(calls) == 4
    assert set(result) == set(modules)
    assert frozen_digest(handle.model) == before
    for path, module in handle.gated_modules().items():
        assert module is modules[path]
        assert torch.equal(module.gate_logits, original_state[path])


def test_zero_gradient_steps_are_logged_without_failure(tmp_path):
    class ZeroObjective(AnswerCrossEntropy):
        def loss_sum(self, model, batch):
            return super().loss_sum(model, batch) * 0

    handle = make_handle(joint=True)
    initial = {name: p.detach().clone() for name, p in handle.gate_parameters()}
    experiment = trainer(
        tmp_path, handle, config(max_steps=1, optimizer="adam", validation_steps=0)
    )
    experiment.objective = ZeroObjective()
    experiment.train()
    for name, parameter in handle.gate_parameters():
        assert torch.equal(initial[name], parameter)
        path = name.removesuffix(".gate_logits")
        assert experiment.last_record[f"{path}/gradient_norm"] == 0
        assert experiment.last_record[f"{path}/update_norm"] == 0


def test_tracking_profiles_keep_each_target_and_component(monkeypatch):
    table = Mock(side_effect=lambda **fields: fields)
    monkeypatch.setitem(__import__("sys").modules, "wandb", SimpleNamespace(Table=table))
    handle = make_handle(joint=True)
    run = Mock()
    log_gate_profiles(run, handle, "selected", 100)
    rows = table.call_args.kwargs["data"]
    assert len(rows) == sum(module.s.numel() for module in handle.gated_modules().values())
    for path, module in handle.gated_modules().items():
        target_rows = [row for row in rows if row[0] == path]
        assert [row[1] for row in target_rows] == list(range(1, module.s.numel() + 1))
        assert [row[2] for row in target_rows] == module.gates.detach().tolist()
        assert [row[3] for row in target_rows] == module.s.detach().tolist()
    assert run.log.call_args.args[0]["train/step"] == 100
