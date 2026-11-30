"""Check gate-only Trainer optimization and persistence on small CPU Qwen fixtures.

Compare accumulated and unsplit gradients/updates, verify masked objective
reductions and frozen state, and exercise checkpoint reload, interrupted resume,
data order and validation selection. Random models and synthetic examples keep
these checks independent of pretrained downloads and task-performance results.
"""

import importlib.util
import json
import random
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_gate_data import CharacterTokenizer
from transformers import Qwen3Config, Qwen3ForCausalLM, TrainerCallback

import qwen_gates as qg
from gate_data import AnswerOnlyCollator
from gate_training import (
    AnswerCrossEntropy,
    EpochSampler,
    FullModelOutputMSE,
    GateTrainer,
    LayerOutputMSE,
    RunConfig,
    load_pretrained,
    masked_squared_error,
)


def make_handle(formulation="independent", dropout=0, joint=False):
    torch.manual_seed(11)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=64,
        attention_dropout=dropout,
        tie_word_embeddings=False,
    )
    config._name_or_path, config._commit_hash = qg.MODEL, qg.REVISION
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).float()
    target = (
        qg.GateTarget(0, "gate_proj", formulation, initial_gates=0.8)
        if formulation == "independent"
        else qg.GateTarget(0, "gate_proj", "projected", initial_gates=0.8, gate_bounds=(-1, 1))
        if formulation == "projected"
        else qg.GateTarget(0, "gate_proj", formulation, initial_cutoff=5.4, temperature=2)
    )
    if joint:
        target = replace(target, projection="down_proj")
    targets = [target]
    if joint:
        targets.append(
            qg.GateTarget(1, "up_proj", formulation, initial_gates=0.8)
            if formulation == "independent"
            else qg.GateTarget(1, "up_proj", formulation, initial_cutoff=5.4, temperature=2)
        )
    return qg.apply_gates(model, targets)


def examples(n=5):
    return [
        {"example_id": str(i), "question": "q" * (i + 1), "answer": " " + "a" * (i + 1)}
        for i in range(n)
    ]


def config(**overrides):
    defaults = {
        "initialization_seed": 11,
        "training_seed": 13,
        "shuffle_seed": 17,
        "learning_rate": 0.1,
        "scheduler": "linear",
        "microbatch_size": 1,
        "accumulation_steps": 3,
        "max_steps": 4,
        "optimizer": "sgd",
        "validation_steps": 1,
    }
    return RunConfig(**(defaults | overrides))


class Capture(TrainerCallback):
    def __init__(self, stop=None, interrupt=False):
        self.gradients, self.lrs, self.steps = [], [], []
        self.stop, self.interrupt = stop, interrupt

    def on_pre_optimizer_step(self, args, state, control, model=None, optimizer=None, **kw):
        self.gradients.append(
            torch.cat(
                [p.grad.detach().flatten().clone() for p in model.parameters() if p.requires_grad]
            )
        )
        self.lrs.append(optimizer.param_groups[0]["lr"])

    def on_step_end(self, args, state, control, **kw):
        self.steps.append(state.global_step)
        if self.stop == state.global_step:
            control.should_training_stop = True

    def on_substep_end(self, args, state, control, **kw):
        if self.interrupt and state.global_step == 1:
            raise RuntimeError("power failure inside accumulation")


def validation(model, step):
    assert not model.training
    # Tie accuracy; loss improves at step 2 and ties thereafter.
    return {"primary_accuracy": 0.5, "token_mean_answer_loss": 2 if step == 1 else 1}


def trainer(path, handle=None, cfg=None, capture=None, data=None, hook=validation):
    return GateTrainer(
        handle=handle or make_handle(),
        run_config=cfg or config(),
        train_dataset=data or examples(),
        data_collator=AnswerOnlyCollator(CharacterTokenizer()),
        output_dir=path,
        cpu=True,
        validation_hook=hook,
        callbacks=[capture] if capture else [],
    )


def gate_vector(handle):
    return torch.cat([p.detach().flatten() for _, p in handle.gate_parameters()])


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_accumulation_matches_unsplit_updates_including_partial_windows_and_epochs(
    tmp_path, formulation, optimizer
):
    captures, trainers = [], []
    for name, micro, accumulation in [("split", 1, 3), ("whole", 3, 1)]:
        capture = Capture()
        t = trainer(
            tmp_path / name,
            make_handle(formulation),
            config(microbatch_size=micro, accumulation_steps=accumulation, optimizer=optimizer),
            capture,
        )
        frozen = {
            k: v.clone() for k, v in t.model.state_dict().items() if not k.endswith("gate_logits")
        }
        t.train()
        assert all(torch.equal(t.model.state_dict()[k], v) for k, v in frozen.items())
        assert len(capture.gradients) == 4
        assert t.committed_examples == 10  # two full epochs, final window has two examples
        assert t.selection["step"] == 2
        captures.append(capture)
        trainers.append(t)
    assert trainers[0].data_trace == trainers[1].data_trace
    for split, whole in zip(captures[0].gradients, captures[1].gradients, strict=True):
        torch.testing.assert_close(split, whole, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        gate_vector(trainers[0].handle), gate_vector(trainers[1].handle), rtol=1e-4, atol=1e-5
    )
    a, b = [
        json.loads((tmp_path / name / "metrics.jsonl").read_text().splitlines()[0])
        for name in ("split", "whole")
    ]
    assert a["train/loss"] == pytest.approx(b["train/loss"], rel=1e-5)


@pytest.mark.parametrize("stop", [1, 2, 3])
@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_resume_optimizer_scheduler_rng_order_selection_and_gate_reload(
    tmp_path, stop, formulation
):
    c = config(optimizer="adam")
    reference_capture = Capture()
    reference = trainer(
        tmp_path / "reference", make_handle(formulation, dropout=0.2), c, reference_capture
    )
    reference.train()
    interrupted = trainer(
        tmp_path / "restart", make_handle(formulation, dropout=0.2), c, Capture(stop=stop)
    )
    interrupted.train()
    checkpoint = tmp_path / "restart" / f"checkpoint-{stop}"
    resumed_capture = Capture()
    resumed = trainer(
        tmp_path / "restart", make_handle(formulation, dropout=0.2), c, resumed_capture
    )
    with pytest.MonkeyPatch.context() as patch:
        # Reload must reuse saved factors instead of running SVD.
        patch.setattr(torch.linalg, "svd", lambda *a, **kw: pytest.fail("resume ran SVD"))
        resumed.train(resume_from_checkpoint=str(checkpoint))
    torch.testing.assert_close(
        gate_vector(resumed.handle), gate_vector(reference.handle), rtol=1e-4, atol=1e-5
    )
    assert interrupted.data_trace + resumed.data_trace == reference.data_trace
    assert resumed.data_position() == reference.data_position()
    assert resumed.selection == reference.selection
    assert resumed_capture.lrs == reference_capture.lrs[stop:]
    for a, b in zip(resumed_capture.gradients, reference_capture.gradients[stop:], strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    assert resumed.lr_scheduler.state_dict() == reference.lr_scheduler.state_dict()
    for a, b in zip(
        resumed.optimizer.state_dict()["state"].values(),
        reference.optimizer.state_dict()["state"].values(),
        strict=True,
    ):
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=1e-4, atol=1e-5)
    # Parent Trainer saves optimizer, scheduler, RNG and trainer state, but no backbone.
    assert {p.name for p in checkpoint.iterdir()} == {
        "gates.pt",
        "run.json",
        "runner.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        "selected_gates.pt",
        "metrics-history.jsonl",
    }
    restored = make_handle(formulation)
    restored.restore()
    restored = qg.load_gates(
        restored.model, torch.load(tmp_path / "reference/checkpoint-4/gates.pt", weights_only=True)
    )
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


def batch_inputs(batch):
    return {k: v for k, v in AnswerOnlyCollator.model_inputs(batch).items() if k != "labels"}


@pytest.mark.parametrize("steps", [1, 4])
def test_completed_resume_rejects_without_updating_gates(tmp_path, steps):
    # Four updates per epoch: exercise both a mid-epoch and an epoch-end checkpoint.
    c = config(max_steps=steps, microbatch_size=1, accumulation_steps=4, scheduler="constant")
    completed = trainer(tmp_path / "completed", cfg=c, data=examples(16))
    completed.train()
    capture = Capture()
    resumed = trainer(tmp_path / "resume", cfg=c, data=examples(16), capture=capture)
    before = gate_vector(resumed.handle).clone()
    with pytest.raises(ValueError, match="already reached the optimizer-step budget"):
        resumed.train(resume_from_checkpoint=str(tmp_path / "completed" / f"checkpoint-{steps}"))
    assert not capture.gradients
    assert resumed.committed_examples == 0
    assert torch.equal(gate_vector(resumed.handle), before)


@pytest.mark.parametrize("scheduler", ["linear", "cosine"])
def test_logged_learning_rates_match_actual_optimizer_updates(tmp_path, scheduler):
    c = config(scheduler=scheduler, logging_steps=1)
    capture = Capture()
    t = trainer(tmp_path, cfg=c, capture=capture)
    t.train()
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    logged = [record["train/learning_rate"] for record in records if "train/step" in record]
    assert logged == capture.lrs
    assert logged[0] == c.learning_rate
    assert logged[-1] > 0
    assert t.optimizer.param_groups[0]["lr"] == 0


def test_unfinished_accumulation_is_replayed_from_last_checkpoint(tmp_path):
    reference = trainer(tmp_path / "reference")
    reference.train()
    broken = trainer(tmp_path / "broken", capture=Capture(interrupt=True))
    with pytest.raises(RuntimeError, match="power failure"):
        broken.train()
    assert (tmp_path / "broken/checkpoint-1").exists()
    assert not (tmp_path / "broken/checkpoint-2").exists()
    resumed = trainer(tmp_path / "broken")
    resumed.train(resume_from_checkpoint=str(tmp_path / "broken/checkpoint-1"))
    torch.testing.assert_close(gate_vector(resumed.handle), gate_vector(reference.handle))
    assert resumed.data_trace == reference.data_trace[3:]


def test_resume_rejects_changed_inputs_and_tampered_position(tmp_path):
    t = trainer(tmp_path / "run", capture=Capture(stop=1))
    t.train()
    checkpoint = tmp_path / "run/checkpoint-1"
    changed = trainer(tmp_path / "changed", cfg=config(shuffle_seed=18))
    with pytest.raises(ValueError, match="mismatch"):
        changed.train(resume_from_checkpoint=str(checkpoint))
    position = json.loads((checkpoint / "runner.json").read_text())
    position["data_position"]["order"].reverse()
    (checkpoint / "runner.json").write_text(json.dumps(position))
    with pytest.raises(ValueError, match="permutation"):
        trainer(tmp_path / "tamper").train(resume_from_checkpoint=str(checkpoint))


@pytest.mark.parametrize("corruption", ["missing", "changed"])
def test_resume_rejects_corrupt_metric_history_before_updates(tmp_path, corruption):
    original = trainer(tmp_path / "original", capture=Capture(stop=1))
    original.train()
    checkpoint = tmp_path / "original/checkpoint-1"
    history = checkpoint / "metrics-history.jsonl"
    if corruption == "missing":
        history.unlink()
    else:
        history.write_bytes(history.read_bytes() + b"{}\n")
    capture = Capture()
    resumed = trainer(tmp_path / "resumed", capture=capture)
    before = gate_vector(resumed.handle).clone()
    with pytest.raises(ValueError, match="metric history"):
        resumed.train(resume_from_checkpoint=str(checkpoint))
    assert capture.steps == []
    assert torch.equal(before, gate_vector(resumed.handle))


def test_validation_restores_all_modes_on_success_and_error_and_earliest_tie(tmp_path):
    t = trainer(tmp_path)
    t.model.train()
    t.model.model.layers[1].eval()
    modes = [m.training for m in t.model.modules()]
    t.state.global_step = 2
    t.validate()
    t.state.global_step = 3
    t.validate()
    assert t.selection["step"] == 2
    assert [m.training for m in t.model.modules()] == modes

    def failure(model, step):
        raise RuntimeError("evaluator failed")

    t.validation_hook = failure
    with pytest.raises(RuntimeError, match="evaluator failed"):
        t.validate()
    assert [m.training for m in t.model.modules()] == modes
    t.validation_hook = lambda model, step: {"loss": float("nan")}
    with pytest.raises(ValueError, match="finite"):
        t.validate()


def test_objectives_have_explicit_masked_scalar_reductions_and_gradients(tmp_path):
    handle = make_handle()
    path = handle.module_paths[0]
    inputs = torch.randn(2, 3, 8)
    target = torch.randn(2, 3, 12)
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    target[~mask.bool()] = float("nan")
    batch = {"layer_inputs": inputs, "target_outputs": target, "valid_mask": mask}
    objective = LayerOutputMSE(path)
    assert objective.count(batch) == 36
    actual = handle.model.get_submodule(path)(inputs)
    expected = (actual[mask.bool()] - target[mask.bool()]).square().mean()
    torch.testing.assert_close(objective.loss_sum(handle.model, batch) / 36, expected)
    ids = torch.tensor([[1, 2, 3], [4, 0, 0]])
    logits = torch.randn(2, 3, 128)
    full = {"input_ids": ids, "attention_mask": mask, "target_logits": logits}
    objective = FullModelOutputMSE()
    assert objective.count(full) == 384
    loss = objective.loss_sum(handle.model, full) / objective.count(full)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for _, p in handle.gate_parameters()
    )
    with pytest.raises(ValueError, match="detached"):
        masked_squared_error(actual, target.requires_grad_(), mask)


@pytest.mark.parametrize("kind", ["layer", "full"])
def test_recovery_objectives_train_via_actual_trainer_accumulation(tmp_path, kind):
    handles = [make_handle(), make_handle()]
    torch.manual_seed(1)
    data = []
    path = handles[0].module_paths[0]
    for i in range(3):
        item = {"example_id": str(i)}
        if kind == "layer":
            item.update(
                layer_inputs=torch.randn(3, 8),
                target_outputs=torch.randn(3, 12),
                valid_mask=torch.tensor([1, 1, i % 2]),
            )
        else:
            item.update(
                input_ids=torch.tensor([1, 2, 3]),
                attention_mask=torch.tensor([1, 1, i % 2]),
                target_logits=torch.randn(3, 128),
            )
        data.append(item)

    def collate(rows):
        return {"example_ids": [r["example_id"] for r in rows]} | {
            k: torch.stack([r[k] for r in rows]) for k in rows[0] if k != "example_id"
        }

    captures = []
    for i, (micro, accum) in enumerate([(1, 2), (2, 1)]):
        capture = Capture()
        t = GateTrainer(
            handle=handles[i],
            run_config=config(
                microbatch_size=micro, accumulation_steps=accum, max_steps=2, validation_steps=0
            ),
            train_dataset=data,
            data_collator=collate,
            output_dir=tmp_path / str(i),
            objective=LayerOutputMSE(path) if kind == "layer" else FullModelOutputMSE(),
            cpu=True,
            callbacks=[capture],
        )
        t.train()
        captures.append(capture)
    for a, b in zip(captures[0].gradients, captures[1].gradients, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gate_vector(handles[0]), gate_vector(handles[1]))


def test_only_declared_gates_can_be_optimized_and_shuffle_does_not_use_training_rng(tmp_path):
    handle = make_handle()
    handle.model.lm_head.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="exactly"):
        trainer(tmp_path, handle)
    torch_state, python_state = torch.get_rng_state(), random.getstate()
    sampler = EpochSampler(8, 17)
    assert list(sampler) == list(sampler)
    sampler.set_epoch(1)
    assert list(sampler) != sampler.order(0)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    assert AnswerCrossEntropy().count({"answer_lengths": [2, 5]}) == 7
    with pytest.raises(ValueError):
        replace(config(), microbatch_size=0)


def test_pinned_loader_adapts_verified_revision_metadata_without_downloads(monkeypatch):
    import transformers
    from transformers.utils import hub

    handle = make_handle()
    model = handle.restore()
    del model.config._commit_hash
    calls = []

    def cached(repo, filename, **kwargs):
        calls.append((repo, filename, kwargs))
        return f"/tmp/cache/models--Qwen/snapshots/{qg.REVISION}/{filename}"

    monkeypatch.setattr(hub, "cached_file", cached)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: CharacterTokenizer()
    )

    def load(repo, **kwargs):
        assert repo == qg.MODEL
        assert kwargs == {
            "revision": qg.REVISION,
            "local_files_only": True,
            "dtype": torch.float32,
            "attn_implementation": "eager",
        }
        return model

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    result, _ = load_pretrained()
    assert result.config._commit_hash == qg.REVISION
    assert not result.config.use_cache
    assert [call[1] for call in calls] == ["config.json", "tokenizer_config.json"]
    assert all(call[2] == {"revision": qg.REVISION, "local_files_only": True} for call in calls)
    monkeypatch.setattr(
        hub, "cached_file", lambda *a, **kw: f"/tmp/cache/snapshots/{'0' * 40}/config.json"
    )
    with pytest.raises(ValueError, match="immutable revision"):
        load_pretrained()


def test_resume_rejects_changed_content_targets_and_incomplete_checkpoint(tmp_path):
    original = trainer(tmp_path / "original", capture=Capture(stop=1))
    original.train()
    path = tmp_path / "original/checkpoint-1"
    data = examples()
    data[0]["answer"] = " different"
    with pytest.raises(ValueError, match="mismatch"):
        trainer(tmp_path / "changed-data", data=data).train(resume_from_checkpoint=str(path))
    with pytest.raises(ValueError, match="mismatch"):
        trainer(tmp_path / "changed-target", make_handle("cutoff")).train(
            resume_from_checkpoint=str(path)
        )
    (path / "optimizer.pt").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        trainer(tmp_path / "incomplete").train(resume_from_checkpoint=str(path))


def test_validation_selection_accuracy_then_loss_then_earliest_step(tmp_path):
    scores = {1: (0.6, 4), 2: (0.5, 1), 3: (0.6, 3), 4: (0.6, 3)}

    def hook(model, step):
        accuracy, loss = scores[step]
        return {"primary_accuracy": accuracy, "token_mean_answer_loss": loss}

    t = trainer(tmp_path, hook=hook)
    for step in scores:
        t.state.global_step = step
        t.validate()
    assert t.selection == {"step": 3, "primary_accuracy": 0.6, "token_mean_answer_loss": 3}


def test_resume_preserves_selected_gates_when_only_checkpoint_is_relocated(tmp_path):
    original = trainer(tmp_path / "source", capture=Capture(stop=3))
    original.train()
    expected = torch.load(tmp_path / "source/best/gates.pt", weights_only=True)
    checkpoint = tmp_path / "relocated-checkpoint"
    shutil.copytree(tmp_path / "source/checkpoint-3", checkpoint)
    shutil.rmtree(tmp_path / "source")
    resumed = trainer(tmp_path / "new-run")
    resumed.train(resume_from_checkpoint=str(checkpoint))
    actual = torch.load(tmp_path / "new-run/best/gates.pt", weights_only=True)
    assert resumed.selection["step"] == 2
    assert json.loads((tmp_path / "new-run/best/selection.json").read_text()) == resumed.selection
    for path, envelope in expected["targets"].items():
        for name, value in envelope["state_dict"].items():
            assert torch.equal(actual["targets"][path]["state_dict"][name], value)


def test_training_disables_existing_checkpointing_and_preserves_existing_run_metadata(tmp_path):
    handle = make_handle()
    handle.model.gradient_checkpointing_enable()
    assert handle.model.is_gradient_checkpointing
    t = trainer(tmp_path / "run", handle)
    assert not t.model.is_gradient_checkpointing
    assert not t.model.config.use_cache
    original = (tmp_path / "run/run.json").read_bytes()
    with pytest.raises(ValueError, match="different run identity"):
        trainer(tmp_path / "run", cfg=config(shuffle_seed=18))
    assert (tmp_path / "run/run.json").read_bytes() == original


def test_verification_update_and_time_budgets_stop_without_cuda_access(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CUDA queried"))
    source = Path(__file__).resolve().parents[1] / "experiments/gates/verify_training.py"
    spec = importlib.util.spec_from_file_location("bounded_verification", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, "monotonic", lambda: 0)
    budget = module.Budget(tmp_path, started=0, seconds=300)
    for _ in range(20):
        budget.on_pre_optimizer_step(None, None, None)
    with pytest.raises(RuntimeError, match="20-update"):
        budget.on_pre_optimizer_step(None, None, None)
    assert json.loads((tmp_path / "budget.json").read_text())["attempted_updates"] == 20
    monkeypatch.setattr(module.time, "monotonic", lambda: 300)
    with pytest.raises(RuntimeError, match="300-second"):
        budget.check()


@pytest.mark.parametrize("visible", ["0", "3", "GPU-single-device"])
def test_reusable_trainer_accepts_caller_selected_single_device_with_cpu_mock(
    tmp_path, monkeypatch, visible
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    arguments = RunConfig.arguments
    monkeypatch.setattr(
        RunConfig, "arguments", lambda cfg, output_dir, cpu: arguments(cfg, output_dir, cpu=True)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a: pytest.fail("GPU device selected"))
    t = GateTrainer(
        handle=make_handle(),
        run_config=config(),
        train_dataset=examples(),
        data_collator=AnswerOnlyCollator(CharacterTokenizer()),
        output_dir=tmp_path,
        cpu=False,
    )
    assert t.args.use_cpu


@pytest.mark.parametrize("visible", ["", "-1", "0,1"])
def test_reusable_trainer_rejects_ambiguous_device_selection(tmp_path, monkeypatch, visible):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    with pytest.raises(ValueError, match="exactly one"):
        GateTrainer(
            handle=make_handle(),
            run_config=config(),
            train_dataset=examples(),
            data_collator=AnswerOnlyCollator(CharacterTokenizer()),
            output_dir=tmp_path,
            cpu=False,
        )
