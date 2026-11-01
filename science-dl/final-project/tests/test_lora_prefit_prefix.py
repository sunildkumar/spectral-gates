"""Test the bounded LoRA prefix and read-only observations on small CPU fixtures.

Verify native initialization, exact maintained-function order and row binding,
zero prefix optimizer work, neutral state/window recording, wrong-case rejection,
and strict retention of both historical references. No pretrained model loads.
"""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from reporting_rng import exact_equal, rng_components
from test_gate_training import make_handle

import diagnose_lora_saved_replay as diagnostic


def native_fixture():
    from model_spec import discover_targets, model_identity

    model = make_handle().restore().eval().requires_grad_(False)
    spec = {"model": model_identity(model), "targets": discover_targets(model)}
    rng = torch.get_rng_state().clone()
    handle, codec = diagnostic.install_replay_adapter(model, spec)
    initial = codec.snapshot(handle)
    handle.restore()
    torch.set_rng_state(rng)
    return model, spec, initial


def test_native_identity_prefix_order_initial_binding_and_no_optimizer(monkeypatch):
    model, spec, initial = native_fixture()
    events = []
    forward = type(model).forward
    install = diagnostic.install_replay_adapter

    def observed_forward(self, *args, **kwargs):
        events.append("zero_lora" if hasattr(self, "peft_config") else "dense")
        assert args[0].tolist() == [[1, 2, 3, 4]] and kwargs == {"use_cache": False}
        return forward(self, *args, **kwargs)

    def observed_install(*args):
        events.append("native_install")
        return install(*args)

    def forbidden(*args, **kwargs):
        pytest.fail("Prefix must not create any optimizer")

    monkeypatch.setattr(type(model), "forward", observed_forward)
    monkeypatch.setattr(diagnostic, "install_replay_adapter", observed_install)
    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    monkeypatch.setattr(torch.optim, "SGD", forbidden)
    handle, codec = diagnostic.initialize_prefix(model, spec, initial)
    assert events == ["dense", "native_install", "zero_lora"]
    assert exact_equal(codec.snapshot(handle), initial)
    handle.restore()
    assert not hasattr(model, "peft_config")


def test_native_prefix_rejects_wrong_original_initial_without_forcing_state():
    model, spec, initial = native_fixture()
    next(iter(initial["adapters"].values())).flatten()[0] += 1
    with pytest.raises(ValueError, match="original snapshot"):
        diagnostic.initialize_prefix(model, spec, initial)
    assert not hasattr(model, "peft_config")


def roles():
    from gate_evaluation import content_digest

    fitting = SimpleNamespace(
        task="fever",
        identity={"role": "fitting"},
        supervised=[{"example_id": str(i), "question": "q", "answer": "a"} for i in range(128)],
    )
    selection = SimpleNamespace(
        task="fever",
        identity={"role": "selection_validation"},
        protocol={"kind": "candidate"},
        evaluation=[{"example_id": "s", "group_id": "g", "candidates": ["a", "b"]}],
    )
    job = {"fitting_diagnostic_limit": 128, "evaluation_batch": 1}
    binding = {
        "fitting_first128_ids_sha256": content_digest(
            [r["example_id"] for r in fitting.supervised]
        ),
        "fitting_first128_content_sha256": content_digest(fitting.supervised),
        "selection_ids_sha256": content_digest(["s"]),
        "smoke_ids_sha256": content_digest(["s"]),
        "smoke_rows": 1,
        "smoke_candidate_forwards": 2,
    }
    return fitting, selection, job, binding, content_digest


def test_prefix_canonical_membership_wrong_case_extra_role_and_candidate_rejection():
    fitting, selection, job, binding, digest = roles()
    assert (
        diagnostic.bind_prefix_roles(fitting, selection, job, binding, digest) == fitting.supervised
    )
    fitting.supervised[0]["answer"] = "different"
    with pytest.raises(ValueError, match="membership"):
        diagnostic.bind_prefix_roles(fitting, selection, job, binding, digest)
    fitting, selection, job, binding, digest = roles()
    selection.identity["role"] = "assessment"
    with pytest.raises(ValueError, match="roles"):
        diagnostic.bind_prefix_roles(fitting, selection, job, binding, digest)
    selection.identity["role"] = "selection_validation"
    selection.evaluation[0]["candidates"].append("extra")
    with pytest.raises(ValueError, match="candidate count"):
        diagnostic.bind_prefix_roles(fitting, selection, job, binding, digest)


def test_prefit_maintained_call_order_counts_rows_and_zero_updates(monkeypatch):
    fitting, selection, job, binding, digest = roles()
    rows = diagnostic.bind_prefix_roles(fitting, selection, job, binding, digest)
    model, tokenizer, collator = object(), object(), object()
    state = {"adapters": torch.tensor([1.0])}
    trainer = SimpleNamespace(
        model=model,
        optimizer=None,
        lr_scheduler=None,
        state=SimpleNamespace(global_step=0),
        gate_snapshot=lambda: copy.deepcopy(state),
    )
    task, calls = SimpleNamespace(collator=collator), []

    def fitting_loss(actual_model, actual_rows, actual_collator, batch):
        calls.append("fitting128")
        assert actual_model is model and actual_rows is rows and actual_collator is collator
        assert batch == 1 and len(actual_rows) == 128
        return {"ce": 1.0}

    def adapter_smoke(actual_model, actual_tokenizer, actual_fit, actual_selection):
        calls.append("smoke2")
        assert (
            actual_model is model
            and actual_tokenizer is tokenizer
            and actual_fit is fitting
            and actual_selection is selection
        )
        return {"mask_passed": True}

    campaign = SimpleNamespace(fitting_loss=fitting_loss, adapter_smoke=adapter_smoke)
    result = diagnostic.observe_prefit(trainer, task, tokenizer, fitting, selection, rows, campaign)
    assert calls == ["fitting128", "smoke2"] and result["top_level_forwards"] == 132
    assert trainer.optimizer is None and trainer.state.global_step == 0
    trainer.optimizer = object()
    with pytest.raises(ValueError, match="precede"):
        diagnostic.observe_prefit(trainer, task, tokenizer, fitting, selection, rows, campaign)
    assert calls == ["fitting128", "smoke2"]


def test_state_recording_captures_nonpersistent_buffers_and_preserves_rng_modes(
    tmp_path, monkeypatch
):
    model, _, _ = native_fixture()
    before = rng_components()
    modes = [module.training for module in model.modules()]
    model.register_buffer("fixture_nonpersistent", torch.tensor([3.0]), persistent=False)

    def forbidden(*args, **kwargs):
        pytest.fail("State observation must never forward")

    monkeypatch.setattr(model, "forward", forbidden)
    first = diagnostic.capture_state(model, tmp_path / "first.pt")
    assert "fixture_nonpersistent" in first["buffers"]
    assert "fixture_nonpersistent" in first["modules"][0]["nonpersistent_buffers"]
    assert first["execution_config"]["attention"] == model.config._attn_implementation
    assert first["execution_config"]["revision"] == model.config._commit_hash
    assert first["modules"][0]["forward_override"] is not None
    assert exact_equal(before, rng_components())
    assert modes == [module.training for module in model.modules()]
    model.fixture_nonpersistent.add_(1)
    second = diagnostic.capture_state(model, tmp_path / "second.pt")
    assert first["backbone_sha256"] == second["backbone_sha256"]
    assert not torch.equal(
        first["buffers"]["fixture_nonpersistent"], second["buffers"]["fixture_nonpersistent"]
    )
    assert (
        torch.load(tmp_path / "first.pt", weights_only=True)["buffers"][
            "fixture_nonpersistent"
        ].item()
        == 3
    )


def test_actual_batch_observation_returns_unchanged_base_result_and_is_rng_neutral(tmp_path):
    batches = [{"example_ids": [str(i)], "input_ids": torch.tensor([[i]])} for i in range(128)]
    result = (batches, 128)

    class Base:
        args = SimpleNamespace(output_dir=tmp_path / "fit")

        def get_batch_samples(self, *args, **kwargs):
            assert args == ("iterator", 128, "cpu") and kwargs == {}
            return result

    observed = diagnostic.observed_trainer_class(Base)()
    before = rng_components()
    assert observed.get_batch_samples("iterator", 128, "cpu") is result
    assert observed.observed_window["examples"] == 128
    assert exact_equal(torch.load(tmp_path / "actual-next-window.pt", weights_only=True), batches)
    assert exact_equal(before, rng_components())
    with pytest.raises(RuntimeError, match="second training window"):
        observed.get_batch_samples("iterator", 128, "cpu")


def test_dual_historical_and_raw_rng_comparisons_cannot_be_dropped():
    payload = dict.fromkeys(
        (
            "position",
            "scheduler",
            "exposure",
            "selection",
            "patience",
            "selected_snapshot_sha256",
            "tokenization",
        ),
        "same",
    )
    payload |= {
        "gates": torch.tensor([1.0]),
        "optimizer": {"moment": torch.tensor([2.0])},
        "rng_sha256": "replay_rng",
    }
    raw = dict.fromkeys(("torch", "cuda", "python", "numpy"), "same")
    historical = payload | {"rng_sha256": "historical_different"}
    assert diagnostic.strict_historical_comparison(
        historical, payload, [payload, payload], raw, [raw, raw]
    )[-1]
    wrong = payload | {"gates": torch.tensor([1.00001])}
    assert not diagnostic.strict_historical_comparison(
        historical, payload, [wrong, wrong], raw, [raw, raw]
    )[-1]
    wrong = payload | {"optimizer": {"moment": torch.tensor([2.00001])}}
    assert not diagnostic.strict_historical_comparison(
        historical, payload, [wrong, wrong], raw, [raw, raw]
    )[-1]
    wrong_raw = raw | {"python": "different"}
    assert not diagnostic.strict_historical_comparison(
        historical, payload, [payload, payload], raw, [wrong_raw, wrong_raw]
    )[-1]
    incomplete = dict(payload)
    incomplete.pop("exposure")
    with pytest.raises(ValueError, match="omitted scientific"):
        diagnostic.strict_historical_comparison(
            incomplete, incomplete, [incomplete, incomplete], raw, [raw, raw]
        )


def test_plan_rejects_missing_prefix_wrong_case_extra_budget_and_reference_swap(tmp_path):
    def save(path, value):
        path.write_text(json.dumps(value))
        return {"path": str(path), "sha256": diagnostic.sha(path)}

    output = tmp_path / "original"
    (output / "resume-input").mkdir(parents=True)
    (output / "resume-input/runner.json").write_text(
        json.dumps({"global_step": 1, "supervised_control": {"last_step": 0}})
    )
    config = {
        "initialization_seed": 11,
        "training_seed": 13,
        "shuffle_seed": 17,
        "learning_rate": 0.001,
        "microbatch_size": 1,
        "accumulation_steps": 128,
        "max_steps": 288,
        "gradient_checkpointing": True,
    }
    original = tmp_path / "original.json"
    job = {
        "id": "fever-lora-fit-lr0.001",
        "formulation": "lora",
        "run_config": config,
        "output": str(output),
    }
    save(original, {"jobs": [job]})
    proposal = save(tmp_path / "proposal.json", {"fixture": True})
    acceptance = save(
        tmp_path / "acceptance.json", {"CPU_code_preparation_approved": True, "proposal": proposal}
    )
    plan = {
        "original_plan": str(original),
        "job_id": job["id"],
        "original_run_config": config,
        "prefix_proposal": proposal,
        "prefix_acceptance": acceptance,
        "checkpoint": str(output / "resume-input"),
        "original_next": str(output / "next.pt"),
        "original_replayed": str(output / "replayed.pt"),
        "original_replay_rng": str(output / "recovery/checkpoint-2/rng_state.pth"),
        "original_initial": str(output / "initial-gates.pt"),
        "prefix": {
            "mode": "original_prefit_132",
            "prefix_forwards_per_branch": 132,
            "training_forwards_per_branch": 128,
            "top_level_forward_budget": 520,
            "optimizer_updates": 2,
            "full_selection_forwards": 0,
            "assessment_forwards": 0,
        },
    }
    diagnostic.verify_prefix_plan(plan)
    for change in (
        {"prefix": {}},
        {"job_id": "wrong"},
        {"prefix": plan["prefix"] | {"assessment_forwards": 1}},
        {"original_replayed": str(tmp_path / "other.pt")},
    ):
        with pytest.raises(ValueError):
            diagnostic.verify_prefix_plan(plan | change)


def test_observed_native_trainer_retains_identity_and_training_implementation(
    tmp_path, monkeypatch
):
    from test_gate_data import CharacterTokenizer
    from test_gate_training import examples

    from gate_data import AnswerOnlyCollator
    from gate_training import GateTrainer, RunConfig

    model, spec, _ = native_fixture()
    handle, codec = diagnostic.install_replay_adapter(model, spec)
    config = RunConfig(
        initialization_seed=11,
        training_seed=13,
        shuffle_seed=17,
        learning_rate=0.001,
        scheduler="cosine",
        microbatch_size=1,
        accumulation_steps=128,
        max_steps=288,
        validation_steps=18,
        gradient_checkpointing=True,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Constructing or observing a prefix trainer must not create an optimizer")

    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    monkeypatch.setattr(torch.optim, "SGD", forbidden)
    kwargs = {
        "handle": handle,
        "run_config": config,
        "train_dataset": examples(128),
        "data_collator": AnswerOnlyCollator(CharacterTokenizer()),
        "checkpoint_io": codec,
        "cpu": True,
    }
    ordinary = GateTrainer(output_dir=tmp_path / "ordinary", **kwargs)
    observed_type = diagnostic.observed_trainer_class(GateTrainer)
    observed = observed_type(output_dir=tmp_path / "observed", **kwargs)
    assert observed.identity() == ordinary.identity()
    for name in ("compute_loss", "create_optimizer", "training_step", "_load_from_checkpoint"):
        assert getattr(observed_type, name) is getattr(GateTrainer, name)
    assert observed.optimizer is ordinary.optimizer is None
    assert observed.lr_scheduler is ordinary.lr_scheduler is None
    assert observed.state.global_step == ordinary.state.global_step == 0
    assert model.is_gradient_checkpointing
    handle.restore()
