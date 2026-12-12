"""Compare real Qwen adapter objectives with non-reentrant recomputation on CPU.

Unequal answer lengths exercise accumulation-window normalization. Identical
frozen models compare logits, adapter gradients and Adam updates, while mode
restoration and legacy identities guard the optional execution path.
"""

import json

import pytest
import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import config, examples, make_handle

import qwen_gates as qg
from gate_data import AnswerOnlyCollator, answer_loss
from gate_training import GateTrainer
from lora_adapters import install_lora
from model_spec import near_open_settings
from supervised_campaign import training_shape_mode


def adapter(family):
    base = make_handle().restore()
    if family == "lora":
        pytest.importorskip("peft")
        return install_lora(base, require_pinned_shapes=False)
    return qg.apply_gates(
        base,
        [
            qg.GateTarget(layer, projection, family, **near_open_settings(8, family))
            for layer in range(2)
            for projection in qg.PROJECTIONS
        ],
    )


@pytest.mark.parametrize("family", ["independent", "cutoff", "lora"])
def test_checkpointing_matches_logits_window_loss_gradients_and_adam(tmp_path, family):
    rows = examples(2)
    collator = AnswerOnlyCollator(CharacterTokenizer())
    results = []
    for enabled in (False, True):
        handle = adapter(family)
        trainer = GateTrainer(
            handle=handle,
            run_config=config(
                gradient_checkpointing=enabled,
                microbatch_size=1,
                accumulation_steps=2,
                optimizer="adam",
                learning_rate=0.003,
            ),
            output_dir=tmp_path / str(enabled),
            train_dataset=rows,
            data_collator=collator,
            cpu=True,
        )
        model = handle.model.train()
        frozen = {
            name: tensor.detach().clone()
            for name, tensor in [*model.named_parameters(), *model.named_buffers()]
            if not tensor.requires_grad
        }
        assert model.is_gradient_checkpointing is enabled
        assert not model.get_input_embeddings()(torch.tensor([[1, 2]])).requires_grad
        calls = []
        if enabled:
            for layer in model.model.layers:
                original = layer._gradient_checkpointing_func

                def counted(function, *args, _original=original, _calls=calls, **kwargs):
                    _calls.append(True)
                    return _original(function, *args, **kwargs)

                layer._gradient_checkpointing_func = counted
        batch = collator(rows)
        assert len(set(batch["answer_lengths"])) == 2
        inputs = AnswerOnlyCollator.model_inputs(batch)
        inputs.pop("labels")
        logits = model(**inputs, use_cache=False).logits
        expected = answer_loss(logits, batch)["per_example_sum"].sum() / sum(
            batch["answer_lengths"]
        )
        expected = expected.detach()
        detached_logits = logits.detach().clone()
        del logits
        losses = [
            trainer.compute_loss(
                model, collator([row]), num_items_in_batch=sum(batch["answer_lengths"])
            )
            for row in rows
        ]
        loss = sum(losses)
        torch.testing.assert_close(loss.detach(), expected, rtol=1e-5, atol=1e-7)
        loss.backward()
        parameters = dict(handle.gate_parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters.values())
        assert not any(p.grad is not None for p in model.parameters() if not p.requires_grad)
        if enabled:
            assert len(calls) >= 2 * len(model.model.layers)
        gradients = {name: p.grad.detach().clone() for name, p in parameters.items()}
        assert any(bool(grad.ne(0).any()) for grad in gradients.values())
        trainer.create_optimizer()
        assert {id(p) for g in trainer.optimizer.param_groups for p in g["params"]} == {
            id(p) for p in parameters.values()
        }
        trainer.optimizer.step()
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
            if name in frozen:
                assert torch.equal(tensor, frozen[name]), name
        results.append(
            {
                "logits": detached_logits,
                "loss": loss.detach(),
                "gradients": gradients,
                "updated": {name: p.detach().clone() for name, p in parameters.items()},
            }
        )
    errors = {}
    for field in ("logits", "loss", "gradients", "updated"):
        off, on = results[0][field], results[1][field]
        if not isinstance(off, dict):
            off, on = {field: off}, {field: on}
        assert off.keys() == on.keys()
        errors[field] = max(float((off[name] - on[name]).abs().max()) for name in off)
        for name in off:
            torch.testing.assert_close(off[name], on[name], rtol=1e-5, atol=1e-7)
    (tmp_path / "equivalence.json").write_text(
        json.dumps({"family": family, "maximum_absolute_errors": errors, "passed": True}) + "\n"
    )


def test_checkpoint_mode_restores_mixed_module_modes_even_on_failure():
    model = adapter("independent").model
    config(gradient_checkpointing=True).configure_model(model)
    model.eval()
    model.model.layers[1].mlp.train()
    before = [m.training for m in model.modules()]
    with pytest.raises(RuntimeError, match="probe failed"), training_shape_mode(model):
        assert all(m.training for m in model.modules())
        assert model.is_gradient_checkpointing
        raise RuntimeError("probe failed")
    assert [m.training for m in model.modules()] == before
    config().configure_model(model)
    with training_shape_mode(model):
        assert [m.training for m in model.modules()] == before


def test_default_off_legacy_identity_and_reject_mismatched_checkpoint_mode(tmp_path):
    def build(enabled, path):
        return GateTrainer(
            handle=adapter("independent"),
            run_config=config(gradient_checkpointing=enabled),
            output_dir=path,
            train_dataset=examples(2),
            data_collator=AnswerOnlyCollator(CharacterTokenizer()),
            cpu=True,
        )

    off, on = build(False, tmp_path / "off"), build(True, tmp_path / "on")
    legacy = off.identity()
    legacy["config"].pop("gradient_checkpointing")
    assert off._compatible_identity(legacy)
    assert not on._compatible_identity(legacy)
    assert not off._compatible_identity(on.identity())
    assert on.args.gradient_checkpointing_kwargs == {
        "use_reentrant": False,
        "preserve_rng_state": True,
    }
    assert on.identity()["numerics"]["gradient_checkpointing"]
    with pytest.raises(ValueError, match="must be boolean"):
        config(gradient_checkpointing=1)
