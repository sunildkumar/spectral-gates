"""Exercise full-weight validation, fitting, and reload on a small tied Qwen."""

import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import examples, make_handle

import fever_full_finetune as ft
from fever_compute import ForwardCosts, Measurements
from gate_data import AnswerOnlyCollator


def test_initial_and_final_validation_save_full_parameters(tmp_path, monkeypatch):
    gates = make_handle()
    gates.restore()
    model = gates.model
    model.get_output_embeddings().weight = model.get_input_embeddings().weight
    count = sum(p.numel() for p in model.parameters())
    monkeypatch.setattr(ft, "TRAINABLE_PARAMETERS", count)
    backbone = ft.FullParameterHandle(model, "fixture")
    config = ft.configuration(1e-3, 2)
    trainer = ft.FullTrainer(
        handle=backbone,
        run_config=config,
        train_dataset=examples(16),
        data_collator=AnswerOnlyCollator(CharacterTokenizer()),
        output_dir=tmp_path / "fit",
        validation_hook=lambda model, step: {"primary_score": step, "selection_ce": 1.0},
        selection_metric="primary_score",
        selection_loss_metric="selection_ce",
        cpu=True,
    )
    trainer.costs = ForwardCosts(model)
    trainer.add_callback(Measurements(trainer, tmp_path, [0, 2], count))
    try:
        trainer.train()
    finally:
        trainer.costs.close()
    assert trainer.selection["step"] == 2
    path = tmp_path / "fit" / "best" / "model.pt"
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert saved.keys() == model.state_dict().keys()
    assert all(torch.equal(saved[name], tensor) for name, tensor in model.state_dict().items())
    assert trainer.checkpoint_io is not None
