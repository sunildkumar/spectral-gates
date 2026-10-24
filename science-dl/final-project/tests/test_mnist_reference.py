"""Dataset-free contract checks for the reference consumed by ticket 005."""

import json

import torch

from mnist_reference import CONFIG, ReferenceMLP, layer_io, load_reference, split_indices


def test_partition_is_reproducible_disjoint_and_exhaustive():
    splits = split_indices(CONFIG)
    assert len(splits["train"]) == 50_000
    assert len(splits["validation"]) == 10_000
    combined = torch.cat(list(splits.values()))
    assert torch.equal(combined.sort().values, torch.arange(60_000))
    assert torch.equal(splits["train"], split_indices(CONFIG)["train"])


def test_frozen_checkpoint_and_replacement_target_round_trip(tmp_path):
    torch.manual_seed(7)
    model = ReferenceMLP().eval()
    inputs = torch.randn(4, 1, 28, 28)
    expected = model(inputs)
    torch.save(model.state_dict(), tmp_path / "reference.pt")
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    splits = split_indices(CONFIG)
    torch.save(splits, tmp_path / "split_indices.pt")
    loaded, config, restored_splits = load_reference(tmp_path)
    assert config["target_layer"] == "fc1"
    assert loaded.fc1.weight.shape == (128, 784)
    assert loaded.fc1.bias is not None and loaded.fc2.bias is not None
    assert not loaded.training
    assert all(not parameter.requires_grad for parameter in loaded.parameters())
    assert torch.equal(loaded(inputs), expected)
    assert torch.equal(loaded(inputs), loaded(inputs))
    assert torch.equal(restored_splits["validation"], splits["validation"])
    recorded = []
    handle = loaded.fc1.register_forward_hook(
        lambda module, args, out: recorded.append((args[0], out))
    )
    loaded(inputs)
    handle.remove()
    x, y = layer_io(loaded, inputs)
    assert torch.equal(x, recorded[0][0])
    assert torch.equal(y, recorded[0][1])
    # A normal Linear can replace the target without changing any caller code.
    replacement = torch.nn.Linear(784, 128)
    replacement.load_state_dict(loaded.fc1.state_dict())
    loaded.fc1 = replacement
    assert torch.equal(loaded(inputs), expected)


def test_tracking_uses_explicit_config_without_secrets(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from mnist_reference import WANDB_PROJECT, start_tracking

    fake_run = Mock()
    fake_wandb = SimpleNamespace(init=Mock(return_value=fake_run), Settings=Mock())
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setenv("WANDB_API_KEY", "test-key-never-log")
    monkeypatch.setenv("WANDB_ENTITY", "test-entity")
    assert start_tracking(WANDB_PROJECT, "test-run", CONFIG) is fake_run
    kwargs = fake_wandb.init.call_args.kwargs
    assert kwargs["project"] == "mnist-gate-recovery"
    assert kwargs["entity"] == "test-entity"
    assert kwargs["mode"] == "online"
    assert all(kwargs["config"][key] == value for key, value in CONFIG.items())
    assert "software" in kwargs["config"] and "dataset" in kwargs["config"]
    assert "test-key-never-log" not in repr(kwargs)
    fake_wandb.Settings.assert_called_once_with(disable_code=True)
    fake_run.define_metric.assert_any_call("validation/*", step_metric="epoch")
    fake_run.reset_mock()
    start_tracking(WANDB_PROJECT, "reload", CONFIG, job_type="evaluate-reference")
    fake_run.define_metric.assert_not_called()


def test_training_logs_to_wandb_and_saves_only_reload_bundle(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import mnist_reference as reference

    config = {
        **CONFIG,
        "train_size": 12,
        "validation_size": 4,
        "epochs": 1,
        "batch_size": 4,
        "adequacy_accuracy": 0.0,
    }
    monkeypatch.setattr(reference, "CONFIG", config)
    generator = torch.Generator().manual_seed(9)
    dataset = torch.utils.data.TensorDataset(
        torch.randn(16, 1, 28, 28, generator=generator), torch.arange(16) % 10
    )
    monkeypatch.setattr(reference, "training_data", lambda *_: dataset)
    run = SimpleNamespace(log=Mock(), summary={})
    bundle = tmp_path / "reference"
    reference.train(tmp_path / "unused-data", bundle, run)
    assert {p.name for p in bundle.iterdir()} == {"reference.pt", "split_indices.pt", "config.json"}
    rows = [call.args[0] for call in run.log.call_args_list]
    assert [row["epoch"] for row in rows] == [0, 1]
    assert all(row["train/examples"] == 12 and row["validation/examples"] == 4 for row in rows)
    assert run.summary["best_epoch"] == 1
    assert run.summary["official_test_accessed"] is False
    assert run.summary["repeated_inference_bitwise_equal"] is True
    loaded, loaded_config, splits = reference.load_reference(bundle)
    metrics = reference.evaluate(
        loaded, reference.make_loader(dataset, splits["validation"], loaded_config)
    )
    assert metrics["accuracy"] == run.summary["best_validation_accuracy"]
    assert metrics["loss"] == run.summary["best_validation_loss"]
