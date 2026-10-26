"""Shared evaluation contract fixtures; no model or dataset downloads."""

import json
from unittest.mock import patch

import pytest
import torch
from test_laser_qwen import CharacterTokenizer
from test_qwen_gates import TinyModel, assert_unchanged, snapshot
from torch import nn

import gate_evaluation as ge
from gate_data import build_manifest, raw_dataset_digest, save_manifest
from qwen_gates import GateTarget, apply_gates


class Tokenizer(CharacterTokenizer):
    name_or_path = ge.MODEL

    def __init__(self):
        self.init_kwargs = {"_commit_hash": ge.REVISION}


class Model(TinyModel):
    def __init__(self):
        super().__init__()
        self.config._attn_implementation = "eager"
        self.embedding = nn.Embedding(128, 4)
        self.lm_head = nn.Linear(4, 128, bias=False)

    def generate(self, input_ids, attention_mask=None, generation_config=None):
        assert not self.training and not torch.is_grad_enabled()
        assert generation_config.max_new_tokens == 10
        assert generation_config.min_new_tokens == 1
        assert not generation_config.do_sample
        assert generation_config.use_cache
        return torch.cat([input_ids, input_ids.new_full((len(input_ids), 1), ord("x"))], dim=1)

    def forward(self, *args, **kwargs):
        assert not self.training and not torch.is_grad_enabled()
        assert kwargs["use_cache"] is False
        return super().forward(*args, **kwargs)


@pytest.fixture
def inputs(tmp_path):
    raw = [
        {
            "case_id": i,
            "requested_rewrite": {
                "subject": "a",
                "prompt": "{} xx",
                "target_true": {"str": "x" if i % 2 else "xx"},
            },
            "paraphrase_prompts": ["q", "long q"],
        }
        for i in range(60)
    ]
    data = json.dumps(raw).encode()
    dataset = tmp_path / "data.json"
    dataset.write_bytes(data)
    manifest = tmp_path / "manifest.json"
    save_manifest(build_manifest(raw, raw_dataset_digest(data), diagnostics_size=6), manifest)
    return {
        "dataset_path": dataset,
        "manifest_path": manifest,
        "partition": "diagnostics",
        "batch_size": 3,
    }


def evaluate(model, inputs, tmp_path, method="base", name="result", **kwargs):
    return ge.evaluate_partition(
        model, Tokenizer(), **inputs, method=method, output_dir=tmp_path / name, **kwargs
    )


def test_original_evaluator_exact_rows_losses_and_modes(inputs, tmp_path):
    model = Model()
    model.embedding.eval()
    before = snapshot(model)
    with patch.object(ge, "laser_evaluate", wraps=ge.laser_evaluate) as shared:
        result = evaluate(model, inputs, tmp_path)
    shared.assert_called_once()
    assert_unchanged(model, before)
    model.eval()
    original = ge.laser_evaluate(model, Tokenizer(), result["rows"], tmp_path / "original.jsonl", 3)
    rows = [json.loads(line) for line in (tmp_path / "original.jsonl").read_text().splitlines()]
    assert rows == result["rows"]
    for name, value in original.items():
        if name != "seconds":
            assert result["metrics"][name] == value
    assert result["metrics"]["answer_tokens"] == sum(row["answer_tokens"] for row in rows)
    assert result["metrics"]["primary_accuracy"] == result["metrics"]["accuracy"]
    assert (
        result["metrics"]["token_mean_answer_loss"] == original["answer_cross_entropy_token_mean"]
    )
    # Prompt-inclusive matching stays diagnostic, including an answer present in the prompt.
    assert any(row["prompt_plus_completion_correct"] and not row["correct"] for row in rows)
    for name, module in model.named_modules():
        module.training = before["modes"][name]
    assert_unchanged(model, before)


def test_fixed_laser_dispatch_and_failure_restoration(inputs, tmp_path):
    model = Model()
    before = snapshot(model)
    laser = {"layer": 0, "projection": "gate_proj", "fraction": 0.6}
    result = evaluate(model, inputs, tmp_path, method="laser", laser=laser)
    assert result["metadata"]["intervention"]["retained_rank"] == 2
    assert_unchanged(model, before)
    with (
        patch.object(ge, "laser_evaluate", side_effect=RuntimeError("fixture failure")),
        pytest.raises(RuntimeError, match="fixture failure"),
    ):
        evaluate(model, inputs, tmp_path, method="laser", laser=laser, name="failure")
    assert_unchanged(model, before)


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_saved_gates_reload_and_validation_contract(inputs, tmp_path, formulation):
    model = Model()
    before = snapshot(model)
    target = GateTarget(
        0,
        "gate_proj",
        formulation,
        **(
            {"initial_gates": 0.7}
            if formulation == "independent"
            else {"initial_cutoff": 2.4, "temperature": 0.5}
        ),
    )
    handle = apply_gates(model, [target])
    gated = snapshot(model)
    memory = evaluate(model, inputs, tmp_path, "learned", handle=handle)
    assert_unchanged(model, gated)
    artifact = tmp_path / "checkpoint"
    artifact.mkdir()
    handle.save(artifact / "gates.pt")
    settings = {k: v for k, v in inputs.items() if k != "partition"}
    hook = ge.ValidationEvaluator(
        Tokenizer(), handle=lambda: handle, output_dir=tmp_path / "validation", **settings
    )
    metrics = hook(model, 2)
    assert all(isinstance(value, (int, float)) for value in metrics.values())
    ge.checkpoint_selection_key(metrics, 2)
    result = json.loads((tmp_path / "validation/step-2/attempt-000/result.json").read_text())
    assert result["metadata"]["partition"] == "validation"
    assert not result["metadata"]["test_evaluated"]
    assert_unchanged(model, gated)
    handle.restore()
    loaded = evaluate(model, inputs, tmp_path, "learned", name="loaded", checkpoint=artifact)
    assert loaded["rows"] == memory["rows"]
    assert loaded.keys() == memory.keys()
    assert loaded["metadata"].keys() == memory["metadata"].keys()
    assert loaded["metadata"]["intervention"]["checkpoint"]["sha256"] == ge.file_digest(
        artifact / "gates.pt"
    )
    assert_unchanged(model, before)


def test_failure_restores_mixed_modes_and_trainability(inputs, tmp_path):
    model = Model()
    model.embedding.eval()
    before = snapshot(model)
    with (
        patch.object(ge, "laser_evaluate", side_effect=RuntimeError("fixture failure")),
        pytest.raises(RuntimeError, match="fixture failure"),
    ):
        evaluate(model, inputs, tmp_path)
    assert_unchanged(model, before)


def test_partition_validation_and_separate_test_opt_in(inputs, tmp_path):
    model = Model()
    with pytest.raises(ValueError, match="allow_test"):
        evaluate(model, inputs | {"partition": "test"}, tmp_path)
    with pytest.raises(ValueError, match="Unknown partition"):
        evaluate(model, inputs | {"partition": "calibration"}, tmp_path)
    manifest = json.loads(inputs["manifest_path"].read_text())
    manifest["diagnostics_example_ids"][0] = manifest["ordered_example_ids"][-1]
    save_manifest(manifest, inputs["manifest_path"])
    with pytest.raises(ValueError, match="does not match"):
        evaluate(model, inputs, tmp_path)


@pytest.mark.parametrize(
    "setting",
    [
        {"limit": 0},
        {"limit": 9999},
        {"max_length": 2},
        {"batch_size": 0},
    ],
)
def test_rejects_invalid_limits_without_truncation(inputs, tmp_path, setting):
    with pytest.raises(ValueError):
        evaluate(Model(), inputs | setting, tmp_path)


def test_mismatched_revision_and_gate_bypass_rejected(inputs, tmp_path):
    model = Model()
    model.config._commit_hash = "0" * 40
    with pytest.raises(ValueError, match="pinned Qwen"):
        evaluate(model, inputs, tmp_path)
    model.config._commit_hash = ge.REVISION
    handle = apply_gates(model, [GateTarget(0, "gate_proj", "independent", initial_gates=0.7)])
    with pytest.raises(ValueError, match="unmodified"):
        evaluate(model, inputs, tmp_path)
    handle.restore()


def test_selection_accuracy_then_loss_then_earliest():
    candidates = [
        ({"primary_accuracy": 0.5, "token_mean_answer_loss": 1}, 0),
        ({"primary_accuracy": 0.6, "token_mean_answer_loss": 4}, 1),
        ({"primary_accuracy": 0.6, "token_mean_answer_loss": 3}, 3),
        ({"primary_accuracy": 0.6, "token_mean_answer_loss": 3}, 2),
    ]
    assert min(candidates, key=lambda x: ge.checkpoint_selection_key(*x)) == candidates[-1]
    with pytest.raises(ValueError, match="finite"):
        ge.checkpoint_selection_key(
            {"primary_accuracy": 0.5, "token_mean_answer_loss": float("nan")}, 0
        )


def test_cli_test_requires_separate_command_before_loading():
    with patch.object(ge, "load_pretrained") as loader, pytest.raises(SystemExit):
        ge.main(
            [
                "evaluate",
                "--manifest",
                "m",
                "--dataset",
                "d",
                "--partition",
                "test",
                "--method",
                "base",
                "--output",
                "out",
            ]
        )
    loader.assert_not_called()


def test_validation_disallows_partition_override(tmp_path):
    with pytest.raises(ValueError, match="only"):
        ge.ValidationEvaluator(
            Tokenizer(),
            handle=None,
            manifest_path="m",
            dataset_path="d",
            output_dir=tmp_path,
            partition="test",
        )


def test_tokenizer_immutable_paths_and_mismatches(inputs, tmp_path):
    tokenizer = Tokenizer()
    tokenizer.init_kwargs = {
        "vocab_file": f"/cache/models--Qwen--Qwen3-0.6B-Base/snapshots/{ge.REVISION}/vocab.json"
    }
    ge.evaluate_partition(
        Model(), tokenizer, **inputs, method="base", output_dir=tmp_path / "paths"
    )
    tokenizer.init_kwargs["merges_file"] = "/cache/snapshots/" + "0" * 40 + "/merges.txt"
    with pytest.raises(ValueError, match="Tokenizer"):
        ge.evaluate_partition(
            Model(), tokenizer, **inputs, method="base", output_dir=tmp_path / "wrong"
        )


def test_output_never_overwritten(inputs, tmp_path):
    model = Model()
    evaluate(model, inputs, tmp_path)
    with pytest.raises(FileExistsError):
        evaluate(model, inputs, tmp_path)


@pytest.mark.parametrize("partial_prior", [False, True])
def test_validation_repeated_step_retains_attempts_and_modes(inputs, tmp_path, partial_prior):
    model = Model()
    model.embedding.eval()
    handle = apply_gates(model, [GateTarget(0, "gate_proj", "independent", initial_gates=0.7)])
    before = snapshot(model)
    output = tmp_path / "validation"
    step_dir = output / "step-2"
    if partial_prior:
        failed = step_dir / "attempt-000"
        failed.mkdir(parents=True)
        (failed / "examples.jsonl").write_text("partial previous attempt\n")
    settings = {key: value for key, value in inputs.items() if key != "partition"}
    hook = ge.ValidationEvaluator(Tokenizer(), handle=lambda: handle, output_dir=output, **settings)
    first = hook(model, 2)
    assert_unchanged(model, before)
    first_path = step_dir / f"attempt-{int(partial_prior):03d}" / "result.json"
    saved = first_path.read_bytes()
    second = hook(model, 2)
    assert_unchanged(model, before)
    assert first_path.read_bytes() == saved
    second_path = step_dir / f"attempt-{int(partial_prior) + 1:03d}" / "result.json"
    assert second_path.is_file()
    assert {key: value for key, value in first.items() if key != "seconds"} == {
        key: value for key, value in second.items() if key != "seconds"
    }
    if partial_prior:
        assert (step_dir / "attempt-000/examples.jsonl").read_text() == "partial previous attempt\n"
        assert not (step_dir / "attempt-000/result.json").exists()
    handle.restore()


def test_base_and_laser_schema_match(inputs, tmp_path):
    model = Model()
    base = evaluate(model, inputs, tmp_path)
    laser = evaluate(
        model,
        inputs,
        tmp_path,
        method="laser",
        name="laser",
        laser={"layer": 0, "projection": "gate_proj", "fraction": 0.6},
    )
    assert base.keys() == laser.keys()
    assert base["metadata"].keys() == laser["metadata"].keys()
    assert base["metrics"].keys() == laser["metrics"].keys()
    assert base["rows"][0].keys() == laser["rows"][0].keys()
    assert base["metadata"]["example_ids"] == laser["metadata"]["example_ids"]


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_merged_runner_validation_resume_and_selected_checkpoint(inputs, tmp_path, formulation):
    pytest.importorskip("accelerate")
    from test_gate_training import Capture, config, gate_vector, make_handle

    from gate_data import AnswerOnlyCollator, load_partition
    from gate_training import GateTrainer

    tokenizer = Tokenizer()
    training = load_partition(inputs["manifest_path"], inputs["dataset_path"], "diagnostics")
    run_config = config(max_steps=2, microbatch_size=2, accumulation_steps=1, save_steps=1)
    settings = {key: value for key, value in inputs.items() if key != "partition"}

    def trainer(path, *, stop=False):
        instance = GateTrainer(
            handle=make_handle(formulation),
            run_config=run_config,
            train_dataset=training,
            data_collator=AnswerOnlyCollator(tokenizer),
            output_dir=path,
            callbacks=[Capture(stop=1)] if stop else [],
            cpu=True,
        )
        instance.validation_hook = ge.ValidationEvaluator(
            tokenizer,
            handle=lambda: instance.handle,
            output_dir=path / "validation",
            **settings,
        )
        return instance

    reference = trainer(tmp_path / "reference")
    reference.train()
    interrupted = trainer(tmp_path / "restart", stop=True)
    interrupted.train()
    partial = tmp_path / "restart/validation/step-2/attempt-000"
    partial.mkdir(parents=True)
    (partial / "examples.jsonl").write_text("interrupted validation\n")
    resumed = trainer(tmp_path / "restart")
    resumed.train(resume_from_checkpoint=str(tmp_path / "restart/checkpoint-1"))
    torch.testing.assert_close(
        gate_vector(resumed.handle), gate_vector(reference.handle), rtol=1e-4, atol=1e-5
    )
    assert resumed.selection == reference.selection
    assert (partial / "examples.jsonl").read_text() == "interrupted validation\n"
    assert not (partial / "result.json").exists()
    repeated = partial.parent / "attempt-001"
    expected = json.loads(
        (tmp_path / "reference/validation/step-2/attempt-000/result.json").read_text()
    )
    actual = json.loads((repeated / "result.json").read_text())
    assert {key: value for key, value in actual["metrics"].items() if key != "seconds"} == {
        key: value for key, value in expected["metrics"].items() if key != "seconds"
    }

    resumed.model.train()
    resumed.model.model.layers[0].mlp.eval()
    before = snapshot(resumed.model)
    resumed.validate()
    assert_unchanged(resumed.model, before)

    selected_step = resumed.selection["step"]
    selected_attempt = next(
        (tmp_path / f"restart/validation/step-{selected_step}").glob("attempt-*/result.json")
    ).parent
    selected_rows = [
        json.loads(line) for line in (selected_attempt / "examples.jsonl").read_text().splitlines()
    ]
    resumed.handle.restore()
    restored = ge.evaluate_partition(
        resumed.model,
        tokenizer,
        **settings,
        partition="validation",
        method="learned",
        checkpoint=tmp_path / "restart/best",
        output_dir=tmp_path / "selected-reloaded",
    )
    assert restored["rows"] == selected_rows
