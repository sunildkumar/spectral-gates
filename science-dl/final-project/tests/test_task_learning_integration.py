"""Exercise the shared loader, gate Trainer, and evaluator together on CPU.

Only Hugging Face acquisition is replaced: real loader provenance checks, a
random Qwen model, gate installation, generation scoring, validation selection,
checkpoint restoration and resumed handle lookup all run through maintained
code. Tokenizer fixtures cover retained immutable paths and missing provenance.
"""

import json
from dataclasses import replace

import pytest
import torch
from test_gate_evaluation import Tokenizer
from test_gate_training import Capture, config, gate_vector, make_handle
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import hub

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import (
    AnswerOnlyCollator,
    build_manifest,
    load_partition,
    raw_dataset_digest,
    save_manifest,
)
from gate_training import GateTrainer, load_pretrained


@pytest.fixture
def integration_data(tmp_path):
    raw = [
        {
            "case_id": i,
            "requested_rewrite": {
                "subject": "a",
                "prompt": "{} q",
                "target_true": {"str": "x" if i % 2 else "xx"},
            },
            "paraphrase_prompts": ["q", "qq"],
        }
        for i in range(60)
    ]
    contents = json.dumps(raw).encode()
    dataset = tmp_path / "data.json"
    dataset.write_bytes(contents)
    manifest = tmp_path / "manifest.json"
    save_manifest(build_manifest(raw, raw_dataset_digest(contents), diagnostics_size=6), manifest)
    return {"dataset_path": dataset, "manifest_path": manifest}


def fixture_loader(monkeypatch, formulation, *, retained_paths):
    """Run the real pinned loader with random-model acquisition and fixture paths."""
    root = f"/fixture/cache/models--Qwen/snapshots/{qg.REVISION}"
    tokenizer = Tokenizer()
    tokenizer.init_kwargs = {"vocab_file": f"{root}/vocab.json"} if retained_paths else {}

    def cached(repo, filename, **options):
        assert repo == qg.MODEL
        assert options == {"revision": qg.REVISION, "local_files_only": True}
        return f"{root}/{filename}"

    def model_acquisition(repo, **options):
        assert repo == qg.MODEL
        assert options == {
            "revision": qg.REVISION,
            "local_files_only": True,
            "dtype": torch.float32,
            "attn_implementation": "eager",
        }
        model = make_handle(formulation).restore()
        del model.config._commit_hash  # Transformers 5's observed model metadata shape.
        return model

    def tokenizer_acquisition(repo, **options):
        assert repo == qg.MODEL
        assert options == {"revision": qg.REVISION, "local_files_only": True}
        return tokenizer

    monkeypatch.setattr(hub, "cached_file", cached)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", model_acquisition)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_acquisition)
    return load_pretrained()


def make_trainer(monkeypatch, formulation, data, output, *, stop=None):
    model, tokenizer = fixture_loader(monkeypatch, formulation, retained_paths=True)
    target = (
        qg.GateTarget(0, "gate_proj", "independent", initial_gates=0.9)
        if formulation == "independent"
        else qg.GateTarget(0, "gate_proj", "cutoff", initial_cutoff=8.1, temperature=2)
    )
    handle = qg.apply_gates(model, [target])
    trainer = GateTrainer(
        handle=handle,
        run_config=replace(
            config(),
            max_steps=2,
            microbatch_size=1,
            accumulation_steps=2,
            save_steps=1,
            validation_steps=1,
            scheduler="constant",
            optimizer="adam",
            learning_rate=0.001 if formulation == "independent" else 0.01,
        ),
        train_dataset=load_partition(data["manifest_path"], data["dataset_path"], "diagnostics"),
        data_collator=AnswerOnlyCollator(tokenizer, revision=qg.REVISION),
        output_dir=output,
        callbacks=[Capture(stop=stop)],
        cpu=True,
    )
    trainer.validation_hook = ge.ValidationEvaluator(
        tokenizer,
        handle=lambda: trainer.handle,
        **data,
        output_dir=output / "validation",
        batch_size=1,
        limit=2,
    )
    return trainer, tokenizer


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_combined_trainer_evaluator_checkpoint_resume(
    monkeypatch, tmp_path, integration_data, formulation
):
    continuous, _ = make_trainer(
        monkeypatch, formulation, integration_data, tmp_path / "continuous"
    )
    continuous.train()
    interrupted, _ = make_trainer(
        monkeypatch, formulation, integration_data, tmp_path / "interrupted", stop=1
    )
    interrupted.train()
    checkpoint = tmp_path / "interrupted/checkpoint-1"
    resumed, tokenizer = make_trainer(
        monkeypatch, formulation, integration_data, tmp_path / "resumed"
    )
    stale_handle = resumed.handle
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.handle is not stale_handle
    with pytest.raises(RuntimeError, match="restored"):
        stale_handle.gated_modules()
    assert resumed.validation_hook.handle() is resumed.handle
    assert resumed.selection == continuous.selection
    torch.testing.assert_close(
        gate_vector(resumed.handle), gate_vector(continuous.handle), rtol=0, atol=0
    )
    result = json.loads(
        (tmp_path / "resumed/validation/step-2/attempt-000/result.json").read_text()
    )
    reference = json.loads(
        (tmp_path / "continuous/validation/step-2/attempt-000/result.json").read_text()
    )
    assert result["metadata"]["partition"] == "validation"
    assert not result["metadata"]["test_evaluated"]
    assert (
        result["metadata"]["intervention"]["gate_state_sha256"]
        == (reference["metadata"]["intervention"]["gate_state_sha256"])
    )
    for metric in ("primary_accuracy", "token_mean_answer_loss"):
        assert result["metrics"][metric] == reference["metrics"][metric]
    for filename in ("gates.pt", "optimizer.pt", "scheduler.pt", "runner.json"):
        assert (tmp_path / "resumed/checkpoint-2" / filename).is_file()

    # 008's actual checkpoint envelope is reloaded by 009 on a fresh base model.
    base, _ = fixture_loader(monkeypatch, formulation, retained_paths=True)
    reloaded = ge.evaluate_partition(
        base,
        tokenizer,
        **integration_data,
        partition="validation",
        output_dir=tmp_path / "reloaded",
        method="learned",
        checkpoint=tmp_path / "resumed/checkpoint-2",
        batch_size=1,
        limit=2,
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "resumed/validation/step-2/attempt-000/examples.jsonl")
        .read_text()
        .splitlines()
    ]
    assert reloaded["rows"] == rows


def test_combined_loader_missing_tokenizer_provenance_is_rejected(
    monkeypatch, tmp_path, integration_data
):
    model, tokenizer = fixture_loader(monkeypatch, "independent", retained_paths=False)
    assert model.config._commit_hash == qg.REVISION
    assert "_commit_hash" not in tokenizer.init_kwargs
    with pytest.raises(ValueError, match="Tokenizer must carry the verified immutable revision"):
        ge.evaluate_partition(
            model,
            tokenizer,
            **integration_data,
            partition="diagnostics",
            output_dir=tmp_path / "rejected",
            method="base",
        )
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_validation_replay_after_crash_before_checkpoint(
    monkeypatch, tmp_path, integration_data, formulation
):
    output = tmp_path / "same-run"
    interrupted, _ = make_trainer(monkeypatch, formulation, integration_data, output)
    hook = interrupted.validation_hook

    def crash_after_validation(model, step):
        metrics = hook(model, step)
        if step == 2:
            raise RuntimeError("crash after validation before checkpoint")
        return metrics

    interrupted.validation_hook = crash_after_validation
    with pytest.raises(RuntimeError, match="crash after validation"):
        interrupted.train()
    checkpoint = output / "checkpoint-1"
    assert checkpoint.is_dir()
    assert not (output / "checkpoint-2").exists()
    expected_gates = gate_vector(interrupted.handle).clone()
    step_dir = output / "validation/step-2"
    first_result = next(step_dir.rglob("result.json"))
    first_bytes = first_result.read_bytes()
    first_rows = first_result.with_name("examples.jsonl").read_bytes()

    resumed, _ = make_trainer(monkeypatch, formulation, integration_data, output)
    stale_handle = resumed.handle
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.handle is not stale_handle
    assert resumed.validation_hook.handle() is resumed.handle
    torch.testing.assert_close(gate_vector(resumed.handle), expected_gates, rtol=0, atol=0)
    assert first_result.read_bytes() == first_bytes
    assert first_result.with_name("examples.jsonl").read_bytes() == first_rows
    attempts = sorted(step_dir.glob("attempt-*/result.json"))
    assert len(attempts) == 2
    assert attempts[1].with_name("examples.jsonl").read_bytes() == first_rows
    assert (output / "checkpoint-2/gates.pt").is_file()
