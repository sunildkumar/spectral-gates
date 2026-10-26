"""Check the diagnostic plan contract and three-path reconstruction on CPU fixtures."""

import json
from unittest.mock import patch

import pytest
import torch
from test_qwen_gates import TinyModel, assert_unchanged, snapshot

import qwen_gates as qg
from gate_training import RunConfig
from task_learning import MANIFEST, build_proposal, main, measure_fidelity


def test_proposal_writes_runner_and_target_contracts_without_model_loading(tmp_path):
    output = tmp_path / "proposal"
    with patch("gate_training.load_pretrained", side_effect=AssertionError("model load")):
        main(["--output", str(output)])
    plan = json.loads((output / "proposal.json").read_text())
    manifest = json.loads(MANIFEST.read_text())
    assert plan["data"]["example_ids"] == manifest["diagnostics_example_ids"]
    assert len(plan["data"]["example_ids"]) == 24
    assert plan["evaluation_steps"] == list(range(0, 201, 25))
    assert plan["singular_value_scale"] == 1
    assert plan["budget"]["optimizer_steps_total"] == 400
    assert plan["status"] == "proposal_only"
    for formulation in ("independent", "cutoff"):
        config = RunConfig(**json.loads((output / f"{formulation}-run.json").read_text()))
        assert config.max_steps == 200
        assert config.microbatch_size * config.accumulation_steps == 4
        assert config.learning_rate == (0.001 if formulation == "independent" else 0.01)
    target = qg.load_config(output / "independent-targets.json")
    assert len(target) == 1
    assert (target[0].layer, target[0].projection, target[0].formulation) == (
        26,
        "down_proj",
        "independent",
    )
    cutoff = qg.load_config(output / "cutoff-targets.json")[0]
    assert cutoff.initial_cutoff == 0.9 * (1024 + 1)
    assert cutoff.temperature == 32
    assert plan["runs"][1]["initialization_status"] == "provisional"
    assert not plan["comparison_report"]["initial_advantage_is_learning"]
    with pytest.raises(FileExistsError):
        main(["--output", str(output)])


def test_proposal_rejects_changed_diagnostic_manifest(tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    manifest["diagnostics_example_ids"][0] = "different"
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="exact"):
        build_proposal(path)


def batch():
    return {
        "input_ids": torch.tensor([[1, 2, 3], [2, 4, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
        "labels": torch.tensor([[-100, 2, 3], [-100, 4, -100]]),
        "prompt_lengths": [1, 1],
        "answer_lengths": [2, 1],
        "example_ids": ["fixture:0", "fixture:1"],
    }


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_three_path_fidelity_reports_loss_floor_and_restores_state(formulation):
    torch.manual_seed(42)
    model = TinyModel()
    target = (
        qg.GateTarget(1, "down_proj", formulation, initial_gates=0.9)
        if formulation == "independent"
        else qg.GateTarget(1, "down_proj", formulation, initial_cutoff=3, temperature=1)
    )
    handle = qg.apply_gates(model, [target])
    model.embedding.eval()
    before = snapshot(model)
    rng_before = torch.get_rng_state().clone()
    report = measure_fidelity(handle, [batch()])
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert report["passed"]
    assert report["tolerances"] == qg.DIAGNOSTIC_TOLERANCES
    case = report["cases"][0]
    assert case["example_ids"] == batch()["example_ids"]
    assert case["input_ids"] == batch()["input_ids"].tolist()
    assert set(case["comparisons"]) == {
        "repeated_source_vs_source",
        "dense_vs_source",
        "factorized_vs_source",
        "factorized_vs_dense",
    }
    assert case["answer_loss"]["source"]["token_mean"] == pytest.approx(
        case["answer_loss"]["factorized"]["token_mean"], abs=1e-5
    )
    assert_unchanged(model, before)
    assert not next(iter(handle.gated_modules().values()))._all_open


def test_fidelity_failure_restores_modules_modes_and_gates():
    handle = qg.apply_gates(
        TinyModel(), [qg.GateTarget(1, "down_proj", "independent", initial_gates=0.9)]
    )
    before = snapshot(handle.model)
    # Failure occurs after temporary original-module replacement.
    with (
        patch.object(qg, "_run_model", side_effect=RuntimeError("forward failed")),
        pytest.raises(RuntimeError, match="forward failed"),
    ):
        measure_fidelity(handle, [batch()])
    assert_unchanged(handle.model, before)
    assert not next(iter(handle.gated_modules().values()))._all_open


def test_fidelity_detects_changed_singular_value_scale():
    handle = qg.apply_gates(
        TinyModel(), [qg.GateTarget(1, "down_proj", "independent", initial_gates=0.9)]
    )
    with torch.no_grad():
        next(iter(handle.gated_modules().values())).s.mul_(2)
    report = measure_fidelity(handle, [batch()])
    assert not report["passed"]
    assert not report["weights"]["model.layers.1.mlp.down_proj"]["passed"]
