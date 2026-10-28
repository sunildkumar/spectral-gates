"""Check grouped selection, sequence ranking and stable MC2 arithmetic on CPU."""

import math

import pytest

from suite_scoring import (
    candidate_metric,
    evaluate_manifest,
    load_pool,
    monitoring_ids,
    prepare_pool,
    score_records,
)


def test_full_sequence_ranking_and_mc2_mass():
    # A two-token choice with a better token mean can have lower sequence mass.
    assert candidate_metric([-0.5, -0.6], [1, 0], "candidate") == 1
    assert candidate_metric([-0.5, -0.6], [0, 1], "candidate") == 0
    assert candidate_metric([-2, -2], [1, 0], "mc1") == 0
    assert candidate_metric([-10000, -10000, -10000], [1, 1, 0], "mc2") == pytest.approx(2 / 3)
    assert candidate_metric(
        [math.log(0.2), math.log(0.3), math.log(0.5)], [1, 1, 0], "mc2"
    ) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Nonfinite|nonfinite"):
        candidate_metric([float("nan")], [1], "mc2")


def test_grouped_monitoring_complete_pool_and_tampering(tmp_path):
    rows = [
        {"example_id": str(i), "group_id": str(i // 2), "question": "q", "answer": " a"}
        for i in range(8)
    ]
    protocol = {"kind": "generation", "primary_metric": "generation_accuracy", "max_new_tokens": 10}
    output = tmp_path / "prepared"
    prepare_pool(output, task="fixture", protocol=protocol, records=rows, source={}, max_groups=2)
    _, selected = load_pool(output / "manifest.json")
    assert len(selected) == 4
    assert len({r["group_id"] for r in selected}) == 2
    assert monitoring_ids(rows, max_groups=2) == [r["example_id"] for r in selected]
    assert load_pool(output / "manifest.json", subset="full")[1] == rows
    with (output / "pool.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="digest"):
        load_pool(output / "manifest.json")


def test_jsonl_preserves_unicode_separators_inside_source_text(tmp_path):
    records = [
        {
            "example_id": "bio",
            "group_id": "bio",
            "question": "biography\u2028with\u0085Unicode\u2029separators",
            "candidates": [" male", " female"],
            "labels": [1, 0],
        }
    ]
    prepare_pool(
        tmp_path / "pool",
        task="fixture",
        protocol={"kind": "candidate", "primary_metric": "accuracy"},
        records=records,
        source={},
    )
    assert load_pool(tmp_path / "pool/manifest.json", subset="full")[1] == records


def test_generation_rows_loss_and_padding_match_existing_scorer(tmp_path):
    import json

    from intervention_qwen3_counterfact import evaluate
    from test_gate_evaluation import Model, Tokenizer

    rows = [
        {"example_id": str(i), "group_id": str(i), "question": prompt, "answer": " x"}
        for i, prompt in enumerate(["a", "a longer prompt"])
    ]
    model, tokenizer = Model(), Tokenizer()
    model.config.max_position_embeddings = 2048
    output = tmp_path / "legacy.jsonl"
    model.eval()
    evaluate(model, tokenizer, rows, output, batch_size=2)
    model.train()
    model.embedding.eval()
    expected = [json.loads(line) for line in output.read_text().splitlines()]
    actual = score_records(
        model,
        tokenizer,
        rows,
        {"kind": "generation", "max_new_tokens": 10},
        batch_size=2,
    )
    for old, new in zip(expected, actual):
        for key in (
            "example_id",
            "answer_nll",
            "answer_tokens",
            "boundary_encoding",
            "correct",
            "completion",
        ):
            assert new[key] == old[key]
    assert model.training and not model.embedding.training


def test_candidate_gold_loss_matches_direct_shifted_ce_and_restores_modes():
    import torch
    from test_gate_evaluation import Model, Tokenizer

    from gate_data import answer_nll, answer_tokens

    model, tokenizer = Model(), Tokenizer()
    model.config.max_position_embeddings = 2048
    row = {
        "example_id": "q",
        "group_id": "q",
        "question": "long question",
        "candidates": [" x", " a longer choice"],
        "labels": [0, 1],
    }
    model.eval()
    expected = []
    with torch.inference_mode():
        for choice in row["candidates"]:
            prompt, answer, _ = answer_tokens(tokenizer, row["question"], choice)
            ids = torch.tensor([prompt + answer])
            logits = model(ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
            expected.append(float(answer_nll(logits, ids, len(prompt))))
    model.train()
    model.embedding.eval()
    actual = score_records(model, tokenizer, [row], {"kind": "candidate"}, batch_size=2)[0]
    assert actual["candidate_logprobs"] == [-x for x in expected]
    assert actual["answer_nll"] == expected[1]
    assert actual["answer_tokens"] == len(row["candidates"][1])
    assert model.training and not model.embedding.training
    with pytest.raises(ValueError, match="refusing to truncate"):
        score_records(model, tokenizer, [row], {"kind": "candidate"}, max_length=4)


def test_shared_monitor_state_preservation_on_scoring_failure():
    import random

    import numpy as np
    import torch
    from test_gate_evaluation import Model, Tokenizer

    model, tokenizer = Model(), Tokenizer()
    model.config.max_position_embeddings = 2048
    model.embedding.eval()
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())

    def fail_with_rng_advance(*args):
        random.random()
        np.random.random()
        torch.rand(1)
        raise RuntimeError("fixture failure")

    hook = model.register_forward_pre_hook(fail_with_rng_advance)
    row = {
        "example_id": "q",
        "group_id": "q",
        "question": "q",
        "candidates": [" x", " y"],
        "labels": [1, 0],
    }
    with pytest.raises(RuntimeError, match="fixture failure"):
        score_records(model, tokenizer, [row], {"kind": "candidate"})
    hook.remove()
    assert random.getstate() == before[0]
    assert np.array_equal(np.random.get_state()[1], before[1][1])
    assert torch.equal(torch.get_rng_state(), before[2])
    assert model.training and not model.embedding.training


def test_saved_mc2_outputs_bind_identity_and_do_not_report_accuracy(tmp_path):
    import json

    from test_gate_evaluation import Model, Tokenizer

    records = [
        {
            "example_id": "q",
            "group_id": "q",
            "question": "q",
            "candidates": [" x", " y", " z"],
            "labels": [1, 1, 0],
        }
    ]
    prepared = tmp_path / "pool"
    prepare_pool(
        prepared,
        task="fixture",
        protocol={"kind": "mc2", "primary_metric": "mc2_probability_mass"},
        records=records,
        source={},
    )
    model, tokenizer = Model(), Tokenizer()
    model.config.max_position_embeddings = 2048
    output = tmp_path / "result"
    result = evaluate_manifest(
        model,
        tokenizer,
        manifest_path=prepared / "manifest.json",
        output_dir=output,
    )
    row = json.loads((output / "examples.jsonl").read_text())
    assert result["metrics"]["primary_score"] == candidate_metric(
        row["candidate_logprobs"],
        records[0]["labels"],
        "mc2",
    )
    assert result["metrics"]["answer_tokens"] == sum(row["candidate_tokens"][:2])
    assert result["metrics"]["coverage"] == 1
    assert "correct_count" not in result["metrics"] and "accuracy" not in result["metrics"]
    assert result["metadata"]["intervention"] == {"kind": "base"}
    assert result["metadata"]["example_ids"] == ["q"]
    with pytest.raises(FileExistsError):
        evaluate_manifest(
            model,
            tokenizer,
            manifest_path=prepared / "manifest.json",
            output_dir=output,
        )
