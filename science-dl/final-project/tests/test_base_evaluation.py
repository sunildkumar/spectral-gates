"""Check causal CE, uneven padding coverage and strict eight-task aggregation."""

import json
import math
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
import torch.nn.functional as F

from base_evaluation import PRIMARY, aggregate_tasks
from evaluate_lm import causal_chunk_sums, score_lm
from fineweb_lm import NextTokenCollator


def test_causal_ce_matches_direct_shift_and_keeps_real_eos():
    torch.manual_seed(7)
    rows = [
        {"input_ids": [2, 3, 0, 4, 0], "valid_token_count": 4},
        {"input_ids": [1, 0], "valid_token_count": 1},
    ]
    batch = NextTokenCollator(0)(rows)
    logits = torch.randn(2, 5, 6)
    sums, counts = causal_chunk_sums(logits, batch["labels"])
    assert counts.tolist() == [4, 1]
    for i, row in enumerate(rows):
        n = len(row["input_ids"])
        reference = (
            F.cross_entropy(
                logits[i, : n - 1], torch.tensor(row["input_ids"][1:]), reduction="none"
            )
            .double()
            .sum()
        )
        assert sums[i] == reference
    changed = logits.clone()
    changed[1, 1:] = 999  # All logits except the first target are irrelevant.
    assert torch.equal(causal_chunk_sums(changed, batch["labels"])[0], sums)


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, attention_mask, use_cache):
        # Deliberately position-dependent predictions detect off-by-one shifts.
        predictions = (input_ids + 1) % 6
        logits = F.one_hot(predictions, num_classes=6).float() * 2 + self.anchor
        return SimpleNamespace(logits=logits)


class ToyDataset:
    partition = "validation"
    manifest: ClassVar[dict] = {
        "tokenization": {"pad_token_id": 0},
        "totals": {"validation": {"chunks": 3, "documents": 2, "targets": 7}},
    }
    rows: ClassVar[list] = [
        {
            "example_id": "a:0",
            "group_id": "a",
            "document_index": 0,
            "document_offset": 0,
            "input_ids": [1, 2, 3, 0],
            "valid_token_count": 3,
        },
        {
            "example_id": "a:3",
            "group_id": "a",
            "document_index": 0,
            "document_offset": 3,
            "input_ids": [0, 1, 0],
            "valid_token_count": 2,
        },
        {
            "example_id": "b:0",
            "group_id": "b",
            "document_index": 1,
            "document_offset": 0,
            "input_ids": [2, 3, 0],
            "valid_token_count": 2,
        },
    ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def test_uneven_batches_full_coverage_and_token_weighting(tmp_path):
    model = ToyModel().train()
    rng = torch.get_rng_state().clone()
    outputs = []
    for batch in (1, 2, 3):
        path = tmp_path / f"rows-{batch}.jsonl"
        result = score_lm(model, ToyDataset(), batch_size=batch, output=path)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert result["valid_targets"] == 7
        assert result["token_mean_ce"] == math.fsum(r["nll_sum"] for r in rows) / 7
        assert result["perplexity"] == math.exp(result["token_mean_ce"])
        assert [r["example_id"] for r in rows] == ["a:0", "a:3", "b:0"]
        outputs.append(result)
    assert outputs[0] == outputs[1] == outputs[2]
    assert model.training and torch.equal(torch.get_rng_state(), rng)
    with pytest.raises(FileExistsError):
        score_lm(model, ToyDataset(), output=path)
    with pytest.raises(ValueError, match="positive"):
        score_lm(model, ToyDataset(), batch_size=0, output=tmp_path / "bad")


def test_macro_requires_all_eight_and_one_truthfulqa_weight():
    suite = {"tasks": {}}
    results = {}
    for i, task in enumerate(PRIMARY):
        entry = {
            "rows": 10,
            "manifest_sha256": task,
            "protocol_sha256": task,
            "ordered_ids_sha256": task,
        }
        suite["tasks"][task] = entry
        results[task] = {
            "metrics": {"primary_score": i / 10, "examples": 10},
            "metadata": {
                "manifest_sha256": task,
                "protocol_sha256": task,
                "example_ids_sha256": task,
            },
        }
    results["truthfulqa_mc1"] = {"metrics": {"primary_score": 1}}
    assert aggregate_tasks(suite, results)["macro_task_score"] == pytest.approx(35)
    del results["fever"]
    assert aggregate_tasks(suite, results) == {
        "macro_task_score": None,
        "missing_primary_tasks": ["fever"],
    }
    results["fever"] = results["hotpotqa"]
    with pytest.raises(ValueError, match="fever"):
        aggregate_tasks(suite, results)
