"""Verify document pairing, target weighting, and exact loss deltas."""

import pytest

from evaluate_fineweb_retention import document_sums, paired_interval


def chunk(document, offset, nll, count):
    return {
        "example_id": f"{document}:{offset}",
        "group_id": document,
        "document_index": ord(document),
        "document_offset": offset,
        "input_tokens": count + 1,
        "valid_targets": count,
        "nll_sum": nll,
    }


def test_document_aggregation_and_mask():
    rows = [chunk("a", 0, 2, 2), chunk("a", 1, 4, 3), chunk("b", 0, 9, 8)]
    documents, mask = document_sums(rows)
    assert documents == [
        {"document": "a", "nll_sum": 6, "valid_targets": 5},
        {"document": "b", "nll_sum": 9, "valid_targets": 8},
    ]
    assert document_sums([{**row, "nll_sum": 2 * row["nll_sum"]} for row in rows])[1] == mask
    assert document_sums(rows[::-1])[1] != mask
    with pytest.raises(ValueError, match="Duplicate LM chunks"):
        document_sums([rows[0], rows[0]])


def test_paired_bootstrap_weights_tokens_and_matches_docs():
    base, _ = document_sums([chunk("a", 0, 50, 50), chunk("b", 0, 100, 100)])
    shifted = [{**doc, "nll_sum": doc["nll_sum"] + doc["valid_targets"] / 4} for doc in base]
    result = paired_interval(base, shifted, draws=100)
    assert result["delta_ce"] == 0.25
    assert result["ci95"] == [0.25, 0.25]
    unequal = [{**row, "nll_sum": row["nll_sum"] + delta} for row, delta in zip(base, [10, 30])]
    assert paired_interval(base, unequal, draws=100)["delta_ce"] == pytest.approx(40 / 150)
    with pytest.raises(ValueError, match="Paired document identities"):
        paired_interval(base, shifted[::-1], draws=100)
