"""Check generation adapter membership, exact templates and reserved exclusion."""

import json

import pytest

from gate_evaluation import content_digest, file_digest
from suite_generation import (
    PROJECT,
    counterfact_records,
    evaluate_counterfact,
    generation_protocol,
    group_questions,
    hotpot_records,
    read_json_prefix,
    wikidata_records,
)
from suite_scoring import SCORING_CONVENTIONS, load_pool, prepare_pool


class AnswerTokenizer:
    """Expose special-token/leading-space mistakes at the fifteen-token edge."""

    def __init__(self):
        self.seen = []

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        assert text == text.strip()
        self.seen.append(text)
        return list(range(int(text))) if text.isdigit() else [1]


def hp(id_, question, answer):
    return {"id": id_, "question": question, "answer": answer}


def test_hotpot_prefix_before_filter_and_exact_prompt_punctuation():
    tokenizer = AnswerTokenizer()
    validation = [
        hp("d", "  Ends with dot. ", "15"),
        hp("e", "Ends with bang!", "16"),
        hp("a", " Repeat? ", "yes"),
    ]

    def train():
        yield hp("a", "Repeat?", " 15 ")
        yield hp("b", "No punctuation", "16")
        yield hp("c", "Bang!", "14")
        pytest.fail("Training beyond the validation-length prefix was accessed")

    rows, counts = hotpot_records(train(), validation, tokenizer)
    assert [r["example_id"] for r in rows] == [
        "hotpotqa:train:0:a",
        "hotpotqa:train:2:c",
        "hotpotqa:validation:0:d",
        "hotpotqa:validation:2:a",
    ]
    assert [r["question"] for r in rows] == [
        "Repeat? The answer is",
        "Bang!? The answer is",
        "Ends with dot. The answer is",
        "Repeat? The answer is",
    ]
    assert [r["answer"] for r in rows] == [" 15", " 14", " 15", " yes"]
    assert [r["answer_filter_tokens"] for r in rows] == [15, 14, 15, 1]
    assert tokenizer.seen == ["15", "16", "14", "15", "16", "yes"]
    assert counts == {
        "validation_rows": 3,
        "train_prefix_rows": 3,
        "considered": 6,
        "excluded_answer_over_15": 2,
        "kept_train": 2,
        "kept_validation": 2,
    }
    assert (
        rows[0]["group_id"]
        == rows[-1]["group_id"]
        == "qa:"
        + content_digest(
            [
                "hotpotqa:train:0:a",
                "hotpotqa:validation:2:a",
            ]
        )
    )


def test_hotpot_plain_question_without_punctuation():
    rows, _ = hotpot_records([], [hp("a", "  A question  ", " answer ")], AnswerTokenizer())
    assert rows[0]["question"] == "A question? The answer is"
    assert rows[0]["answer"] == " answer"


def test_wikidata_exact_membership_raw_input_order_and_whole_groups(tmp_path):
    validation = [
        {"inputs": "  Question? \n", "targets": [" first "], "idx": 42},
        {"inputs": "multiple", "targets": ["a", "b"]},
        {"inputs": "empty targets", "targets": []},
    ]
    train = [
        {"inputs": "question?", "targets": ["second"], "idx": 42},
        {"inputs": "Other.", "targets": ["15"]},
    ]
    rows, counts = wikidata_records(validation, train)
    assert [r["example_id"] for r in rows] == [
        "wikidataqa:validation:0",
        "wikidataqa:train:0",
        "wikidataqa:train:1",
    ]
    assert [r["question"] for r in rows] == ["  Question? \n", "question?", "Other."]
    assert [r["answer"] for r in rows] == [" first", " second", " 15"]
    assert [r["source_idx"] for r in rows] == [42, 42, 1]
    assert [r["source_id"] for r in rows] == ["validation:42", "train:42", "train:1"]
    assert rows[0]["group_id"] == rows[1]["group_id"]
    assert counts == {
        "considered": 5,
        "excluded_not_single_target": 2,
        "kept_validation": 1,
        "kept_train": 2,
    }
    output = tmp_path / "wikidata"
    manifest = prepare_pool(
        output,
        task="wikidataqa",
        protocol=generation_protocol("wikidataqa"),
        records=rows,
        source={"filter_counts": counts},
        max_groups=1,
    )
    assert manifest["protocol"] == SCORING_CONVENTIONS | generation_protocol("wikidataqa")
    assert load_pool(output / "manifest.json", subset="full")[1] == rows
    chosen = load_pool(output / "manifest.json")[1]
    assert chosen == [r for r in rows if r["group_id"] == chosen[0]["group_id"]]
    assert [r["example_id"] for r in chosen] == manifest["monitoring"]["example_ids"]


def test_transitive_source_and_question_grouping():
    rows = [
        {"example_id": "a", "raw_question": "Q", "source_id": "id"},
        {"example_id": "b", "raw_question": "Other", "source_id": "id"},
        {"example_id": "c", "raw_question": " OTHER ", "source_id": "id2"},
        {"example_id": "d", "raw_question": "Unrelated"},
    ]
    grouped = group_questions(rows)
    assert len({r["group_id"] for r in grouped[:3]}) == 1
    assert grouped[0]["group_id"] != grouped[3]["group_id"]


def fact(case_id):
    return {
        "case_id": case_id,
        "requested_rewrite": {
            "prompt": "{} is",
            "subject": f"Subject {case_id}",
            "target_true": {"str": f"Target {case_id}"},
        },
        "paraphrase_prompts": ["First paraphrase", "Second paraphrase"],
    }


def historical_fixture(tmp_path):
    from gate_data import preprocessing_source_digest

    cache = tmp_path / "counterfact.json"
    # Deliberately invalid reserved content. A whole-file JSON parse must fail.
    cache.write_text(
        "["
        + json.dumps(fact(10))
        + ","
        + json.dumps(fact(11))
        + ",THIS RESERVED FACT MUST NEVER BE JSON DECODED]"
    )
    vendor = PROJECT / "vendor/laser/src/intervention_qwen3_counterfact.py"
    manifest = {
        "dataset": {"sha256": file_digest(cache)},
        "preprocessing": {"source_sha256": preprocessing_source_digest(vendor.read_text())},
        "baseline_split": {"calibration_range": [0, 7], "boundary_crossing_fact_ids": [12]},
        "ordered_fact_ids": [10, 11, 12, 13],
        "assignments": {
            "10": "validation",
            "11": "fitting",
            "12": "excluded_boundary_crossing",
            "13": "excluded_test_fact",
        },
        "partition_example_ids": {"validation": ["10:0", "10:1", "10:2"]},
    }
    path = tmp_path / "split.json"
    path.write_text(json.dumps(manifest))
    return cache, path


def test_counterfact_prefix_only_membership_exclusion_and_hash(tmp_path):
    cache, manifest = historical_fixture(tmp_path)
    rows, source = counterfact_records(cache, manifest)
    assert [r["example_id"] for r in rows] == ["10:0", "10:1", "10:2"]
    assert [r["question"] for r in rows] == [
        "Subject 10 is",
        "First paraphrase",
        "Second paraphrase",
    ]
    assert [r["answer"] for r in rows] == [" Target 10"] * 3
    assert {r["group_id"] for r in rows} == {"counterfact:10"}
    assert source["decoded_complete_calibration_facts"] == 2
    assert source["reserved_facts_decoded"] == 0
    assert source["raw_sha256"] == file_digest(cache)
    assert source["historical_manifest_sha256"] == file_digest(manifest)
    cache.write_text(cache.read_text() + " ")
    with pytest.raises(ValueError, match="raw-byte SHA256"):
        counterfact_records(cache, manifest)


def test_counterfact_rejects_reserved_or_reordered_validation_ids(tmp_path):
    cache, path = historical_fixture(tmp_path)
    manifest = json.loads(path.read_text())
    for invalid in (["10:1", "10:0", "10:2"], ["12:0"], ["11:0"]):
        manifest["partition_example_ids"]["validation"] = invalid
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="membership/order|Non-validation"):
            counterfact_records(cache, path)


def test_prefix_reader_stops_before_excluded_invalid_json(tmp_path):
    path = tmp_path / "prefix.json"
    # Large first object exercises the incremental decode path.
    first = {"field": "x" * 100000}
    path.write_text(" \n[" + json.dumps(first) + ",NOT JSON]")
    assert list(read_json_prefix(path, 1)) == [first]
    with pytest.raises(ValueError, match="Incomplete JSON"):
        list(read_json_prefix(path, 2))


def test_counterfact_wrapper_reuses_historical_evaluator_without_generic_loader(
    tmp_path, monkeypatch
):
    import intervention_qwen3_counterfact as historical
    from test_gate_evaluation import Model, Tokenizer

    import gate_data
    import gate_evaluation
    import suite_generation

    rows = [
        {
            "example_id": "10:0",
            "group_id": "counterfact:10",
            "question": "Fact is",
            "answer": " True",
        }
    ]
    path = tmp_path / "historical.json"
    path.write_text(json.dumps({"partition_example_ids": {"validation": ["10:0"]}}))
    monkeypatch.setattr(suite_generation, "HISTORICAL_MANIFEST", path)
    monkeypatch.setattr(gate_evaluation, "_validate_identity", lambda *args: None)
    monkeypatch.setattr(
        gate_data, "load_partition", lambda *args: pytest.fail("Generic full-raw loader was called")
    )
    seen = []
    monkeypatch.setattr(
        historical,
        "evaluate",
        lambda model, tok, examples, out, **kw: seen.append(examples) or {"ok": True},
    )
    output = tmp_path / "pool"
    prepare_pool(
        output,
        task="counterfact",
        protocol=generation_protocol("counterfact"),
        records=rows,
        source={"historical_manifest_sha256": file_digest(path)},
    )
    model = Model()
    model.embedding.eval()
    assert evaluate_counterfact(
        model,
        Tokenizer(),
        manifest_path=output / "manifest.json",
        output=tmp_path / "scores",
    ) == {"ok": True}
    assert seen == [rows]
    assert model.training and not model.embedding.training
