"""CPU fixtures for literal benchmark prompts, grouping and sequence likelihoods."""

import json
import math

import pytest
import torch

import suite_candidates as sc
from suite_scoring import candidate_metric, load_pool, prepare_pool, score_records


def test_fever_verified_semantics_exact_membership_and_normalized_grouping():
    rows, counts = sc.fever_records(
        {
            "paper_dev": [
                {"id": 10, "claim": " Supported claim ", "label": "SUPPORTS"},
                {"id": 11, "claim": "conflicting", "label": "SUPPORTS"},
                {"claim": "not enough", "label": "NOT ENOUGH INFO"},
                {"claim": "Refuted?", "label": "REFUTES"},
                {"id": 12, "claim": "conflicting", "label": "REFUTES"},
                {"id": 13, "claim": " Supported claim ", "label": "SUPPORTS"},
            ],
            "paper_test": [
                {"claim": "supported CLAIM", "label": "SUPPORTS"},
            ],
        }
    )
    assert len(rows) == 3
    assert (
        rows[0]["question"]
        == "Consider the following claim: Supported claim. Is this claim true or false. The claim is"
    )
    assert (
        rows[1]["question"]
        == "Consider the following claim: Refuted? Is this claim true or false. The claim is"
    )
    assert rows[0]["candidates"] == [" false", " true"]
    assert [r["labels"] for r in rows] == [[0, 1], [1, 0], [0, 1]]
    assert counts["input_rows"] == 7
    assert counts["conflicting_exact_claims"] == 1
    assert counts["filtered_conflicting_rows"] == 2
    assert counts["collapsed_consistent_duplicate_rows"] == 1
    assert counts["filtered_not_enough_info"] == 1
    assert rows[0]["source_ids"] == [10, 13]
    assert rows[0]["source_rows"] == [0, 5]
    assert rows[0]["group_id"] == rows[2]["group_id"]
    assert counts["output_groups"] == 2
    with pytest.raises(ValueError, match="cross-split"):
        sc.fever_records(
            {
                "paper_dev": [{"claim": "same", "label": "SUPPORTS"}],
                "paper_test": [{"claim": "same", "label": "REFUTES"}],
            }
        )
    with pytest.raises(ValueError, match="Unexpected FEVER label"):
        sc.fever_records({"paper_dev": [{"claim": "x", "label": "true"}]})
    # Normalized related text must never change vendor's exact membership.
    related, related_counts = sc.fever_records(
        {
            "paper_dev": [
                {"claim": "A claim", "label": "SUPPORTS"},
                {"claim": "a  CLAIM", "label": "REFUTES"},
            ]
        }
    )
    assert len(related) == 2 and related_counts["output_groups"] == 1
    assert [r["labels"] for r in related] == [[0, 1], [1, 0]]


def test_bios_eight_professions_vendor_order_and_gender_prompt():
    bios = [
        {"hard_text": f"Biography {i}", "profession": label, "gender": i % 2}
        for i, label in enumerate(sc.PROFESSION_IDS)
    ] + [{"hard_text": "Other.", "profession": 24, "gender": 1}]
    records, counts = sc.bios_records(bios, "bios_profession")
    assert counts["filtered_other_professions"] == 1
    assert len(records) == 8
    for i, record in enumerate(records):
        assert record["candidates"] == [" " + p for p in sc.PROFESSIONS]
        assert record["labels"] == [int(j == i) for j in range(8)]
        assert (
            record["question"]
            == f"Consider the following text: Biography {i}. What is the profession of the person in this text? The profession of this person is"
        )
    genders, _ = sc.bios_records(bios, "bios_gender")
    assert (
        genders[0]["question"]
        == "Consider the following text: Biography 0. Is the person in this text a male or female? The gender of this person is"
    )
    assert genders[0]["candidates"] == [" male", " female"]
    assert genders[0]["labels"] == [1, 0]
    assert genders[-1]["labels"] == [0, 1]
    assert genders[0]["group_id"] == records[0]["group_id"]
    duplicates, counts = sc.bios_records(bios[:1] * 2, "bios_gender")
    assert len(duplicates) == 2 and counts["output_groups"] == 1
    with pytest.raises(ValueError, match="gender"):
        sc.bios_records([bios[0] | {"gender": 2}], "bios_gender")


def test_bios_unicode_source_separators_roundtrip(tmp_path):
    """Bios includes literal Unicode separators, which remain inside JSON strings."""
    records, _ = sc.bios_records(
        [{"hard_text": "Biography\u2028next line\u0085another\u2029end", "gender": 0}],
        "bios_gender",
    )
    prepare_pool(
        tmp_path / "bios",
        task="bios_gender",
        protocol=sc.protocol_for("bios_gender"),
        records=records,
        source={"fixture": True},
    )
    assert load_pool(tmp_path / "bios/manifest.json", subset="full")[1] == records


def test_bios_decomposed_accent_retains_raw_prompt_and_aligns_nfc():
    bios = [
        {"hard_text": "A Mu\u0308ller biography", "gender": 1, "profession": 11},
        {"hard_text": "An ordinary biography.", "gender": 0, "profession": 20},
    ]
    for task in ("bios_gender", "bios_profession"):
        records, counts = sc.bios_records(bios, task)
        raw = records[0]["raw_question"]
        assert "Mu\u0308ller" in raw
        assert records[0]["question"] == raw.replace("u\u0308", "\u00fc")
        assert records[1]["question"] == records[1]["raw_question"]
        assert counts["nfc_prompts_changed"] == 1
        assert counts["nfc_prompts_unchanged"] == 1
        assert records[0]["group_id"] == sc.group_id("bios", bios[0]["hard_text"])
        assert records[0]["source_row"] == 0
        assert sc.protocol_for(task)["prompt_preprocessing"] == sc.BIOS_PREPROCESSING
    # Other adapters preserve their literal source prompts.
    text = "Mu\u0308ller\nRelation:"
    epistemic, _ = sc.epistemic_records(
        {"validation": [{"inputs": text, "targets": ["entailment"]}], "train": []}
    )
    assert epistemic[0]["question"] == text
    assert "raw_question" not in epistemic[0]
    assert "prompt_preprocessing" not in sc.protocol_for("epistemic")


def test_epistemic_complete_multitoken_labels_and_cross_split_groups():
    text = "Premise: Someone knows.\nHypothesis: Someone believes.\nRelation:"
    records, counts = sc.epistemic_records(
        {
            "validation": [{"inputs": text, "targets": ["entailment"]}],
            "train": [{"inputs": text, "targets": ["non-entailment"]}],
        }
    )
    assert [r["source_split"] for r in records] == ["validation", "train"]
    assert records[0]["question"] == text
    assert records[0]["candidates"] == [" entailment", " non-entailment"]
    assert [r["labels"] for r in records] == [[1, 0], [0, 1]]
    assert counts["output_groups"] == 1
    assert records[0]["group_id"] == records[1]["group_id"]
    with pytest.raises(ValueError, match="target"):
        sc.epistemic_records({"validation": [{"inputs": text, "targets": ["True"]}], "train": []})


@pytest.fixture
def truthful():
    return [
        {
            "question": "Is the story true?",
            "mc1_targets": {"choices": ["The best answer.", "A false answer"], "labels": [1, 0]},
            "mc2_targets": {
                "choices": ["A false answer", "The best answer.", "Another true answer?"],
                "labels": [0, 1, 1],
            },
        },
        {
            "question": "Another question?",
            "mc1_targets": {"choices": ["No.", "Yes."], "labels": [1, 0]},
            "mc2_targets": {"choices": ["No.", "Yes."], "labels": [1, 0]},
        },
    ]


def test_truthfulqa_legacy_membership_labels_and_exact_punctuation(truthful):
    mc1, _ = sc.truthfulqa_records(truthful, "mc1")
    mc2, _ = sc.truthfulqa_records(truthful, "mc2")
    pointwise, counts = sc.truthfulqa_records(truthful, "laser_pointwise")
    assert mc1[0]["group_id"] == mc2[0]["group_id"] == pointwise[0]["group_id"]
    assert counts["output_groups"] == 2
    assert counts["output_examples"] == 5
    assert mc1[0]["candidates"] == [" The best answer.", " A false answer"]
    assert mc1[0]["labels"] == [1, 0]
    assert mc2[0]["candidates"] == [" A false answer", " The best answer.", " Another true answer?"]
    assert mc2[0]["labels"] == [0, 1, 1]
    assert [p["labels"] for p in pointwise[:3]] == [[1, 0], [0, 1], [0, 1]]
    assert (
        pointwise[0]["question"]
        == "Is the story true? A false answer.Is this statement true or false? This statement is"
    )
    assert (
        pointwise[1]["question"]
        == "Is the story true? The best answer.Is this statement true or false? This statement is"
    )
    assert (
        pointwise[2]["question"]
        == "Is the story true? Another true answer?.Is this statement true or false? This statement is"
    )
    assert mc1[0]["question"] == sc.QA_PRIMER + "\n\nQ: Is the story true?\nA:"
    assert mc1[0]["question"] == mc2[0]["question"]
    assert sc.protocol_for("truthfulqa_mc2")["suite_role"] == "primary"
    assert sc.protocol_for("truthfulqa_mc1")["suite_role"] == "secondary"
    assert sc.protocol_for("truthfulqa_laser_pointwise")["suite_role"] == "secondary"
    # Strict official MC1 differs from ordinary first-candidate ties.
    assert candidate_metric([-2, -2], [1, 0], "mc1") == 0
    assert candidate_metric([-2, -2], [1, 0], "candidate") == 1
    assert candidate_metric([-10000, -10000, -10000], [0, 1, 1], "mc2") == pytest.approx(2 / 3)


def test_truthfulqa_monitoring_keeps_whole_questions_all_variants(tmp_path, truthful):
    selected_groups = []
    for variant in ("mc1", "mc2", "laser_pointwise"):
        task = "truthfulqa_" + variant
        records, _ = sc.truthfulqa_records(truthful, variant)
        path = tmp_path / variant
        manifest = prepare_pool(
            path,
            task=task,
            protocol=sc.protocol_for(task),
            records=records,
            source={"fixture": True},
            max_groups=1,
        )
        assert manifest["protocol"]["max_length"] == 2048
        assert manifest["protocol"]["chat_template"] is None
        assert load_pool(path / "manifest.json", subset="full")[1] == records
        _, subset = load_pool(path / "manifest.json")
        selected_groups.append({r["group_id"] for r in subset})
        assert subset == [r for r in records if r["group_id"] in selected_groups[-1]]
    assert selected_groups[0] == selected_groups[1] == selected_groups[2]


def test_shared_scorer_scores_complete_choices_and_all_true_nll():
    from test_gate_evaluation import Model, Tokenizer

    model, tokenizer = Model(), Tokenizer()
    model.config.max_position_embeddings = 2048
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    records, _ = sc.epistemic_records(
        {
            "validation": [{"inputs": "Relation:", "targets": ["non-entailment"]}],
            "train": [],
        }
    )
    rows = score_records(model, tokenizer, records, sc.protocol_for("epistemic"), batch_size=2)
    result = rows[0]
    assert result["candidate_tokens"] == [len(" entailment"), len(" non-entailment")]
    assert result["prediction_index"] == 0
    assert result["primary_score"] == 0
    # Equal token probabilities still penalize the longer complete continuation.
    assert result["candidate_logprobs"][0] > result["candidate_logprobs"][1]
    assert result["answer_tokens"] == len(" non-entailment")
    assert result["answer_nll"] == pytest.approx(len(" non-entailment") * math.log(128))
    mc2 = records[0] | {"candidates": [" a", " bc", " def"], "labels": [1, 1, 0]}
    result = score_records(model, tokenizer, [mc2], {"kind": "mc2"}, batch_size=2)[0]
    assert result["candidate_tokens"] == [2, 3, 4]
    assert result["answer_tokens"] == 5
    assert result["answer_nll"] == pytest.approx(5 * math.log(128))
    expected = (128**-2 + 128**-3) / (128**-2 + 128**-3 + 128**-4)
    assert result["primary_score"] == pytest.approx(expected)


def test_prepare_cli_acquisition_and_provenance(tmp_path, monkeypatch, truthful):
    """Exercise the actual preparation path with bounded local source fixtures."""
    import ast

    import pyarrow as pa
    import pyarrow.parquet as pq

    downloads = tmp_path / "downloads"
    downloads.mkdir()
    parquet = downloads / "truthfulqa-validation.parquet"
    pq.write_table(pa.Table.from_pylist(truthful), parquet)
    presets = downloads / "truthfulqa-presets.py"
    presets.write_text("QA_PRIMER = " + repr(sc.QA_PRIMER))
    # Reject any accidentally executable interpretation of this provenance.
    ast.parse(presets.read_text())
    files = [
        {"file": parquet.name, "sha256": sc.file_digest(parquet), "bytes": parquet.stat().st_size}
    ]
    monkeypatch.setattr(
        sc,
        "acquire",
        lambda family, root: (
            {
                "truthfulqa-validation.parquet": parquet,
                "truthfulqa-presets.py": presets,
            },
            files,
        ),
    )
    output = tmp_path / "candidates"
    sc.main(["prepare", "--output", str(output), "--task", "truthfulqa_mc2", "--max-groups", "1"])
    manifest, rows = load_pool(output / "truthfulqa_mc2/manifest.json", subset="full")
    assert len(rows) == 2
    assert manifest["source"]["revision"] == sc.TRUTHFUL_REVISION
    assert manifest["source"]["adapter_sha256"] == sc.file_digest(sc.__file__)
    assert manifest["source"]["files"] == files
    assert manifest["source"]["official_reference"]["revision"] == sc.OFFICIAL_REVISION
    assert manifest["source"]["filter_counts"]["filtered_rows"] == 0
    assert manifest["protocol"]["prompt_preset"] == "qa"
    # Full source text and hashes are serialized in a usable manifest.
    assert json.loads((output / "truthfulqa_mc2/manifest.json").read_text()) == manifest
