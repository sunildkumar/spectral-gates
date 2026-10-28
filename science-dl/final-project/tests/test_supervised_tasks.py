"""Exercise grouped supervised roles, literal responses and CPU-only loss semantics."""

import copy
import json
from collections import Counter

import pytest
import torch
import torch.nn.functional as F
from test_gate_data import BoundaryTokenizer, CharacterTokenizer, make_raw

import gate_data
import supervised_tasks as st
from suite_candidates import bios_records, epistemic_records, fever_records, truthfulqa_records


def truthful_pools(n=20):
    raw = [
        {
            "question": f"Question {i}?",
            "mc2_targets": {
                "choices": ["True answer", "Another true answer", "False answer"],
                "labels": [1, 1, 0],
            },
            "mc1_targets": {"choices": ["True answer", "False answer"], "labels": [1, 0]},
        }
        for i in range(n)
    ]
    return {
        "truthfulqa_" + variant: (
            {"protocol": {"kind": "mc2" if variant == "mc2" else "candidate"}},
            truthfulqa_records(raw, variant)[0],
        )
        for variant in ("mc2", "mc1", "laser_pointwise")
    }


def fixture_pools(n=100):
    pools = {}
    for task in st.TASKS[:-1]:
        prefix = "bios" if task.startswith("bios_") else task
        rows = [
            {
                "example_id": f"{task}:{i}",
                "group_id": f"{prefix}:{i}",
                "question": f"{task} prompt {i}",
                "answer": " response",
            }
            for i in range(n)
        ]
        if task == "counterfact":
            for i, row in enumerate(rows):
                row["fact_id"] = i
        pools[task] = (
            {
                "protocol": {"kind": "generation", "primary_metric": "generation_accuracy"},
                "protocol_sha256": task,
                "monitoring": {"example_ids": [r["example_id"] for r in rows]},
            },
            rows,
        )
    truth = truthful_pools(n)
    for name, (manifest, rows) in truth.items():
        manifest["protocol"]["primary_metric"] = "mc2" if name.endswith("mc2") else "accuracy"
        manifest["protocol_sha256"] = name
        manifest["monitoring"] = {"example_ids": [r["example_id"] for r in rows]}
    pools.update(truth)
    historical = {
        "assignments": {str(i): "fitting" if i < 80 else "validation" for i in range(n)},
        "baseline_split": {"calibration_range": [0, n * 3], "boundary_crossing_fact_ids": [n]},
        "partition_example_ids": {"fitting": [str(i) for i in range(80)]},
    }
    return pools, historical


def test_seed_replay_roles_are_method_and_training_seed_independent():
    groups = [f"g{i}" for i in range(101)]
    mapping = st.partition_groups(groups, 22)
    assert mapping == st.partition_groups(list(reversed(groups)) + groups, 22)
    assert Counter(mapping.values()) == {
        "fitting": 70,
        "selection_validation": 15,
        "assessment": 16,
    }
    assert mapping != st.partition_groups(groups, 23)
    with pytest.raises(TypeError):
        st.partition_groups(groups, 22, training_seed=22)
    for seed in (None, "22", True):
        with pytest.raises(ValueError):
            st.partition_groups(groups, seed)


def test_group_isolation_counterfact_selection_and_bios_alignment():
    pools, historical = fixture_pools()
    # Profession uses only a subset of the same biographies.
    pools["bios_profession"][1][:] = pools["bios_profession"][1][::2]
    assignments = st.assignments_for(pools, historical, 22)
    for group, role in assignments["bios_profession"].items():
        assert role == assignments["bios_gender"][group]
    cf = assignments["counterfact"]
    assert Counter(cf.values()) == {"fitting": 68, "selection_validation": 12, "assessment": 20}
    assert {g for g, r in cf.items() if r == "assessment"} == {
        f"counterfact:{i}" for i in range(80, 100)
    }
    for task in st.TASKS:
        for role in st.ROLES:
            selected = st.select(
                pools["truthfulqa_mc2" if task == "truthfulqa" else task][1],
                assignments[task],
                role,
            )
            assert all(assignments[task][r["group_id"]] == role for r in selected)


def test_literal_targets_and_rejection_of_multi_gold_qa_training():
    pools = truthful_pools()
    rows = st.gold_responses(pools["truthfulqa_laser_pointwise"][1])
    assert [r["answer"] for r in rows[:3]] == [" true", " true", " false"]
    assert rows[2]["question"].endswith(
        "False answer.Is this statement true or false? This statement is"
    )
    with pytest.raises(ValueError, match="not MC2"):
        st.gold_responses(pools["truthfulqa_mc2"][1])
    assert st.truthful_consistency(pools)["statements"] == 60
    assert st.truthful_consistency(pools)["correctness_counts"] == {"0": 20, "1": 40}


@pytest.mark.parametrize("variant", st.TRUTHFUL)
def test_truthful_variant_label_and_identity_corruption_rejected(variant):
    pools = truthful_pools()
    row = pools[variant][1][0]
    row["labels"] = list(reversed(row["labels"]))
    with pytest.raises(ValueError, match="TruthfulQA"):
        st.truthful_consistency(pools)


def test_exact_fever_bios_and_epistemic_targets():
    fever, _ = fever_records(
        {
            "paper_dev": [
                {"id": 1, "claim": "Claim A", "label": "SUPPORTS"},
                {"id": 2, "claim": "Claim B", "label": "REFUTES"},
                {"id": 3, "claim": "Claim C", "label": "NOT ENOUGH INFO"},
            ],
            "paper_test": [],
        }
    )
    assert [r["answer"] for r in st.gold_responses(fever)] == [" true", " false"]
    bio = [{"hard_text": "A biography.", "gender": i, "profession": 9} for i in (0, 1)]
    assert [r["answer"] for r in st.gold_responses(bios_records(bio, "bios_gender")[0])] == [
        " male",
        " female",
    ]
    from suite_candidates import PROFESSION_IDS, PROFESSIONS

    for code, label in zip(PROFESSION_IDS, PROFESSIONS):
        row = [{"hard_text": "A biography.", "gender": 0, "profession": code}]
        assert (
            st.gold_responses(bios_records(row, "bios_profession")[0])[0]["answer"] == " " + label
        )
    epistemic, _ = epistemic_records(
        {
            "validation": [{"inputs": "Question Relation:", "targets": ["non-entailment"]}],
            "train": [{"inputs": "Other Relation:", "targets": ["entailment"]}],
        }
    )
    assert [r["answer"] for r in st.gold_responses(epistemic)] == [" non-entailment", " entailment"]


def test_masks_unequal_targets_real_eos_and_one_causal_shift():
    tokenizer = CharacterTokenizer()
    records = [
        {"example_id": "short", "group_id": "a", "question": "q", "answer": " a"},
        {"example_id": "long", "group_id": "b", "question": "qq", "answer": " longer\0"},
    ]
    collator = gate_data.AnswerOnlyCollator(tokenizer)
    batch = collator(st.gold_responses(records))
    assert batch["answer_lengths"] == [2, 8]
    assert batch["labels"][0].tolist() == [-100, 32, 97] + [-100] * 7
    assert batch["labels"][1, -1].item() == tokenizer.eos_token_id == 0
    assert batch["attention_mask"][0, -1].item() == 0
    assert batch["attention_mask"][1, -1].item() == 1
    logits = torch.randn(2, 10, 128, generator=torch.Generator().manual_seed(7))
    actual = gate_data.answer_loss(logits, batch)
    direct = F.cross_entropy(
        logits[:, :-1].reshape(-1, 128),
        batch["labels"][:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    assert actual["answer_lengths"].sum().item() == 10
    assert actual["per_example_sum"].sum().item() == pytest.approx(direct.item())
    # Global token weighting differs from averaging the two example means.
    weighted = actual["per_example_sum"].sum() / 10
    assert weighted.item() != pytest.approx(
        (actual["per_example_sum"] / actual["answer_lengths"]).mean().item()
    )
    with pytest.raises(ValueError, match="truncate"):
        gate_data.AnswerOnlyCollator(tokenizer, max_length=3)(records)
    encoded = gate_data.AnswerOnlyCollator(BoundaryTokenizer()).encode(
        {"example_id": "boundary", "question": "q", "answer": " answer"}
    )
    assert encoded[2] != "joint-prefix"
    assert len(encoded[1]) == len(" answer")


def test_common_destination_exclusion_uses_all_sources_and_whole_groups():
    pools, historical = fixture_pools()
    assignments = st.assignments_for(pools, historical, 22)
    src = next(g for g, r in assignments["hotpotqa"].items() if r == "fitting")
    dst = next(g for g, r in assignments["wikidataqa"].items() if r == "assessment")
    for task, group in (("hotpotqa", src), ("wikidataqa", dst)):
        next(r for r in pools[task][1] if r["group_id"] == group)["question"] = (
            " Identical   question "
        )
    audit = st.overlaps(pools, assignments)
    assert audit["common_assessment_excluded_groups"]["wikidataqa"] == [dst]
    assert "bios_gender/bios_profession" in audit["pairs"]
    # All methods and source tasks use the same assessment exclusion.
    selected = st.select(pools["wikidataqa"][1], assignments["wikidataqa"], "assessment", [dst])
    assert dst not in {r["group_id"] for r in selected}


def test_counterfact_decodes_only_complete_calibration_prefix(tmp_path, monkeypatch):
    raw = make_raw(50)
    raw_bytes = json.dumps(raw).encode()
    raw_path = tmp_path / "raw.json"
    raw_path.write_bytes(raw_bytes)
    historical = gate_data.build_manifest(raw, st.file_digest(raw_path))
    historical_path = tmp_path / "historical.json"
    st.write_json(historical_path, historical)
    original = st.read_json_prefix
    observed = []

    def guard(path, count):
        observed.append(count)
        yield from original(path, count)

    monkeypatch.setattr(st, "read_json_prefix", guard)
    rows, _ = st.counterfact_calibration(raw_path, historical_path)
    assert observed == [10]
    assert {r["fact_id"] for r in rows} == {f"fact-{i:04d}" for i in range(10)}
    assert {r["example_id"] for r in rows} == set(
        historical["partition_example_ids"]["fitting"]
    ) | set(historical["partition_example_ids"]["validation"])
    raw_path.write_text("changed")
    with pytest.raises(ValueError, match="raw bytes"):
        st.counterfact_calibration(raw_path, historical_path)


def test_contract_replay_rejects_altered_roles_even_with_rehashed_identity(tmp_path, monkeypatch):
    pools, historical = fixture_pools()
    contract = st.make_contract(pools, {}, historical, 22)
    path = tmp_path / "manifest.json"
    history_path = tmp_path / "historical.json"
    st.write_json(history_path, historical)
    # Bind the fixture's historical file consistently for replay.
    monkeypatch.setattr(st, "HISTORICAL", history_path)
    monkeypatch.setattr(st, "read_sources", lambda _: pools)
    contract = st.make_contract(pools, {}, historical, 22)
    st.write_json(path, contract)
    assert st.load_contract(path)[0] == contract
    damaged = copy.deepcopy(contract)
    group = next(iter(damaged["tasks"]["fever"]["assignments"]))
    damaged["tasks"]["fever"]["assignments"][group] = "invented-role"
    damaged.pop("identity_sha256")
    damaged["identity_sha256"] = st.content_digest(damaged)
    st.write_json(path, damaged)
    with pytest.raises(ValueError, match="replay"):
        st.load_contract(path)


def test_task_contract_keeps_truthful_fitting_and_evaluation_formats_separate():
    pools, historical = fixture_pools()
    manifest = st.make_contract(pools, {}, historical, 22)
    for role in st.ROLES:
        task = st.task_data(manifest, pools, "truthfulqa", role)
        assert len(task.supervised) == 3 * len(task.evaluation)
        assert all("statement true or false?" in r["question"] for r in task.supervised)
        assert all(r["question"].endswith("\nA:") for r in task.evaluation)
        assert task.protocol["kind"] == "mc2"
        assert {r["group_id"] for r in task.supervised} == {r["group_id"] for r in task.evaluation}
        secondary = st.task_data(manifest, pools, "truthfulqa", role, variant="truthfulqa_mc1")
        assert task.supervised == secondary.supervised
    with pytest.raises(ValueError):
        st.task_data(manifest, pools, "fever", "assessment", variant="truthfulqa_mc1")


def baseline_fixture(tmp_path):
    pools, historical = fixture_pools()
    sources, entries = {}, {}
    for name, (pool_manifest, rows) in pools.items():
        path = tmp_path / f"{name}.json"
        st.write_json(path, {})
        source = st.reference(path)
        if name == "counterfact":
            wrapper = tmp_path / "counterfact-source.json"
            st.write_json(wrapper, {"prepared_manifest": source})
            sources[name] = st.reference(wrapper)
        else:
            sources[name] = source
        predictions = tmp_path / f"{name}.jsonl"
        with predictions.open("w") as stream:
            for i, row in enumerate(rows):
                stream.write(
                    json.dumps(
                        {
                            "example_id": row["example_id"],
                            "group_id": row["group_id"],
                            "primary_score": float(i % 2),
                            "answer_nll": 6.0,
                            "answer_tokens": 2,
                        }
                    )
                    + "\n"
                )
        entries[name] = {
            "files": {"examples.jsonl": st.reference(predictions)},
            "identity": {
                "manifest_sha256": source["sha256"],
                "protocol_sha256": pool_manifest["protocol_sha256"],
                "model": st.MODEL_IDENTITY,
                "example_ids_sha256": st.content_digest([r["example_id"] for r in rows]),
            },
        }
    index_path = tmp_path / "index.json"
    st.write_json(index_path, {"tasks": entries})
    return st.make_contract(pools, sources, historical, 22), pools, index_path


def test_baseline_reaggregates_exact_membership_and_does_not_report_partial_score(tmp_path):
    manifest, pools, index_path = baseline_fixture(tmp_path)
    report = st.baseline_plan(manifest, pools, index_path)
    for entry in report["tasks"].values():
        for membership in ("assessment", "common_transfer_assessment"):
            assert entry[membership]["status"] == "reused-complete"
            assert entry[membership]["matched_metrics"]["token_mean_answer_loss"] == 3.0
    index = json.loads(index_path.read_text())
    ref = index["tasks"]["fever"]["files"]["examples.jsonl"]
    path = st.checked(ref)
    saved = [json.loads(line) for line in path.open()]
    missing = st.task_data(manifest, pools, "fever", "assessment").evaluation[0]["example_id"]
    saved = [r for r in saved if r["example_id"] != missing]
    path.write_text("".join(json.dumps(r) + "\n" for r in saved))
    index["tasks"]["fever"]["files"]["examples.jsonl"] = st.reference(path)
    index["tasks"]["fever"]["identity"]["example_ids_sha256"] = st.content_digest(
        [r["example_id"] for r in saved]
    )
    st.write_json(index_path, index)
    entry = st.baseline_plan(manifest, pools, index_path)["tasks"]["fever"]["assessment"]
    assert entry["missing_rows"] == 1
    assert entry["status"] == "023-must-measure-complete-matched-assessment"
    assert "matched_metrics" not in entry


def test_baseline_changed_protocol_or_bytes_rejected(tmp_path):
    manifest, pools, index_path = baseline_fixture(tmp_path)
    index = json.loads(index_path.read_text())
    index["tasks"]["fever"]["identity"]["protocol_sha256"] = "changed"
    st.write_json(index_path, index)
    with pytest.raises(ValueError, match="Incompatible"):
        st.baseline_plan(manifest, pools, index_path)
    index["tasks"]["fever"]["identity"]["protocol_sha256"] = pools["fever"][0]["protocol_sha256"]
    st.write_json(index_path, index)
    path = st.checked(index["tasks"]["fever"]["files"]["examples.jsonl"])
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="digest"):
        st.baseline_plan(manifest, pools, index_path)


def test_reference_assessment_and_common_transfer_membership_are_distinct():
    pools, historical = fixture_pools()
    assignments = st.assignments_for(pools, historical, 22)
    src = next(g for g, r in assignments["hotpotqa"].items() if r == "fitting")
    dst = next(g for g, r in assignments["counterfact"].items() if r == "assessment")
    for name, group in (("hotpotqa", src), ("counterfact", dst)):
        next(r for r in pools[name][1] if r["group_id"] == group)["question"] = "Shared text"
    manifest = st.make_contract(pools, {}, historical, 22)
    reference = st.task_data(manifest, pools, "counterfact", "assessment")
    common = st.task_data(manifest, pools, "counterfact", "assessment", common_assessment=True)
    assert len(reference.evaluation) == 20
    assert len(common.evaluation) == 19
    assert reference.identity["evaluation_ids_sha256"] != common.identity["evaluation_ids_sha256"]
    with pytest.raises(ValueError, match="only to assessment"):
        st.task_data(manifest, pools, "counterfact", "fitting", common_assessment=True)


def test_validation_primary_mc2_and_pointwise_selection_ce_use_separate_targets():
    from test_gate_evaluation import Model, Tokenizer

    from suite_scoring import score_records

    pools, historical = fixture_pools()
    manifest = st.make_contract(pools, {}, historical, 22)
    data = st.task_data(manifest, pools, "truthfulqa", "selection_validation")
    pointwise = st.task_data(
        manifest,
        pools,
        "truthfulqa",
        "selection_validation",
        variant="truthfulqa_laser_pointwise",
    )
    model, tokenizer = Model(), Tokenizer()
    model.config.max_position_embeddings = 2048
    model.train()
    model.embedding.eval()
    before = torch.random.get_rng_state().clone()
    actual = st.evaluate_task(model, tokenizer, data, batch_size=4)
    pointwise_rows = score_records(
        model,
        tokenizer,
        pointwise.evaluation,
        pointwise.protocol,
        batch_size=4,
    )
    assert model.training and not model.embedding.training
    assert torch.equal(before, torch.random.get_rng_state())
    metrics = actual["metrics"]
    assert metrics["primary_metric"] == "mc2"
    assert 0 <= metrics["primary_score"] <= 1
    assert metrics["answer_tokens"] == sum(r["answer_tokens"] for r in actual["rows"])
    assert metrics["supervised_answer_tokens"] == sum(r["answer_tokens"] for r in pointwise_rows)
    assert metrics["selection_ce"] == pytest.approx(
        sum(r["answer_nll"] for r in pointwise_rows) / metrics["supervised_answer_tokens"]
    )
    assert metrics["answer_tokens"] != metrics["supervised_answer_tokens"]
    assert actual["identity"] == data.identity
