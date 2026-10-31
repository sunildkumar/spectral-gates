"""Exercise complete groups, padded cached horizons and admission rejects on CPU."""

import copy
from types import SimpleNamespace

import pytest
import torch
from test_gate_data import CharacterTokenizer
from transformers import Qwen3Config, Qwen3ForCausalLM

import transfer_capacity as capacity
from supervised_tasks import TaskData


class Tokenizer(CharacterTokenizer):
    backend_tokenizer = SimpleNamespace(to_str=lambda: '{"test":"character-v1"}')


def data():
    result = {}
    for key, cap in capacity.GENERATION.items():
        records = [
            {
                "example_id": f"{key}:{i}",
                "group_id": f"g{i // 3}" if key == "counterfact" else f"g{i}",
                "question": "x" * (12 - i),
                "answer": " y",
            }
            for i in range(9)
        ]
        result[key] = TaskData(
            key,
            "assessment",
            records,
            records,
            {"kind": "generation", "max_new_tokens": cap, "primary_metric": "accuracy"},
            {"key": key},
        )
    candidates = [
        {
            "example_id": "c",
            "group_id": "c",
            "question": "z" * 20,
            "candidates": [" a", " b", " c", " d"],
            "labels": [1, 0, 0, 0],
        }
    ]
    supervised = [{"example_id": "gold", "group_id": "c", "question": "z" * 25, "answer": " gold"}]
    result["truthfulqa_mc2"] = TaskData(
        "truthfulqa",
        "assessment",
        supervised,
        candidates,
        {"kind": "mc2", "primary_metric": "mc2"},
        {"key": "mc2"},
    )
    return result


def test_manifest_keeps_whole_groups_and_audits_extra_supervised_context():
    d = data()
    m = capacity.build_manifest(d, Tokenizer())
    assert len(m["fixtures"]["counterfact"]["evaluation_ids"]) == 6
    assert len(m["fixtures"]["hotpotqa"]["evaluation_ids"]) == 4
    assert m["audit"]["truthfulqa_mc2"]["sequence_count"] == 5
    assert m["teacher_capacity"][0]["row"]["example_id"] == "gold"
    assert m["teacher_capacity"][0]["length"] == 30
    capacity.validate_manifest(m, d, Tokenizer())


@pytest.mark.parametrize("change", ["row", "tokenizer", "cap", "identity"])
def test_manifest_rejects_changed_inputs(change):
    d, t = data(), Tokenizer()
    m = capacity.build_manifest(d, t)
    if change == "row":
        d["counterfact"].evaluation[0]["question"] += "xx"
    elif change == "tokenizer":
        t.backend_tokenizer = SimpleNamespace(to_str=lambda: '{"test":"changed"}')
    elif change == "cap":
        d["wikidataqa"].protocol["max_new_tokens"] = 9
    else:
        m["batch_size"] = 1
    with pytest.raises(ValueError):
        capacity.validate_manifest(m, d, t)


def test_generation_context_and_padding_are_required():
    d = data()
    for r in d["hotpotqa"].evaluation:
        r["question"] = "x"
    with pytest.raises(ValueError, match="padding"):
        capacity.build_manifest(d, Tokenizer())
    d = data()
    d["hotpotqa"].evaluation[0]["question"] = "x" * 2040
    with pytest.raises(ValueError, match="context"):
        capacity.build_manifest(d, Tokenizer())


def model():
    torch.manual_seed(17)
    return (
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=256,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                max_position_embeddings=2048,
                eos_token_id=0,
                pad_token_id=0,
                attention_dropout=0.0,
            )
        )
        .eval()
        .requires_grad_(False)
    )


def test_real_cpu_cached_generation_full4_entire_horizon_and_frozen_state():
    d, t, lm = data(), Tokenizer(), model()
    m = capacity.build_manifest(d, t)
    f = capacity.whole_groups(d["hotpotqa"], m["fixtures"]["hotpotqa"]["groups"])
    before = {k: v.clone() for k, v in lm.state_dict().items()}
    a = capacity.cached_horizon(lm, t, f, 15)
    assert a == capacity.cached_horizon(lm, t, f, 15)
    assert len(a["trace"]) == 15
    assert a["trace"][1]["past_length"] == max(a["prompt_lengths"])
    assert any(0 in row for row in a["initial_attention_mask"])
    assert all(torch.equal(v, before[k]) for k, v in lm.state_dict().items())


def test_cached_horizon_rejects_early_exit_and_removes_observer():
    d, t, lm = data(), Tokenizer(), model()
    m = capacity.build_manifest(d, t)
    f = capacity.whole_groups(d["hotpotqa"], m["fixtures"]["hotpotqa"]["groups"])
    lm.generate = lambda **kwargs: kwargs["input_ids"]
    with pytest.raises(ValueError, match="horizon"):
        capacity.cached_horizon(lm, t, f, 15)
    assert not lm._forward_pre_hooks


def test_qualify_and_report_reject_wrong_device_profile_or_missing_evidence():
    d, t, lm = data(), Tokenizer(), model()
    m = capacity.build_manifest(d, t)
    before = {k: v.clone() for k, v in lm.state_dict().items()}
    fixtures, evidence = capacity.qualify(lm, t, d, m)
    device = {"host": "observed", "uuid": "gpu"}
    plan = {
        "devices": [device],
        "capacity_device": device,
        "capacity_measurement_configuration": {"batch_size": 4},
    }
    report = {
        "device": device,
        "measurement_configuration": {"batch_size": 4},
        "capacity": evidence,
        "repeat_fixtures": fixtures,
    }
    capacity.require_report(m, report, plan)
    assert all(f["exact"] for f in fixtures.values())
    assert all(torch.equal(v, before[k]) for k, v in lm.state_dict().items())
    for change in (
        "device",
        "profile",
        "horizon",
        "teacher",
        "nan",
        "siblingdevice",
        "missingmask",
        "wrongrows",
        "wrongwidth",
        "allones",
        "wrongdirection",
        "nonbinary",
        "floatmask",
    ):
        bad = copy.deepcopy(report)
        bad_plan = copy.deepcopy(plan)
        if change == "device":
            bad["device"] = {"host": "wrong", "uuid": "other"}
        elif change == "profile":
            bad["measurement_configuration"]["batch_size"] = 1
        elif change == "horizon":
            bad["capacity"]["horizons"]["hotpotqa"]["trace"].pop()
        elif change == "teacher":
            bad["capacity"]["teacher"]["lengths"][0] -= 1
        elif change == "nan":
            bad["capacity"]["teacher"]["nll"][0] = float("nan")
        elif change == "siblingdevice":
            bad_plan["devices"].append({"host": "observed", "uuid": "sibling"})
        else:
            h = bad["capacity"]["horizons"]["hotpotqa"]
            if change == "missingmask":
                h.pop("initial_attention_mask")
            elif change == "wrongrows":
                h["initial_attention_mask"].pop()
            elif change == "wrongwidth":
                h["initial_attention_mask"][0].pop()
            elif change == "allones":
                h["initial_attention_mask"] = [[1] * max(h["prompt_lengths"]) for _ in range(4)]
            elif change == "wrongdirection":
                for row in h["initial_attention_mask"]:
                    row.reverse()
            elif change == "nonbinary":
                h["initial_attention_mask"][0][0] = 2
            else:
                h["initial_attention_mask"][0][0] = 1.0
        with pytest.raises(ValueError):
            capacity.require_report(m, bad, bad_plan)


def test_capacity_binding_keeps_complete_family_gate(tmp_path):
    from supervised_tasks import TASKS
    from transfer_campaign import reference, write_json

    m = capacity.build_manifest(data(), Tokenizer())
    path = tmp_path / "fixtures.json"
    write_json(path, m)
    device = {"host": "observed", "uuid": "gpu"}
    plan = {
        "source_families": ["independent"],
        "batch_size": 4,
        "model": {"revision": "pinned"},
        "contract": {"sha256": "contract"},
        "devices": [device],
        "jobs": [{"source": t, "family": "independent"} for t in TASKS],
        "audit": {"columns": m["audit"]},
    }
    config = {
        "source_families": ["independent"],
        "model": plan["model"],
        "contract": plan["contract"],
        "capacity_device": device,
        "capacity_qualification": reference(path),
        "capacity_measurement_configuration": {"batch_size": 4},
    }
    config_path = tmp_path / "config.json"
    write_json(config_path, config)
    capacity.bind_plan(plan, reference(config_path))
    for change in (
        "missing",
        "duplicate",
        "wrongfamily",
        "model",
        "membership",
        "batch",
        "siblingdevice",
    ):
        bad = copy.deepcopy(plan)
        if change == "missing":
            bad["jobs"].pop()
        elif change == "duplicate":
            bad["jobs"][-1] = bad["jobs"][0]
        elif change == "wrongfamily":
            bad["source_families"] = ["cutoff"]
        elif change == "model":
            bad["model"] = {"revision": "wrong"}
        elif change == "membership":
            bad["audit"]["columns"]["counterfact"]["identity"] = {}
        elif change == "batch":
            bad["batch_size"] = 1
        else:
            bad["devices"].append({"host": "observed", "uuid": "sibling"})
        with pytest.raises(ValueError, match="complete"):
            capacity.bind_plan(bad, reference(config_path))
