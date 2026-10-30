"""Check cross-size placement, full spectra and immutable artifact identities."""

import copy
import json
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import qwen_gates as qg
from gate_evaluation import content_digest, file_digest
from lora_adapters import LoRACheckpoints, install_lora
from model_spec import discover_targets, load_spec, near_open_settings


def model(layers=2, hidden=8, intermediate=12, name="Qwen/Qwen3-1.7B-Base"):
    config = Qwen3Config(
        vocab_size=19,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=hidden // 2,
    )
    config._name_or_path, config._commit_hash = name, "a" * 40
    config._attn_implementation = "eager"
    torch.manual_seed(11)
    return Qwen3ForCausalLM(config).eval()


def spec_file(tmp_path, base):
    blob = tmp_path / "factor"
    blob.write_bytes(b"immutable-file")
    reference = {"path": str(blob), "sha256": file_digest(blob)}
    snapshot = tmp_path / "hub" / "model" / "snapshots" / base.config._commit_hash
    snapshot.mkdir(parents=True)
    files = []
    for filename, role in (
        ("config.json", "config"),
        ("tokenizer_config.json", "tokenizer"),
        ("tokenizer.json", "tokenizer"),
        ("model.safetensors", "weights"),
    ):
        path = snapshot / filename
        path.write_bytes(b"immutable-model-file")
        files.append({"path": str(path), "sha256": file_digest(path), "role": role})
    spec = {
        "schema_version": 1,
        "model": {"name": base.config._name_or_path, "revision": base.config._commit_hash},
        "tokenizer": {"name": base.config._name_or_path, "revision": base.config._commit_hash},
        "config": base.config.to_dict(),
        "targets": discover_targets(base),
        "files": files,
        "factors": {t["module_path"]: reference for t in discover_targets(base)},
        "execution": {"dtype": "float32", "attention": "eager"},
    }
    spec["identity_sha256"] = content_digest(spec)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(spec))
    return path, json.loads(path.read_text())


@pytest.mark.parametrize("layers,hidden,intermediate", [(1, 8, 12), (3, 12, 20)])
@pytest.mark.parametrize("family", ["independent", "cutoff", "lora"])
def test_discovered_full_targets_gradients_and_roundtrip(layers, hidden, intermediate, family):
    base = model(layers, hidden, intermediate)
    descriptors = discover_targets(base)
    assert len(descriptors) == layers * 3
    assert all(d["rank"] == hidden for d in descriptors)
    spec = {
        "model": {"name": base.config._name_or_path, "revision": "a" * 40},
        "targets": descriptors,
    }
    inputs = torch.tensor([[1, 2, 3, 4], [1, 4, 2, 3]])
    before = base(inputs).logits.detach()
    frozen = {n: p.detach().clone() for n, p in base.named_parameters()}
    if family == "lora":
        pytest.importorskip("peft", reason="Run with the maintained LoRA dependency group")
        handle = install_lora(base, spec=spec)
        codec = LoRACheckpoints(spec=spec)
        assert torch.equal(before, base(inputs).logits)
        count = layers * 3 * (hidden + intermediate)
    else:
        targets = [
            qg.GateTarget(i, p, family, **near_open_settings(hidden, family))
            for i in range(layers)
            for p in qg.PROJECTIONS
        ]
        handle = qg.apply_gates(base, targets)
        codec = None
        count = layers * 3 * (hidden if family == "independent" else 1)
        for module in handle.gated_modules().values():
            assert module.s.numel() == hidden
            assert float(module.gates[-1].detach()) == pytest.approx(0.99, abs=1e-6)
    assert sum(p.numel() for _, p in handle.gate_parameters()) == count
    expected_parameters = {id(p) for _, p in handle.gate_parameters()}
    optimizer = torch.optim.Adam([p for _, p in handle.gate_parameters()], lr=0.01)
    assert {
        id(p) for group in optimizer.param_groups for p in group["params"]
    } == expected_parameters
    initial = torch.cat([p.detach().flatten() for _, p in handle.gate_parameters()])
    for _ in range(2):
        optimizer.zero_grad()
        logits = base(inputs).logits
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].flatten(0, 1), inputs[:, 1:].flatten()
        )
        loss.backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for _, p in handle.gate_parameters()
        )
        optimizer.step()
    final = torch.cat([p.detach().flatten() for _, p in handle.gate_parameters()])
    assert not torch.equal(initial, final)
    expected_logits = base(inputs).logits.detach()
    snapshot = codec.snapshot(handle) if codec else handle.checkpoint()
    handle.restore()
    assert all(torch.equal(frozen[n], p) for n, p in base.named_parameters())
    handle = codec.load(base, snapshot) if codec else qg.load_gates(base, snapshot)
    torch.testing.assert_close(base(inputs).logits, expected_logits, atol=0, rtol=0)
    handle.restore()
    other = model(layers, hidden, intermediate, name="Qwen/Qwen3-4B-Base")
    with pytest.raises(ValueError, match="identity|manifest"):
        if codec:
            codec.load(other, snapshot)
        else:
            qg.load_gates(other, snapshot)


def test_fractional_rank_cutoff_profile_and_historical_mapping():
    baseline = near_open_settings(1024, "cutoff")
    assert baseline["temperature"] == 32
    assert baseline["initial_cutoff"] == 1024 + 32 * __import__("math").log(99)
    positions = torch.linspace(0, 1, 101, dtype=torch.float64)
    profiles = []
    for rank in (8, 1024, 2048, 2560):
        setting = near_open_settings(rank, "cutoff")
        assert setting["temperature"] / rank == 32 / 1024
        profiles.append(
            torch.sigmoid((setting["initial_cutoff"] - positions * rank) / setting["temperature"])
        )
    for profile in profiles[1:]:
        torch.testing.assert_close(profile, profiles[0], rtol=0, atol=1e-15)


def test_manifest_rejects_omissions_truncation_shapes_and_stale_bytes(tmp_path):
    path, original = spec_file(tmp_path, model())
    assert load_spec(path) == original
    mutations = [
        lambda s: s["targets"].pop(),
        lambda s: s["targets"][0].update(rank=3),
        lambda s: s["targets"][0].update(shape=[8, 12]),
        lambda s: s["factors"].pop(next(iter(s["factors"]))),
        lambda s: s["tokenizer"].update(revision="b" * 40),
        lambda s: s.update(files=[r for r in s["files"] if r["role"] != "tokenizer"]),
        lambda s: s.update(files=[r for r in s["files"] if r["role"] != "weights"]),
    ]
    for mutate in mutations:
        spec = copy.deepcopy(original)
        spec.pop("identity_sha256")
        mutate(spec)
        spec["identity_sha256"] = content_digest(spec)
        path.write_text(json.dumps(spec))
        with pytest.raises(ValueError):
            load_spec(path)
    path.write_text(json.dumps(original))
    (tmp_path / "factor").write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity"):
        load_spec(path)


def test_discovery_rejects_wrong_orientation_shared_weights_and_bias():
    base = model()
    base.model.layers[0].mlp.down_proj = torch.nn.Linear(8, 12)
    with pytest.raises(ValueError, match="orientation"):
        discover_targets(base)
    base = model()
    base.model.layers[0].mlp.up_proj.weight = base.model.layers[0].mlp.gate_proj.weight
    with pytest.raises(ValueError, match="share"):
        discover_targets(base)
    base = model()
    base.model.layers[0].mlp.down_proj.bias = torch.nn.Parameter(torch.zeros(7))
    with pytest.raises(ValueError, match="bias"):
        discover_targets(base)


def test_model_plan_keeps_bounded_pilots_and_exact_three_method_coverage(tmp_path):
    from dataclasses import asdict

    from gate_training import RunConfig
    from supervised_campaign import configure_model_plan
    from supervised_tasks import TASKS
    from supervised_training import ExposurePolicy

    path, spec = spec_file(tmp_path, model())
    config = RunConfig(11, 13, 17, 0.3, "cosine", 1, 128, 32)
    base = {
        "identity_sha256": "base",
        "artifact_root": str(tmp_path / "runs"),
        "jobs": [
            {
                "task": t,
                "formulation": "independent",
                "fitting_rows": 1024,
                "run_config": asdict(config),
                "policy": asdict(ExposurePolicy()),
            }
            for t in TASKS
        ],
    }
    execution = {
        "stage": "pilot",
        "devices": [{"host": "bumbershoot2", "uuid": "GPU-fixture"}],
        "jobs": [
            {
                "task": task,
                "formulation": family,
                "microbatch_size": 2,
                "evaluation_batch": 1,
                "learning_rates": [1e-4, 3e-4, 1e-3],
                "device_index": 0,
                "resource_requirements": {"precision": "float32"},
            }
            for task in TASKS
            for family in ("independent", "cutoff", "lora")
        ],
    }
    plan = configure_model_plan(base, path, execution)
    assert len(plan["jobs"]) == 72
    assert len({j["output"] for j in plan["jobs"]}) == 72
    assert all(j["run_config"]["max_steps"] == 4 for j in plan["jobs"])
    assert all(
        j["run_config"]["microbatch_size"] * j["run_config"]["accumulation_steps"] == 128
        for j in plan["jobs"]
    )
    assert plan["model"] == spec["model"]
    for j in plan["jobs"]:
        assert j["policy"]["budget_epochs"] == 0.5
    broken = copy.deepcopy(execution)
    broken["jobs"][0]["learning_rates"].append(0.01)
    with pytest.raises(ValueError, match="three"):
        configure_model_plan(base, path, broken)
    broken = copy.deepcopy(execution)
    broken["jobs"][0]["microbatch_size"] = 3
    with pytest.raises(ValueError, match="divide"):
        configure_model_plan(base, path, broken)
    broken = copy.deepcopy(execution)
    broken["stage"] = "fit"
    with pytest.raises(ValueError, match="one selected"):
        configure_model_plan(base, path, broken)
    for value in (False, True):
        options = copy.deepcopy(execution)
        options["jobs"][0].update(
            verify_portable_replay=value,
            fitting_diagnostic_limit=128,
            gradient_checkpointing=value,
        )
        configured = configure_model_plan(base, path, options)
        assert configured["jobs"][0]["verify_portable_replay"] is value
        assert configured["jobs"][0]["fitting_diagnostic_limit"] == 128
        assert configured["jobs"][0]["run_config"]["gradient_checkpointing"] is value
    for field, value, message in (
        ("verify_portable_replay", "false", "boolean"),
        ("gradient_checkpointing", "true", "boolean"),
        ("fitting_diagnostic_limit", 0, "positive integer"),
        ("fitting_diagnostic_limit", True, "positive integer"),
    ):
        broken = copy.deepcopy(execution)
        broken["jobs"][0][field] = value
        with pytest.raises(ValueError, match=message):
            configure_model_plan(base, path, broken)
    broken = copy.deepcopy(execution)
    broken["stage"] = "qualify"
    broken["jobs"][0]["verify_portable_replay"] = False
    with pytest.raises(ValueError, match="enabled for qualification"):
        configure_model_plan(base, path, broken)


def test_loader_binds_actual_cache_files_and_resolved_architecture(tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import hub

    base = model()
    path, _ = spec_file(tmp_path, base)
    spec = load_spec(path)
    snapshot = Path(spec["files"][0]["path"]).parent
    cache_calls = []

    def cached(name, filename, **options):
        cache_calls.append((name, options))
        return str(snapshot / filename)

    monkeypatch.setattr(hub, "cached_file", cached)
    from types import SimpleNamespace

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: copy.deepcopy(base)
    )
    loaded, tokenizer = qg.load_pretrained(spec=spec)
    assert tokenizer._nyu_model_identity == spec["tokenizer"]
    assert discover_targets(loaded) == spec["targets"]
    assert all(c[1]["cache_dir"] == str(snapshot.parents[2]) for c in cache_calls)
    monkeypatch.setattr(hub, "cached_file", lambda *a, **kw: str(tmp_path / "other" / a[1]))
    with pytest.raises(ValueError, match="cache files"):
        qg.load_pretrained(spec=spec)
