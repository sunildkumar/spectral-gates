"""Test Qwen spectral-gate configuration, numerical fidelity, and model restoration.

CPU fixtures cover target validation, frozen-backbone optimization, checkpoint
loading, factor reuse, and cleanup after failures. A small randomly initialized
Qwen3 model exercises attention masks and padding; pretrained loaders and device
transfers are replaced with CPU stand-ins when testing the command line.
"""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

import qwen_gates as qg
from spectral_gating import SpectralLinear


class TinyModel(nn.Module):
    """Two-layer MLP model with Qwen projection paths for target and checkpoint tests.

    Omits attention; test_real_random_qwen_masking_padding_and_factorized_logits
    covers the causal-attention model.
    """

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            model_type="qwen3",
            _name_or_path=qg.MODEL,
            _commit_hash=qg.REVISION,
        )
        self.embedding = nn.Embedding(11, 4)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList()
        for _ in range(2):
            layer = nn.Module()
            layer.mlp = nn.Module()
            layer.mlp.gate_proj = nn.Linear(4, 7, bias=False)
            layer.mlp.up_proj = nn.Linear(4, 7, bias=False)
            layer.mlp.down_proj = nn.Linear(7, 4, bias=True)
            self.model.layers.append(layer)
        self.lm_head = nn.Linear(4, 11, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        hidden = self.embedding(input_ids)
        for layer in self.model.layers:
            hidden = hidden + layer.mlp.down_proj(
                torch.nn.functional.silu(layer.mlp.gate_proj(hidden)) * layer.mlp.up_proj(hidden)
            )
        return SimpleNamespace(logits=self.lm_head(hidden))


def targets():
    return [
        qg.GateTarget(0, "gate_proj", "independent", initial_gates=0.9),
        qg.GateTarget(1, "down_proj", "cutoff", initial_cutoff=3.5, temperature=0.5),
    ]


def test_inactive_handles_release_replaced_factor_modules():
    import gc
    import weakref

    model = TinyModel()
    handle = qg.apply_gates(model, targets())
    references = [weakref.ref(m) for m in handle.gated_modules().values()]
    originals = dict(handle.originals)
    handle.restore()
    gc.collect()
    assert all(ref() is None for ref in references)
    assert all(model.get_submodule(path) is original for path, original in originals.items())
    handle.restore()


def snapshot(model):
    return {
        "modules": dict(model.named_modules()),
        "state": {name: tensor.clone() for name, tensor in model.state_dict().items()},
        "flags": {name: p.requires_grad for name, p in model.named_parameters()},
        "modes": {name: m.training for name, m in model.named_modules()},
    }


def assert_unchanged(model, before):
    assert dict(model.named_modules()) == before["modules"]
    assert {name: p.requires_grad for name, p in model.named_parameters()} == before["flags"]
    assert {name: m.training for name, m in model.named_modules()} == before["modes"]
    assert model.state_dict().keys() == before["state"].keys()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, before["state"][name]), name


@pytest.mark.parametrize("selection", [targets()[:1], targets(), targets()[::-1]])
def test_resolution_replacement_manifest_and_restoration(selection):
    model = TinyModel()
    model.embedding.weight.requires_grad_(False)
    model.model.layers[0].eval()
    before = snapshot(model)
    paths = [f"model.layers.{t.layer}.mlp.{t.projection}" for t in selection]
    assert [entry.module_path for entry in qg.resolve_targets(model, selection)] == paths
    with patch.object(torch.linalg, "svd", wraps=torch.linalg.svd) as svd:
        handle = qg.apply_gates(model, selection)
    assert svd.call_count == len(paths)
    assert handle.module_paths == paths
    assert set(handle.gated_modules()) == set(paths)
    assert all(
        not parameter.requires_grad
        for original in handle.originals.values()
        for parameter in original.parameters()
    )
    for path, module in before["modules"].items():
        if path not in paths:
            assert model.get_submodule(path) is module
    manifest = json.loads(json.dumps(handle.manifest))
    assert manifest["model_revision"] == qg.REVISION
    assert manifest["tokenizer_revision"] == qg.REVISION
    assert manifest["trainable_gate_parameters"] == sum(
        p.numel() for _, p in handle.gate_parameters()
    )
    for entry, target in zip(manifest["targets"], selection, strict=True):
        expected = dict(target.__dict__)
        if expected["cutoff_bound"] is None:
            expected.pop("cutoff_bound")
        expected.pop("gate_bounds")  # Legacy manifests have no projected bounds field.
        assert entry["target"] == expected
        assert entry["module_path"] in paths
        assert entry["shape"] == list(before["modules"][entry["module_path"]].weight.shape)
        assert entry["provenance"]["relative_error"] <= 1e-5
        assert set(entry["provenance"]["factor_sha256"]) == {"U", "s", "Vh", "bias"}
    assert handle.restore() is model
    assert handle.restore() is model
    assert_unchanged(model, before)
    with pytest.raises(RuntimeError, match="restored"):
        handle.checkpoint()


@pytest.mark.parametrize(
    "selection,error",
    [
        ([], "no targets"),
        ([targets()[0], targets()[0]], "Duplicate"),
        ([qg.GateTarget(0, "q_proj", "independent", 0.9)], "Unsupported"),
        ([qg.GateTarget(2, "gate_proj", "independent", 0.9)], "out of range"),
        ([qg.GateTarget(-1, "gate_proj", "independent", 0.9)], "out of range"),
        ([qg.GateTarget(True, "gate_proj", "independent", 0.9)], "integer"),
        ([qg.GateTarget(0.5, "gate_proj", "independent", 0.9)], "integer"),
        ([qg.GateTarget(0, "gate_proj", "unknown")], "Unknown formulation"),
        ([qg.GateTarget(0, "gate_proj", "independent")], "initial_gates"),
        ([qg.GateTarget(0, "gate_proj", "independent", 1.0)], "inside"),
        ([qg.GateTarget(0, "gate_proj", "independent", 1.0 - 1e-12)], "inside"),
        ([qg.GateTarget(0, "gate_proj", "independent", 0.9, temperature=1.0)], "only"),
        ([qg.GateTarget(0, "gate_proj", "cutoff", 0.5, 2.0, 1.0)], "only"),
        (
            [qg.GateTarget(0, "gate_proj", "cutoff", initial_cutoff=5.0, temperature=1.0)],
            "interior",
        ),
        ([qg.GateTarget(0, "gate_proj", "cutoff", initial_cutoff=2.0, temperature=0)], "positive"),
        (
            [qg.GateTarget(0, "gate_proj", "cutoff", initial_cutoff=2.0, temperature=1e-50)],
            "positive",
        ),
        (
            [qg.GateTarget(0, "gate_proj", "cutoff", initial_cutoff=float("nan"), temperature=1)],
            "finite",
        ),
    ],
)
def test_invalid_config_fails_before_svd_or_mutation(selection, error):
    model = TinyModel()
    before = snapshot(model)
    # Invalid second-target settings must also be caught before the first SVD.
    if selection and selection[0].layer != 0:
        selection = [targets()[0], *selection]
    with (
        patch.object(qg, "decompose", side_effect=AssertionError("must not decompose")),
        pytest.raises(ValueError, match=error),
    ):
        qg.apply_gates(model, selection)
    assert_unchanged(model, before)


def test_rejects_non_linear_and_shared_weight_targets():
    model = TinyModel()
    model.model.layers[0].mlp.gate_proj = nn.Identity()
    with pytest.raises(TypeError, match="not an nn.Linear"):
        qg.resolve_targets(model, targets())
    model = TinyModel()
    model.model.layers[0].mlp.up_proj.weight = model.model.layers[0].mlp.gate_proj.weight
    with pytest.raises(ValueError, match="Overlapping"):
        qg.resolve_targets(model, [targets()[0], qg.GateTarget(0, "up_proj", "independent", 0.8)])


@pytest.mark.parametrize(
    "field,value", [("model_type", "llama"), ("_name_or_path", "other"), ("_commit_hash", "0" * 40)]
)
def test_rejects_actual_base_identity_mismatch(field, value):
    model = TinyModel()
    setattr(model.config, field, value)
    with pytest.raises(ValueError, match="identity/revision"):
        qg.apply_gates(model, targets())


def test_requires_fp32_whole_model_and_immutable_revision():
    model = TinyModel()
    model.embedding.to(torch.float64)
    with pytest.raises(ValueError, match="FP32"):
        qg.apply_gates(model, targets())
    with pytest.raises(ValueError, match="immutable"):
        qg.apply_gates(TinyModel(), targets(), model_revision="main")
    model = TinyModel()
    model.register_buffer("extra", torch.zeros(1, dtype=torch.float16))
    with pytest.raises(ValueError, match="FP32"):
        qg.apply_gates(model, targets())


def test_rejects_second_integration_without_touching_first():
    model = TinyModel()
    handle = qg.apply_gates(model, targets()[:1])
    before = snapshot(model)
    with pytest.raises(ValueError, match="overlapping"):
        qg.apply_gates(model, targets()[1:])
    assert_unchanged(model, before)
    handle.restore()


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_backward_and_optimizer_update_only_declared_gates(formulation):
    torch.manual_seed(12)
    model = TinyModel()
    target = targets()[0] if formulation == "independent" else targets()[1]
    handle = qg.apply_gates(model, [target])
    before = {name: t.clone() for name, t in model.state_dict().items()}
    gates = dict(handle.gate_parameters())
    assert set(gates) == {f"{handle.module_paths[0]}.gate_logits"}
    assert {n for n, p in model.named_parameters() if p.requires_grad} == set(gates)
    loss = model(torch.tensor([[1, 2, 3], [4, 5, 6]])).logits.square().mean()
    loss.backward()
    for name, parameter in model.named_parameters():
        if name in gates:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
        else:
            assert parameter.grad is None
    torch.optim.Adam(gates.values(), lr=0.01).step()
    for name, tensor in model.state_dict().items():
        if name in gates:
            assert not torch.equal(tensor, before[name])
        else:
            assert torch.equal(tensor, before[name]), name


@pytest.mark.parametrize("failure", ["decompose", "construct", "install"])
def test_failure_preserves_originals_and_trainability(failure, monkeypatch):
    model = TinyModel()
    model.embedding.weight.requires_grad_(False)
    model.model.layers[0].eval()
    before = snapshot(model)
    name = {"decompose": "decompose", "construct": "from_factors", "install": "_replace_module"}[
        failure
    ]
    owner = SpectralLinear if failure == "construct" else qg
    real = getattr(owner, name)
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, fail_second)
    with pytest.raises(RuntimeError, match="injected"):
        qg.apply_gates(model, targets())
    assert_unchanged(model, before)


def test_checkpoint_round_trip_no_svd_and_independent_snapshot(tmp_path, monkeypatch):
    torch.manual_seed(3)
    base = TinyModel()
    fresh = deepcopy(base)
    handle = qg.apply_gates(base, targets())
    for _, parameter in handle.gate_parameters():
        with torch.no_grad():
            parameter.add_(0.3)
    inputs = torch.tensor([[1, 2, 3], [0, 4, 5]])
    expected = base(inputs).logits.detach()
    checkpoint = handle.checkpoint()
    frozen_snapshot = deepcopy(checkpoint)
    for _, parameter in handle.gate_parameters():
        with torch.no_grad():
            parameter.add_(0.7)
    assert checkpoint["manifest"] == frozen_snapshot["manifest"]
    for path in checkpoint["targets"]:
        assert torch.equal(
            checkpoint["targets"][path]["state_dict"]["gate_logits"],
            frozen_snapshot["targets"][path]["state_dict"]["gate_logits"],
        )
    path = tmp_path / "gates.pt"
    torch.save(checkpoint, path)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    before = snapshot(fresh)
    monkeypatch.setattr(torch.linalg, "svd", lambda *a, **kw: pytest.fail("unexpected SVD"))
    restored = qg.load_gates(fresh, saved)
    torch.testing.assert_close(fresh(inputs).logits, expected, rtol=0, atol=0)
    restored.restore()
    assert_unchanged(fresh, before)


@pytest.mark.parametrize(
    "corruption",
    [
        "revision",
        "identity",
        "paths",
        "shape",
        "factor",
        "base",
        "formulation",
        "count",
        "temperature",
        "metadata",
        "bias",
    ],
)
def test_checkpoint_validation_is_atomic(corruption):
    torch.manual_seed(1)
    base = TinyModel()
    fresh = deepcopy(base)
    handle = qg.apply_gates(base, targets())
    saved = handle.checkpoint()
    first, second = handle.module_paths
    if corruption == "revision":
        saved["manifest"]["model_revision"] = "0" * 40
    elif corruption == "identity":
        saved["manifest"]["model"] = "wrong-model"
    elif corruption == "paths":
        saved["manifest"]["module_paths"].reverse()
    elif corruption == "shape":
        saved["targets"][second]["state_dict"]["U"] = torch.zeros(2, 2)
    elif corruption == "factor":
        saved["targets"][second]["state_dict"]["s"][0] += 1
    elif corruption == "base":
        with torch.no_grad():
            fresh.get_submodule(second).weight.add_(0.01)
    elif corruption == "formulation":
        saved["targets"][first]["formulation"] = "cutoff"
    elif corruption == "count":
        saved["manifest"]["trainable_gate_parameters"] += 1
    elif corruption == "temperature":
        saved["targets"][second]["state_dict"]["temperature"] *= 2
    elif corruption == "metadata":
        saved["manifest"]["targets"][1]["shape"] = [1, 2]
    elif corruption == "bias":
        saved["targets"][second]["state_dict"].pop("bias")
    before = snapshot(fresh)
    with pytest.raises(ValueError):
        qg.load_gates(fresh, saved)
    assert_unchanged(fresh, before)


def test_recovery_reuses_and_explicitly_scales_saved_factors_without_svd(monkeypatch):
    torch.manual_seed(4)
    base = TinyModel()
    fresh = deepcopy(base)
    handle = qg.apply_gates(base, targets()[:1])
    artifact = handle.factor_artifacts()
    path = handle.module_paths[0]
    scaled = qg.scale_factor_artifact(artifact[path], 2.0)
    assert torch.equal(scaled["state_dict"]["s"], 2 * artifact[path]["state_dict"]["s"])
    assert scaled["provenance"]["spectrum_scale"] == 2
    inputs = torch.tensor([[1, 2, 3]])
    handle.restore()
    expected = base(inputs).logits
    monkeypatch.setattr(torch.linalg, "svd", lambda *a, **kw: pytest.fail("unexpected SVD"))
    student = qg.apply_gates(
        fresh, [qg.GateTarget(0, "gate_proj", "independent", 0.5)], factor_artifacts={path: scaled}
    )
    torch.testing.assert_close(fresh(inputs).logits, expected, atol=1e-6, rtol=1e-5)
    restored_base = deepcopy(base)
    qg.load_gates(restored_base, student.checkpoint())
    torch.testing.assert_close(restored_base(inputs).logits, fresh(inputs).logits, atol=0, rtol=0)
    assert student.manifest["targets"][0]["provenance"]["spectrum_scale"] == 2


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_all_open_actual_forward_and_exception_cleanup(formulation):
    layer = nn.Linear(5, 3, dtype=torch.float64)
    options = (
        {"initial_gates": 0.7}
        if formulation == "independent"
        else {"initial_cutoff": 2.0, "temperature": 0.7}
    )
    module = SpectralLinear.from_linear(layer, formulation=formulation, **options)
    inputs = torch.randn(2, 4, 5, dtype=torch.float64)
    saved = deepcopy(module.state_dict())
    with pytest.raises(RuntimeError, match="intentional"), module.all_open():
        assert torch.equal(module.gates, torch.ones(3, dtype=torch.float64))
        torch.testing.assert_close(module(inputs), layer(inputs))
        with pytest.raises(RuntimeError, match="already active"), module.all_open():
            pass
        raise RuntimeError("intentional")
    assert not module._all_open
    for name, value in module.state_dict().items():
        assert torch.equal(value, saved[name])


@pytest.mark.parametrize("failing_pass", ["reference", "gated"])
def test_diagnostic_restores_hooks_modes_modules_and_gate_state_on_error(failing_pass, monkeypatch):
    model = TinyModel()
    model.model.layers[0].eval()
    handle = qg.apply_gates(model, targets())
    before = snapshot(model)
    real_forward = model.forward

    def forward(*args, **kwargs):
        is_gated = isinstance(model.model.layers[0].mlp.gate_proj, SpectralLinear)
        if is_gated == (failing_pass == "gated"):
            raise RuntimeError("intentional forward failure")
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward", forward)
    with pytest.raises(RuntimeError, match="intentional"):
        qg.verify_all_open(handle, torch.tensor([[1, 2, 3]]))
    assert_unchanged(model, before)
    for module in [*model.modules(), *handle.originals.values()]:
        assert not module._forward_hooks
        assert not getattr(module, "_all_open", False)


def test_real_random_qwen_masking_padding_and_factorized_logits():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=17,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    config._name_or_path = qg.MODEL
    config._commit_hash = qg.REVISION
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).float().eval()
    right = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]])
    left = torch.tensor([[0, 0, 1, 2, 3], [4, 5, 6, 7, 8]])
    handle = qg.apply_gates(model, targets())
    for inputs, mask in [(right[:, :3], None), (right, right != 0), (left, left != 0)]:
        report = qg.verify_all_open(handle, inputs, mask)
        assert report["passed"], report
        assert report["valid_logits"]["passed"]
        for entry in report["per_target"].values():
            assert entry["valid_layer_output"]["passed"]
    # Demonstrate that masking is actually applied: changing masked token IDs
    # leaves valid logits unchanged; exposing those changed tokens does not.
    with (
        handle.gated_modules()[handle.module_paths[0]].all_open(),
        handle.gated_modules()[handle.module_paths[1]].all_open(),
    ):
        mask = left != 0
        changed = left.clone()
        changed[~mask] = 9
        logits = model(left, attention_mask=mask).logits
        changed_logits = model(changed, attention_mask=mask).logits
        torch.testing.assert_close(logits[mask], changed_logits[mask], atol=1e-6, rtol=1e-5)
        exposed = model(changed, attention_mask=torch.ones_like(mask)).logits
        assert (logits[mask] - exposed[mask]).abs().max() > 1e-6
    # Both gate families participate in real transformer backpropagation.
    before = {name: value.clone() for name, value in model.state_dict().items()}
    model(right, attention_mask=right != 0).logits.square().mean().backward()
    optimizer = torch.optim.Adam([p for _, p in handle.gate_parameters()], lr=0.01)
    for _, parameter in handle.gate_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    optimizer.step()
    names = {name for name, _ in handle.gate_parameters()}
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]) == (name not in names), name


def test_config_json(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"targets": [t.__dict__ for t in targets()]}))
    assert qg.load_config(path) == targets()
    path.write_text('{"targets": [{}]}')
    with pytest.raises(ValueError, match="Invalid target"):
        qg.load_config(path)


def test_cli_refuses_pretrained_access_without_explicit_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected CUDA query"))
    with pytest.raises(SystemExit):
        qg.main(
            ["--config", str(tmp_path / "absent.json"), "--output", str(tmp_path / "report.json")]
        )
    assert not (tmp_path / "report.json").exists()


def test_invalid_later_initialization_precedes_any_decomposition(monkeypatch):
    model = TinyModel()
    before = snapshot(model)
    monkeypatch.setattr(qg, "decompose", lambda *a: pytest.fail("unexpected SVD"))
    with pytest.raises(ValueError, match="temperature"):
        qg.apply_gates(
            model,
            [
                targets()[0],
                qg.GateTarget(1, "down_proj", "cutoff", initial_cutoff=2.0, temperature=-1.0),
            ],
        )
    assert_unchanged(model, before)


def test_svd_guard_rejects_nonfinite_and_bad_reconstruction(monkeypatch):
    with pytest.raises(ValueError, match="finite FP32"):
        qg.decompose(torch.tensor([[float("nan")]]))
    weight = torch.eye(3)
    monkeypatch.setattr(
        torch.linalg, "svd", lambda *a, **kw: (weight, torch.full((3,), 2.0), weight)
    )
    with pytest.raises(RuntimeError, match="reconstruction error"):
        qg.decompose(weight)


def test_load_construction_failure_preserves_fresh_base(monkeypatch):
    base = TinyModel()
    fresh = deepcopy(base)
    checkpoint = qg.apply_gates(base, targets()).checkpoint()
    before = snapshot(fresh)
    real = SpectralLinear.from_checkpoint
    calls = 0

    def fail_second(envelope):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("invalid second envelope")
        return real(envelope)

    monkeypatch.setattr(SpectralLinear, "from_checkpoint", fail_second)
    with pytest.raises(RuntimeError, match="second envelope"):
        qg.load_gates(fresh, checkpoint)
    assert_unchanged(fresh, before)


@pytest.mark.parametrize("passes", [True, False])
def test_pretrained_command_contract_using_only_cpu_mocks(tmp_path, monkeypatch, passes):
    """Check CLI loading options, JSON reports, failure exits, and restoration with CPU mocks."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import hub

    model = TinyModel().eval()
    before = snapshot(model)
    calls = []

    def load_model(name, **kwargs):
        calls.append((name, kwargs))
        return model

    def cached_config(name, filename, **kwargs):
        calls.append((name, kwargs))
        return f"/cache/models--Qwen/snapshots/{qg.REVISION}/{filename}"

    class Batch(SimpleNamespace):
        def to(self, device):
            assert device == "cuda:0"  # Device transfer is mocked, tensors stay on CPU.
            return self

    class Tokenizer:
        eos_token = "<eos>"
        padding_side = "right"

        def __call__(self, text, **kwargs):
            if isinstance(text, str):
                ids = torch.tensor([[1, 2, 3]])
            elif self.padding_side == "right":
                ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
            else:
                ids = torch.tensor([[0, 1, 2], [3, 4, 5]])
            return Batch(input_ids=ids, attention_mask=ids != 0)

    def load_tokenizer(name, **kwargs):
        calls.append((name, kwargs))
        return Tokenizer()

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(hub, "cached_file", cached_config)
    monkeypatch.setattr(model, "to", lambda device: model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected CUDA query"))
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda value: None)
    # Restore numerical flags and environment after testing the CLI.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not passes:
        real_verify = qg.verify_all_open

        def failed(*args, **kwargs):
            report = real_verify(*args, **kwargs)
            report["passed"] = False
            return report

        monkeypatch.setattr(qg, "verify_all_open", failed)
    config = tmp_path / "config.json"
    output = tmp_path / "report.json"
    config.write_text(json.dumps({"targets": [t.__dict__ for t in targets()]}))
    args = ["--config", str(config), "--output", str(output), "--allow-pretrained-cuda"]
    if passes:
        qg.main(args)
    else:
        with pytest.raises(SystemExit, match="failed declared tolerances"):
            qg.main(args)
    assert_unchanged(model, before)
    report = json.loads(output.read_text())
    assert report["passed"] == passes
    assert report["numerical_settings"]["dtype"] == "float32"
    assert set(report["cases"]) == {"ordinary", "left_padding", "right_padding"}
    assert all(
        "input_ids" in case and "attention_mask" in case for case in report["cases"].values()
    )
    assert len(calls) == 4
    for name, kwargs in calls:
        assert name == qg.MODEL
        assert kwargs["local_files_only"] is True
        assert kwargs["revision"] == qg.REVISION
