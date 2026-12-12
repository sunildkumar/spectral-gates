"""Check full-rank preparation, immutable file identity and cutoff coordinates."""

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

import prepare_scaling_models as prep
import qwen_gates as qg
from spectral_gating import SpectralLinear


@pytest.mark.parametrize("rank", [1024, 2048, 2560])
def test_cutoff_fractional_profile_and_historical_identity(rank):
    settings = prep.gate_settings(rank, "cutoff")
    reference = prep.gate_settings(1024, "cutoff")
    positions = torch.tensor([0.125, 0.5, 0.875, 1.0], dtype=torch.float64)
    actual = torch.sigmoid(
        (settings["initial_cutoff"] - positions * rank) / settings["temperature"]
    )
    expected = torch.sigmoid(
        (reference["initial_cutoff"] - positions * 1024) / reference["temperature"]
    )
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
    assert actual[-1] == pytest.approx(0.99)
    assert settings["temperature"] / rank == 32 / 1024
    if rank == 1024:
        assert settings["temperature"] == 32


@pytest.mark.parametrize("shape,bias", [([7, 4], False), ([4, 7], True)])
@pytest.mark.parametrize("transpose_wide", [False, True])
def test_checkpoint_codec_full_rank_orientation_and_source_identity(shape, bias, transpose_wide):
    torch.manual_seed(13)
    weight = torch.randn(*shape)
    bias_tensor = torch.randn(shape[0]) if bias else None
    target = {
        "module_path": "model.layers.0.mlp.down_proj"
        if shape[0] < shape[1]
        else "model.layers.0.mlp.up_proj",
        "shape": shape,
        "rank": min(shape),
        "bias": bias,
    }
    record = {"model": {"name": qg.MODEL, "revision": qg.REVISION}}
    checkpoint = prep.checkpoint_for_matrix(
        record, target, weight, bias_tensor, transpose_wide=transpose_wide
    )
    envelope = checkpoint["targets"][target["module_path"]]
    layer = SpectralLinear.from_checkpoint(envelope)
    assert layer.s.numel() == min(shape)
    inputs = torch.randn(2, shape[1])
    with layer.all_open():
        torch.testing.assert_close(
            layer(inputs),
            torch.nn.functional.linear(inputs, weight, bias_tensor),
            rtol=1e-4,
            atol=1e-5,
        )
    provenance = checkpoint["manifest"]["targets"][0]["provenance"]
    assert provenance["source_weight_sha256"] == qg._digest(weight)
    assert provenance["source_bias_sha256"] == qg._digest(bias_tensor)
    assert provenance["spectrum_scale"] == 1
    if transpose_wide and shape[0] < shape[1]:
        assert provenance["input_orientation"].startswith("transpose-wide")
    with pytest.raises(ValueError, match="layout"):
        prep.checkpoint_for_matrix(record, target, weight.T, bias_tensor)


@pytest.mark.parametrize("svd_compute_dtype", ["float32", "float64"])
def test_streamed_all_projection_preparation_and_tamper_rejection(tmp_path, svd_compute_dtype):
    config = {
        "num_hidden_layers": 2,
        "hidden_size": 4,
        "intermediate_size": 7,
        "model_type": "qwen3",
    }
    targets = prep.expected_targets(config)
    tensors = {t["module_path"] + ".weight": torch.randn(*t["shape"]) for t in targets}
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    weight_file = snapshot / "model.safetensors"
    save_file(tensors, weight_file)
    record = {
        "model": {"name": qg.MODEL, "revision": qg.REVISION},
        "config": config,
        "targets": targets,
        "files": [
            {
                "filename": weight_file.name,
                "role": "weights",
                "size": weight_file.stat().st_size,
                "published_lfs_sha256": prep.digest_file(weight_file),
            }
        ],
    }
    files = prep.verify_files(record, snapshot)
    prep.write_json(tmp_path / "download.json", {"snapshot": str(snapshot), "files": files})
    options = {"threads": 1, "device": "cpu", "svd_compute_dtype": svd_compute_dtype}
    prep.prepare_factors(record, tmp_path, limit=1, **options)
    assert not (tmp_path / "model-manifest.json").exists()
    prep.prepare_factors(record, tmp_path, **options)
    manifest = json.loads((tmp_path / "model-manifest.json").read_text())
    identity = manifest.pop("identity_sha256")
    assert prep.content_digest(manifest) == identity
    assert list(manifest["factors"]) == [t["module_path"] for t in targets]
    assert not (tmp_path / "scientific-numerical-acceptance-v2.json").exists()
    for reference in manifest["factors"].values():
        checkpoint = torch.load(reference["path"], weights_only=True)
        entry = checkpoint["manifest"]["targets"][0]
        assert entry["provenance"].get("svd_compute_dtype", "float32") == svd_compute_dtype
        original = tensors[entry["module_path"] + ".weight"]
        layer = SpectralLinear.from_checkpoint(checkpoint["targets"][entry["module_path"]])
        with layer.all_open():
            torch.testing.assert_close(layer.effective_weight(), original, rtol=1e-4, atol=1e-5)
    # A resume cannot relabel existing FP32 factors as FP64-computed, or vice versa.
    with pytest.raises(ValueError, match="identity changed"):
        prep.prepare_factors(
            record,
            tmp_path,
            threads=1,
            device="cpu",
            svd_compute_dtype="float64" if svd_compute_dtype == "float32" else "float32",
        )
    # Existing immutable evidence is checked instead of silently recomputing SVDs.
    first = tmp_path / "original-factors-v1" / (targets[0]["module_path"] + ".json")
    evidence = json.loads(first.read_text())
    evidence["sha256"] = "0" * 64
    first.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="identity changed"):
        prep.prepare_factors(record, tmp_path, **options)


@pytest.mark.parametrize("shape", [(7, 4), (4, 7)])
def test_fp64_svd_computes_double_and_preserves_fp32_codec_identity(shape, monkeypatch):
    weight = torch.randn(*shape)
    before = weight.clone()
    target = {
        "module_path": "model.layers.0.mlp.up_proj",
        "shape": list(shape),
        "rank": min(shape),
        "bias": False,
    }
    record = {"model": {"name": qg.MODEL, "revision": qg.REVISION}}
    actual_svd = torch.linalg.svd
    calls = []

    def observe_svd(value, **kwargs):
        calls.append((value.dtype, value.device.type, kwargs))
        return actual_svd(value, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", observe_svd)
    checkpoint = prep.checkpoint_for_matrix(
        record, target, weight, None, svd_compute_dtype="float64"
    )
    assert calls == [(torch.float64, "cpu", {"full_matrices": False})]
    assert torch.equal(weight, before)
    envelope = checkpoint["targets"][target["module_path"]]
    state = envelope["state_dict"]
    assert all(value.dtype == torch.float32 for value in state.values() if value is not None)
    assert state["s"].numel() == min(shape)
    provenance = checkpoint["manifest"]["targets"][0]["provenance"]
    assert provenance["svd_compute_dtype"] == "float64"
    assert provenance["factor_storage_dtype"] == provenance["dtype"] == "float32"
    assert provenance["spectrum_scale"] == 1
    assert provenance["source_weight_sha256"] == qg._digest(weight)
    assert provenance["factor_sha256"] == qg._factor_digests(state)
    assert provenance["relative_error"] <= qg.SVD_RELATIVE_ERROR_TOLERANCE
    original = torch.nn.Linear(shape[1], shape[0], bias=False)
    original.weight = torch.nn.Parameter(weight, requires_grad=False)
    qg._validate_artifact(original, {"state_dict": state, "provenance": provenance})
    layer = SpectralLinear.from_checkpoint(envelope)
    with layer.all_open():
        torch.testing.assert_close(layer.effective_weight(), weight, rtol=1e-4, atol=1e-5)
    changed_identity = json.loads(json.dumps(checkpoint["manifest"]))
    changed_identity["targets"][0]["provenance"]["svd_compute_dtype"] = "float32"
    assert prep.content_digest(changed_identity) != prep.content_digest(checkpoint["manifest"])


@pytest.mark.parametrize(
    "dtype,device,transpose",
    [
        ("float16", "cpu", False),
        ("float64", "cuda:0", False),
        ("float64", "cpu", True),
    ],
)
def test_fp64_svd_rejects_invalid_settings(dtype, device, transpose):
    with pytest.raises(ValueError):
        prep.validate_svd_settings(dtype, device, transpose)


def test_fp64_svd_retains_original_reconstruction_guard(monkeypatch):
    target = {
        "module_path": "model.layers.0.mlp.up_proj",
        "shape": [3, 2],
        "rank": 2,
        "bias": False,
    }
    record = {"model": {"name": qg.MODEL, "revision": qg.REVISION}}
    weight = torch.ones(3, 2)
    monkeypatch.setattr(
        torch.linalg,
        "svd",
        lambda value, **kwargs: (
            torch.zeros(3, 2, dtype=torch.float64),
            torch.ones(2, dtype=torch.float64),
            torch.eye(2, dtype=torch.float64),
        ),
    )
    with pytest.raises(RuntimeError, match="reconstruction error too high"):
        prep.checkpoint_for_matrix(record, target, weight, None, svd_compute_dtype="float64")
    with pytest.raises(ValueError, match="finite"):
        prep.checkpoint_for_matrix(
            record, target, weight * float("nan"), None, svd_compute_dtype="float64"
        )


def test_hashes_small_git_files_and_rejects_modified_bytes(tmp_path):
    config = tmp_path / "config.json"
    config.write_bytes(b'{"model_type":"qwen3"}')
    blob = hashlib.sha1(
        f"blob {config.stat().st_size}\0".encode() + config.read_bytes()
    ).hexdigest()
    record = {
        "files": [
            {
                "filename": config.name,
                "role": "config",
                "size": config.stat().st_size,
                "git_blob_id": blob,
                "published_lfs_sha256": None,
            }
        ]
    }
    assert prep.verify_files(record, tmp_path)[0]["sha256"] == prep.digest_file(config)
    config.write_bytes(config.read_bytes().replace(b"qwen3", b"qwenX"))
    with pytest.raises(ValueError, match="Git blob"):
        prep.verify_files(record, tmp_path)


def test_storage_uses_complete_rank_and_architecture():
    config = {
        "num_hidden_layers": 2,
        "hidden_size": 4,
        "intermediate_size": 7,
        "model_type": "qwen3",
    }
    estimate = prep.storage_estimate(config, 1024)
    assert estimate["fp32_factor_tensor_bytes"] == 2 * 3 * 4 * 4 * (7 + 4 + 1)
    assert estimate["persistent_bytes_with_5pct_factor_serialization_margin"] > 1024


def test_actual_qwen_numerical_controls_keep_acceptance_separate():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from qualify_scaling_numerics import acceptance_summary
    from task_learning import measure_fidelity

    config = Qwen3Config(
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
    )
    config._name_or_path = qg.MODEL
    config._commit_hash = qg.REVISION
    config._attn_implementation = "eager"
    torch.manual_seed(11)
    model = Qwen3ForCausalLM(config).float().eval()
    handle = qg.apply_gates(
        model,
        [
            qg.GateTarget(layer, projection, "independent", initial_gates=0.99)
            for layer in range(2)
            for projection in prep.PROJECTIONS
        ],
    )
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [1, 2, 0, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]),
        "labels": torch.tensor([[-100, -100, 3, 4], [-100, 2, -100, -100]]),
        "example_ids": ["qa-long", "qa-short"],
        "answer_lengths": [2, 1],
        "prompt_lengths": [2, 1],
    }
    raw = measure_fidelity(handle, [batch])
    summary = acceptance_summary(raw)
    assert summary["checks"]["source_repeat_exact"]
    assert summary["numerical_floor_checks_passed"]
    assert summary["accepted_roundoff"] is False
    # A strict discrepancy remains visible even when other measured controls pass.
    raw["passed"] = False
    assert acceptance_summary(raw)["strict_passed"] is False
    assert raw["cases"][0]["example_ids"] == batch["example_ids"]
    handle.restore()
