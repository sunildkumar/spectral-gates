"""Verify gate-output reconstruction, concentration weights and the analysis gate."""

import json

import numpy as np
import pytest
import torch

import analyze_transfer_gates as analysis
from spectral_gating import SpectralLinear
from transfer_campaign import content_digest, reference


@pytest.mark.parametrize(
    "family,extended", [("independent", False), ("cutoff", False), ("cutoff", True)]
)
def test_normalized_outputs_equal_actual_spectral_layer(family, extended):
    options = (
        {"initial_gates": 0.8}
        if family == "independent"
        else {"initial_cutoff": 3.0, "temperature": 0.7}
    )
    if extended:
        options["cutoff_bound"] = 12.0
    module = SpectralLinear.from_factors(
        torch.eye(4), torch.ones(4), torch.eye(4), formulation=family, **options
    )
    with torch.no_grad():
        module.gate_logits.add_(0.31)
    assert np.array_equal(
        analysis.normalized_gates(module.checkpoint(), 4),
        module.gates.detach().double().numpy(),
    )


def test_energy_weights_and_no_op_are_explicit():
    initial = np.ones((84, 1024))
    no_op = analysis.energy_profile(initial, initial)
    assert no_op["no_op"]
    assert no_op["squared_change_energy_share"]["layer"] is None
    selected = initial.copy()
    selected[:3] = 0.5
    profile = analysis.energy_profile(selected, initial)
    assert profile["delta_rms"] == pytest.approx(0.5 / np.sqrt(28))
    assert profile["effective_units_by_entropy"]["layer"] == pytest.approx(1)
    assert profile["effective_units_by_entropy"]["projection"] == pytest.approx(3)
    assert profile["effective_units_by_entropy"]["rank_quartile"] == pytest.approx(4)
    assert profile["squared_change_energy_share"]["layer"] == [1] + [0] * 27


def test_tied_ranks_and_undefined_correlations():
    assert analysis.average_ranks([3, 1, 1, 2]).tolist() == [4, 1.5, 1.5, 3]
    assert analysis.correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert analysis.correlation([], []) is None
    assert analysis.correlation([1, 1, 1], [1, 2, 3]) is None


@pytest.mark.parametrize("selected_cells", [128, 192])
def test_no_learned_gate_analysis_before_complete_audit(tmp_path, selected_cells):
    plan = {"schema_version": 1}
    plan["identity_sha256"] = content_digest(plan)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps({"selected_cells": selected_cells, "plan": reference(plan_path), "reports": {}})
    )
    (tmp_path / "artifacts.json").write_text(json.dumps({"summary.json": reference(summary_path)}))
    with pytest.raises(ValueError, match="three verified|Incomplete"):
        analysis.analyze(plan_path, summary_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


# Geometry fixtures describe saved metadata and tiny gate tensors, never a model.
def geometry_fixture(tmp_path, *, layers=36, rank=2560, intermediate=9728, legacy=False):
    model = {
        "name": "Qwen/Qwen3-0.6B-Base" if legacy else "Qwen/Qwen3-4B-Base",
        "revision": "a" * 40,
    }
    targets = [
        {
            "module_path": f"model.layers.{layer}.mlp.{projection}",
            "shape": [rank, intermediate] if projection == "down_proj" else [intermediate, rank],
            "rank": rank,
            "bias": False,
        }
        for layer in range(layers)
        for projection in analysis.PROJECTIONS
    ]
    factors = {
        target["module_path"]: {
            "path": str(tmp_path / "DO-NOT-READ-FACTOR" / (target["module_path"] + ".pt")),
            "sha256": "b" * 64,
        }
        for target in targets
    }
    spec = {
        "schema_version": 1,
        "model": model.copy(),
        "tokenizer": model.copy(),
        "config": {
            "model_type": "qwen3",
            "num_hidden_layers": layers,
            "hidden_size": rank,
            "intermediate_size": intermediate,
        },
        "targets": targets,
        "factors": factors,
        "files": [{"path": str(tmp_path / "DO-NOT-READ-MODEL.safetensors"), "sha256": "c" * 64}],
    }
    plan = {"model": model.copy(), "factor_references": {k: v.copy() for k, v in factors.items()}}
    manifest = tmp_path / "model-manifest.json"
    if not legacy:
        seal_geometry_manifest(plan, spec, manifest)
    return plan, spec, manifest


def seal_geometry_manifest(plan, spec, manifest):
    spec.pop("identity_sha256", None)
    spec["identity_sha256"] = content_digest(spec)
    manifest.write_text(json.dumps(spec))
    plan["model_spec"] = reference(manifest)


def guard_metadata_reads(monkeypatch, permitted):
    original = analysis.checked
    calls = []

    def checked_only_small_files(ref):
        assert ref["path"] in {str(p) for p in permitted}, "Unexpected model/factor read"
        calls.append(ref["path"])
        return original(ref)

    monkeypatch.setattr(analysis, "checked", checked_only_small_files)
    return calls


@pytest.mark.parametrize(
    "legacy,layers,rank,intermediate,count,coordinates",
    [
        (True, 28, 1024, 3072, 84, 86016),
        (False, 28, 2048, 6144, 84, 172032),
        (False, 36, 2560, 9728, 108, 276480),
    ],
)
def test_model_geometry_counts_and_orientation_without_any_blob_read(
    tmp_path, monkeypatch, legacy, layers, rank, intermediate, count, coordinates
):
    plan, spec, manifest = geometry_fixture(
        tmp_path, layers=layers, rank=rank, intermediate=intermediate, legacy=legacy
    )
    if not legacy and rank == 2048:
        plan["model"]["name"] = "Qwen/Qwen3-1.7B-Base"
        spec["model"]["name"] = spec["tokenizer"]["name"] = plan["model"]["name"]
        seal_geometry_manifest(plan, spec, manifest)
    calls = guard_metadata_reads(monkeypatch, [manifest])
    geometry = analysis.target_geometry(plan)
    assert (geometry["layers"], geometry["target_count"], geometry["rank"]) == (layers, count, rank)
    assert geometry["component_count"] == coordinates
    assert geometry["factor_references"] == plan["factor_references"]
    assert [t["module_path"] for t in geometry["targets"]] == [
        t["module_path"] for t in spec["targets"]
    ]
    if legacy:
        assert geometry["model_spec"] is None and calls == []
    else:
        assert calls == [str(manifest)]
        assert [t["shape"] for t in geometry["targets"][:3]] == [
            [intermediate, rank],
            [intermediate, rank],
            [rank, intermediate],
        ]


@pytest.mark.parametrize(
    "mutation",
    [
        "file_hash",
        "canonical_identity",
        "model",
        "tokenizer",
        "layer_bool",
        "layer_zero",
        "missing_target",
        "reordered_target",
        "duplicate_target",
        "orientation",
        "rank",
        "fractional_rank",
        "empty_targets",
        "factor_mismatch",
        "missing_factor_both",
        "extra_factor_both",
        "shape_zero",
        "wrong_model_type",
    ],
)
def test_geometry_rejects_bad_manifest_without_reading_blobs(tmp_path, monkeypatch, mutation):
    plan, spec, manifest = geometry_fixture(tmp_path)
    first = spec["targets"][0]["module_path"]
    if mutation == "model":
        spec["model"]["revision"] = "d" * 40
    elif mutation == "tokenizer":
        spec["tokenizer"]["revision"] = "d" * 40
    elif mutation == "layer_bool":
        spec["config"]["num_hidden_layers"] = True
    elif mutation == "layer_zero":
        spec["config"]["num_hidden_layers"] = 0
    elif mutation == "missing_target":
        spec["targets"].pop()
    elif mutation == "reordered_target":
        spec["targets"][:2] = reversed(spec["targets"][:2])
    elif mutation == "duplicate_target":
        spec["targets"][1] = spec["targets"][0].copy()
    elif mutation == "orientation":
        spec["targets"][0]["shape"].reverse()
    elif mutation == "rank":
        spec["targets"][0]["rank"] -= 1
    elif mutation == "fractional_rank":
        for target in spec["targets"]:
            target["rank"] = float(target["rank"])
    elif mutation == "empty_targets":
        spec["targets"] = []
    elif mutation == "factor_mismatch":
        plan["factor_references"][first]["sha256"] = "e" * 64
    elif mutation == "missing_factor_both":
        spec["factors"].pop(first)
        plan["factor_references"].pop(first)
    elif mutation == "extra_factor_both":
        spec["factors"]["unexpected"] = {"path": "/never-read.pt", "sha256": "e" * 64}
        plan["factor_references"]["unexpected"] = spec["factors"]["unexpected"].copy()
    elif mutation == "shape_zero":
        spec["config"]["hidden_size"] = 0
    elif mutation == "wrong_model_type":
        spec["config"]["model_type"] = "other"
    seal_geometry_manifest(plan, spec, manifest)
    if mutation == "file_hash":
        manifest.write_text(manifest.read_text() + " ")
    if mutation == "canonical_identity":
        spec["identity_sha256"] = "0" * 64
        manifest.write_text(json.dumps(spec))
        plan["model_spec"] = reference(manifest)
    guard_metadata_reads(monkeypatch, [manifest])
    with pytest.raises(ValueError):
        analysis.target_geometry(plan)


def test_legacy_model_without_manifest_is_narrow_and_complete(tmp_path):
    plan, _, _ = geometry_fixture(tmp_path, layers=28, rank=1024, legacy=True)
    plan["model"]["name"] = "Qwen/Qwen3-4B-Base"
    with pytest.raises(ValueError, match="pinned model manifest"):
        analysis.target_geometry(plan)
    plan["model"]["name"] = "Qwen/Qwen3-0.6B-Base"
    plan["factor_references"].pop(next(iter(plan["factor_references"])))
    with pytest.raises(ValueError, match="original-basis references"):
        analysis.target_geometry(plan)


def test_nonquarter_geometry_rejected(tmp_path):
    plan, _, _ = geometry_fixture(tmp_path, layers=2, rank=6, intermediate=12)
    with pytest.raises(ValueError, match="quartiles"):
        analysis.target_geometry(plan)


def tiny_gate_snapshot(spec, family, extended=False):
    envelopes = {}
    for target in spec["targets"]:
        path, rank = target["module_path"], target["rank"]
        state = {"gate_logits": torch.zeros(rank) if family == "independent" else torch.tensor(0.0)}
        if family == "cutoff":
            state["temperature"] = torch.tensor(0.7)
            if extended:
                state["cutoff_bound"] = torch.tensor(1.5 * rank)
        envelopes[path] = {
            "formulation": family,
            "version": 2 if extended else 1,
            "factor_reference": spec["factors"][path].copy(),
            "state_dict": state,
        }
    return {
        "format": "referenced-original-factors",
        "version": 1,
        "manifest": {
            "module_paths": [t["module_path"] for t in spec["targets"]],
            "targets": [dict(t, provenance={"spectrum_scale": 1}) for t in spec["targets"]],
        },
        "targets": envelopes,
    }


@pytest.mark.parametrize(
    "family,extended", [("independent", False), ("cutoff", False), ("cutoff", True)]
)
def test_small_checkpoint_reconstructs_actual_ordered_tensor_geometry(
    tmp_path, monkeypatch, family, extended
):
    plan, spec, _manifest = geometry_fixture(tmp_path, layers=2, rank=8, intermediate=12)
    geometry = analysis.target_geometry(plan)
    snapshot = tiny_gate_snapshot(spec, family, extended)
    checkpoint = tmp_path / "tiny-gates.pt"
    torch.save(snapshot, checkpoint)
    calls = guard_metadata_reads(monkeypatch, [checkpoint])
    actual = analysis.checkpoint_outputs(
        reference(checkpoint), family, plan["factor_references"], geometry
    )
    assert actual.shape == (6, 8) and actual.dtype == np.float64
    if family == "independent":
        assert np.array_equal(actual, np.full((6, 8), 0.5))
    else:
        bound = 12.0 if extended else 9.0
        expected = torch.sigmoid((bound / 2 - torch.arange(1, 9)) / torch.tensor(0.7))
        assert np.array_equal(actual, np.tile(expected.double().numpy(), (6, 1)))
    assert calls == [str(checkpoint)]


@pytest.mark.parametrize(
    "mutation",
    [
        "family",
        "factor",
        "passed_factor_map",
        "missing_module",
        "reordered_module",
        "duplicate_descriptor",
        "missing_descriptor",
        "orientation",
        "scale",
        "vector_rank",
        "dtype",
        "nonfinite",
        "format",
    ],
)
def test_checkpoint_basis_family_and_actual_tensor_guards(tmp_path, monkeypatch, mutation):
    import copy

    plan, spec, _ = geometry_fixture(tmp_path, layers=2, rank=8, intermediate=12)
    geometry = analysis.target_geometry(plan)
    snapshot = tiny_gate_snapshot(spec, "independent")
    first = spec["targets"][0]["module_path"]
    factors = copy.deepcopy(plan["factor_references"])
    if mutation == "family":
        snapshot["targets"][first]["formulation"] = "cutoff"
    elif mutation == "factor":
        snapshot["targets"][first]["factor_reference"]["sha256"] = "d" * 64
    elif mutation == "passed_factor_map":
        factors[first]["sha256"] = "d" * 64
    elif mutation == "missing_module":
        snapshot["targets"].pop(first)
    elif mutation == "reordered_module":
        snapshot["manifest"]["module_paths"][:2] = reversed(
            snapshot["manifest"]["module_paths"][:2]
        )
    elif mutation == "duplicate_descriptor":
        snapshot["manifest"]["targets"].append(copy.deepcopy(snapshot["manifest"]["targets"][0]))
    elif mutation == "missing_descriptor":
        snapshot["manifest"]["targets"].pop()
    elif mutation == "orientation":
        snapshot["manifest"]["targets"][0]["shape"] = [8, 12]
    elif mutation == "scale":
        snapshot["manifest"]["targets"][0]["provenance"]["spectrum_scale"] = 2
    elif mutation == "vector_rank":
        snapshot["targets"][first]["state_dict"]["gate_logits"] = torch.zeros(7)
    elif mutation == "dtype":
        snapshot["targets"][first]["state_dict"]["gate_logits"] = torch.zeros(
            8, dtype=torch.float64
        )
    elif mutation == "nonfinite":
        snapshot["targets"][first]["state_dict"]["gate_logits"][0] = float("nan")
    elif mutation == "format":
        snapshot["format"] = "not-gates"
    checkpoint = tmp_path / "tiny-invalid.pt"
    torch.save(snapshot, checkpoint)
    guard_metadata_reads(monkeypatch, [checkpoint])
    with pytest.raises(ValueError):
        analysis.checkpoint_outputs(reference(checkpoint), "independent", factors, geometry)


@pytest.mark.parametrize("layers,rank", [(28, 1024), (28, 2048), (36, 2560)])
def test_known_layer_projection_quartile_energy_and_no_op(layers, rank):
    initial = np.ones((layers * 3, rank))
    zero = analysis.energy_profile(initial, initial)
    assert zero["no_op"] and zero["delta_rms"] == 0
    assert all(v is None for v in zero["squared_change_energy_share"].values())
    assert all(v is None for v in zero["effective_units_by_entropy"].values())
    changed = initial.copy()
    changed[:3] = 0.5
    one_layer = analysis.energy_profile(changed, initial)
    assert one_layer["delta_rms"] == pytest.approx(0.5 / np.sqrt(layers))
    assert one_layer["squared_change_energy_share"]["layer"] == [1] + [0] * (layers - 1)
    assert one_layer["squared_change_energy_share"]["projection"] == pytest.approx([1 / 3] * 3)
    assert one_layer["squared_change_energy_share"]["rank_quartile"] == [0.25] * 4
    assert one_layer["effective_units_by_entropy"] == pytest.approx(
        {"layer": 1, "projection": 3, "rank_quartile": 4}
    )
    changed = initial.copy()
    changed[::3, : rank // 4] = 0.75
    corner = analysis.energy_profile(changed, initial)
    assert corner["delta_rms"] == pytest.approx(0.25 / np.sqrt(12))
    assert corner["squared_change_energy_share"]["layer"] == pytest.approx([1 / layers] * layers)
    assert corner["squared_change_energy_share"]["projection"] == [1, 0, 0]
    assert corner["squared_change_energy_share"]["rank_quartile"] == [1, 0, 0, 0]
    assert corner["effective_units_by_entropy"]["layer"] == pytest.approx(layers)


@pytest.mark.parametrize("shape", [(5, 8), (6, 6), (6, 0), (0, 8), (2, 3, 8)])
def test_invalid_actual_array_geometry_rejected(shape):
    values = np.ones(shape)
    with pytest.raises(ValueError):
        analysis.energy_profile(values, values)


def test_gate_initial_shape_must_match():
    with pytest.raises(ValueError, match="geometry must match"):
        analysis.energy_profile(np.ones((6, 8)), np.ones((6, 4)))


def test_import_uses_exact_geometry_candidate():
    from pathlib import Path

    expected = Path(__file__).with_name("analyze_transfer_gates.py")
    if not expected.is_file():
        expected = Path(__file__).resolve().parents[1] / "analyze_transfer_gates.py"
    assert Path(analysis.__file__).resolve() == expected.resolve()
