"""Exercise the real-model regression harness through a tiny CPU checkpoint."""

import argparse
import json

import pytest
import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import make_handle
from test_model_spec import spec_file

import lora_adapters
import qwen_gates as qg
import supervised_campaign
import verify_scaling_regression as regression

pytest.importorskip("peft", reason="The three-method harness uses the qualified PEFT runtime")


@pytest.mark.parametrize("family", ["independent", "cutoff", "lora"])
def test_sampling_and_comparison_uses_portable_resume(tmp_path, monkeypatch, family):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    source = tmp_path / "source"
    source.mkdir()
    (source / "source-manifest.json").write_text(json.dumps({"head": "fixture", "files": {}}))

    manifest_calls = []

    def load(**kwargs):
        model = make_handle().restore()
        model.config.max_position_embeddings = 2048
        manifest_calls.append(kwargs.get("spec"))
        return model, CharacterTokenizer()

    path, _ = spec_file(tmp_path, load()[0])
    monkeypatch.setattr(qg, "load_pretrained", load)
    real_install = lora_adapters.install_lora

    def tiny_lora(m, **kwargs):
        kwargs["require_pinned_shapes"] = False
        return real_install(m, **kwargs)

    monkeypatch.setattr(lora_adapters, "install_lora", tiny_lora)

    def factors(model, root, formulation, **kwargs):
        settings = (
            {"initial_gates": 0.99}
            if formulation == "independent"
            else {"initial_cutoff": 9.0, "temperature": 1.0, "cutoff_bound": 10.0}
        )
        handle = qg.apply_gates(model, [qg.GateTarget(0, "gate_proj", formulation, **settings)])
        path = handle.module_paths[0]
        artifact = tmp_path / f"{formulation}-factor.pt"
        handle.save(artifact)
        return handle, {"sources": {path: {"path": str(artifact)}}}

    monkeypatch.setattr(supervised_campaign, "install_factors", factors)
    for label in ("old", "new"):
        regression.sample(
            argparse.Namespace(
                source=source,
                output=tmp_path / label,
                family=family,
                factors=tmp_path,
                device="cpu",
                model_spec=path if label == "new" else None,
            )
        )
    args = argparse.Namespace(
        old=tmp_path / "old/measurements.pt",
        new=tmp_path / "new/measurements.pt",
        output=tmp_path / "comparison.json",
    )
    regression.compare(args)
    assert json.loads(args.output.read_text())["passed"]
    assert manifest_calls[-1] is not None
    measured = torch.load(args.new, weights_only=True)
    from copy import deepcopy

    for mutate in (
        lambda m: m["resumed"]["counts"].__setitem__(0, 999),
        lambda m: m.update(gradients=[]),
        lambda m: m["selected_reload"].update(loss=torch.tensor([999.0])),
    ):
        corrupted = deepcopy(measured)
        mutate(corrupted)
        torch.save(corrupted, args.new)
        torch.save(corrupted, args.old)
        with pytest.raises((SystemExit, ValueError)):
            regression.compare(args)
