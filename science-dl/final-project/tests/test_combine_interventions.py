"""Check atomic composition, exact saved state and rejection of invalid pairs."""

import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/gates/task-learning"))
from combine_interventions import combine_checkpoints, same_state
from report_composition import compatible
from test_qwen_gates import TinyModel

import qwen_gates as qg

PATHS = ("model.layers.0.mlp.gate_proj", "model.layers.1.mlp.down_proj")


def singles(model, formulation):
    checkpoints = []
    for layer, projection in ((0, "gate_proj"), (1, "down_proj")):
        settings = (
            {"initial_gates": 0.37}
            if formulation == "independent"
            else {"initial_cutoff": 2.3, "temperature": 0.7}
        )
        handle = qg.apply_gates(model, [qg.GateTarget(layer, projection, formulation, **settings)])
        checkpoints.append(handle.checkpoint())
        handle.restore()
    return checkpoints


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_both_saved_interventions_survive_loading_reload_and_removal(formulation, tmp_path):
    model = TinyModel().eval().requires_grad_(False)
    original = deepcopy(model.state_dict())
    checkpoints = singles(model, formulation)
    combined = combine_checkpoints(checkpoints, formulation, PATHS)
    with patch.object(qg, "decompose", side_effect=AssertionError("No new SVD")):
        handle = qg.load_gates(model, combined)
    assert handle.module_paths == list(PATHS)
    assert same_state(combined, handle.checkpoint())
    inputs = torch.tensor([[1, 2, 3]])
    paired_logits = model(inputs).logits.detach()
    remaining = handle.gated_modules()[PATHS[0]]
    removed = handle.gated_modules()[PATHS[1]]
    qg._replace_module(model, PATHS[1], handle.originals[PATHS[1]])
    removal_logits = model(inputs).logits.detach()
    qg._replace_module(model, PATHS[1], removed)
    assert model.get_submodule(PATHS[0]) is remaining
    assert torch.equal(paired_logits, model(inputs).logits)
    handle.save(tmp_path / "pair.pt")
    handle.restore()
    single = qg.load_gates(model, checkpoints[0])
    assert torch.equal(removal_logits, model(inputs).logits)
    single.restore()
    loaded = torch.load(tmp_path / "pair.pt", weights_only=True)
    reloaded = qg.load_gates(model, loaded)
    assert same_state(combined, reloaded.checkpoint())
    assert torch.equal(paired_logits, model(inputs).logits)
    reloaded.restore()
    assert same_state(original, model.state_dict())
    assert not any(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("defect", ["revision", "path", "formulation", "scale"])
def test_rejects_incompatible_pair(defect):
    checkpoints = singles(TinyModel(), "independent")
    second = checkpoints[1]
    if defect == "revision":
        second["manifest"]["model_revision"] = "bad"
    elif defect == "path":
        second["manifest"]["module_paths"] = ["wrong"]
    elif defect == "formulation":
        second["targets"][PATHS[1]]["formulation"] = "cutoff"
    else:
        second["manifest"]["targets"][0]["provenance"]["spectrum_scale"] = 2
    with pytest.raises(ValueError):
        combine_checkpoints(checkpoints, "independent", PATHS)


def test_reference_reuse_requires_matching_scoring_and_runtime():
    reference = json_reference()
    fresh = deepcopy(reference)
    fresh["numerics"]["cuda_visible_devices"] = "0"
    assert compatible(reference, fresh)
    fresh["scoring"]["max_new_tokens"] = 9
    assert not compatible(reference, fresh)
    fresh = deepcopy(reference)
    fresh["software"]["torch"] = "different"
    assert not compatible(reference, fresh)
    fresh = deepcopy(reference)
    fresh["numerics"]["tf32_matmul"] = True
    assert not compatible(reference, fresh)


def json_reference():
    import json

    source = Path(__file__).resolve().parents[1] / (
        "experiments/gates/task-learning/second-matrix/references.json"
    )
    return json.loads(source.read_text())["scores"]["base"]["fitting"]["metadata"]
