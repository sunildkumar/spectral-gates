import ast
import os
from pathlib import Path

import pytest

SOURCE = Path(__file__).with_name("analyze_transfer_gates.py")
if not SOURCE.is_file():
    SOURCE = Path(__file__).resolve().parents[1] / "analyze_transfer_gates.py"
TREE = ast.parse(SOURCE.read_text())
HELPER = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "selected_step")
NAMESPACE = {}
exec(compile(ast.Module(body=[HELPER], type_ignores=[]), str(SOURCE), "exec"), NAMESPACE)  # noqa: S102
selected_step = NAMESPACE["selected_step"]


@pytest.mark.parametrize("step", [0, 54, 144])
@pytest.mark.parametrize("kind", ["native", "linked"])
def test_original_selected_step_retained_without_mutation(step, kind):
    import copy

    job = {"source": "fever", "family": "independent"}
    if kind == "native":
        job["registry_entry"] = {"selection": {"step": step}}
    else:
        job["linked_firstfit"] = {
            "kind": "linked_firstfit",
            "original_selection": {"step": step},
        }
    original = copy.deepcopy(job)
    assert selected_step(job) == step
    assert job == original
    assert ("registry_entry" in job) == (kind == "native")


@pytest.mark.parametrize("step", [-1, True, 1.0, "54", None])
@pytest.mark.parametrize("kind", ["registry_entry", "linked_firstfit"])
def test_invalid_selection_rejected(step, kind):
    job = {
        "source": "fever",
        kind: {
            "selection" if kind == "registry_entry" else "original_selection": {"step": step},
            "kind": "linked_firstfit",
        },
    }
    with pytest.raises(ValueError, match="nonnegative integer"):
        selected_step(job)


@pytest.mark.parametrize("job", [{}, {"registry_entry": {}, "linked_firstfit": {}}])
def test_missing_or_conflicting_sources_rejected(job):
    with pytest.raises(ValueError, match="exactly one"):
        selected_step(job)


@pytest.mark.parametrize("kind,source", [("native", "fever"), ("linked_firstfit", "hotpotqa")])
def test_wrong_linked_identity_rejected(kind, source):
    with pytest.raises(ValueError, match="Invalid linked"):
        selected_step(
            {
                "source": source,
                "linked_firstfit": {"kind": kind, "original_selection": {"step": 54}},
            }
        )


def test_missing_original_selection_fails_closed():
    with pytest.raises(KeyError):
        selected_step(
            {
                "source": "fever",
                "linked_firstfit": {
                    "kind": "linked_firstfit",
                    "selection": {"step": 54},
                },
            }
        )


def test_profile_record_uses_selection_resolver():
    analyzer = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "analyze")
    calls = [
        n
        for n in ast.walk(analyzer)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "selected_step"
    ]
    assert len(calls) == 1
    assert ast.unparse(calls[0]) == "selected_step(job)"


@pytest.mark.parametrize("family,step", [("independent", 54), ("cutoff", 54), ("lora", 144)])
def test_real_typed_linked_selection_data_only(family, step):
    import json

    evidence_root = os.environ.get("NYU_4B_EVIDENCE_ROOT")
    if evidence_root is None:
        pytest.skip("NOT VALIDATED: set NYU_4B_EVIDENCE_ROOT to enable native evidence checks")
    root = (
        Path(evidence_root) / "transfer-preparation/4B-linked-firstfit-input-resolution-proposal-r2"
    )
    supplement = json.loads((root / f"{family}-FEVER-linked-supplement.json").read_text())
    job = {
        "source": supplement["task"],
        "family": supplement["method"],
        "linked_firstfit": {
            "kind": "linked_firstfit",
            "original_selection": supplement["original_selection"],
        },
    }
    assert selected_step(job) == step
    assert "registry_entry" not in job
