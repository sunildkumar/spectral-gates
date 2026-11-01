"""In-pool replacement admission is mandatory; same-native contexts stay valid."""

import copy
from pathlib import Path

import pytest
from test_campaign_contexts import bind_admission_fixture, map_fixture, sign, write

import summarize_supervised_campaign as r


def replacement_fixture(tmp):
    value, plans = map_fixture(tmp / "declared")
    declared = plans[0]
    row = value["rows"][0]
    actual = copy.deepcopy(declared)
    actual["artifact_root"] = str(tmp / "replacement")
    actual["jobs"] = [actual["jobs"][0]]
    job = actual["jobs"][0]
    job["output"] = str(tmp / "replacement/fit")
    actual_ref = sign(tmp / "replacement/plan.json", actual)
    write(
        tmp / "replacement/queue.json",
        {
            "plan": actual["identity_sha256"],
            "jobs": {job["id"]: {"status": "running", "output": job["output"]}},
        },
    )
    row.update(
        actual_plan=actual_ref,
        actual_identity=actual["identity_sha256"],
        actual_output=job["output"],
    )
    bind_admission_fixture(tmp / "chain", row, declared, actual, job)
    assert job["device"] in declared["devices"]
    return value, row, actual, job


def edit_chain(row, *, raw_edit=None, native_edit=None, retirement_edit=None):
    native = r.read(r.checked(row["native_resource_binding"]))
    view_review = r.read(r.checked(row["resource_binding"]))
    binding = native["jobs"][0]
    view_ref = view_review["jobs"][0]["admission"]
    view = r.read(r.checked(view_ref))
    raw_ref = binding["admission"]
    raw = r.read(r.checked(raw_ref))
    if retirement_edit:
        ref = row["active_FC0_descendant_supersession"]
        retirement = r.read(r.checked(ref))
        retirement_edit(retirement)
        ref = write(Path(ref["path"]), retirement)
        row["active_FC0_descendant_supersession"] = ref
        binding["active_descendant_supersession_receipt"] = ref
        raw["supersession"] = view["supersession"] = ref
    if raw_edit:
        raw_edit(raw, view)
    if native_edit:
        native_edit(binding)
    binding["admission"] = view["raw_admission"] = write(Path(raw_ref["path"]), raw)
    new_view_ref = write(Path(view_ref["path"]), view)
    view_review["jobs"] = [{**binding, "admission": new_view_ref}]
    row["native_resource_binding"] = write(Path(row["native_resource_binding"]["path"]), native)
    row["resource_binding"] = write(Path(row["resource_binding"]["path"]), view_review)


def test_same_native_plan_requires_no_replacement_chain(tmp_path):
    value, _ = map_fixture(tmp_path)
    _, contexts, metadata, _, retired = r.context_map_inputs(write(tmp_path / "map.json", value))
    assert len(contexts) == 24 and retired == []
    assert all(row["verified_admission"] is None for row in metadata.values())


def test_in_pool_replacement_has_verified_chain(tmp_path):
    value, _row, actual, job = replacement_fixture(tmp_path)
    _, contexts, metadata, _, retired = r.context_map_inputs(write(tmp_path / "map.json", value))
    assert len(contexts) == 24 and len(retired) == 1
    assert metadata[job["id"]]["verified_admission"]["retirement_parent_plan"]
    assert metadata[job["id"]]["verified_admission"]["raw"]
    assert contexts[0][1]["identity_sha256"] == actual["identity_sha256"]


@pytest.mark.parametrize(
    "key", ["resource_binding", "native_resource_binding", "active_FC0_descendant_supersession"]
)
def test_missing_replacement_binding_or_retirement_rejects(tmp_path, key):
    value, row, _, _ = replacement_fixture(tmp_path)
    row.pop(key)
    with pytest.raises((ValueError, KeyError)):
        r.context_map_inputs(write(tmp_path / "map.json", value))


@pytest.mark.parametrize("pid", [None, 0, -1, True, 1.5, "123"])
def test_in_pool_invalid_native_pid_rejects_even_if_view_agrees(tmp_path, pid):
    value, row, _, _ = replacement_fixture(tmp_path)
    edit_chain(row, raw_edit=lambda raw, view: (raw.update(pid=pid), view.update(pid=pid)))
    with pytest.raises(ValueError):
        r.context_map_inputs(write(tmp_path / "map.json", value))


def test_in_pool_missing_native_pid_rejects(tmp_path):
    value, row, _, _ = replacement_fixture(tmp_path)
    edit_chain(row, raw_edit=lambda raw, view: (raw.pop("pid"), view.pop("pid")))
    with pytest.raises(ValueError):
        r.context_map_inputs(write(tmp_path / "map.json", value))


@pytest.mark.parametrize(
    "damage",
    [
        "wrong_parent",
        "missing_parent",
        "wrong_retirement_identity",
        "missing_job",
        "not_queued",
        "wrong_old_output",
        "wrong_replacement",
        "other_entry",
        "missing_retirement_file",
    ],
)
def test_in_pool_retirement_must_match_exact_canonical_parent(tmp_path, damage):
    value, row, _, job = replacement_fixture(tmp_path)
    if damage == "wrong_parent":
        edit_chain(
            row,
            native_edit=lambda binding: binding.update(active_descendant_plan=row["declared_plan"]),
        )
    elif damage == "missing_parent":
        edit_chain(row, native_edit=lambda binding: binding.pop("active_descendant_plan"))
    elif damage == "missing_retirement_file":
        Path(row["active_FC0_descendant_supersession"]["path"]).unlink()
    else:

        def change(retirement):
            before, after = retirement["before"], retirement["after"]
            if damage == "wrong_retirement_identity":
                before["plan"] = after["plan"] = "wrong-parent"
            if damage == "missing_job":
                before["jobs"].pop(job["id"])
            if damage == "not_queued":
                before["jobs"][job["id"]]["status"] = "running"
            if damage == "wrong_old_output":
                before["jobs"][job["id"]]["output"] += "-wrong"
            if damage == "wrong_replacement":
                after["jobs"][job["id"]]["replacement_identity"] = "wrong"
            if damage == "other_entry":
                other = next(k for k in after["jobs"] if k != job["id"])
                after["jobs"][other]["status"] = "superseded"

        edit_chain(row, retirement_edit=change)
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        r.context_map_inputs(write(tmp_path / "map.json", value))
