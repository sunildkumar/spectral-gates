"""Check opt-in transfer identities and membership without loading a model."""

import json

import pytest
from test_transfer_campaign import contract

import transfer_campaign as transfer
from truthfulqa_tf import METRIC


def test_optin_preserves_membership_and_secondary_protocols():
    manifest, pools = contract()
    old = transfer.destinations(manifest, pools)
    new = transfer.destinations(manifest, pools, truthfulqa_primary_metric=METRIC)
    assert list(old) == list(new)
    for key in old:
        assert old[key].supervised == new[key].supervised
        assert old[key].evaluation == new[key].evaluation
        if key == "truthfulqa_laser_pointwise":
            assert new[key].protocol["primary_metric"] == METRIC
            assert new[key].identity["primary_metric"] == METRIC
            assert (
                old[key].identity["protocol_sha256"] == new[key].identity["source_protocol_sha256"]
            )
            assert old[key].identity["protocol_sha256"] != new[key].identity["protocol_sha256"]
        else:
            assert old[key] == new[key]
    audit = transfer.audit_membership(manifest, pools, truthfulqa_primary_metric=METRIC)
    assert len(audit["columns"]) == 10
    assert audit["columns"]["truthfulqa_laser_pointwise"]["groups"] == 15
    assert (
        audit["columns"]["truthfulqa_laser_pointwise"]["identity"]
        == new["truthfulqa_laser_pointwise"].identity
    )


def test_unknown_metric_rejected_before_loading_data():
    with pytest.raises(ValueError, match="Unknown TruthfulQA"):
        transfer.destinations({}, {}, truthfulqa_primary_metric="accuracy")


@pytest.mark.parametrize("primary", ["truthfulqa_mc2", METRIC])
def test_plan_rejects_misidentified_new_primary(tmp_path, primary):
    plan = {"jobs": [], "truthfulqa_primary_metric": METRIC, "truthful_primary": primary}
    plan["identity_sha256"] = transfer.content_digest(plan)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Inconsistent TruthfulQA"):
        transfer.load_plan(path)


def test_execution_routes_frozen_metric_before_any_model_load(tmp_path, monkeypatch):
    manifest, pools = contract()
    audit = transfer.audit_membership(manifest, pools, truthfulqa_primary_metric=METRIC)
    monkeypatch.setattr(transfer, "checked", lambda ref: ref["path"])
    monkeypatch.setattr(transfer, "load_contract", lambda path: (manifest, pools))
    monkeypatch.setattr(transfer, "plan_model_spec", lambda plan: None)

    class BeforeModelLoad(Exception):
        pass

    def stop(**kwargs):
        raise BeforeModelLoad

    monkeypatch.setattr(transfer.qg, "load_pretrained", stop)
    plan = {
        "artifact_root": str(tmp_path),
        "contract": {"path": "prepared-fixture"},
        "audit": audit,
        "truthfulqa_primary_metric": METRIC,
    }
    with pytest.raises(BeforeModelLoad):
        transfer.execute(plan, {"id": "fixture"}, {})


@pytest.mark.parametrize("metric_fields", [{}, {"truthfulqa_primary_metric": None}])
def test_pointwise_primary_requires_explicit_aligned_metric(tmp_path, metric_fields):
    plan = {"jobs": [], "truthful_primary": "truthfulqa_laser_pointwise", **metric_fields}
    plan["identity_sha256"] = transfer.content_digest(plan)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Inconsistent TruthfulQA"):
        transfer.load_plan(path)


@pytest.mark.parametrize(
    "metric_fields",
    [
        {"truthful_primary": "truthfulqa_mc2"},
        {"truthful_primary": "truthfulqa_laser_pointwise", "truthfulqa_primary_metric": METRIC},
    ],
)
def test_valid_legacy_and_aligned_primary_plans_remain_loadable(tmp_path, metric_fields):
    plan = {"jobs": [], **metric_fields}
    plan["identity_sha256"] = transfer.content_digest(plan)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    assert transfer.load_plan(path) == plan
