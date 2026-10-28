"""Exercise exclusive transfer claims without starting a model or GPU process."""

import json

import pytest

import supplemental_supervised_dispatch as dispatch


def fixture(tmp_path):
    (tmp_path / "console").mkdir()
    worker = {"device": {"host": "host", "uuid": "GPU-test"}, "jobs": ["tail-job"]}
    manifest = {"identity_sha256": "transfer", "original_plan_identity_sha256": "plan"}
    item = {
        "status": "reassigned",
        "operational_transfer": "transfer",
        "execution_device": worker["device"],
        "output": str(tmp_path / "output"),
    }
    path = tmp_path / "queue.json"
    path.write_text(json.dumps({"plan": "plan", "jobs": {"tail-job": item}}))
    return manifest, worker, path


def test_transfer_claim_is_exclusive_and_preserves_other_queue_fields(tmp_path):
    manifest, worker, path = fixture(tmp_path)
    dispatch.transition(tmp_path, "tail-job", manifest, worker, "running")
    claimed = path.read_bytes()
    with pytest.raises(ValueError, match="reserved worker"):
        dispatch.transition(tmp_path, "tail-job", manifest, worker, "running")
    assert path.read_bytes() == claimed
    dispatch.transition(tmp_path, "tail-job", manifest, worker, "completed")
    assert json.loads(path.read_text())["jobs"]["tail-job"]["status"] == "completed"


@pytest.mark.parametrize("existing", ["output", "console/tail-job.txt"])
def test_transfer_refuses_any_existing_job_evidence(tmp_path, existing):
    manifest, worker, path = fixture(tmp_path)
    (tmp_path / existing).touch()
    before = path.read_bytes()
    with pytest.raises(ValueError, match="already has"):
        dispatch.transition(tmp_path, "tail-job", manifest, worker, "running")
    assert path.read_bytes() == before


def test_wrong_transfer_owner_cannot_claim_or_finish(tmp_path):
    manifest, worker, path = fixture(tmp_path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="reserved worker"):
        dispatch.transition(
            tmp_path, "tail-job", manifest | {"identity_sha256": "other"}, worker, "running"
        )
    with pytest.raises(ValueError, match="reserved worker"):
        dispatch.transition(tmp_path, "tail-job", manifest, worker, "completed")
    assert path.read_bytes() == before
