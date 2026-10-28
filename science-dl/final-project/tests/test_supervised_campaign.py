"""Exercise the real task-envelope/trainer boundary and campaign isolation.

Small random Qwen fixtures score real MC2 candidates and pointwise statements,
then train, select and resume with partial accumulation windows. These tests
require neither pretrained weights nor GPUs or benchmark files.
"""

import copy
import json
import shutil
from dataclasses import asdict, replace

import pytest
import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import Capture, config, gate_vector, make_handle
from test_supervised_tasks import fixture_pools

import supervised_campaign as campaign
import supervised_tasks as st
from gate_training import GateTrainer
from summarize_supervised_campaign import audit_selection
from supervised_training import ExposurePolicy


def data():
    pools, historical = fixture_pools()
    manifest = st.make_contract(pools, {}, historical, 22)
    fit = st.task_data(manifest, pools, "truthfulqa", "fitting")
    selection = st.task_data(manifest, pools, "truthfulqa", "selection_validation")
    # Two whole questions expand to six pointwise rows; updates contain 4 then 2.
    groups = {r["group_id"] for r in fit.evaluation[:2]}
    fit = replace(fit, supervised=[r for r in fit.supervised if r["group_id"] in groups])
    group = selection.evaluation[0]["group_id"]
    selection = replace(
        selection,
        evaluation=selection.evaluation[:1],
        supervised=[r for r in selection.supervised if r["group_id"] == group],
    )
    return fit, selection


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_actual_truthful_envelope_partial_windows_reload_and_resume(tmp_path, formulation):
    fit, selection = data()
    tokenizer = CharacterTokenizer()
    cfg = config(
        max_steps=3, save_steps=1, microbatch_size=2, accumulation_steps=2, optimizer="adam"
    )
    policy = ExposurePolicy(patience_epochs=10)

    def build(path, capture=None, selection_data=selection):
        handle = make_handle(formulation)
        handle.model.config.max_position_embeddings = 2048
        source = tmp_path / "original-factor.pt"
        if not source.exists():
            handle.save(source)
        codec = campaign.ReferencedFactors([(handle.module_paths[0], source)])
        task = campaign.build_task(
            fit, selection_data, tokenizer, path.parent / f"{path.name}.jsonl", batch_size=2
        )
        trainer = GateTrainer(
            handle=handle,
            run_config=cfg,
            output_dir=path,
            **task.trainer_kwargs(),
            cpu=True,
            selection_policy=policy,
            callbacks=[capture] if capture else [],
            checkpoint_io=codec,
        )
        return trainer, task

    full, task = build(tmp_path / "full")
    initial = full.validate()
    assert initial["supervised_answer_tokens"] != initial["answer_tokens"]
    assert initial["selection_ce"] == pytest.approx(
        initial["supervised_answer_nll"] / initial["supervised_answer_tokens"]
    )
    assert initial["primary_score"] >= 0
    full.train()
    expected = campaign.expected_exposure(fit.supervised, task.collator, cfg, 3)
    assert full.data_trace == expected["ids"]
    assert full.committed_examples == len(expected["ids"]) == 10
    assert full.answer_tokens == expected["answer_tokens"]
    assert full.input_tokens == expected["input_tokens"]
    frozen = campaign.frozen_digest(full.model)

    interrupted, _ = build(tmp_path / "interrupted", Capture(stop=1))
    interrupted.train()
    relocated = tmp_path / "checkpoint-only"
    shutil.copytree(tmp_path / "interrupted/checkpoint-1", relocated)
    (tmp_path / "interrupted").rename(tmp_path / "original-logs")
    resumed, _ = build(tmp_path / "resumed")
    resumed.train(resume_from_checkpoint=str(relocated))
    torch.testing.assert_close(
        gate_vector(full.handle), gate_vector(resumed.handle), atol=1e-6, rtol=0
    )
    assert interrupted.data_trace + resumed.data_trace == full.data_trace
    assert resumed.data_position() == full.data_position()
    assert resumed.selection == full.selection
    assert resumed.score_progress.state == full.score_progress.state
    assert campaign.frozen_digest(resumed.model) == frozen
    records = list(map(json.loads, resumed.metrics_history().splitlines()))
    assert audit_selection(
        records,
        {
            "policy": asdict(policy),
            "fitting_rows": len(fit.supervised),
            "run_config": asdict(cfg),
            "resolved": policy.resolve(
                len(fit.supervised), cfg.microbatch_size, cfg.accumulation_steps
            ),
        },
        {
            "steps": resumed.state.global_step,
            "selection": resumed.selection,
            "patience": resumed.score_progress.state,
            "stop_reason": resumed.score_progress.state["stop_reason"] or "four_epoch_ceiling",
        },
    )["passed"]
    checkpoint = torch.load(tmp_path / "full/best/gates.pt", weights_only=True)
    assert checkpoint["format"] == "referenced-original-factors"
    assert not {"U", "s", "Vh"} & next(iter(checkpoint["targets"].values()))["state_dict"].keys()
    rows = list(map(json.loads, (tmp_path / "full.jsonl").read_text().splitlines()))
    assert rows[0]["result"]["identity"] == selection.identity
    assert rows[0]["result"]["metrics"]["primary_metric"] == "mc2"
    assert [r["example_id"] for r in rows[0]["result"]["rows"]] == [
        r["example_id"] for r in selection.evaluation
    ]

    full.handle.restore()
    full.handle = full.checkpoint_io.load(
        full.model, torch.load(tmp_path / "full/best/gates.pt", weights_only=True)
    )
    selected = task.validation(full.model, full.selection["step"])
    assert selected["primary_score"] == full.selection["primary_score"]
    assert selected["selection_ce"] == full.selection["selection_ce"]

    # Role membership is part of resume identity, even if target rows are unchanged.
    changed = replace(selection, identity=selection.identity | {"changed_membership": True})
    rejected, _ = build(tmp_path / "rejected", selection_data=changed)
    with pytest.raises(ValueError, match="mismatch"):
        rejected.train(resume_from_checkpoint=str(relocated))


def test_external_factor_reload_rejects_changed_file_without_mutating_model(tmp_path):
    handle = make_handle()
    source = tmp_path / "source.pt"
    handle.save(source)
    codec = campaign.ReferencedFactors([(handle.module_paths[0], source)])
    compact = codec.snapshot(handle)
    model = handle.restore()
    before = campaign.frozen_digest(model)
    source.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="reference changed"):
        codec.load(model, compact)
    assert campaign.frozen_digest(model) == before


def test_assessment_and_group_overlap_cannot_enter_selection(tmp_path):
    fit, selection = data()
    with pytest.raises(ValueError, match="selection_validation"):
        campaign.build_task(
            fit, replace(selection, role="assessment"), CharacterTokenizer(), tmp_path / "journal"
        )
    shared = copy.deepcopy(selection.supervised)
    shared[0]["group_id"] = fit.supervised[0]["group_id"]
    with pytest.raises(ValueError, match="overlap"):
        campaign.build_task(
            fit, replace(selection, supervised=shared), CharacterTokenizer(), tmp_path / "journal"
        )


def test_plan_declares_sixteen_single_device_jobs_and_fixed_exposure(tmp_path):
    pools, historical = fixture_pools()
    manifest = st.make_contract(pools, {}, historical, 22)
    contract = tmp_path / "contract.json"
    contract.write_text("{}")
    for name in (
        "independent-targets.json",
        "cutoff-targets.json",
        "scientific-numerical-acceptance-v2.json",
    ):
        (tmp_path / name).write_text("{}")
    plan = campaign.make_plan(
        manifest,
        contract=contract,
        factors=tmp_path,
        artifact_root=tmp_path / "artifacts",
        source_head="fixture",
        runtime=tmp_path / "runtime",
    )
    assert len(plan["jobs"]) == len({j["id"] for j in plan["jobs"]}) == 16
    for job in plan["jobs"]:
        cfg = campaign.RunConfig(**job["run_config"])
        assert cfg.microbatch_size * cfg.accumulation_steps == 128
        assert cfg.initialization_seed == 11 and cfg.training_seed == 13 and cfg.shuffle_seed == 17
        assert job["resolved"] == ExposurePolicy().resolve(
            job["fitting_rows"], cfg.microbatch_size, cfg.accumulation_steps
        )
        assert job["policy"] == asdict(ExposurePolicy())
        assert not (
            job["device"]["host"] == "bumbershoot2" and job["device"]["physical_index"] == 0
        )
    path = tmp_path / "plan.json"
    campaign.write_json(path, plan)
    assert campaign.load_plan(path) == plan
    damaged = copy.deepcopy(plan)
    damaged["jobs"][0]["run_config"]["learning_rate"] = 1
    campaign.write_json(path, damaged)
    with pytest.raises(ValueError, match="identity"):
        campaign.load_plan(path)
    with pytest.raises(ValueError, match="approval"):
        campaign.execute(plan, plan["jobs"][0], mode="fit")


def test_shared_lease_rejects_double_claim_and_preserves_failure(tmp_path):
    device = campaign.DEVICES[0]
    with (
        campaign.lease(tmp_path, device, "outer"),
        pytest.raises(RuntimeError, match="review"),
        campaign.lease(tmp_path, device, "inner"),
    ):
        pytest.fail("double allocation")
    with pytest.raises(ValueError), campaign.lease(tmp_path, device, "failed"):
        raise ValueError("failed qualification")
    state = json.loads((tmp_path / "leases.json").read_text())
    assert state[device["host"] + "/" + device["uuid"]]["status"] == "failed_requires_review"
    with (
        pytest.raises(RuntimeError, match="review"),
        campaign.lease(tmp_path, device, "must-not-reclaim"),
    ):
        pytest.fail("failed lease reused")
