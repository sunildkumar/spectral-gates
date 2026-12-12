"""Exercise the real task-envelope/trainer boundary and campaign isolation.

Small random Qwen fixtures score real MC2 candidates and pointwise statements,
then train, select and resume with partial accumulation windows. These tests
require neither pretrained weights nor GPUs or benchmark files.
"""

import copy
import json
import shutil
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import Capture, config, gate_vector, make_handle
from test_gate_training import trainer as gate_trainer
from test_supervised_tasks import fixture_pools

import summarize_supervised_campaign as summary
import supervised_campaign as campaign
import supervised_tasks as st
from gate_training import GateTrainer
from lora_adapters import LoRACheckpoints, backbone_digest, install_lora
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


@pytest.mark.parametrize("formulation", ["independent", "cutoff", "projected", "lora"])
def test_actual_truthful_envelope_partial_windows_reload_and_resume(tmp_path, formulation):
    fit, selection = data()
    tokenizer = CharacterTokenizer()
    cfg = config(
        max_steps=3, save_steps=1, microbatch_size=2, accumulation_steps=2, optimizer="adam"
    )
    policy = ExposurePolicy(patience_epochs=10)

    def build(path, capture=None, selection_data=selection):
        handle = make_handle() if formulation == "lora" else make_handle(formulation)
        handle.model.config.max_position_embeddings = 2048
        if formulation == "lora":
            pytest.importorskip(
                "peft", reason="Use the pinned LoRA dependency group or CPU overlay"
            )
            torch.manual_seed(11)
            handle = install_lora(handle.restore(), require_pinned_shapes=False)
            codec = LoRACheckpoints(require_pinned_shapes=False)
        else:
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
    digest = backbone_digest if formulation == "lora" else campaign.frozen_digest
    frozen_before = digest(full.model)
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
    frozen = digest(full.model)
    assert frozen == frozen_before

    interrupted, _ = build(tmp_path / "interrupted", Capture(stop=1))
    interrupted.train()
    relocated = tmp_path / "checkpoint-only"
    shutil.copytree(tmp_path / "interrupted/checkpoint-1", relocated)
    shutil.rmtree(tmp_path / "interrupted")
    resumed, _ = build(tmp_path / "resumed")
    resumed.train(resume_from_checkpoint=str(relocated))
    torch.testing.assert_close(
        gate_vector(full.handle), gate_vector(resumed.handle), atol=1e-6, rtol=0
    )
    assert interrupted.data_trace + resumed.data_trace == full.data_trace
    assert resumed.data_position() == full.data_position()
    assert resumed.selection == full.selection
    assert resumed.score_progress.state == full.score_progress.state
    assert digest(resumed.model) == frozen
    records = [json.loads(line) for line in resumed.metrics_history().splitlines()]
    assert summary.audit_selection(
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
    if formulation == "lora":
        assert checkpoint["format"] == "qwen-mlp-peft-lora"
        assert all(
            name.endswith((".lora_A.weight", ".lora_B.weight")) for name in checkpoint["adapters"]
        )
    else:
        assert checkpoint["format"] == "referenced-original-factors"
        assert (
            not {"U", "s", "Vh"} & next(iter(checkpoint["targets"].values()))["state_dict"].keys()
        )
    if formulation == "projected":
        envelope = next(iter(checkpoint["targets"].values()))
        assert envelope["version"] == 3
        assert set(envelope["state_dict"]) == {"gate_values", "gate_bounds"}
        assert all(
            (module.gates >= -1).all() and (module.gates <= 1).all()
            for module in resumed.handle.gated_modules().values()
        )
        assert any(
            "0.mlp.gate_proj/gate_fraction_at_upper_bound" in key
            for record in records
            for key in record
        )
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


@pytest.mark.parametrize("failed", ["frozen_training", "selected_reload", "frozen_selected"])
def test_failed_fit_verification_never_reaches_assessment(tmp_path, monkeypatch, failed):
    context = cpu_executor(tmp_path, monkeypatch, failed=failed)
    with pytest.raises(RuntimeError, match=failed):
        campaign.execute(
            context.plan, context.job, mode="fit", approval="fixture", wandb_mode="disabled"
        )
    result = json.loads((tmp_path / "fit-output/report.json").read_text())
    assert result["checks"][failed] is False
    assert result["status"] == "incomplete"
    assert "selected_assessment" not in result
    assert not (tmp_path / "fit-output/registry.json").exists()
    assert context.finished == [1]


def cpu_executor(tmp_path, monkeypatch, *, failed=None):
    """Run the actual campaign executor with tiny contracts and CPU hardware seams."""
    fit, selection = data()
    if failed is None:
        fit = replace(
            fit,
            supervised=[
                row | {"example_id": row["example_id"] + f"-{copy}"}
                for copy in range(4)
                for row in fit.supervised
            ],
        )
    manifest = {"identity_sha256": "fixture"}
    source = make_handle()
    targets = [entry.target for entry in source.resolved]
    source_path = tmp_path / "factor.pt"
    source.save(source_path)
    model = source.restore()
    model.config.max_position_embeddings = 2048
    # Execute the real campaign/trainer path, substituting only CPU hardware and inputs.
    monkeypatch.setattr(model, "to", lambda *args, **kwargs: model)
    monkeypatch.setattr(campaign, "hardware", lambda device: {"device": "cpu-fixture"})
    monkeypatch.setattr(campaign, "verify_snapshot", lambda plan: None)
    monkeypatch.setattr(campaign, "load_contract", lambda path: (manifest, {}))

    def frozen_task(manifest, pools, task, role, *, truthfulqa_primary_metric=None):
        assert truthfulqa_primary_metric is None  # This fixture exercises legacy MC2 selection.
        return fit if role == "fitting" else selection

    monkeypatch.setattr(campaign, "task_data", frozen_task)
    monkeypatch.setattr(campaign.qg, "load_pretrained", lambda: (model, CharacterTokenizer()))

    def install(model, root, formulation):
        handle = campaign.qg.apply_gates(model, targets)
        return handle, {
            "sources": {
                handle.module_paths[0]: {
                    "path": str(source_path),
                    "sha256": campaign.file_digest(source_path),
                }
            }
        }

    monkeypatch.setattr(campaign, "install_factors", install)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    finished = []
    monkeypatch.setattr(
        campaign,
        "start_tracking",
        lambda *args, **kwargs: SimpleNamespace(
            id="cpu-fixture",
            url=None,
            log=lambda row: None,
            finish=lambda **kwargs: finished.append(kwargs["exit_code"]),
        ),
    )
    trainers = []

    class CPUTrainer(GateTrainer):
        def __init__(self, **kwargs):
            super().__init__(cpu=True, **kwargs)
            trainers.append(self)

        def train(self, **kwargs):
            result = super().train(**kwargs)
            if failed == "frozen_training":
                with torch.no_grad():
                    self.model.lm_head.weight[0, 0] += 1
            return result

    monkeypatch.setattr(campaign, "GateTrainer", CPUTrainer)
    original_build = campaign.build_task

    def build(*args, **kwargs):
        task = original_build(*args, **kwargs)
        validation = task.validation

        def check(model, step):
            metrics = validation(model, step)
            if failed and trainers and not trainers[0].handle._active:
                if failed == "selected_reload":
                    metrics["primary_score"] += 0.25
                elif failed == "frozen_selected":
                    with torch.no_grad():
                        model.lm_head.weight[0, 0] += 1
            return metrics

        return replace(task, validation=check)

    monkeypatch.setattr(campaign, "build_task", build)

    def forbidden(*args, **kwargs):
        pytest.fail("Assessment ran after failed scientific verification")

    monkeypatch.setattr(campaign, "assessment", forbidden)
    monkeypatch.setattr(campaign, "baseline", forbidden)
    contract = tmp_path / "contract.json"
    contract.write_text("{}")
    device = {"host": "cpu-fixture", "uuid": "fixture"}
    plan = {
        "identity_sha256": "fixture",
        "source_head": "fixture",
        "contract": {"path": str(contract), "sha256": campaign.file_digest(contract)},
        "manifest_identity_sha256": "fixture",
        "factors_root": str(tmp_path),
        "factor_configuration": {},
        "artifact_root": str(tmp_path / "artifacts"),
    }
    job = {
        "id": "truthfulqa-independent",
        "task": "truthfulqa",
        "formulation": "independent",
        "output": str(tmp_path / "fit-output"),
        "device": device,
        "evaluation_batch": 2,
        "run_config": asdict(
            config(
                max_steps=3, save_steps=1, microbatch_size=2, accumulation_steps=2, optimizer="adam"
            )
        ),
        "policy": asdict(ExposurePolicy(patience_epochs=10)),
    }
    return SimpleNamespace(plan=plan, job=job, finished=finished)


@pytest.mark.parametrize("mode", ["qualify", "pilot", "pilot-no-replay"])
def test_peft_uses_shared_executor_without_assessment(tmp_path, monkeypatch, mode):
    import lora_adapters as la

    verify_replay = mode != "pilot-no-replay"
    mode = "pilot" if not verify_replay else mode
    pytest.importorskip("peft")
    context = cpu_executor(tmp_path, monkeypatch)
    install, checkpoints = la.install_lora, la.LoRACheckpoints
    monkeypatch.setattr(
        la, "install_lora", lambda model, **kwargs: install(model, require_pinned_shapes=False)
    )
    monkeypatch.setattr(la, "LoRACheckpoints", lambda: checkpoints(require_pinned_shapes=False))
    monkeypatch.setattr(
        campaign,
        "shape_probe",
        lambda *args: {"finite": True, "peak_allocated_bytes": 100},
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory=1000)
    )
    context.job.update(
        formulation="lora",
        mode=mode,
        qualification_selection_groups=1,
        fitting_diagnostic_limit=8,
        verify_portable_replay=verify_replay,
    )
    result = campaign.execute(
        context.plan, context.job, mode=mode, approval="fixture", wandb_mode="disabled"
    )
    assert result["status"] == "completed" and all(result["checks"].values())
    assert result["steps"] == 3
    assert result["initial_identity"]["exact_logits"]
    assert result["adaptation"]["identity"]["implementation"] == "huggingface-peft"
    assert result["fitting_diagnostic_membership"]["rows"] == 8
    if verify_replay:
        assert result["recovery"]["passed"]
    else:
        assert result["portable_replay"]["performed"] is False
        assert "recovery" not in result and "resume" not in result["checks"]
    assert not any("assessment" in key and key != "assessment_used_for_selection" for key in result)
    assert context.finished == [0]
    assert not (tmp_path / "fit-output/registry.json").exists()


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


@pytest.mark.parametrize("mode", ["pilot", "fit"])
def test_explicit_replay_omission_preserves_selection_and_scientific_checks(
    tmp_path, monkeypatch, mode
):
    context = cpu_executor(tmp_path, monkeypatch)
    context.job.update(verify_portable_replay=False, fitting_diagnostic_limit=8)
    measured = []

    def assessment(*args, **kwargs):
        measured.append(str(args[5]))
        return {"cpu_fixture": True}

    def forbidden(*args, **kwargs):
        pytest.fail("An omitted replay must not invoke its comparator")

    monkeypatch.setattr(campaign, "assessment", assessment)
    monkeypatch.setattr(campaign, "baseline", lambda *args, **kwargs: measured.append("base") or {})
    monkeypatch.setattr(campaign, "compare_recovery", forbidden)
    result = campaign.execute(
        context.plan, context.job, mode=mode, approval="fixture", wandb_mode="disabled"
    )
    assert result["status"] == "completed" and all(result["checks"].values())
    assert result["steps"] == 3
    assert result["portable_replay"]["performed"] is False
    assert result["portable_replay"]["optimizer_updates"] == 0
    assert "recovery" not in result and "resume" not in result["checks"]
    assert result["checks"]["selected_reload"] and result["checks"]["frozen_selected"]
    assert result["checks"]["target_coverage"] and result["checks"]["data_order"]
    assert result["fitting_diagnostic_membership"]["rows"] == 8
    assert len(result["update_seconds"]) == 3
    assert len(measured) == (3 if mode == "fit" else 0)
    output = tmp_path / "fit-output"
    assert (output / "fit/best/gates.pt").is_file()
    assert not any((output / name).exists() for name in ("next.pt", "replayed.pt", "resume-input"))


def test_timing_only_probe_does_not_force_replay_checkpoints(tmp_path):
    probe = campaign.RecoveryProbe(tmp_path, capture_replay=False)
    state, control = SimpleNamespace(global_step=1), SimpleNamespace(should_save=False)
    probe.on_step_begin(None, state, control)
    probe.on_step_end(None, state, control)
    assert control.should_save is False and len(probe.update_seconds) == 1
    probe.on_save(SimpleNamespace(output_dir=str(tmp_path)), state, control)
    assert not (tmp_path / "resume-input").exists()


def test_qualification_cannot_omit_portable_replay(tmp_path, monkeypatch):
    context = cpu_executor(tmp_path, monkeypatch)
    context.job["verify_portable_replay"] = False
    with pytest.raises(ValueError, match="enabled for qualification"):
        campaign.execute(
            context.plan, context.job, mode="qualify", approval="fixture", wandb_mode="disabled"
        )
    assert not (tmp_path / "fit-output").exists()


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


def test_projected_plan_declares_only_matched_counterfact_arms(tmp_path):
    contract = tmp_path / "contract.json"
    contract.write_text("{}")
    for name in ("independent-targets.json", "scientific-numerical-acceptance-v2.json"):
        (tmp_path / name).write_text("{}")
    plan = campaign.make_plan(
        {
            "identity_sha256": "fixture",
            "tasks": {"counterfact": {"roles": {"fitting": {"supervised": {"rows": 1024}}}}},
        },
        contract=contract,
        factors=tmp_path,
        artifact_root=tmp_path / "artifacts",
        source_head="fixture",
        runtime=tmp_path / "runtime",
        projected_counterfact=True,
    )
    jobs = plan["jobs"]
    assert {job["id"] for job in jobs} == {
        "counterfact-projected-attenuation",
        "counterfact-projected-amplification",
        "counterfact-projected-reversal",
    }
    assert {tuple(job["gate_bounds"]) for job in jobs} == {(0, 1), (0, 2), (-1, 1)}
    for key in ("task", "formulation", "run_config", "policy", "initialization"):
        assert all(job[key] == jobs[0][key] for job in jobs)
    path = tmp_path / "plan.json"
    campaign.write_json(path, plan)
    assert campaign.load_plan(path) == plan


@pytest.mark.parametrize(
    "formulation,snapshot_name",
    [("projected", "gates.pt"), ("projected", "selected_gates.pt"), ("independent", "gates.pt")],
)
def test_projected_resume_rejects_cross_arm_snapshot(tmp_path, formulation, snapshot_name):
    handle = make_handle(formulation)
    run = gate_trainer(
        tmp_path / "original",
        handle=handle,
        cfg=config(save_steps=1),
        capture=Capture(stop=1),
    )
    run.train()
    checkpoint = tmp_path / "original/checkpoint-1" / snapshot_name
    saved = make_handle("projected").checkpoint()
    # Replace the embedded arm with a coherent, independently valid wider
    # interval while preserving the run identity, step and optimizer state.
    saved["manifest"]["targets"][0]["target"]["gate_bounds"] = [-1, 2]
    target = next(iter(saved["targets"].values()))
    target["state_dict"]["gate_bounds"][1] = 2
    torch.save(saved, checkpoint)
    resumed = gate_trainer(
        tmp_path / "resume", handle=make_handle(formulation), cfg=config(save_steps=1)
    )
    with pytest.raises(ValueError, match="configured arm"):
        resumed.train(resume_from_checkpoint=str(checkpoint.parent))
    assert next(iter(resumed.handle.gated_modules().values())).formulation == formulation


def test_projected_optimizer_step_and_ablation(tmp_path):
    fit, selection = data()
    handle = make_handle("projected")
    handle.model.config.max_position_embeddings = 2048
    module = next(iter(handle.gated_modules().values()))

    class OutOfBoundsUpdate(Capture):
        def on_optimizer_step(self, args, state, control, **kwargs):
            with torch.no_grad():
                module.gate_values[0] = -2.0
                module.gate_values[1] = 2.0

        def on_step_end(self, args, state, control, **kwargs):
            torch.testing.assert_close(module.gates[:2], module.s.new_tensor([-1, 1]))

    task = campaign.build_task(fit, selection, CharacterTokenizer(), tmp_path / "val.jsonl")
    trainer = GateTrainer(
        handle=handle,
        run_config=config(max_steps=1, save_steps=1),
        output_dir=tmp_path / "fit",
        cpu=True,
        callbacks=[OutOfBoundsUpdate()],
        **task.trainer_kwargs(),
    )
    trainer.train()
    saved = module.gates.detach().clone()
    with (
        pytest.raises(RuntimeError, match="fixture abort"),
        campaign.remove_out_of_range_gates(handle) as ablation,
    ):
        assert ablation["changed_gates"] == 1
        assert ablation["spectral_perturbation_l2"] == pytest.approx(float(module.s[0]))
        torch.testing.assert_close(module.gates[:2], module.s.new_tensor([0, 1]))
        raise RuntimeError("fixture abort")
    torch.testing.assert_close(module.gates, saved)
    checkpoint = handle.checkpoint()
    model = handle.restore()
    checkpoint["manifest"]["targets"][0]["target"]["gate_bounds"] = [-1, 2]
    with pytest.raises(ValueError, match="bounds disagree"):
        campaign.qg.load_gates(model, checkpoint)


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
