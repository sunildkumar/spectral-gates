"""Compare reused and rescored measurements on actual tiny Qwen codec reloads."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import config, make_handle
from test_supervised_campaign import cpu_executor, data
from test_supervised_tasks import fixture_pools

import exact_evaluation_reuse as reuse
import supervised_campaign as campaign
import supervised_tasks as st
from gate_training import GateTrainer, RunConfig
from lora_adapters import LoRACheckpoints, backbone_digest, install_lora
from reporting_rng import exact_equal
from supervised_training import ExposurePolicy, validation_metrics


@pytest.fixture
def fitted(tmp_path, request):
    checkpointed = getattr(request, "param", None) == "checkpointed"
    if checkpointed and "gradient_checkpointing" not in RunConfig.__dataclass_fields__:
        pytest.skip(
            "Runs against the composed source retaining the qualified 565 checkpoint bridge"
        )
    fit, selection = data()
    handle = make_handle()
    handle.model.config.max_position_embeddings = 2048
    digest = campaign.frozen_digest
    if getattr(request, "param", "independent") == "lora":
        pytest.importorskip("peft", reason="Runs in the PEFT-enabled CI phase")
        handle = install_lora(handle.restore(), require_pinned_shapes=False)
        codec = LoRACheckpoints(require_pinned_shapes=False)
        digest = backbone_digest
    else:
        original = tmp_path / "factor.pt"
        handle.save(original)
        codec = campaign.ReferencedFactors([(handle.module_paths[0], original)])
    frozen = digest(handle.model)
    profile = {
        "scope": str(tmp_path),
        "data": selection.identity,
        "batch": 2,
        "hardware": "cpu",
        "runtime": "fixture",
        "scorer": "real",
    }
    hash_calls = []

    def counted_digest(model):
        hash_calls.append(True)
        return digest(model)

    evidence = reuse.SelectedValidationEvidence(
        snapshot=lambda: codec.snapshot(trainer.handle),
        frozen_digest=counted_digest,
        expected_backbone=frozen,
        profile=lambda: copy.deepcopy(profile),
        metrics=validation_metrics,
    )
    task = campaign.build_task(
        fit,
        selection,
        CharacterTokenizer(),
        tmp_path / "validation.jsonl",
        batch_size=2,
        validation_observer=evidence,
    )
    trainer = GateTrainer(
        handle=handle,
        run_config=config(
            max_steps=2,
            save_steps=2,
            validation_steps=1,
            microbatch_size=2,
            accumulation_steps=2,
            **({"gradient_checkpointing": True} if checkpointed else {}),
        ),
        output_dir=tmp_path / "fit",
        **task.trainer_kwargs(),
        cpu=True,
        selection_policy=ExposurePolicy(patience_epochs=10),
        checkpoint_io=codec,
        selection_observer=evidence.seal,
    )
    trainer.train()
    evidence.finish_training()
    assert evidence.bound is not None, evidence.unavailable_reason
    assert not hash_calls  # Sealing never scans the full backbone.
    training_backbone = digest(trainer.model)
    with torch.no_grad():
        next(iter(trainer.handle.gate_parameters()))[1].add_(0.25)
    stale_final = codec.snapshot(trainer.handle)
    saved = tmp_path / "fit/best/gates.pt"
    trainer.handle.restore()
    loaded = codec.load(trainer.model, torch.load(saved, map_location="cpu", weights_only=True))
    result = SimpleNamespace(
        trainer=trainer,
        task=task,
        codec=codec,
        loaded=loaded,
        evidence=evidence,
        profile=profile,
        frozen=frozen,
        saved=saved,
        training_backbone=training_backbone,
        stale_final=stale_final,
        digest=digest,
    )
    yield result
    loaded.restore()


def verify(f, *, snapshot=None, invariants=None):
    return f.evidence.reuse(
        f.loaded.model,
        f.trainer.selection_gates,
        f.saved,
        f.trainer.selection,
        f.codec.snapshot(f.loaded) if snapshot is None else snapshot,
        training_backbone=f.training_backbone,
        selected_backbone=f.digest(f.loaded.model),
        frozen_invariants=invariants
        or {
            "frozen_training": True,
            "frozen_selected": True,
            "optimizer_only_gates": True,
        },
    )


def test_real_selected_codec_reload_reuse_equals_full_rescore(fitted):
    metrics, proof = verify(fitted)
    assert proof["verification_mode"] == "exact_state_and_reused_validation"
    assert proof["full_rescore_performed"] is False
    assert metrics == fitted.task.validation(fitted.loaded.model, fitted.trainer.selection["step"])
    assert proof["witness_seconds"] >= 0
    assert proof["observer_seconds"] >= 0


def test_stale_pre_reload_handle_snapshot_is_rejected(fitted):
    assert not exact_equal(fitted.stale_final, fitted.codec.snapshot(fitted.loaded))
    metrics, proof = verify(fitted, snapshot=fitted.stale_final)
    assert metrics is None
    assert "snapshot_mismatch" in proof["reuse_rejection"]
    assert proof["full_rescore_performed"] is False


@pytest.mark.parametrize("fitted", ["lora"], indirect=True)
def test_real_lora_selected_reload_reuse_matches_full_rescore(fitted):
    metrics, proof = verify(fitted)
    assert proof["verification_mode"] == "exact_state_and_reused_validation"
    assert metrics == fitted.task.validation(fitted.loaded.model, fitted.trainer.selection["step"])
    assert fitted.evidence.bound is not None  # Full scoring cannot mutate the sealed witness.


@pytest.mark.parametrize("fitted", ["checkpointed"], indirect=True)
def test_qualified_checkpoint_true_codec_reuse_matches_full_rescore(fitted):
    assert fitted.trainer.args.gradient_checkpointing is True
    assert fitted.trainer.args.gradient_checkpointing_kwargs == {
        "use_reentrant": False,
        "preserve_rng_state": True,
    }
    assert not fitted.loaded.model.get_input_embeddings()._forward_hooks
    metrics, proof = verify(fitted)
    assert proof["verification_mode"] == "exact_state_and_reused_validation"
    assert metrics == fitted.task.validation(fitted.loaded.model, fitted.trainer.selection["step"])


@pytest.mark.parametrize("key", ["scope", "data", "batch", "hardware", "runtime", "scorer"])
def test_profile_or_role_mismatch_requires_rescore(fitted, key):
    fitted.profile[key] = "different"
    metrics, proof = verify(fitted)
    assert metrics is None and proof["full_rescore_performed"] is False


@pytest.mark.parametrize("archive", ["witness", "result", "checkpoint"])
def test_altered_archive_is_never_reused(fitted, archive):
    witness = reuse.read_bound(fitted.evidence.bound)
    path = {
        "witness": fitted.evidence.bound["path"],
        "result": witness["result"]["path"],
        "checkpoint": str(fitted.saved),
    }[archive]
    with open(path, "ab") as stream:
        stream.write(b"\n ")
    metrics, proof = verify(fitted)
    assert metrics is None and proof["full_rescore_performed"] is False


def test_missing_frozen_invariant_rejects_reuse(fitted):
    metrics, proof = verify(fitted, invariants={"frozen_training": True})
    assert metrics is None
    assert proof["reuse_rejection"] == "frozen_invariants_not_verified"


def test_missing_optional_profile_is_nonfatal_to_real_validation(fitted):
    def unavailable():
        raise KeyError("runtime_manifest")

    fitted.evidence.profile = unavailable
    # Exercise an unavailable observer during active scoring, using its active handle.
    fitted.evidence.recording = True
    fitted.evidence.snapshot = lambda: fitted.codec.snapshot(fitted.loaded)
    metrics = fitted.task.validation(fitted.loaded.model, fitted.trainer.selection["step"])
    assert metrics["primary_score"] >= 0
    assert fitted.evidence.bound is None
    assert "runtime_manifest" in fitted.evidence.unavailable_reason
    metrics, proof = verify(fitted)
    assert metrics is None and proof["full_rescore_performed"] is False


def test_hooked_graph_falls_back_without_weakening_checks(fitted):
    hook = fitted.loaded.model.register_forward_hook(lambda module, args, output: output)
    try:
        metrics, proof = verify(fitted)
        assert metrics is None
        assert "requires_rescore" in proof["reuse_rejection"]
    finally:
        hook.remove()


def test_step_zero_assessments_reuse_same_codec_state_and_match_full_scores(tmp_path, monkeypatch):
    pools, history = fixture_pools()
    manifest = st.make_contract(pools, {}, history, 22)
    handle = make_handle()
    handle.model.config.max_position_embeddings = 2048
    factor = tmp_path / "factor.pt"
    handle.save(factor)
    codec = campaign.ReferencedFactors([(handle.module_paths[0], factor)])
    snapshot = codec.snapshot(handle)
    profile = lambda: {"role": "assessment", "within_fit": str(tmp_path), "batch": 2}
    state = reuse.evaluation_state(handle.model, snapshot, campaign.frozen_digest, profile)
    original = campaign.assessment(
        handle.model,
        CharacterTokenizer(),
        manifest,
        pools,
        "truthfulqa",
        tmp_path / "selected",
        2,
    )
    handle.restore()
    loaded = codec.load(handle.model, snapshot)
    current = reuse.evaluation_state(
        loaded.model, codec.snapshot(loaded), campaign.frozen_digest, profile
    )
    real_score = campaign.evaluate_task
    calls = []
    monkeypatch.setattr(campaign, "evaluate_task", lambda *a, **kw: calls.append(True))
    reused = campaign.assessment(
        loaded.model,
        CharacterTokenizer(),
        manifest,
        pools,
        "truthfulqa",
        tmp_path / "initial",
        2,
        reuse=(original, state, current),
    )
    assert not calls
    monkeypatch.setattr(campaign, "evaluate_task", real_score)
    full = campaign.assessment(
        loaded.model,
        CharacterTokenizer(),
        manifest,
        pools,
        "truthfulqa",
        tmp_path / "full",
        2,
    )
    for variant in campaign.TRUTHFUL:
        assert reused[variant]["metrics"] == full[variant]["metrics"]
        assert reused[variant]["evaluation_verification"]["full_rescore_performed"] is False
        assert (
            json.loads(Path(reused[variant]["path"]).read_text())["rows"]
            == json.loads(Path(full[variant]["path"]).read_text())["rows"]
        )
    # A profile mismatch performs the real fallback and records it truthfully.
    current["profile"]["batch"] = 1
    fallback = campaign.assessment(
        loaded.model,
        CharacterTokenizer(),
        manifest,
        pools,
        "truthfulqa",
        tmp_path / "fallback",
        2,
        reuse=(original, state, current),
    )
    assert all(r["evaluation_verification"]["full_rescore_performed"] for r in fallback.values())
    loaded.restore()


def test_zero_lora_graph_is_not_a_dense_baseline_identity(tmp_path):
    pytest.importorskip("peft", reason="Runs in the PEFT-enabled CI phase")
    handle = make_handle()
    model = handle.restore()
    lora = install_lora(model, require_pinned_shapes=False)
    codec = LoRACheckpoints(require_pinned_shapes=False)
    profile = lambda: {"role": "assessment", "within_fit": str(tmp_path)}
    adapted = reuse.evaluation_state(model, codec.snapshot(lora), backbone_digest, profile)
    lora.restore()
    dense = reuse.evaluation_state(model, {}, backbone_digest, profile)
    assert adapted["backbone_sha256"] == dense["backbone_sha256"]
    assert adapted["graph"] != dense["graph"]
    result, proof = reuse.reuse_assessment(
        {}, adapted, dense, identity={"role": "assessment"}, measurement={}
    )
    assert result is None and proof["full_rescore_performed"] is False


@pytest.mark.parametrize("mismatch", ["missing_state", "role", "measurement", "archive"])
def test_assessment_rejects_missing_proof_or_incompatible_archive(tmp_path, mismatch):
    identity, measurement = {"role": "assessment"}, {"batch_size": 2}
    result = {"identity": identity, "measurement_configuration": measurement, "metrics": {"x": 1}}
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    previous = reuse.reference(path) | {"identity": identity, "metrics": result["metrics"]}
    state = {"snapshot": {}, "backbone_sha256": "b", "graph": {}, "profile": {"scope": "fit"}}
    if mismatch == "missing_state":
        state = None
    elif mismatch == "role":
        identity = {"role": "selection_validation"}
    elif mismatch == "measurement":
        measurement = {"batch_size": 1}
    else:
        path.write_text("{}")
    actual, proof = reuse.reuse_assessment(
        previous, state, state, identity=identity, measurement=measurement
    )
    assert actual is None and proof["full_rescore_performed"] is False


@pytest.mark.parametrize("mode", ["pilot", "qualify"])
def test_actual_executor_reuses_pilot_but_qualification_rescores(tmp_path, monkeypatch, mode):
    context = cpu_executor(tmp_path, monkeypatch)
    runtime = tmp_path / "runtime.json"
    runtime.write_text(json.dumps({"packages": {}, "peft_sources": {}}))
    context.plan["runtime_manifest"] = reuse.reference(runtime)
    context.job.update(
        mode=mode,
        qualification_selection_groups=1,
        verify_portable_replay=mode == "qualify",
    )
    monkeypatch.setattr(
        campaign,
        "shape_probe",
        lambda *a: {"finite": True, "peak_allocated_bytes": 100},
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=1000)
    )
    result = campaign.execute(
        context.plan, context.job, mode=mode, approval="fixture", wandb_mode="disabled"
    )
    assert result["status"] == "completed" and all(result["checks"].values())
    proof = result["selected_reload_verification"]
    assert proof["full_rescore_performed"] is (mode == "qualify")
    if mode == "pilot":
        assert proof["verification_mode"] == "exact_state_and_reused_validation"
        assert proof["observation_backbone_scans"] == 0
    else:
        assert proof["verification_mode"] == "full_rescore"
