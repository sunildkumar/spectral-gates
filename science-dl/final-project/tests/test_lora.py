"""Exercise LoRA identity, frozen state and the shared trainer on tiny CPU Qwen."""

import json
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import Capture, batch_inputs, config, examples, make_handle

from gate_data import AnswerOnlyCollator, answer_loss
from lora_adapters import LoRACheckpoints, backbone_digest, install_lora
from lora_campaign import build_lora_trainer
from supervised_training import PreparedAnswerCollator, SupervisedTask

pytest.importorskip("peft", reason="Use the pinned LoRA dependency group or CPU overlay")


def model():
    return make_handle().restore()


def vector(handle):
    return torch.cat([p.detach().flatten() for _, p in handle.adapter_parameters()])


def build(path, *, cfg=None, capture=None, scoring=False):
    rows = examples()
    task = SupervisedTask(
        "tiny-lora",
        rows,
        PreparedAnswerCollator(AnswerOnlyCollator(CharacterTokenizer()), rows),
        lambda model, step: {
            "primary_score": {0: 0.4, 1: 0.5, 2: 0.5, 3: 0.49, 4: 0.49}[step]
            if scoring
            else 0.4 + 0.01 * step,
            "selection_ce": 10 - step,
        },
        {"fixture": "tiny-lora"},
    )
    return build_lora_trainer(
        model(),
        task,
        cfg or config(),
        path,
        cpu=True,
        callbacks=[capture] if capture else None,
        require_pinned_shapes=False,
    )


def test_exact_initial_identity_all_targets_and_adapter_only_gradients():
    base = model()
    original_flags = [p.requires_grad for p in base.parameters()]
    batch = AnswerOnlyCollator(CharacterTokenizer())(examples())
    base.eval()
    original = base(**batch_inputs(batch)).logits.detach()
    frozen = backbone_digest(base)
    torch.manual_seed(11)
    handle = install_lora(base, require_pinned_shapes=False)
    assert len(handle.module_paths) == 6
    assert sum(p.numel() for _, p in handle.adapter_parameters()) == 6 * (8 + 12)
    assert torch.equal(base(**batch_inputs(batch)).logits, original)
    assert backbone_digest(base) == frozen
    parameters = dict(handle.adapter_parameters())
    assert {id(p) for p in parameters.values()} == {
        id(p) for p in base.parameters() if p.requires_grad
    }
    loss = answer_loss(base(**batch_inputs(batch)).logits, batch)
    (loss["per_example_sum"].sum() / sum(batch["answer_lengths"])).backward()
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in parameters.values())
    assert all(torch.count_nonzero(p.grad) == 0 for n, p in parameters.items() if ".lora_A." in n)
    assert all(torch.count_nonzero(p.grad) > 0 for n, p in parameters.items() if ".lora_B." in n)
    assert all(type(module).__module__.startswith("peft.") for module in handle.modules.values())
    assert all(p.grad is None for p in base.parameters() if not p.requires_grad)
    with pytest.raises(ValueError, match="already contains LoRA"):
        install_lora(base, require_pinned_shapes=False)
    assert handle.restore() is base
    assert torch.equal(base(**batch_inputs(batch)).logits, original)
    assert [p.requires_grad for p in base.parameters()] == original_flags
    handle.restore()
    with pytest.raises(RuntimeError, match="no longer"):
        handle.adapter_parameters()
    with pytest.raises(ValueError, match="84 pinned"):
        install_lora(base)


def test_loss_count_partial_accumulation_optimizer_and_frozen_state(tmp_path):
    runs, captures = [], []
    for micro, accum in ((1, 3), (3, 1)):
        capture = Capture()
        trainer = build(
            tmp_path / str(micro),
            cfg=config(microbatch_size=micro, accumulation_steps=accum),
            capture=capture,
        )
        before = backbone_digest(trainer.model)
        trainer.train()
        assert backbone_digest(trainer.model) == before
        optimized = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
        assert optimized == {id(p) for _, p in trainer.handle.adapter_parameters()}
        assert trainer.answer_tokens == 2 * sum(len(r["answer"]) for r in examples())
        assert trainer.data_trace.count("4") == 2
        runs.append(trainer)
        captures.append(capture)
    assert runs[0].data_trace == runs[1].data_trace
    assert runs[0].input_tokens == runs[1].input_tokens
    for a, b in zip(captures[0].gradients, captures[1].gradients, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(vector(runs[0].handle), vector(runs[1].handle))
    records = [
        [
            json.loads(line)["train/loss"]
            for line in (tmp_path / str(micro) / "metrics.jsonl").read_text().splitlines()
            if "train/loss" in json.loads(line)
        ]
        for micro in (1, 3)
    ]
    torch.testing.assert_close(torch.tensor(records[0]), torch.tensor(records[1]))
    # An independent direct batch calculation checks the shared shift/mask denominator.
    fresh = build(tmp_path / "direct")
    batch = fresh.data_collator(examples())
    labels = batch["labels"]
    assert int(labels.ne(-100).sum()) == sum(batch["answer_lengths"])
    logits = fresh.model(**batch_inputs(batch)).logits
    direct = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
    )
    actual = fresh.objective.loss_sum(fresh.model, batch) / fresh.objective.count(batch)
    torch.testing.assert_close(actual, direct)


def test_relocated_resume_selection_patience_cursor_and_selected_reload(tmp_path):
    reference = build(tmp_path / "reference", scoring=True)
    reference.train()
    interrupted = build(tmp_path / "interrupted", capture=Capture(stop=1), scoring=True)
    interrupted.train()
    relocated = tmp_path / "relocated"
    shutil.copytree(tmp_path / "interrupted/checkpoint-1", relocated)
    shutil.rmtree(tmp_path / "interrupted")
    resumed = build(tmp_path / "resumed", scoring=True)
    resumed.train(resume_from_checkpoint=str(relocated))
    assert resumed.state.global_step == reference.state.global_step == 3
    assert resumed.selection == reference.selection
    assert resumed.selection["step"] == 2
    assert resumed.score_progress.state == reference.score_progress.state
    assert resumed.score_progress.state["anchor_examples"] == 3
    assert resumed.data_position() == reference.data_position()
    assert interrupted.data_trace + resumed.data_trace == reference.data_trace
    assert resumed.prior_answer_tokens + resumed.answer_tokens == reference.answer_tokens
    torch.testing.assert_close(vector(resumed.handle), vector(reference.handle), rtol=0, atol=0)
    assert (
        resumed.optimizer.state_dict()["param_groups"]
        == reference.optimizer.state_dict()["param_groups"]
    )
    for a, b in zip(
        resumed.optimizer.state_dict()["state"].values(),
        reference.optimizer.state_dict()["state"].values(),
        strict=True,
    ):
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    codec = LoRACheckpoints(require_pinned_shapes=False)
    selected = torch.load(tmp_path / "resumed/best/gates.pt", weights_only=True)
    expected = torch.load(tmp_path / "reference/best/gates.pt", weights_only=True)
    for key, tensor in selected["adapters"].items():
        assert torch.equal(tensor, expected["adapters"][key])
    resumed.handle.restore()
    rng = torch.get_rng_state()
    loaded = codec.load(resumed.model, selected)
    assert torch.equal(rng, torch.get_rng_state())
    batch = AnswerOnlyCollator(CharacterTokenizer())(examples())
    resumed.model.eval()
    logits = resumed.model(**batch_inputs(batch)).logits.detach()
    loaded.restore()
    assert not hasattr(resumed.model, "peft_config")
    reloaded = codec.load(resumed.model, expected)
    assert torch.equal(resumed.model(**batch_inputs(batch)).logits, logits)
    assert (
        backbone_digest(resumed.model) == selected["manifest"]["adaptation_identity"]["base_sha256"]
    )
    reloaded.restore()
    with pytest.raises(ValueError, match="stopping criterion"):
        build(tmp_path / "stopped", scoring=True).train(
            resume_from_checkpoint=str(tmp_path / "reference/checkpoint-3")
        )


def test_partial_window_interrupt_replays_committed_boundary(tmp_path):
    reference = build(tmp_path / "reference")
    reference.train()
    broken = build(tmp_path / "broken", capture=Capture(interrupt=True))
    with pytest.raises(RuntimeError, match="power failure"):
        broken.train()
    resumed = build(tmp_path / "resumed")
    resumed.train(resume_from_checkpoint=str(tmp_path / "broken/checkpoint-1"))
    torch.testing.assert_close(vector(reference.handle), vector(resumed.handle), rtol=0, atol=0)
    assert resumed.data_trace == reference.data_trace[3:]


@pytest.mark.parametrize("tamper", ["base", "revision", "coverage", "shape", "nan"])
def test_checkpoint_rejects_wrong_provenance_and_state_without_leaking_wrappers(tamper):
    base = model()
    handle = install_lora(base, require_pinned_shapes=False)
    codec = LoRACheckpoints(require_pinned_shapes=False)
    saved = deepcopy(codec.snapshot(handle))
    handle.restore()
    if tamper == "base":
        with torch.no_grad():
            base.lm_head.weight[0, 0] += 1
    elif tamper == "revision":
        saved["manifest"]["adaptation_identity"]["revision"] = "0" * 40
    elif tamper == "coverage":
        saved["adapters"].pop(next(iter(saved["adapters"])))
    elif tamper == "shape":
        saved["adapters"][next(iter(saved["adapters"]))] = torch.zeros(1)
    else:
        saved["adapters"][next(iter(saved["adapters"]))].fill_(float("nan"))
    with pytest.raises(ValueError):
        codec.load(base, saved)
    assert isinstance(base.model.layers[0].mlp.gate_proj, torch.nn.Linear)


def test_plan_keeps_eight_task_contracts_but_no_gate_lr_or_device(tmp_path, monkeypatch):
    from test_supervised_tasks import fixture_pools

    import lora_campaign as lc
    import supervised_campaign as campaign
    import supervised_tasks as st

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
    gate_plan = campaign.make_plan(
        manifest,
        contract=contract,
        factors=tmp_path,
        artifact_root=tmp_path / "gates",
        source_head="gate-fixture",
        runtime=tmp_path / "runtime",
    )
    path = tmp_path / "gate-plan.json"
    campaign.write_json(path, gate_plan)
    monkeypatch.setattr(lc, "load_contract", lambda path: (manifest, pools))
    plan = lc.make_plan(path, tmp_path / "lora", "lora-fixture")
    assert len(plan["jobs"]) == 8
    assert {j["task"] for j in plan["jobs"]} == set(st.TASKS)
    assert plan["parameters"] == {"lora": 344064, "independent_gates": 86016, "cutoffs": 84}
    for job in plan["jobs"]:
        assert job["device"] is None
        assert job["run_config"]["learning_rate"] is None
        assert job["effective_batch"] == 128
        assert job["run_config"]["max_steps"] == job["resolved"]["max_steps"]
    assert not plan["proposed_pilots"]["assessment_access"]
    sized = deepcopy(plan)
    for job in sized["jobs"]:
        job["fitting_rows"] = 1024
    runtime = tmp_path / "runtime.json"
    runtime.write_text(
        json.dumps(
            {
                "core_runtime": str(tmp_path / "core"),
                "core_site_packages": str(tmp_path / "core/lib/python3.13/site-packages"),
            }
        )
    )
    arguments = {
        "runtime": tmp_path / "runtime",
        "runtime_manifest": {"path": str(runtime), "sha256": campaign.file_digest(runtime)},
        "model_cache": tmp_path / "model-cache",
    }
    pilot = lc.make_execution_plan(sized, stage="pilot", **arguments)
    qualification = lc.make_execution_plan(sized, stage="qualification", **arguments)
    assert len(pilot["jobs"]) == 24 and len(qualification["jobs"]) == 2
    assert {job["run_config"]["learning_rate"] for job in pilot["jobs"]} == {1e-4, 3e-4, 1e-3}
    assert all(job["policy"]["budget_epochs"] == 0.5 for job in pilot["jobs"])
    assert all(job["run_config"]["max_steps"] == 4 for job in pilot["jobs"])
    assert all(job["run_config"]["max_steps"] == 3 for job in qualification["jobs"])
    assert not pilot["assessment_access"] and not qualification["assessment_access"]
    pilot["source_snapshot"] = {"path": str(tmp_path / "source/source-manifest.json")}
    scripts = lc.write_launchers(pilot, tmp_path / "plan.json", tmp_path / "launchers")
    assert len(scripts) == 4
    for ref in scripts:
        subprocess.run(["bash", "-n", ref["path"]], check=True)
        script = Path(ref["path"]).read_text()
        assert "supervised_campaign.py worker" in script
        assert "ssh " not in script
    gate_plan["jobs"][0]["run_config"]["learning_rate"] = 1
    campaign.write_json(path, gate_plan)
    with pytest.raises(ValueError, match="Gate plan identity"):
        lc.make_plan(path, tmp_path / "bad", "fixture")


def test_explicit_lora_targets_and_selected_reload():
    base = model()
    paths = ["model.layers.1.mlp.up_proj", "model.layers.0.mlp.down_proj"]
    frozen = backbone_digest(base)
    with pytest.raises(ValueError, match="distinct full MLP paths"):
        install_lora(base, require_pinned_shapes=False, target_paths=[paths[0], paths[0]])
    with pytest.raises(ValueError, match="distinct full MLP paths"):
        install_lora(base, require_pinned_shapes=False, target_paths=["up_proj"])
    handle = install_lora(base, require_pinned_shapes=False, target_paths=paths)
    assert handle.module_paths == paths
    assert sum(p.numel() for _, p in handle.adapter_parameters()) == 2 * (8 + 12)
    assert backbone_digest(base) == frozen
    codec = LoRACheckpoints(require_pinned_shapes=False, target_paths=paths)
    with torch.no_grad():
        current = dict(handle.adapter_parameters())
        next(p for name, p in current.items() if ".lora_B." in name).fill_(0.25)
    snapshot = codec.snapshot(handle)
    handle.restore()
    with pytest.raises(ValueError, match="targets or adaptation identity mismatch"):
        LoRACheckpoints(require_pinned_shapes=False).load(base, snapshot)
    assert not hasattr(base, "peft_config")
    reloaded = codec.load(base, snapshot)
    assert reloaded.module_paths == paths
    assert all(
        torch.equal(value, codec.snapshot(reloaded)["adapters"][name])
        for name, value in snapshot["adapters"].items()
    )
    reloaded.restore()
    assert backbone_digest(base) == frozen
