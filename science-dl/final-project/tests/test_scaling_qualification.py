"""Check qualification fixtures, model-specific provenance and exact replay state."""

import json
from pathlib import Path

import pytest
import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import config, make_handle
from test_supervised_campaign import data
from test_supervised_tasks import fixture_pools

import qwen_gates as qg
from gate_training import GateTrainer
from model_spec import discover_targets, near_open_settings
from prepare_scaling_qualification import fixture_inputs, freeze
from supervised_campaign import (
    RecoveryComplete,
    RecoveryProbe,
    build_task,
    compare_recovery,
    placement_report,
    qualification_selection,
)
from supervised_tasks import TASKS, make_contract, task_data
from supervised_training import ExposurePolicy


def test_fixture_declaration_binds_groups_and_does_not_read_assessment():
    pools, historical = fixture_pools()
    manifest = make_contract(pools, {}, historical, 22)
    declaration = {
        "assessment_access": False,
        "effective_batch": 128,
        "actual_update_tasks": ["counterfact", "fever"],
        "tasks": [],
    }
    for task in TASKS:
        fit = task_data(manifest, pools, task, "fitting")
        selection = qualification_selection(
            task_data(manifest, pools, task, "selection_validation"), 4
        )
        declaration["tasks"].append(
            {
                "task": task,
                "first_fitting_example_ids": [r["example_id"] for r in fit.supervised[:2]],
                "selection_group_ids": selection.identity["qualification_groups"],
                "selection_example_ids": [r["example_id"] for r in selection.evaluation],
            }
        )
    tokenizer = CharacterTokenizer()
    tokenizer._nyu_model_identity = {"name": "Qwen/Qwen3-1.7B-Base", "revision": "a" * 40}
    result = fixture_inputs(manifest, pools, tokenizer, declaration)
    assert set(result["audit"]) == set(TASKS)
    assert set(result["training_exposure"]) == {"counterfact", "fever"}
    assert result["longest_shape"]["tokens"] == max(
        a["longest_tokens"] for a in result["audit"].values()
    )
    declaration["tasks"][0]["selection_example_ids"].reverse()
    with pytest.raises(ValueError, match="membership"):
        fixture_inputs(manifest, pools, tokenizer, declaration)


@pytest.mark.parametrize("family", ["independent", "cutoff", "lora"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_larger_identity_persists_and_recovery_matches_extended_state(
    tmp_path, family, checkpointing
):
    if family == "lora":
        pytest.importorskip("peft")
    fit, selection = data()
    tokenizer = CharacterTokenizer()
    identity = {"name": "Qwen/Qwen3-1.7B-Base", "revision": "a" * 40}
    tokenizer._nyu_model_identity = identity
    cfg = config(
        max_steps=3,
        microbatch_size=2,
        accumulation_steps=2,
        save_steps=1,
        validation_steps=2,
        optimizer="adam",
        gradient_checkpointing=checkpointing,
    )

    def build(output, probe):
        base = make_handle().restore()
        base.config._name_or_path, base.config._commit_hash = identity["name"], identity["revision"]
        base.config.max_position_embeddings = 2048
        spec = {
            "model": identity,
            "tokenizer": identity,
            "identity_sha256": "fixture-manifest",
            "targets": discover_targets(base),
        }
        if family == "lora":
            from lora_adapters import LoRACheckpoints, install_lora

            handle = install_lora(base, spec=spec)
            codec = LoRACheckpoints(spec=spec)
        else:
            handle = qg.apply_gates(
                base,
                [
                    qg.GateTarget(i, p, family, **near_open_settings(8, family))
                    for i in range(2)
                    for p in qg.PROJECTIONS
                ],
            )
            codec = None
        task = build_task(
            fit, selection, tokenizer, tmp_path / f"{output.name}.jsonl", batch_size=2, spec=spec
        )
        trainer = GateTrainer(
            handle=handle,
            run_config=cfg,
            output_dir=output,
            **task.trainer_kwargs(),
            cpu=True,
            checkpoint_io=codec,
            selection_policy=ExposurePolicy(patience_epochs=10),
            callbacks=[probe],
        )
        probe.trainer = trainer
        return trainer

    full_probe = RecoveryProbe(tmp_path)
    full = build(tmp_path / "full", full_probe)
    full.train()
    full.handle.restore()
    replay = RecoveryProbe(tmp_path, replay=True)
    resumed = build(tmp_path / "recovery", replay)
    with pytest.raises(RecoveryComplete):
        resumed.train(resume_from_checkpoint=str(tmp_path / "resume-input"))
    result = compare_recovery(tmp_path)
    assert result["passed"] and result["extended_state_passed"], result
    if checkpointing:
        assert resumed.model.is_gradient_checkpointing
        assert not resumed.model.get_input_embeddings()(torch.tensor([[1, 2]])).requires_grad
        (tmp_path / "cpu-checkpoint-replay.json").write_text(json.dumps(result) + "\n")
    run = json.loads((tmp_path / "recovery/run.json").read_text())
    tokenization = run["metadata"]["task_identity"]["tokenization"]
    assert tokenization["model"] == identity["name"]
    assert tokenization["tokenizer_revision"] == identity["revision"]
    assert placement_report(resumed.model, resumed.handle, device="cpu", originals_on_cpu=True)[
        "coherent"
    ]
    corrupted = torch.load(tmp_path / "replayed.pt", weights_only=True)
    corrupted["exposure"]["answer_tokens"] += 1
    torch.save(corrupted, tmp_path / "replayed.pt")
    assert not compare_recovery(tmp_path)["extended_state_passed"]


def test_freeze_rejects_unaccepted_or_missing_numerical_artifacts(tmp_path):
    from gate_evaluation import content_digest

    settings = {"model_spec": {"path": str(tmp_path / "missing"), "sha256": "unverified"}}
    settings["identity_sha256"] = content_digest(settings)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(FileNotFoundError):
        freeze(path, tmp_path / "missing-acceptance")


@pytest.mark.parametrize("supported_length", [2048, 297])
def test_freeze_seals_four_existing_worker_plans_and_blocks_false_acceptance(
    tmp_path, monkeypatch, supported_length
):
    from test_model_spec import model, spec_file

    import lora_campaign
    import prepare_scaling_qualification as preparation
    from gate_evaluation import content_digest

    model_path, spec = spec_file(tmp_path, model())
    pools, historical = fixture_pools()
    manifest = make_contract(pools, {}, historical, 22)
    contract = tmp_path / "contract.json"
    contract.write_text("{}")
    source = tmp_path / "source-manifest.json"
    source.write_text("{}")
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text("{}")
    for family in ("independent", "cutoff"):
        (tmp_path / f"{family}-targets.json").write_text("[]")
    monkeypatch.setattr(preparation, "load_contract", lambda path: (manifest, pools))
    core_paths = []

    def runtime_manifest(path):
        core_paths.append(Path(path))
        return {"fixture": "runtime"}

    monkeypatch.setattr(lora_campaign, "runtime_manifest", runtime_manifest)
    root = tmp_path / "qualification"
    settings = {
        "max_supported_length": supported_length,
        "model_spec": preparation.reference(model_path),
        "fixture_declaration": preparation.reference(fixtures),
        "source_snapshot": preparation.reference(source),
        "source_head": "frozen-fixture",
        "contract": preparation.reference(contract),
        "required_numerical_acceptance": str(tmp_path / "scientific-numerical-acceptance-v2.json"),
        "runtime": str(tmp_path),
        "artifact_root": str(root),
        "factors_root": str(tmp_path),
        "lease_root": str(tmp_path / "leases"),
        "devices": [
            {"host": "bumbershoot1", "uuid": "GPU-first", "model": "RTX 3090"},
            {"host": "bumbershoot2", "uuid": "GPU-second", "model": "RTX 4090"},
        ],
        "microbatches": [1, 2],
        "update_tasks": ["counterfact", "fever"],
        "fixtures": {
            "tokenization": {"max_length": 2048},
            "representative_shapes": {
                t: {"task": t, "example_id": "fixed", "row_sha256": "fixed"} for t in TASKS
            },
            "longest_shape": {
                "task": "fever",
                "example_id": "long",
                "row_sha256": "long",
                "tokens": 297,
            },
            "training_exposure": {
                t: {"ids": ["fixed"], "answer_tokens": 1, "input_tokens": 2}
                for t in ("counterfact", "fever")
            },
        },
    }
    if supported_length < 2048:
        audit = tmp_path / "length-audit.json"
        audit.write_text(
            json.dumps(
                {
                    "model_identity_sha256": spec["identity_sha256"],
                    "contract": settings["contract"],
                    "maximum": {"tokens": 297},
                    "supervised_maximum": 297,
                }
            )
        )
        settings.update(
            sequence_length_audit=preparation.reference(audit), padding_stress_length=512
        )
    settings["identity_sha256"] = content_digest(settings)
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps(settings))
    acceptance_path = tmp_path / "scientific-numerical-acceptance-v2.json"
    acceptance_path.write_text(
        json.dumps({"accepted_roundoff": False, "factor_sources": spec["factors"]})
    )
    with pytest.raises(ValueError, match="unresolved"):
        freeze(settings_path, acceptance_path)
    assert not root.exists()
    acceptance_path.write_text(
        json.dumps({"accepted_roundoff": True, "factor_sources": spec["factors"]})
    )
    refs = freeze(settings_path, acceptance_path)
    assert len(refs) == 4
    from importlib.metadata import distribution

    actual_core_site = Path(distribution("torch").locate_file("")).resolve()
    assert core_paths == [actual_core_site.parents[2]]
    assert core_paths[0] != Path(settings["runtime"])
    outputs = []
    for ref in refs:
        plan = json.loads(Path(ref["path"]).read_text())
        assert len(plan["jobs"]) == 6
        assert {j["formulation"] for j in plan["jobs"]} == {"independent", "cutoff", "lora"}
        assert plan["source_snapshot"] == settings["source_snapshot"]
        assert plan["configuration_generator"] == preparation.reference(preparation.__file__)
        runtime = json.loads(Path(plan["runtime_manifest"]["path"]).read_text())
        assert runtime["execution_runtime"] == settings["runtime"]
        assert runtime["resolved_torch_site_packages"] == str(actual_core_site)
        assert all(j["run_config"]["max_steps"] == 3 for j in plan["jobs"])
        assert all(
            j["run_config"]["microbatch_size"] * j["run_config"]["accumulation_steps"] == 128
            for j in plan["jobs"]
        )
        stress = 2048 if supported_length == 2048 else 512
        assert all(j["campaign_supported_length"] == supported_length for j in plan["jobs"])
        assert all(
            j["qualification_shapes"][f"supported_{stress}"]["padded_length"] == stress
            for j in plan["jobs"]
        )
        assert plan["factor_configuration"][
            "scientific-numerical-acceptance-v2.json"
        ] == preparation.reference(acceptance_path)
        outputs.extend(j["output"] for j in plan["jobs"])
    assert len(set(outputs)) == 24


def test_bounded_support_requires_matching_audit_and_covers_every_role(tmp_path):
    from test_model_spec import model, spec_file

    from prepare_scaling_qualification import qualification_shape_inputs, reference

    path, spec = spec_file(tmp_path, model())
    settings = {
        "model_spec": reference(path),
        "contract": {"path": "frozen-contract", "sha256": "frozen"},
        "max_supported_length": 297,
        "padding_stress_length": 512,
        "fixtures": {
            "tokenization": {"max_length": 2048},
            "longest_shape": {"tokens": 297},
            "representative_shapes": {},
        },
    }
    with pytest.raises(ValueError, match="bound sequence-length audit"):
        qualification_shape_inputs(settings)
    audit = {
        "model_identity_sha256": spec["identity_sha256"],
        "contract": settings["contract"],
        "maximum": {"tokens": 297},
        "supervised_maximum": 297,
    }
    audit_path = tmp_path / "length-audit.json"

    def bind_audit():
        audit_path.write_text(json.dumps(audit))
        settings["sequence_length_audit"] = reference(audit_path)

    bind_audit()
    assert qualification_shape_inputs(settings)["padded"]["padded_length"] == 512
    audit["maximum"]["tokens"] = 298  # E.g. a longer assessment candidate.
    bind_audit()
    with pytest.raises(ValueError, match="exceeds support"):
        qualification_shape_inputs(settings)
    audit["maximum"]["tokens"] = 297
    audit["model_identity_sha256"] = "different-basis"
    bind_audit()
    with pytest.raises(ValueError, match="different inputs"):
        qualification_shape_inputs(settings)
    settings["padding_stress_length"] = 296
    with pytest.raises(ValueError, match="cover actual rows"):
        qualification_shape_inputs(settings)


@pytest.mark.parametrize("length", [512, 2048])
@pytest.mark.parametrize("corrupt", [None, "answer_ce", "actual_input_tokens", "target_tokens"])
def test_every_padded_shape_checks_valid_tokens_and_ce(tmp_path, monkeypatch, length, corrupt):
    import supervised_campaign as campaign
    from gate_evaluation import content_digest

    pools, historical = fixture_pools()
    manifest = make_contract(pools, {}, historical, 22)
    row = task_data(manifest, pools, "fever", "fitting").supervised[0]
    reference = {
        "task": "fever",
        "example_id": row["example_id"],
        "row_sha256": content_digest(row),
    }

    def probe(*args, padded_length, **kwargs):
        result = {"answer_ce": 1.0, "actual_input_tokens": 20, "target_tokens": 1}
        if padded_length is not None and corrupt is not None:
            result[corrupt] += 0.01 if corrupt == "answer_ce" else 1
        return result

    monkeypatch.setattr(campaign, "shape_probe", probe)
    job = {
        "run_config": {"microbatch_size": 1},
        "qualification_shapes": {
            "longest_observed": reference,
            f"supported_{length}": reference | {"padded_length": length},
        },
    }
    if corrupt is None:
        assert f"supported_{length}" in campaign.qualification_shapes(
            None, None, CharacterTokenizer(), manifest, pools, job, output=tmp_path
        )
    else:
        with pytest.raises(RuntimeError, match="Right-padding"):
            campaign.qualification_shapes(
                None, None, CharacterTokenizer(), manifest, pools, job, output=tmp_path
            )
