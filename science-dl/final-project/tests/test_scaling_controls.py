"""Exercise phased controls with the actual shared gates, PEFT and task scorers."""

import json
from copy import deepcopy
from dataclasses import asdict

import pytest
import torch
from test_gate_evaluation import Model, Tokenizer
from test_supervised_tasks import fixture_pools

import qwen_gates as qg
import scaling_control_helpers as controls
import supervised_tasks as st
from prepare_scaling_models import content_digest


@pytest.fixture(params=("mlp", "attention"))
def prepared(request):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    if request.param == "attention":
        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(
            hidden_size=8,
            intermediate_size=12,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            vocab_size=128,
        )
        config._name_or_path = qg.MODEL
        config._commit_hash = qg.REVISION
        config._attn_implementation = "eager"
        model = Qwen3ForCausalLM(config).float().eval().requires_grad_(False)
    else:
        model = Model().eval().requires_grad_(False)
    model.config.max_position_embeddings = 2048
    targets = [
        qg.GateTarget(layer, projection, "independent", initial_gates=0.99)
        for layer in range(model.config.num_hidden_layers)
        for projection in qg.PROJECTIONS
    ]
    handle = qg.apply_gates(model, targets)
    artifacts = handle.factor_artifacts()
    handle.restore()
    descriptors = [
        {
            "module_path": f"model.layers.{target.layer}.mlp.{target.projection}",
            "shape": list(
                model.get_submodule(
                    f"model.layers.{target.layer}.mlp.{target.projection}"
                ).weight.shape
            ),
            "rank": min(
                model.get_submodule(
                    f"model.layers.{target.layer}.mlp.{target.projection}"
                ).weight.shape
            ),
            "bias": model.get_submodule(f"model.layers.{target.layer}.mlp.{target.projection}").bias
            is not None,
        }
        for target in targets
    ]
    spec = {
        "model": {"name": qg.MODEL, "revision": qg.REVISION},
        "tokenizer": {"name": qg.MODEL, "revision": qg.REVISION},
        "targets": descriptors,
        "identity_sha256": "tiny-fixture",
    }
    tasks = {}
    for task in st.TASKS:
        row = {"example_id": task + ":selection", "group_id": task + ":group", "question": "a"}
        if task in ("counterfact", "hotpotqa", "wikidataqa"):
            row["answer"] = " x"
            protocol = {
                "kind": "generation",
                "primary_metric": "generation_accuracy",
                "max_new_tokens": 10,
            }
            supervised = [row]
        else:
            row |= {
                "candidates": [" x", " y", " z"],
                "labels": [1, 1, 0] if task == "truthfulqa" else [1, 0, 0],
            }
            protocol = {
                "kind": "mc2" if task == "truthfulqa" else "candidate",
                "primary_metric": "mc2" if task == "truthfulqa" else "accuracy",
            }
            supervised = [
                {
                    "example_id": task + ":pointwise",
                    "group_id": row["group_id"],
                    "question": "a true claim",
                    "answer": " true",
                }
            ]
        tasks[task] = asdict(
            st.TaskData(
                task,
                "selection_validation",
                supervised,
                [row],
                protocol,
                {"task": task},
            )
        )
    bundle = {
        "schema_version": 1,
        "model": spec["model"],
        "model_identity_sha256": spec["identity_sha256"],
        "forms": list(controls.FORMS),
        "optimizer_steps": 0,
        "numerical_examples": [
            {"example_id": "fit:short", "group_id": "fit:g1", "question": "a", "answer": " x"},
            {
                "example_id": "fit:long",
                "group_id": "fit:g2",
                "question": "a long q",
                "answer": " xy\0",
            },
        ],
        "tasks": tasks,
    }
    bundle["identity_sha256"] = content_digest(bundle)
    return model, Tokenizer(), spec, artifacts, bundle


def test_phased_forms_use_all_scorers_restore_backbone_and_never_accept(prepared, tmp_path):
    pytest.importorskip("peft", reason="Complete controls require the maintained LoRA group")
    model, tokenizer, spec, artifacts, bundle = prepared
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    result = controls.run_control_forms(
        model,
        tokenizer,
        spec,
        artifacts,
        bundle,
        tmp_path / "controls",
        test_shapes=True,
    )
    assert result["complete_form_coverage"]
    assert result["roundoff_candidate_checks_passed"]
    assert result["accepted_roundoff"] is False
    assert result["optimizer_steps"] == 0
    assert result["all_original_cpu_factors_unchanged"]
    assert not (tmp_path / "controls/scientific-numerical-acceptance-v2.json").exists()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, before[name])
    for form in controls.FORMS:
        evidence = result["forms"][form]
        assert evidence["residency"]["unused_originals_cpu"]
        assert evidence["residency"]["cached_original_factors_cpu"]
        assert evidence["adapter_state_unchanged"] and evidence["no_gradients_created"]
        scores = json.loads((tmp_path / "controls" / form / "task-results.json").read_text())
        assert list(scores) == list(st.TASKS)
        truth = scores["truthfulqa"]
        assert truth["metrics"]["primary_metric"] == "mc2"
        assert truth["metrics"]["supervised_answer_tokens"] != truth["metrics"]["answer_tokens"]
    assert result["forms"]["lora_zero"]["adaptation"]["all_B_exact_zero"]
    assert result["forms"]["independent_near_open"]["adaptation"]["initialization_profile_passed"]
    cutoff = result["forms"]["cutoff_near_open"]["adaptation"]
    assert all(p["temperature_fraction"] == 1 / 32 for p in cutoff["gate_profiles"].values())
    source = torch.load(tmp_path / "controls/source/numerical-outputs.pt", weights_only=True)
    assert source[-1]["input_ids"].shape[0] == 2
    assert source[-1]["labels"][1, -1].item() == tokenizer.eos_token_id
    assert source[-1]["attention_mask"][0, -1].item() == 0


def test_changed_backbone_stops_with_preserved_measurements(prepared, tmp_path, monkeypatch):
    model, tokenizer, spec, artifacts, bundle = prepared
    real = controls.evaluate_task
    changed = False

    def corrupt(*args, **kwargs):
        nonlocal changed
        result = real(*args, **kwargs)
        if not changed:
            with torch.no_grad():
                next(model.parameters()).add_(0.1)
            changed = True
        return result

    monkeypatch.setattr(controls, "evaluate_task", corrupt)
    with pytest.raises(ValueError, match="Frozen/control state changed"):
        controls.run_control_forms(
            model,
            tokenizer,
            spec,
            artifacts,
            bundle,
            tmp_path / "failed",
            forms=("source",),
            test_shapes=True,
        )
    state = json.loads((tmp_path / "failed/source/state-and-cost.json").read_text())
    assert state["installed_frozen_unchanged"] is False
    assert (tmp_path / "failed/source/numerical-outputs.pt").is_file()
    assert not (tmp_path / "failed/source_repeat").exists()


def test_nonfinite_outputs_are_saved_before_scoring_or_acceptance(prepared, tmp_path, monkeypatch):
    model, tokenizer, spec, artifacts, bundle = prepared
    real = model.forward

    def nonfinite(*args, **kwargs):
        result = real(*args, **kwargs)
        result.logits[0, 0, 0] = float("nan")
        return result

    monkeypatch.setattr(model, "forward", nonfinite)
    with pytest.raises(ValueError, match="Nonfinite outputs retained"):
        controls.run_control_forms(
            model,
            tokenizer,
            spec,
            artifacts,
            bundle,
            tmp_path / "nonfinite",
            forms=("source",),
            test_shapes=True,
        )
    raw = torch.load(tmp_path / "nonfinite/source/numerical-outputs.pt", weights_only=True)
    assert raw[0]["finite"] is False
    assert not bool(raw[0]["logits"].isfinite().all())
    assert not (tmp_path / "nonfinite/source/task-results.json").exists()


def test_execution_seal_rejects_changed_helper(tmp_path, monkeypatch):
    import qualify_scaling_controls as command
    from prepare_scaling_models import digest_file

    script = tmp_path / "qualify_scaling_controls.py"
    helper = tmp_path / "scaling_control_helpers.py"
    script.write_text("control source\n")
    helper.write_text("helper source\n")
    manifest = tmp_path / "source-manifest.json"
    content = {"files": {path.name: digest_file(path) for path in (script, helper)}}
    manifest.write_text(json.dumps(content))
    monkeypatch.setattr(command, "__file__", str(script))
    assert command.verify_source(manifest, digest_file(manifest)) == content
    helper.write_text("changed helper source\n")
    with pytest.raises(ValueError, match="Reviewed input bytes changed"):
        command.verify_source(manifest, digest_file(manifest))


def test_bundle_rejects_role_and_task_omissions_even_with_new_checksum(prepared):
    _, _, spec, _, bundle = prepared
    bad = deepcopy(bundle)
    bad["tasks"]["fever"]["role"] = "assessment"
    bad.pop("identity_sha256")
    bad["identity_sha256"] = content_digest(bad)
    with pytest.raises(ValueError, match="selection role"):
        controls.validate_bundle(bad, spec)
    bad = deepcopy(bundle)
    del bad["tasks"]["truthfulqa"]
    bad.pop("identity_sha256")
    bad["identity_sha256"] = content_digest(bad)
    with pytest.raises(ValueError, match="coverage"):
        controls.validate_bundle(bad, spec)


def test_numeric_comparison_rejects_changed_masks_and_counts(prepared):
    model, tokenizer, spec, _, bundle = prepared
    collator = controls.collator_for(tokenizer, spec)
    batches = controls.numerical_batches(collator, bundle["numerical_examples"])
    captures = controls.capture_numerics(
        model, batches, [t["module_path"] for t in spec["targets"]], "cpu"
    )
    bad = deepcopy(captures)
    bad[-1]["labels"][0, 0] = 1
    with pytest.raises(ValueError, match="encoding/mask"):
        controls.compare_numerics(bad, captures)
    bad = deepcopy(captures)
    bad[-1]["answer_tokens"][0] += 1
    with pytest.raises(ValueError, match="count mismatch"):
        controls.compare_numerics(bad, captures)


def test_empty_or_prediction_changing_evidence_cannot_pass():
    with pytest.raises(ValueError, match="coverage"):
        controls.comparison_checks([], {})
    flags = {
        "finite_loss_and_score_effects": True,
        "expected_exact_identity": False,
        "valid_output_relative_floor": True,
        "answer_CE_floor": True,
        "all_task_predictions_equal": False,
        "all_task_CE_floor": True,
        "all_task_primary_floor": True,
    }
    assert not controls.candidate_passed(flags)


def test_diagnostic_continuation_preserves_failed_CE_and_all_hard_stops():
    checks = {
        "finite_loss_and_score_effects": True,
        "expected_exact_identity": False,
        "valid_output_relative_floor": True,
        "answer_CE_floor": False,
        "all_task_predictions_equal": True,
        "all_task_CE_floor": False,
        "all_task_primary_floor": True,
        "exact_all_positions_outputs": True,
        "exact_all_task_scores": False,
    }
    assert not controls.candidate_passed(checks)
    assert not controls.comparison_can_continue(checks)
    assert controls.comparison_can_continue(checks, collect_ce_violations=True)
    for key in (
        "finite_loss_and_score_effects",
        "valid_output_relative_floor",
        "all_task_predictions_equal",
        "all_task_primary_floor",
    ):
        assert not controls.comparison_can_continue(
            checks | {key: False}, collect_ce_violations=True
        )
    assert not controls.comparison_can_continue(
        checks | {"expected_exact_identity": True}, collect_ce_violations=True
    )
    assert checks["all_task_CE_floor"] is False


def test_collected_CE_failure_never_becomes_positive_candidate(prepared, tmp_path, monkeypatch):
    pytest.importorskip("peft", reason="Complete controls require maintained PEFT")
    model, tokenizer, spec, artifacts, bundle = prepared
    original = controls.comparison_checks
    injected = False

    def record_failure(*args, **kwargs):
        nonlocal injected
        result = original(*args, **kwargs)
        if not injected and not result["expected_exact_identity"]:
            result["all_task_CE_floor"] = False
            injected = True
        return result

    monkeypatch.setattr(controls, "comparison_checks", record_failure)
    result = controls.run_control_forms(
        model,
        tokenizer,
        spec,
        artifacts,
        bundle,
        tmp_path / "diagnostic",
        test_shapes=True,
        collect_ce_violations=True,
    )
    assert result["complete_form_coverage"]
    assert result["roundoff_candidate_checks_passed"] is False
    assert result["accepted_roundoff"] is False
    assert result["original_comparison_checks"]["dense_svd_vs_source"]["all_task_CE_floor"] is False
    assert result["original_comparison_checks"]["dense_svd_vs_source"]["candidate_passed"] is False
    assert result["forms"]["lora_zero"]["adaptation"]["all_B_exact_zero"]
    assert result["optimizer_steps"] == 0


def test_wrong_collator_identity_is_rejected_before_controls(prepared, monkeypatch):
    _, tokenizer, spec, _, _ = prepared
    base = controls.AnswerOnlyCollator

    class WrongMetadata(base):
        def tokenization_metadata(self):
            return super().tokenization_metadata() | {
                "model": qg.MODEL,
                "tokenizer_revision": qg.REVISION,
            }

    monkeypatch.setattr(controls, "AnswerOnlyCollator", WrongMetadata)
    wrong = deepcopy(spec)
    wrong["tokenizer"] = {"name": "Qwen/Qwen3-4B-Base", "revision": "a" * 40}
    with pytest.raises(ValueError, match="actual model/tokenizer"):
        controls.collator_for(tokenizer, wrong, require_metadata=True)


def test_extra_trainable_backbone_is_not_hidden_by_control_handle(prepared):
    model, _, spec, artifacts, _ = prepared
    with controls.installed_form(
        model, spec, artifacts, "independent_near_open", test_shapes=True
    ) as (handle, _):
        next(model.parameters()).requires_grad_(True)
        report = controls.adaptation_checks(model, handle, "independent_near_open", spec)
        assert not report["adapter_only_trainability"]
        assert not report["passed"]
    assert not next(model.parameters()).requires_grad


def test_fixture_resolution_preserves_complete_groups_and_truthful_roles():
    pools, historical = fixture_pools()
    manifest = st.make_contract(pools, {}, historical, 22)
    reference = {
        "path": "/frozen/contract.json",
        "sha256": "fixture",
        "identity_sha256": manifest["identity_sha256"],
    }
    declaration = {"contract": reference, "tasks": []}
    for task in st.TASKS:
        selection = st.task_data(manifest, pools, task, "selection_validation")
        group = selection.evaluation[0]["group_id"]
        declaration["tasks"].append(
            {
                "task": task,
                "selection_group_ids": [group],
                "selection_example_ids": [
                    r["example_id"] for r in selection.evaluation if r["group_id"] == group
                ],
            }
        )
    fit = st.task_data(manifest, pools, "counterfact", "fitting")
    numerical = {"role": "fitting", "contract": reference, "examples": fit.supervised[:2]}
    spec = {"model": {"name": qg.MODEL, "revision": qg.REVISION}, "identity_sha256": "fixture"}
    bundle = controls.resolve_fixture_bundle(spec, numerical, declaration, manifest, pools)
    controls.validate_bundle(bundle, spec)
    assert bundle["tasks"]["truthfulqa"]["protocol"]["kind"] == "mc2"
    bad = deepcopy(declaration)
    bad["tasks"][0]["selection_example_ids"] = []
    with pytest.raises(ValueError, match="incomplete"):
        controls.resolve_fixture_bundle(spec, numerical, bad, manifest, pools)
    bad_numerical = deepcopy(numerical)
    bad_numerical["examples"][0]["answer"] = " altered"
    with pytest.raises(ValueError, match="exact frozen fitting"):
        controls.resolve_fixture_bundle(spec, bad_numerical, declaration, manifest, pools)
