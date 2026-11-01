"""Explicit own-run reporting: matched archives qualify comparisons, never shared-base PASS."""

import copy
import json
from pathlib import Path

import pytest
from test_campaign_contexts import sign, write
from test_summarize_supervised_campaign import lora_campaign_fixture

import summarize_supervised_campaign as r


def own_fixture(
    tmp, monkeypatch, *, families=("cutoff", "lora"), step_zero=False, drift=True, omit_replay=False
):
    plan_path, index = lora_campaign_fixture(tmp)
    plan = r.read(plan_path)
    templates = {
        j["task"]: (
            copy.deepcopy(j),
            r.read(Path(j["output"]) / "report.json"),
            r.read(Path(j["output"]) / "registry.json"),
        )
        for j in plan["jobs"]
    }
    model = {"name": "fixture/model-17", "revision": "fixture-revision"}
    tokenizer = {
        "model": model["name"],
        "tokenizer_revision": model["revision"],
        "max_length": 2048,
        "padding_side": "right",
        "truncation": "reject",
    }
    packages = {
        k: "fixture-version"
        for k in ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")
    }
    runtime = {
        "python": "fixture-python",
        "packages": packages,
        "peft_sources": {"fixture.py": "fixture"},
    }
    runtime_ref = write(tmp / "runtime-own.json", runtime)
    targets = []
    for layer in range(28):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            targets.append(
                {
                    "module_path": f"model.layers.{layer}.mlp.{projection}",
                    "shape": [1024, 3072] if projection == "down_proj" else [3072, 1024],
                    "rank": 1024,
                }
            )
    spec = {
        "model": model,
        "config": {"num_hidden_layers": 28, "hidden_size": 1024, "intermediate_size": 3072},
        "targets": targets,
    }
    spec_ref = sign(tmp / "model-spec.json", spec)
    scorer = r.digest({"fixture": "same immutable scorer"})
    source_ref = write(
        tmp / "source-manifest.json",
        {"head": plan["source_head"], "files": {"suite_scoring.py": scorer}},
    )
    profile = {
        "model": model,
        "batch_size": 1,
        "max_length": 2048,
        "software": packages,
        "python": "fixture-python",
        "cuda_runtime": "fixture-cuda",
        "scorer_sha256": scorer,
        "numerics": {
            "dtype": "float32",
            "attention": "eager",
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "deterministic_algorithms": True,
        },
    }
    baseline_ref = r.read(index)["artifacts"]["baseline-plan.json"]
    baseline = r.read(baseline_ref["path"])
    original_rows = r.read(tmp / "assessment.json")["rows"]
    for variant, entry in baseline["tasks"].items():
        task = "truthfulqa" if variant.startswith("truthfulqa") else variant
        entry["assessment"]["identity"].update(
            task=task,
            evaluation_variant=variant,
            protocol_sha256=r.digest({"variant": variant}),
            manifest_identity_sha256="fixture-contract",
        )
    baseline_ref = write(Path(baseline_ref["path"]), baseline)
    write(index, {"artifacts": {"baseline-plan.json": baseline_ref}})
    jobs = []
    for family in families:
        for task in r.TASKS:
            job = copy.deepcopy(templates[task][0])
            job.update(
                id=f"{task}-{family}",
                formulation=family,
                output=str(tmp / "runs" / f"{task}-{family}"),
                evaluation_batch=1,
            )
            if omit_replay and family == "cutoff" and task == "counterfact":
                job["verify_portable_replay"] = False
            jobs.append(job)
    plan.update(
        jobs=jobs,
        model=model,
        tokenizer_max_length=2048,
        numerics={"dtype": "float32", "attention": "eager"},
        source_snapshot=source_ref,
        runtime_manifest=runtime_ref,
        model_spec=spec_ref,
    )
    sign(plan_path, plan)
    queue = {"plan": plan["identity_sha256"], "jobs": {}}
    for job in jobs:
        task, family, root = job["task"], job["formulation"], Path(job["output"])
        raw, entry = copy.deepcopy(templates[task][1]), copy.deepcopy(templates[task][2])
        raw.update(plan=plan["identity_sha256"], job=job)
        raw["hardware"].update(
            cuda_runtime="fixture-cuda", python="fixture-python", torch="fixture-version"
        )
        if job.get("verify_portable_replay") is False:
            raw["checks"].pop("resume")
            raw["checks"].pop("frozen_resume")
            raw["portable_replay"] = {"performed": False, "optimizer_updates": 0}
        raw["adaptation"]["module_paths"] = [target["module_path"] for target in targets]
        if family != "lora":
            raw["factors"] = raw.pop("adaptation")
            raw["factors"]["trainable_parameters"] = 84 if family == "cutoff" else 86016
            entry.pop("adaptation", None)
        history = r.checked(raw["training_history"]).read_text()
        zero = step_zero and family == "cutoff" and task == "truthfulqa"
        if zero:
            records = [json.loads(line) for line in history.splitlines()]
            for record in records:
                if record.get("validation/step") == 0:
                    record.update({"validation/primary_score": 0.7, "validation/selection_ce": 0.6})
                if record.get("validation/step") == 1:
                    record.update({"validation/primary_score": 0.5, "validation/selection_ce": 1.0})
            history = "\n".join(json.dumps(record) for record in records) + "\n"
            raw.update(
                selection={"step": 0, "primary_score": 0.7, "selection_ce": 0.6},
                patience={
                    "anchor_score": 0.7,
                    "anchor_examples": 0,
                    "last_step": 1,
                    "stop_reason": "validation_score_plateau",
                },
                stop_reason="validation_score_plateau",
            )
        history_path = root / "fit/training-history.jsonl"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(history)
        raw["training_history"] = r.reference(history_path)
        write(
            root / "fit/run.json",
            {
                "software": {**packages, "python": "fixture-python"},
                "metadata": {
                    "task_identity": {
                        "campaign_plan": plan["identity_sha256"],
                        "source_head": plan["source_head"],
                        "model_manifest": spec["identity_sha256"],
                        "tokenization": tokenizer,
                    }
                },
            },
        )
        variants = (
            ("truthfulqa_mc2", "truthfulqa_mc1", "truthfulqa_laser_pointwise")
            if task == "truthfulqa"
            else (task,)
        )
        base_score = 0.50001 if drift and family == "lora" else 0.5
        for stage in ("base", "initial", "selected"):
            raw[f"{stage}_assessment"] = {}
            for variant in variants:
                score = (
                    base_score
                    if stage == "base" or (stage == "initial" and family == "lora")
                    else 0.6
                    if stage == "initial" or zero
                    else 0.7
                )
                rows = copy.deepcopy(original_rows)
                for row in rows:
                    row["primary_score"] = score
                    row["answer_nll"] = row["answer_tokens"] * (
                        0.25 if variant == "truthfulqa_laser_pointwise" else 1.5
                    )
                archive = {
                    "identity": baseline["tasks"][variant]["assessment"]["identity"],
                    "rows": rows,
                    "metrics": r.metrics(rows),
                    "measurement_configuration": profile,
                    "tokenization": tokenizer,
                }
                ref = write(root / "assessment" / stage / (variant + ".json"), archive)
                raw[f"{stage}_assessment"][variant] = {
                    **ref,
                    "identity": archive["identity"],
                    "metrics": archive["metrics"],
                }
        raw_ref = write(root / "report.json", raw)
        entry.update(
            plan=plan["identity_sha256"],
            task=task,
            formulation=family,
            report=raw_ref,
            selection=raw["selection"],
            selected=write(root / "selected.json", {"fixture": family}),
        )
        if family == "lora":
            entry["adaptation"] = raw["adaptation"]
        write(root / "registry.json", entry)
        queue["jobs"][job["id"]] = {"status": "completed", "output": str(root)}
    write(tmp / "queue.json", queue)
    policy_ref = write(
        tmp / "reviewed-policy.json",
        {
            "reviewer": "029",
            "policy_id": "qualified-own-run-baselines-v1-PROPOSED",
            "raw_reports_or_tolerances_changed": False,
        },
    )
    monkeypatch.setattr(r, "REVIEWED_OWN_RUN_POLICY", policy_ref["sha256"])
    return plan_path, index, policy_ref


def collect_own(fixture):
    plan, index, policy = fixture
    return r.collect(
        plan, index, repetitions=5, baseline_mode=r.OWN_RUN_BASELINE_POLICY, reviewed_policy=policy
    )


def change_case(plan_path, edit):
    plan = r.read(plan_path)
    job = plan["jobs"][0]
    root = Path(job["output"])
    raw = r.read(root / "report.json")
    edit(raw, root)
    ref = write(root / "report.json", raw)
    registry = r.read(root / "registry.json")
    registry["report"] = ref
    write(root / "registry.json", registry)


def change_archive(raw, stage, edit):
    variant = "truthfulqa_mc2" if raw["job"]["task"] == "truthfulqa" else raw["job"]["task"]
    ref = raw[f"{stage}_assessment"][variant]
    archive = r.read(ref["path"])
    edit(archive)
    ref = write(Path(ref["path"]), archive)
    raw[f"{stage}_assessment"][variant] = {
        **ref,
        "identity": archive["identity"],
        "metrics": archive["metrics"],
    }


def test_explicit_own_run_drift_keeps_strict_fail_and_exact_deltas(tmp_path, monkeypatch):
    fixture = own_fixture(tmp_path, monkeypatch)
    strict = r.collect(fixture[0], fixture[1], repetitions=5)
    with pytest.raises(ValueError, match="Matched base scores disagree"):
        r.publish(copy.deepcopy(strict), tmp_path / "strict-fails")
    own = collect_own(fixture)
    assert own["strict_shared_baseline_diagnostic"]["status"] == "FAIL"
    assert own["strict_shared_baseline_diagnostic"]["abs_tol"] == 1e-12
    assert own["publication_authorization"]["status"] == "not_granted"
    assert (
        own["fit_coverage"]["validated_cases"] == 16
        and own["fit_coverage"]["full_24_complete"] is False
    )
    for row in own["completed"]:
        assert (
            row["selected_minus_base"]
            == row["selected"]["primary_score"] - row["base"]["primary_score"]
        )
        assert row["paired_uncertainty"]["repetitions"] == 5
        assert row["portable_replay"] is None
    assert (
        own["macro"]["cutoff"]["selected_minus_base"] != own["macro"]["lora"]["selected_minus_base"]
    )
    output = tmp_path / "own-qualified"
    r.publish(copy.deepcopy(own), output)
    text = (output / "README.md").read_text()
    assert "Own dense" in text and "| Dataset | Base model |" not in text
    assert "95% paired CI" in text
    assert any(
        item["difference"] != 0
        for item in own["strict_shared_baseline_diagnostic"]["raw_differences"]
    )
    assert "diagnostic: FAIL" in text and "not a global scientific/publication PASS" in text
    assert r.read(output / "shared-baseline-diagnostic.json")["status"] == "FAIL"


@pytest.mark.parametrize(
    "damage", ["missing_policy", "wrong_policy_hash", "unknown_mode", "policy_with_strict"]
)
def test_policy_requires_explicit_exact_opt_in(tmp_path, monkeypatch, damage):
    fixture = own_fixture(tmp_path, monkeypatch)
    kwargs = {"baseline_mode": r.OWN_RUN_BASELINE_POLICY, "reviewed_policy": fixture[2]}
    if damage == "missing_policy":
        kwargs.pop("reviewed_policy")
    if damage == "wrong_policy_hash":
        kwargs["reviewed_policy"] = {**fixture[2], "sha256": "0" * 64}
    if damage == "unknown_mode":
        kwargs["baseline_mode"] = "ignore-baseline-errors"
    if damage == "policy_with_strict":
        kwargs["baseline_mode"] = r.STRICT_BASELINE_POLICY
    with pytest.raises(ValueError):
        r.collect(fixture[0], fixture[1], repetitions=5, **kwargs)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_base",
        "cross_run_alias",
        "wrong_stage_alias",
        "role",
        "task",
        "group_order",
        "profile_batch",
        "profile_bool_batch",
        "profile_missing",
        "profile_scorer",
        "model_revision",
        "tokenizer_revision",
        "runtime",
        "native_case",
        "native_runtime",
        "native_model_manifest",
        "raw_candidate_score",
        "omitted_checks_fake_pass",
    ],
)
def test_own_run_rejects_invalid_case_baselines_profiles_and_native_checks(
    tmp_path, monkeypatch, damage
):
    fixture = own_fixture(tmp_path, monkeypatch)

    def edit(raw, root):
        task = raw["job"]["task"]
        if damage == "missing_base":
            raw["base_assessment"].pop(task)
        elif damage == "cross_run_alias":
            other = r.read(tmp_path / "runs" / (task + "-lora") / "report.json")
            raw["base_assessment"][task] = other["base_assessment"][task]
        elif damage == "wrong_stage_alias":
            raw["base_assessment"][task] = raw["selected_assessment"][task]
        elif damage == "native_case":
            native = r.read(root / "fit/run.json")
            native["metadata"]["task_identity"]["campaign_plan"] = "wrong-case"
            write(root / "fit/run.json", native)
        elif damage in {"native_runtime", "native_model_manifest"}:
            native = r.read(root / "fit/run.json")
            if damage == "native_runtime":
                native["software"]["torch"] = "wrong-runtime"
            else:
                native["metadata"]["task_identity"]["model_manifest"] = "wrong-manifest"
            write(root / "fit/run.json", native)
        elif damage == "raw_candidate_score":
            raw["selected_assessment"][task]["metrics"] = {
                **raw["selected_assessment"][task]["metrics"],
                "primary_score": 0.9,
            }
        elif damage == "omitted_checks_fake_pass":
            raw["checks"].pop("resume")
            raw["checks"].pop("frozen_resume")
            raw["portable_replay"] = {"performed": True, "optimizer_updates": 0}
        else:

            def archive_edit(x):
                if damage == "role":
                    x["identity"] = {**x["identity"], "role": "selection_validation"}
                if damage == "task":
                    x["identity"] = {**x["identity"], "task": "wrong-case"}
                if damage == "group_order":
                    x["rows"][0]["group_id"] = "wrong-group"
                if damage == "profile_batch":
                    x["measurement_configuration"] = {
                        **x["measurement_configuration"],
                        "batch_size": 2,
                    }
                if damage == "profile_bool_batch":
                    x["measurement_configuration"] = {
                        **x["measurement_configuration"],
                        "batch_size": True,
                    }
                if damage == "profile_missing":
                    x.pop("measurement_configuration")
                if damage == "profile_scorer":
                    x["measurement_configuration"] = {
                        **x["measurement_configuration"],
                        "scorer_sha256": "wrong-source",
                    }
                if damage == "model_revision":
                    x["measurement_configuration"] = {
                        **x["measurement_configuration"],
                        "model": {"name": "fixture/model-17", "revision": "wrong-revision"},
                    }
                if damage == "tokenizer_revision":
                    x["tokenization"] = {
                        **x["tokenization"],
                        "tokenizer_revision": "wrong-revision",
                    }
                if damage == "runtime":
                    x["measurement_configuration"] = {
                        **x["measurement_configuration"],
                        "python": "wrong-runtime",
                    }

            change_archive(raw, "base", archive_edit)

    change_case(fixture[0], edit)
    with pytest.raises((ValueError, KeyError)):
        collect_own(fixture)


@pytest.mark.parametrize(
    "damage", ["diagnostic_pass", "publication_pass", "candidate_score", "delta", "duplicate_case"]
)
def test_own_run_export_rejects_relabeling_or_changed_scores(tmp_path, monkeypatch, damage):
    fixture = own_fixture(tmp_path, monkeypatch)
    summary = collect_own(fixture)
    if damage == "diagnostic_pass":
        summary["strict_shared_baseline_diagnostic"]["status"] = "PASS"
    if damage == "publication_pass":
        summary["publication_authorization"]["status"] = "PASS"
    if damage == "candidate_score":
        summary["completed"][0]["selected"] = {
            **summary["completed"][0]["selected"],
            "primary_score": 0.9,
        }
    if damage == "delta":
        summary["completed"][0]["selected_minus_base"] = 0.9
    if damage == "duplicate_case":
        summary["completed"].append(copy.deepcopy(summary["completed"][0]))
    with pytest.raises(ValueError):
        r.publish(summary, tmp_path / "must-not-publish")
    assert not (tmp_path / "must-not-publish").exists()


def test_full24_coverage_truthful_secondary_and_step_zero_are_explicit(tmp_path, monkeypatch):
    fixture = own_fixture(tmp_path, monkeypatch, families=r.SUPPORTED_FAMILIES, step_zero=True)
    summary = collect_own(fixture)
    assert summary["fit_coverage"]["full_24_complete"] is True
    for family in r.SUPPORTED_FAMILIES:
        assert summary["macro"][family]["tasks"] == list(r.TASKS)
    row = next(
        row
        for row in summary["completed"]
        if row["task"] == "truthfulqa" and row["formulation"] == "cutoff"
    )
    assert row["selection"]["step"] == 0
    assert set(row["secondary"]) == {"truthfulqa_mc1", "truthfulqa_laser_pointwise"}
    assert row["supervised_assessment_ce"]["selected"] != row["selected"]["scorer_ce"]
    assert "step 0: untrained near-open initialization" in "\n".join(
        r.own_run_overview(summary["completed"], families=summary["families"])
    )


def test_partial_own_run_keeps_incomplete_macro_unset(tmp_path, monkeypatch):
    fixture = own_fixture(tmp_path, monkeypatch)
    queue = r.read(tmp_path / "queue.json")
    queue["jobs"]["truthfulqa-lora"]["status"] = "queued"
    write(tmp_path / "queue.json", queue)
    summary = collect_own(fixture)
    assert summary["status"] == "incomplete"
    assert summary["macro"]["lora"]["score"] is None
    assert summary["fit_coverage"]["full_24_complete"] is False
    assert summary["strict_shared_baseline_diagnostic"]["status"] == "FAIL"


def test_equal_primary_scores_do_not_claim_logit_equivalence_or_publication(tmp_path, monkeypatch):
    summary = collect_own(own_fixture(tmp_path, monkeypatch, drift=False))
    assert summary["strict_shared_baseline_diagnostic"]["status"] == "PASS"
    assert (
        "not state/logit/CE or hardware equivalence"
        in summary["strict_shared_baseline_diagnostic"]["scope"]
    )
    assert summary["publication_authorization"]["status"] == "not_granted"


def test_legitimate_portable_replay_omission_stays_omitted(tmp_path, monkeypatch):
    summary = collect_own(own_fixture(tmp_path, monkeypatch, omit_replay=True))
    row = next(row for row in summary["completed"] if row["id"] == "counterfact-cutoff")
    assert row["portable_replay"] == {"performed": False, "optimizer_updates": 0}
    raw = r.read(r.checked(row["report"]))
    assert not {"resume", "frozen_resume"} & raw["checks"].keys()


def test_secondary_profile_drift_blocks_own_run_case(tmp_path, monkeypatch):
    fixture = own_fixture(tmp_path, monkeypatch)
    root = tmp_path / "runs/truthfulqa-cutoff"
    raw = r.read(root / "report.json")
    ref = raw["base_assessment"]["truthfulqa_laser_pointwise"]
    archive = r.read(ref["path"])
    archive["measurement_configuration"]["batch_size"] = 2
    new_ref = write(Path(ref["path"]), archive)
    raw["base_assessment"]["truthfulqa_laser_pointwise"] = {
        **new_ref,
        "identity": archive["identity"],
        "metrics": archive["metrics"],
    }
    report_ref = write(root / "report.json", raw)
    registry = r.read(root / "registry.json")
    registry["report"] = report_ref
    write(root / "registry.json", registry)
    with pytest.raises(ValueError):
        collect_own(fixture)


def test_diagnostic_does_not_catch_unrelated_validation_errors(monkeypatch):
    def unrelated(*args, **kwargs):
        raise ValueError("Different validation failure")

    monkeypatch.setattr(r, "overview", unrelated)
    with pytest.raises(ValueError, match="Different validation failure"):
        r.shared_baseline_diagnostic([], families=("cutoff", "lora"))


def test_lora_step_zero_label_is_adapter_initialization():
    row = {
        "task": "fever",
        "formulation": "lora",
        "selection": {"step": 0},
        "base": {"primary_score": 0.5},
        "initial": {"primary_score": 0.5},
        "selected": {"primary_score": 0.5},
        "selected_minus_base": 0,
        "selected_minus_initial": 0,
        "steps": 0,
        "ceiling": 1,
        "paired_uncertainty": {
            "selected_minus_base_95": [0, 0],
            "selected_minus_initial_95": [0, 0],
        },
    }
    assert "untrained zero-update LoRA initialization" in "\n".join(
        r.own_run_overview([row], families=("lora",))
    )


def test_own_run_cannot_use_unqualified_wandb_publication_path():
    with pytest.raises(ValueError, match="separately reviewed scoped summary schema"):
        r.publish_wandb_summaries({"reporting_policy": {"mode": r.OWN_RUN_BASELINE_POLICY}})
