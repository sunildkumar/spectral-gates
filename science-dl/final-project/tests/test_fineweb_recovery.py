"""Check document isolation, bounded target IO and actual Trainer recovery on CPU.

Small random Qwen models and synthetic text exercise acquisition limits, source
binding, teacher cache fidelity, padding-safe reductions, accumulation and frozen
state. These tests neither download pretrained weights nor establish FineWeb
recovery; the full-model numerical experiment has a separate finite budget.
"""

import copy
import io
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_gate_data import CharacterTokenizer
from test_gate_training import config, make_handle

import fineweb_recovery as data
import qwen_recovery as recovery
from gate_training import FullModelOutputMSE, GateTrainer, LayerOutputMSE
from qwen_gates import apply_gates, scale_factor_artifact


class PrefixTokenizer(CharacterTokenizer):
    def __call__(self, text, *, add_special_tokens, truncation, max_length):
        return {"input_ids": self.encode(text, add_special_tokens)[:max_length]}


def documents(n=5):
    return [
        {"document_id": f"doc{i}", "source_row": i, "text": f"Some plain text {i}."}
        for i in range(n)
    ]


def rows():
    return [
        {"example_id": "a", "input_ids": [1, 2, 3], "partition": "fitting"},
        {"example_id": "b", "input_ids": [1, 4], "partition": "fitting"},
        {"example_id": "c", "input_ids": [3, 2, 5, 9], "partition": "check"},
    ]


def test_manifest_is_document_grouped_and_bound_to_actual_source():
    docs = documents()
    manifest = data.make_manifest(docs, {"revision": "a" * 40}, fitting=3, check=2)
    assert manifest == data.make_manifest(docs, {"revision": "a" * 40}, fitting=3, check=2)
    assert not set(manifest["partition_order"]["fitting"]) & set(
        manifest["partition_order"]["check"]
    )
    tokens = data.tokenize_documents(docs, manifest, PrefixTokenizer())
    assert len(tokens) == len(docs)
    assert all(len(row["input_ids"]) <= 64 for row in tokens)
    changed = copy.deepcopy(docs)
    changed[0]["text"] += " changed"
    with pytest.raises(ValueError, match="assignments|settings"):
        data.tokenize_documents(changed, manifest, PrefixTokenizer())
    changed_manifest = copy.deepcopy(manifest)
    changed_manifest["documents"][0]["partition"] = "check"
    with pytest.raises(ValueError, match="assignments"):
        data.tokenize_documents(docs, changed_manifest, PrefixTokenizer())
    with pytest.raises(ValueError, match="Repeated"):
        data.make_manifest(docs + [docs[0]], {}, fitting=3, check=3)
    with pytest.raises(ValueError, match="1..256"):
        data.make_manifest(documents(257), {}, fitting=256, check=1)


def test_range_reader_rejects_ignored_ranges_and_enforces_byte_ceiling(monkeypatch):
    requests = []

    class Response(io.BytesIO):
        def __init__(self, request, ignore=False):
            requests.append(request)
            if request.get_method() == "HEAD":
                super().__init__(b"")
                self.headers = {"Content-Length": "10"}
            else:
                start, end = map(int, request.headers["Range"].split("=")[1].split("-"))
                super().__init__(b"0123456789"[start : end + 1])
                self.headers = {"Content-Range": f"bytes {start}-{end}/10"}
            self.status = 200 if ignore else 206

    monkeypatch.setattr(data.urllib.request, "urlopen", lambda request, **kw: Response(request))
    reader = data.RangeReader("https://example.org", limit=4)
    assert reader.read(3) == b"012"
    reader.seek(-1, 2)
    assert reader.read(1) == b"9"
    reader.seek(0)
    before = len(requests)
    with pytest.raises(RuntimeError, match="ceiling"):
        reader.read(1)
    assert len(requests) == before  # cap checked before starting the HTTP request
    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda request, **kw: Response(request, ignore=True)
    )
    with pytest.raises(RuntimeError, match="exact byte range"):
        data.RangeReader("https://example.org").read(1)


def test_memory_bound_includes_accumulation_prefetch():
    plan = data.memory_plan(
        documents=40, tokens=64, vocabulary=151936, input_width=1024, output_width=3072
    )
    per_doc = 64 * (151936 + 1024 + 3072) * 4
    assert plan["teacher_tensor_bytes_on_disk"] == 40 * per_doc
    assert plan["cpu_prefetch_tensor_bytes_bound"] == 10 * per_doc


@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_reachable_saved_basis_targets_and_separate_original_svd_floor(tmp_path, formulation):
    base = make_handle()
    model, artifacts = base.model, base.factor_artifacts()
    original = base.originals[recovery.MODULE_PATH].weight.detach().clone()
    base.restore()
    rank = min(original.shape)
    if formulation == "independent":
        artifacts = {path: scale_factor_artifact(value, 2) for path, value in artifacts.items()}
    teacher = apply_gates(
        model,
        [recovery.target(formulation, 0.5 if formulation == "independent" else 0.6, rank)],
        factor_artifacts=artifacts,
    )
    model.train()
    index = data.cache_teacher(
        model, recovery.MODULE_PATH, rows(), tmp_path / "teacher", identity={"test": True}
    )
    assert model.training  # no leaked teacher eval mode
    for objective_name, objective in (
        ("layer", LayerOutputMSE(recovery.MODULE_PATH)),
        ("full", FullModelOutputMSE()),
    ):
        measurement = data.measure(
            model, index["documents"], objective, data.CacheCollator(objective_name)
        )
        assert measurement["nmse"] == 0
    if formulation == "independent":
        assert torch.allclose(
            teacher.gated_modules()[recovery.MODULE_PATH].effective_weight(),
            original,
            atol=1e-6,
            rtol=1e-5,
        )
    teacher.restore()
    assert torch.equal(model.get_submodule(recovery.MODULE_PATH).weight, original)
    # Target files are independently addressed; layer loads do not read logits.
    Path(index["documents"][0]["cache_paths"]["full"]).unlink()
    batch = data.CacheCollator("layer")([index["documents"][0]])
    assert batch["layer_inputs"].shape[1] == 3
    with pytest.raises(FileNotFoundError):
        data.CacheCollator("full")([index["documents"][0]])


@pytest.mark.parametrize("objective_name", ["layer", "full"])
@pytest.mark.parametrize("formulation", ["independent", "cutoff"])
def test_cache_masking_and_actual_trainer_accumulation(tmp_path, objective_name, formulation):
    torch.set_num_threads(1)
    teacher = make_handle(formulation)
    index = data.cache_teacher(
        teacher.model, recovery.MODULE_PATH, rows(), tmp_path / "teacher", identity={}
    )
    factors = teacher.factor_artifacts()
    teacher.restore()
    # Fresh students share the same source model and saved factors.
    objective = (
        LayerOutputMSE(recovery.MODULE_PATH) if objective_name == "layer" else FullModelOutputMSE()
    )
    collator = data.CacheCollator(objective_name)
    batch = collator(index["documents"])
    target_key, mask_key = (
        ("target_outputs", "valid_mask")
        if objective_name == "layer"
        else ("target_logits", "attention_mask")
    )
    batch[target_key][~batch[mask_key].bool()] = torch.nan
    assert torch.isfinite(objective.loss_sum(teacher.model, batch))
    resulting_gates = []
    for microbatch, accumulation in ((1, 3), (3, 1)):
        target = recovery.target(formulation, 0.2 if formulation == "independent" else 0.3, 8)
        handle = apply_gates(teacher.model, [target], factor_artifacts=factors)
        before = recovery.frozen_digest(handle.model)
        trainer = GateTrainer(
            handle=handle,
            run_config=replace(
                config(),
                microbatch_size=microbatch,
                accumulation_steps=accumulation,
                max_steps=1,
                validation_steps=0,
            ),
            train_dataset=index["documents"],
            data_collator=collator,
            cpu=True,
            output_dir=tmp_path / f"microbatch-{microbatch}",
            objective=objective,
        )
        trainer.train()
        assert before == recovery.frozen_digest(handle.model)
        resulting_gates.append(
            handle.gated_modules()[recovery.MODULE_PATH].gate_logits.detach().clone()
        )
        handle.restore()
    assert torch.allclose(*resulting_gates, atol=1e-6, rtol=1e-5)
    path = Path(index["documents"][0]["cache_paths"][objective_name])
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="content changed"):
        collator([index["documents"][0]])


def test_complete_cpu_recovery_flow_records_bounded_failures_without_tuning(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    base = make_handle()
    model = base.restore()
    monkeypatch.setitem(recovery.PROTOCOL, "layer_steps", 2)
    monkeypatch.setitem(recovery.PROTOCOL, "full_steps", 2)
    budget = recovery.Budget(tmp_path, 300)
    report = recovery.run(model, rows(), tmp_path, budget, {}, cpu=True)
    assert report["all_open"]["passed"]
    assert set(report["all_open"]["calibration"]["calibration_document_ids"]) == {"a", "b"}
    assert all(
        item["original_repeat"]["nmse"] == 0 for item in report["all_open"]["documents"].values()
    )
    assert len(report["recoveries"]) == 8
    assert budget.attempted == 16
    assert not report["passed"]  # two updates are deliberately insufficient
    assert set(report["independent_original_weight_svd_floor"]) == {"layer", "full"}
    for result in report["recoveries"].values():
        assert result["frozen_sha256_before"] == result["frozen_sha256_after"]
        assert result["steps"] == 2
        assert set(result["initial"]) == {"fitting", "check"}
    assert json.loads((tmp_path / "budget.json").read_text())["attempted_updates"] == 16


def test_declared_acceptance_requires_absolute_recovery_on_both_partitions():
    initial = {part: {"nmse": 0.2} for part in ("fitting", "check")}
    final = {"fitting": {"nmse": 1e-6}, "check": {"nmse": 0.01}}
    outcome = recovery.acceptance(initial, final, "layer")
    assert outcome["fitting"]["passed"]
    assert not outcome["check"]["passed"]


def test_absolute_acceptance_ignores_initial_error_and_preserves_legacy_verdict():
    initial = {part: {"nmse": 1e-5} for part in ("fitting", "check")}
    final = {part: {"nmse": 5e-5} for part in ("fitting", "check")}
    assert all(value["passed"] for value in recovery.acceptance(initial, final, "layer").values())
    assert not any(
        value["passed"]
        for value in recovery.acceptance(initial, final, "layer", protocol_version=2).values()
    )
    zeros = {part: {"nmse": 0.0} for part in ("fitting", "check")}
    assert all(value["passed"] for value in recovery.acceptance(zeros, zeros, "full").values())
    for invalid in (-1.0, float("inf"), float("nan")):
        final["check"]["nmse"] = invalid
        assert not recovery.acceptance(initial, final, "layer")["check"]["passed"]


def test_learnability_requires_each_family_and_objective_but_not_every_start():
    passing = {"final": {part: {"nmse": 1e-6} for part in ("fitting", "check")}}
    cases = {
        f"{family}-{objective}-0.2": passing
        for family in ("independent", "cutoff")
        for objective in ("layer", "full")
    }
    cases["independent-full-0.8"] = {"final": {"fitting": {"nmse": 0.01}, "check": {"nmse": 0.02}}}
    result = recovery.assess_learnability(cases)
    assert result["passed"]
    assert not result["all_evaluated_cases_passed"]
    assert result["groups"]["independent-full"]["failed_cases"] == ["independent-full-0.8"]
    del cases["cutoff-full-0.2"]
    assert not recovery.assess_learnability(cases)["passed"]
    assert not recovery.assess_learnability({})["passed"]


def test_saved_checkpoint_adapter_restores_model_and_reuses_factors(tmp_path, monkeypatch):
    handle = make_handle()
    path = tmp_path / "gates.pt"
    handle.save(path)
    expected = handle.factor_artifacts()
    original = handle.originals[recovery.MODULE_PATH]
    model = handle.restore()

    def no_svd(*args, **kwargs):
        raise AssertionError("Loading a saved basis must not compute another SVD")

    monkeypatch.setattr(torch.linalg, "svd", no_svd)
    actual = recovery.load_factor_checkpoint(model, path)
    assert model.get_submodule(recovery.MODULE_PATH) is original
    assert (
        actual[recovery.MODULE_PATH]["provenance"] == expected[recovery.MODULE_PATH]["provenance"]
    )
    for key, value in actual[recovery.MODULE_PATH]["state_dict"].items():
        if value is not None:
            assert value.device.type == "cpu"
            assert torch.equal(value, expected[recovery.MODULE_PATH]["state_dict"][key])


def test_reconstruction_allowance_uses_fitting_only_and_enforces_fixed_ceiling():
    def record(dense, factorized):
        return {
            "original_repeat": {"nmse": 0},
            "dense_vs_original": {"nmse": dense},
            "factorized_vs_original": {"nmse": factorized},
            "factorized_vs_dense": {"nmse": 1e-12},
            "layer_factorized_vs_original": {"strict_passed": True},
            "weight_passed": True,
        }

    docs = {"fit": record(1e-11, 2e-11), "check": record(1e-6, 5e-11)}
    decision = recovery.calibrate_reconstruction(docs, ["fit"])
    assert decision["nmse_allowance"] == pytest.approx(1e-10)
    assert decision["calibration_valid"]
    assert all(decision["documents_passed"].values())
    docs["check"]["factorized_vs_original"]["nmse"] = 1e-6
    failed_check = recovery.calibrate_reconstruction(docs, ["fit"])
    assert failed_check["nmse_allowance"] == decision["nmse_allowance"]
    assert not failed_check["documents_passed"]["check"]
    docs["fit"]["dense_vs_original"]["nmse"] = 1e-4
    assert not recovery.calibrate_reconstruction(docs, ["fit"])["calibration_valid"]


def test_numerical_comparison_preserves_strict_failure_despite_small_nmse():
    reference = torch.tensor([0.0, 10.0])
    actual = reference + torch.tensor([1.57e-4, 0.0])
    result = recovery.numerical_comparison(actual, reference)
    assert not result["strict_passed"]
    assert result["nmse"] == pytest.approx(2.4649e-10, rel=1e-5)
    with pytest.raises(RuntimeError, match="Nonfinite"):
        recovery.numerical_comparison(torch.tensor([float("nan")]), torch.tensor([1.0]))
