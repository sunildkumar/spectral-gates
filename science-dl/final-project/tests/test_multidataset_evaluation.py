"""Integrate real scorers and Trainer callbacks on synthetic CPU Qwen/data.

The fixtures bind a locally measured baseline to ten task variants and an uneven
document-isolated LM holdout. They exercise metric arithmetic, state preservation,
failed and interrupted attempts, exact resume and active-handle reload.
"""

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from test_fineweb_lm import documents
from test_gate_evaluation import Tokenizer
from test_gate_training import Capture, config, gate_vector, make_handle, trainer

import fineweb_lm
import qwen_gates as qg
from base_evaluation import PRIMARY, SECONDARY, aggregate_tasks, state_digest
from evaluate_lm import evaluate_lm
from gate_evaluation import content_digest, file_digest
from multidataset_evaluation import EvaluationIncomplete, EvaluationJournal, SuiteEvaluator
from suite_scoring import MODEL_IDENTITY, evaluate_manifest, load_pool, prepare_pool
from validation_monitor import ValidationMonitor


class PlainTokenizer(Tokenizer):
    def encode(self, text, add_special_tokens=False, truncation=False):
        return super().encode(text, add_special_tokens=add_special_tokens)


def write(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False) + "\n")


def bind_fixture(root, model, tokenizer, manifests, prepared):
    """Freeze a synthetic or explicitly labeled subset suite and measure its base."""
    tasks, results, baseline_tasks = {}, {}, {}
    for task, path in manifests.items():
        manifest, rows = load_pool(path)
        tasks[task] = {
            "manifest": str(path),
            "manifest_sha256": file_digest(path),
            "protocol_sha256": manifest["protocol_sha256"],
            "primary_metric": manifest["protocol"]["primary_metric"],
            "rows": len(rows),
            "groups": len({r["group_id"] for r in rows}),
            "ordered_ids_sha256": content_digest([r["example_id"] for r in rows]),
            "weight": 1 / 8 if task in PRIMARY else 0,
        }
        result = evaluate_manifest(
            model, tokenizer, manifest_path=path, output_dir=root / "base" / task, batch_size=4
        )
        results[task] = result
        baseline_tasks[task] = {"metrics": result["metrics"], "identity": result["metadata"]}
    lm = evaluate_lm(model, tokenizer, prepared=prepared, output_dir=root / "base/lm", batch_size=4)
    prepared_manifest = json.loads((prepared / "manifest.json").read_text())
    suite = {
        "primary_tasks": list(PRIMARY),
        "secondary_variants": list(SECONDARY),
        "subset": "monitoring",
        "numerics": {"dtype": "float32", "attention": "eager", "tf32": False},
        "model": MODEL_IDENTITY,
        "tasks": tasks,
        "fineweb": {
            "prepared_manifest": str(prepared / "manifest.json"),
            "prepared_manifest_sha256": file_digest(prepared / "manifest.json"),
            "tokenization": prepared_manifest["tokenization"],
        },
    }
    suite["identity_sha256"] = content_digest(suite)
    suite_path = root / "suite.json"
    write(suite_path, suite)
    baseline = {
        "tasks": baseline_tasks,
        "lm": lm,
        "aggregate": aggregate_tasks(suite, results),
        "model_state_sha256": state_digest(model),
        "suite": {"sha256": file_digest(suite_path), "identity_sha256": suite["identity_sha256"]},
        "verification": {"status": "passed"},
    }
    baseline["artifact_id"] = "base-evaluation-" + content_digest(baseline)
    path = root / "baseline.json"
    write(path, baseline)
    return {
        "suite_path": suite_path,
        "baseline_path": path,
        "baseline_sha256": file_digest(path),
        "artifact_id": baseline["artifact_id"],
    }


@pytest.fixture
def fixture(tmp_path):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = PlainTokenizer()
    handle = make_handle()
    model = handle.restore()
    manifests = {}
    for i, task in enumerate(PRIMARY + SECONDARY):
        kind = ("generation", "candidate", "mc2", "mc1")[i % 4]
        rows = [
            {"example_id": f"{task}-{j}", "group_id": str(j), "question": "q" * (j + 1)}
            | (
                {"answer": " x" * (j + 1)}
                if kind == "generation"
                else {"candidates": [" x", " yy", " z"], "labels": [1, int(kind == "mc2"), 0]}
            )
            for j in range(2)
        ]
        protocol = {"kind": kind, "primary_metric": "mc2_mass" if kind == "mc2" else "accuracy"}
        if kind == "generation":
            protocol["max_new_tokens"] = 2
        prepare_pool(
            tmp_path / task,
            task=f"fixture_{task}",
            protocol=protocol,
            records=rows,
            source={"synthetic": True},
        )
        manifests[task] = tmp_path / task / "manifest.json"
    prepared = tmp_path / "prepared"
    fineweb_lm.prepare_documents(
        prepared, documents(), tokenizer, source={"synthetic": True}, context_length=8
    )
    binding = bind_fixture(tmp_path, model, tokenizer, manifests, prepared)
    return binding, tokenizer


def monitor(t, fixture, path, *, registry=None, **kwargs):
    binding, tokenizer = fixture
    evaluator = SuiteEvaluator(tokenizer, **binding, output_dir=path / "events", registry=registry)
    callback = ValidationMonitor(evaluator, history_path=path / "history.jsonl", **kwargs).bind(t)
    t.add_callback(callback)
    return callback


def history(callback):
    return callback.journal.read()


def events(callback):
    return [r for r in history(callback) if r["status"] in ("completed", "incomplete", "failed")]


def test_multiple_scorers_exact_lm_and_deltas(tmp_path, fixture):
    t = trainer(tmp_path / "train", make_handle(), config(validation_steps=0), hook=None)
    callback = monitor(t, fixture, tmp_path / "eval")
    result = callback.measure()
    downstream = result["downstream"]["result"]
    assert downstream["status"] == "completed"
    tasks = downstream["tasks"]
    assert downstream["metrics"]["macro_task_score"] == 100 * math.fsum(
        tasks[task]["metrics"]["primary_score"] / 8 for task in PRIMARY
    )
    baseline = callback.evaluator.baseline
    assert downstream["metrics"]["macro_task_score_delta"] == (
        downstream["metrics"]["macro_task_score"] - baseline["aggregate"]["macro_task_score"]
    )
    lm = result["lm"]["result"]["metrics"]
    chunk_path = Path(result["lm"]["output_dir"]) / "lm/chunks.jsonl"
    chunks = [json.loads(line) for line in chunk_path.read_text().splitlines()]
    assert len({r["valid_targets"] for r in chunks}) > 1
    assert lm["token_mean_ce"] == math.fsum(r["nll_sum"] for r in chunks) / sum(
        r["valid_targets"] for r in chunks
    )
    assert lm["perplexity"] == math.exp(lm["token_mean_ce"])
    assert len(tasks) == 10 and tasks["truthfulqa_mc1"]["weight"] == 0
    assert t.selection is None
    callback.measure()
    assert len([r for r in history(callback) if r["status"] == "completed"]) == 2


@pytest.mark.parametrize("mode", ["single", "two", "all"])
def test_training_resume_matches_control_and_selected_reload(tmp_path, fixture, mode):
    def handle():
        h = make_handle(dropout=0.2, joint=mode == "two")
        if mode == "all":
            model = h.restore()
            h = qg.apply_gates(
                model,
                [
                    qg.GateTarget(layer, p, "independent", initial_gates=0.8)
                    for layer in range(2)
                    for p in qg.PROJECTIONS
                ],
            )
        return h

    cfg = config(validation_steps=0, save_total_limit=2)
    plain = trainer(tmp_path / "plain", handle(), cfg, hook=None)
    plain.train()
    path = tmp_path / "resume"
    first = trainer(path, handle(), cfg, Capture(stop=2), hook=None)
    monitor(first, fixture, path, lm_interval=2, downstream_interval=3)
    first.train()
    resumed = trainer(path, handle(), cfg, hook=None)
    callback = monitor(resumed, fixture, path, lm_interval=2, downstream_interval=3)
    unrelated_callback = Capture()
    resumed.add_callback(unrelated_callback)
    resumed.train(resume_from_checkpoint=str(path / "checkpoint-2"))
    assert torch.equal(gate_vector(plain.handle), gate_vector(resumed.handle))
    assert resumed.data_position() == plain.data_position()
    assert unrelated_callback.steps
    assert resumed.selection is None
    completed = [r for r in history(callback) if r["status"] == "completed"]
    assert [r["key"]["step"] for r in completed if r["key"]["channel"] == "lm"] == [0, 2, 4]
    assert [r["key"]["step"] for r in completed if r["key"]["channel"] == "downstream"] == [
        0,
        2,
        3,
        4,
    ]
    saved = resumed.handle.checkpoint()
    resumed.handle.restore()
    resumed.handle = qg.load_gates(resumed.model, saved)
    path_checkpoint = tmp_path / "selected.pt"
    resumed.handle.save(path_checkpoint)
    callback.measure(phase="selected_reload", checkpoint=path_checkpoint)
    selected = [
        r
        for r in history(callback)
        if r["key"]["phase"] == "selected_reload" and r["status"] != "emitted"
    ]
    assert len(selected) == 4
    assert selected[-1]["key"]["checkpoint"]["sha256"] == file_digest(path_checkpoint)


def broken_scorer(model, tokenizer, *, output_dir, **kwargs):
    Path(output_dir).mkdir(parents=True)
    (Path(output_dir) / "partial.jsonl").write_text('{"kept": true}\n')
    random.random()
    np.random.rand()
    torch.rand(3)
    raise RuntimeError("deliberate scorer failure")


def flaky_scorer(model, tokenizer, **kwargs):
    if flaky_scorer.fail:
        return broken_scorer(model, tokenizer, **kwargs)
    return evaluate_manifest(model, tokenizer, **kwargs)


@pytest.mark.parametrize("failed_task", ["fever", "truthfulqa_mc1"])
def test_failure_missing_macro_retry_and_preserved_state(tmp_path, fixture, failed_task):
    t = trainer(tmp_path / "train", make_handle(dropout=0.2), config(validation_steps=0), hook=None)
    flaky_scorer.fail = True
    callback = monitor(t, fixture, tmp_path / "eval", registry={failed_task: flaky_scorer})
    t.model.train()
    t.model.model.layers[0].eval()
    modes = [m.training for m in t.model.modules()]
    weights = state_digest(t.model)
    rng = torch.get_rng_state()
    py_rng, np_rng = random.getstate(), np.random.get_state()
    position = t.data_position()
    with pytest.raises(EvaluationIncomplete):
        callback.measure(channels=["downstream"])
    record = events(callback)[-1]
    assert record["status"] == "incomplete"
    assert record["result"]["metrics"]["macro_task_score"] is None
    assert record["result"]["metrics"]["missing_primary_tasks"] == (
        [failed_task] if failed_task in PRIMARY else []
    )
    assert len(record["result"]["tasks"]) == 10
    assert state_digest(t.model) == weights
    assert modes == [m.training for m in t.model.modules()]
    assert torch.equal(rng, torch.get_rng_state())
    assert random.getstate() == py_rng and np.array_equal(np_rng[1], np.random.get_state()[1])
    assert position == t.data_position()
    partial = Path(record["output_dir"]) / failed_task / "partial.jsonl"
    flaky_scorer.fail = False
    callback.measure(channels=["downstream"])
    assert partial.read_text() == '{"kept": true}\n'
    assert events(callback)[-1]["attempt"] == 1


def interrupted_lm(model, tokenizer, *, output_dir, **kwargs):
    if interrupted_lm.fail:
        Path(output_dir).mkdir(parents=True)
        (Path(output_dir) / "partial.jsonl").write_text('{"partial":true}\n')
        random.random()
        np.random.rand()
        torch.rand(3)
        raise KeyboardInterrupt("simulated process interruption")
    return evaluate_lm(model, tokenizer, output_dir=output_dir, **kwargs)


def test_lm_interrupt_preserves_gradients_and_optimizer_then_retries(tmp_path, fixture):
    t = trainer(tmp_path / "train", make_handle(), config(validation_steps=0), hook=None)
    t.create_optimizer()
    for _, p in t.handle.gate_parameters():
        p.grad = torch.ones_like(p)
    grads = [p.grad.clone() for _, p in t.handle.gate_parameters()]
    interrupted_lm.fail = True
    callback = monitor(t, fixture, tmp_path / "eval", registry={"lm": interrupted_lm})
    before = state_digest(t.model)
    rng = torch.get_rng_state()
    with pytest.raises(KeyboardInterrupt):
        callback.measure(channels=["lm"])
    failed = events(callback)[-1]
    assert failed["status"] == "failed" and "KeyboardInterrupt" in failed["error"]
    assert state_digest(t.model) == before
    assert torch.equal(rng, torch.get_rng_state())
    interrupted_lm.fail = False
    callback.measure(channels=["lm"])
    assert events(callback)[-1]["attempt"] == 1
    assert (Path(failed["output_dir"]) / "lm/partial.jsonl").read_text() == '{"partial":true}\n'
    assert all(
        torch.equal(grad, p.grad)
        for grad, (_, p) in zip(grads, t.handle.gate_parameters(), strict=True)
    )


def test_baseline_algorithm_policy_is_applied_and_caller_policy_restored(tmp_path, fixture):
    t = trainer(tmp_path / "train", make_handle(), config(validation_steps=0), hook=None)
    interrupted_lm.fail = True
    callback = monitor(t, fixture, tmp_path / "eval", registry={"lm": interrupted_lm})
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    caller = not callback.evaluator.deterministic
    try:
        torch.use_deterministic_algorithms(caller, warn_only=True)
        with pytest.raises(KeyboardInterrupt):
            callback.measure(channels=["lm"])
        assert torch.are_deterministic_algorithms_enabled() == caller
        assert torch.is_deterministic_algorithms_warn_only_enabled()
        interrupted_lm.fail = False
        results = callback.measure()
        assert torch.are_deterministic_algorithms_enabled() == caller
        assert torch.is_deterministic_algorithms_warn_only_enabled()
        for task in PRIMARY + SECONDARY:
            meta = json.loads(
                (Path(results["downstream"]["output_dir"]) / task / "result.json").read_text()
            )["metadata"]
            assert meta["numerics"]["deterministic_algorithms"] == callback.evaluator.deterministic
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn)


def test_sink_failure_reuses_completion_and_normal_duplicates_do_not_emit(tmp_path, fixture):
    t = trainer(tmp_path / "train", make_handle(), config(validation_steps=0), hook=None)
    callback = monitor(t, fixture, tmp_path / "eval")
    delivered = []

    def sink(metrics):
        if not delivered:
            delivered.append("interrupted")
            raise RuntimeError("sink interrupted")
        delivered.append(metrics)

    t.metric_sink = sink
    with pytest.raises(RuntimeError, match="sink interrupted"):
        callback.measure(channels=["lm"])
    callback.measure(channels=["lm"])
    callback.measure(channels=["lm"])
    assert len(delivered) == 2
    assert len([r for r in history(callback) if r["status"] == "started"]) == 1
    assert len([r for r in history(callback) if r["status"] == "emitted"]) == 1


def wrong_coverage(model, tokenizer, **kwargs):
    result = evaluate_manifest(model, tokenizer, **kwargs)
    result["metrics"]["examples"] -= 1
    return result


def test_successful_scorer_with_incomplete_coverage_is_incomplete(tmp_path, fixture):
    t = trainer(tmp_path / "train", make_handle(), config(validation_steps=0), hook=None)
    callback = monitor(t, fixture, tmp_path / "eval", registry={"fever": wrong_coverage})
    with pytest.raises(EvaluationIncomplete):
        callback.measure(channels=["downstream"])
    event = events(callback)[-1]
    assert event["result"]["metrics"]["macro_task_score"] is None
    assert "coverage/protocol/model/runtime mismatch" in event["result"]["errors"]["fever"]


def test_interrupted_attempt_torn_journal_and_evidence_corruption(tmp_path, fixture):
    t = trainer(tmp_path / "train", make_handle(), config(validation_steps=0), hook=None)
    callback = monitor(t, fixture, tmp_path / "eval")
    callback.measure(channels=["lm"])
    done = events(callback)[-1]
    started = {k: done[k] for k in ("key", "attempt", "output_dir")}
    callback.journal.path.unlink()  # Simulate crash after started, retaining evaluator artifacts.
    callback.journal.append(started | {"status": "started"})
    with callback.journal.path.open("ab") as stream:
        stream.write(b'{"torn":')
    callback.measure(channels=["lm"])
    rows = history(callback)
    assert [r["status"] for r in rows] == [
        "started",
        "history_damage",
        "interrupted",
        "started",
        "completed",
        "emitted",
    ]
    assert rows[-1]["attempt"] == 1
    first_output = Path(done["output_dir"])
    assert (first_output / "lm/chunks.jsonl").exists()
    latest = Path(events(callback)[-1]["output_dir"]) / "lm/chunks.jsonl"
    latest.write_text("damaged evidence")
    callback.measure(channels=["lm"])
    assert events(callback)[-1]["attempt"] == 2
    assert latest.read_text() == "damaged evidence"


@pytest.mark.parametrize("damage", ["hash", "artifact", "runtime", "membership", "lm_count"])
def test_baseline_mismatch_rejected(tmp_path, fixture, damage):
    binding, tokenizer = fixture
    binding = dict(binding)
    if damage == "hash":
        binding["baseline_sha256"] = "0" * 64
    elif damage == "artifact":
        binding["artifact_id"] = "other"
    else:
        baseline = json.loads(binding["baseline_path"].read_text())
        if damage == "runtime":
            baseline["tasks"]["fever"]["identity"]["software"]["torch"] = "other"
        elif damage == "membership":
            suite = json.loads(binding["suite_path"].read_text())
            suite["tasks"]["truthfulqa_mc1"]["weight"] = 1 / 8
            suite.pop("identity_sha256")
            suite["identity_sha256"] = content_digest(suite)
            write(binding["suite_path"], suite)
            baseline["suite"] = {
                "sha256": file_digest(binding["suite_path"]),
                "identity_sha256": suite["identity_sha256"],
            }
        else:
            baseline["lm"]["metrics"]["valid_targets"] += 1
        baseline.pop("artifact_id")
        baseline["artifact_id"] = "base-evaluation-" + content_digest(baseline)
        write(binding["baseline_path"], baseline)
        binding["artifact_id"] = baseline["artifact_id"]
        binding["baseline_sha256"] = file_digest(binding["baseline_path"])
    with pytest.raises(ValueError, match="mismatch"):
        SuiteEvaluator(tokenizer, **binding, output_dir=tmp_path / "eval")


def test_source_weights_and_data_bytes_checked_before_reuse(tmp_path, fixture):
    t = trainer(tmp_path / "train", make_handle(), config(validation_steps=0), hook=None)
    callback = monitor(t, fixture, tmp_path / "eval")
    callback.measure(channels=["lm"])
    with torch.no_grad():
        t.model.lm_head.weight.add_(0.1)
    with pytest.raises(ValueError, match="source backbone"):
        callback.measure(channels=["lm"])
    # Restore exact source, then corrupt a pool independently of its manifest.
    t.handle.restore()
    t.handle = make_handle()
    t.model = t.handle.model
    manifest_path = Path(callback.evaluator.suite["tasks"]["fever"]["manifest"])
    pool = manifest_path.parent / "pool.jsonl"
    pool.write_text(pool.read_text() + "{}\n")
    with pytest.raises(ValueError, match="digest"):
        callback.measure(channels=["lm"])


def test_empty_or_corrupt_history_fails_closed(tmp_path):
    journal = EvaluationJournal(tmp_path / "events.jsonl")
    assert journal.read() == []
    journal.path.write_text('{"bad"\n{}\n')
    with pytest.raises(ValueError, match="Malformed"):
        journal.read()
