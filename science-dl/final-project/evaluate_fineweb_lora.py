"""Compare archived rank-one LoRA and independent gates on the same FineWeb tokens."""

import argparse
import json
import socket
import time
from pathlib import Path

import torch

from base_evaluation import initialize_model, state_digest
from evaluate_fineweb_retention import (
    PATHS,
    ROOT,
    TASKS,
    TF_ROOT,
    TRANSFER,
    TRANSFER_ID,
    corpus_identity,
    paired_interval,
    read_bound_plan,
    read_json,
    record_arm,
)
from evaluate_lm import check_lm_prefix, score_lm
from fineweb_lm import load_prepared
from gate_evaluation import content_digest, write_json
from lora_adapters import LoRACheckpoints
from supervised_tasks import checked
from transfer_campaign import load_plan, reference

ARCHIVE = ROOT / "ticket043/run-v4/full"
SOURCES = {
    "started": {
        "path": str(ARCHIVE / "started.json"),
        "sha256": "130a09416d63206b14d09ff2f0daca5e947963f7e0bd3f7c42eaae4929439a0a",
    },
    "gates": {
        "path": str(ARCHIVE / "summary.json"),
        "sha256": "9fcbeda6259cc6a6d4b4fcd592b449b030ebf356182f9bfd4007c15b9e5974bd",
    },
    "truthfulqa_registry": {
        "path": str(
            TF_ROOT / "native-COREWEAVE-r1/0.6B-lora-B1gpu2-r1/fit"
            "/truthfulqa-tf-lora-r1/registry.json"
        ),
        "sha256": "2d87d70c40347b509001dc8a354e9a120ef4140834e5970f8554174ec93938d0",
    },
    "truthfulqa_audit": {
        "path": str(TF_ROOT / "029-audit/actual-native-0.6B-lora-B1gpu2-r1-r1/verdict.json"),
        "sha256": "c143f40c893a175672663bb483b8b2a5a0cd2d69d5f60680236015af9f6e3bee",
    },
}


def load_sources():
    paths = {key: checked(ref) for key, ref in SOURCES.items()}
    audit = read_json(paths["truthfulqa_audit"])
    tf = read_json(paths["truthfulqa_registry"])
    if (
        audit["verdict"] != "PASS_ACTUAL_NATIVE_FIT_OWN_SCOPE"
        or audit["report"] != tf["report"]
        or audit["selection"] != tf["selection"]
        or audit["selected_checkpoint"] != tf["selected"]
    ):
        raise ValueError("TruthfulQA audit does not bind the selected LoRA checkpoint")
    transfer = load_plan(TRANSFER)
    if transfer["identity_sha256"] != TRANSFER_ID:
        raise ValueError("Historical transfer plan identity changed")
    entries = {
        job["source"]: job["registry_entry"]
        for job in transfer["jobs"]
        if job["family"] == "lora" and job.get("registry_entry")
    }
    entries["truthfulqa"] = tf
    if set(entries) != set(TASKS):
        raise ValueError("Expected eight task-matched LoRA checkpoints")
    return read_json(paths["started"]), read_json(paths["gates"]), entries


def checkpoint(task, entry):
    report = read_json(checked(entry["report"]))
    if (
        entry["task"] != task
        or report["status"] != "completed"
        or report["job"]["formulation"] != "lora"
        or report["selection"] != entry["selection"]
        or report["assessment_used_for_selection"] is not False
        or not report["checks"]
        or not all(report["checks"].values())
        or entry["adaptation"]["module_paths"] != PATHS
    ):
        raise ValueError(f"Unverified task checkpoint: {task}")
    snapshot = torch.load(checked(entry["selected"]), weights_only=True, map_location="cpu")
    if snapshot["manifest"]["adaptation_identity"] != entry["adaptation"]["identity"]:
        raise ValueError(f"LoRA checkpoint identity differs from its registry: {task}")
    return snapshot


def read_docs(ref):
    return [json.loads(line) for line in checked(ref).read_text().splitlines()]


def score_task(model, dataset, codec, task, entry, base_state, output):
    snapshot = checkpoint(task, entry)
    handle = codec.load(model, snapshot)
    output.mkdir()
    try:
        restored = codec.snapshot(handle)
        if content_digest(restored["manifest"]) != content_digest(snapshot["manifest"]) or any(
            not torch.equal(value, restored["adapters"][name])
            for name, value in snapshot["adapters"].items()
        ):
            raise ValueError(f"Loaded adapter differs from selected checkpoint: {task}")
        prefix = check_lm_prefix(model, dataset)
        active_state = state_digest(model)
        start = time.monotonic()
        metrics = score_lm(model, dataset, batch_size=4, output=output / "chunks.jsonl")
        torch.cuda.synchronize()
        result = {
            "metrics": metrics,
            "cost": {"elapsed_seconds": time.monotonic() - start},
            "checkpoint": entry["selected"],
            "training_report": entry["report"],
            "selected_step": entry["selection"]["step"],
            "active_state_sha256": active_state,
            "prefix": prefix,
        }
        if state_digest(model) != active_state:
            raise ValueError("Scoring modified the adapted model")
    finally:
        handle.restore()
    if state_digest(model) != base_state:
        raise ValueError("Restoration modified the dense base")
    replay = codec.load(model, snapshot)
    try:
        if state_digest(model) != active_state or check_lm_prefix(model, dataset) != prefix:
            raise ValueError("Selected adapter did not reproduce its scoring prefix")
    finally:
        replay.restore()
    if state_digest(model) != base_state:
        raise ValueError("Replay restoration modified the dense base")
    result["exact_reload_prefix_and_dense_restoration"] = True
    write_json(output / "result.json", result)
    return result


def run(output, tasks, *, host, uuid):
    if (
        socket.gethostname().split(".")[0] != host
        or torch.cuda.device_count() != 1
        or str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        != uuid.removeprefix("GPU-")
    ):
        raise ValueError("Worker was not assigned the expected GPU")
    previous, gates, entries = load_sources()
    plan = read_bound_plan(checked(previous["preparation"]))
    prepared = Path(plan["sources"]["fineweb_prepared"]["path"]).parent
    dataset = load_prepared(prepared, partition="validation")
    if corpus_identity(dataset) != gates["corpus"]:
        raise ValueError("FineWeb membership changed")
    model, _ = initialize_model()
    base_state = state_digest(model)
    if (
        base_state != previous["base_state_sha256"]
        or torch.cuda.get_device_name() != previous["gpu_name"]
        or str(torch.__version__) != previous["torch"]
        or check_lm_prefix(model, dataset) != previous["base_prefix"]
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    ):
        raise ValueError("Dense base, hardware, runtime, or exact scoring prefix changed")
    if len(tasks) != len(set(tasks)):
        raise ValueError("Duplicate tasks in a worker")
    base = read_docs(gates["base"]["document_losses"])
    results = {}
    for task in tasks:
        task_output = output / task
        gate = gates["arms"][task]
        result = score_task(
            model, dataset, LoRACheckpoints(), task, entries[task], base_state, task_output
        )
        docs, record = record_arm(task_output, result, expected_mask=gates["base"]["mask_sha256"])
        results[task] = {
            **record,
            "gate_checkpoint": gate["checkpoint"],
            "lora_checkpoint": result["checkpoint"],
            "lora_selected_step": result["selected_step"],
            "gate_minus_dense": gate["paired"],
            "lora_minus_dense": paired_interval(base, docs),
            "gate_minus_lora": paired_interval(docs, read_docs(gate["document_losses"])),
        }
        write_json(task_output / "paired.json", results[task])
        print(task, results[task]["gate_minus_lora"], flush=True)
    write_json(
        output / "summary.json",
        {
            "status": "complete",
            "host": host,
            "gpu_uuid": uuid,
            "source": reference(__file__),
            "archive": SOURCES,
            "corpus": gates["corpus"],
            "dense_exact_prefix": True,
            "tasks": results,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.verify:
        parser.error("GPU scoring must use the leased launcher")
    _, _, entries = load_sources()
    for task, entry in entries.items():
        checkpoint(task, entry)
    print(f"Verified {len(entries)} selected LoRA checkpoints")


if __name__ == "__main__":
    main()
