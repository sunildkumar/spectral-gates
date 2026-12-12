"""Score the three parameter-matched FEVER LoRA draws and their gate on FineWeb."""

import importlib.util
import socket
import time
from pathlib import Path

import torch

from base_evaluation import initialize_model, state_digest
from evaluate_fineweb_lora import SOURCES, read_docs
from evaluate_fineweb_retention import (
    ROOT,
    checked_arm,
    corpus_identity,
    paired_interval,
    read_bound_plan,
    read_json,
    record_arm,
)
from evaluate_lm import check_lm_prefix, score_lm
from fineweb_lm import load_prepared
from gate_evaluation import write_json
from referenced_factors import ReferencedFactors
from supervised_tasks import checked
from transfer_campaign import reference

MATCHED = {
    "path": str(ROOT / "ticket041/results-v1.json"),
    "sha256": "4f7cc770c6d16bca0880ee2b4fcea847874fe511fe113ea5fae952b7a14d7b00",
}
CODEC = {
    "path": str(ROOT / "ticket041/sources/7257fe9/science-dl/final-project/lora_adapters.py"),
    "sha256": "36b7595350ac36e072a93df113b0b47f432166f52a2936b517786c7a31dd12db",
}


def selected_checkpoint(arm):
    matched = read_json(checked(MATCHED))
    if arm == "independent":
        item = matched["references"][arm]
        report, selection, checkpoint = (
            checked(item["pins"][name]) for name in ("result", "selection", "checkpoint")
        )
        result = read_json(report)
        if (
            result["method"] != arm
            or result["selection"] != read_json(selection)
            or result["test"]["primary_score"] != item["accuracy"]
        ):
            raise ValueError("FEVER gate reference differs from the matched experiment")
        return reference(report), reference(checkpoint), result["selection"]["step"], item, None

    item = matched["runs"][arm]
    report = checked(item["run"])
    result = read_json(report)
    checkpoint = {
        "path": str(report.parent / "fit/best/gates.pt"),
        "sha256": result["selected_checkpoint_sha256"],
    }
    checked(checkpoint)
    if (
        result["split_sha256"] != matched["split_sha256"]
        or result["test"]["primary_score"] != item["accuracy"]
        or result["selection_step"] != item["selected_step"]
        or result["placement"]["paths"] != item["placement"]
        or result["trainable_parameters"] != 86016
        or not result["checks"]
        or not all(result["checks"].values())
    ):
        raise ValueError(f"Unverified matched LoRA placement: {arm}")
    spec = importlib.util.spec_from_file_location("matched_lora_adapters", checked(CODEC))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    codec = module.LoRACheckpoints(rank=1, target_paths=item["placement"])
    return item["run"], checkpoint, item["selected_step"], item, codec


def score_lora(model, dataset, codec, snapshot, output, base):
    output.mkdir()
    start = time.monotonic()
    handle = codec.load(model, snapshot)
    try:
        actual = codec.snapshot(handle)
        if actual["adapters"].keys() != snapshot["adapters"].keys() or any(
            not torch.equal(tensor, actual["adapters"][name])
            for name, tensor in snapshot["adapters"].items()
        ):
            raise ValueError("Active LoRA tensors differ from selected state")
        prefix = check_lm_prefix(model, dataset)
        active = state_digest(model)
        count = sum(p.numel() for _, p in handle.gate_parameters())
        if count != 86016:
            raise ValueError("Active LoRA parameter count differs from the matched budget")
        metrics = score_lm(model, dataset, batch_size=4, output=output / "chunks.jsonl")
        if state_digest(model) != active:
            raise ValueError("Scoring changed active LoRA state")
    finally:
        handle.restore()
    if state_digest(model) != base:
        raise ValueError("LoRA restore changed the frozen state")
    replay = codec.load(model, snapshot)
    try:
        if state_digest(model) != active or check_lm_prefix(model, dataset) != prefix:
            raise ValueError("Reload failed exact state and loss reproduction")
    finally:
        replay.restore()
    if state_digest(model) != base:
        raise ValueError("LoRA replay changed the frozen state")
    result = {"metrics": metrics, "cost": {"elapsed_seconds": time.monotonic() - start}}
    write_json(output / "result.json", result)
    return result, {"prefix": prefix, "exact_reload_prefix": True, "dense_restored": True}


def run(output, arm, *, host, uuid):
    if (
        socket.gethostname().split(".")[0] != host
        or torch.cuda.device_count() != 1
        or str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        != uuid.removeprefix("GPU-")
    ):
        raise ValueError("Worker was not assigned the expected GPU")
    started = read_json(checked(SOURCES["started"]))
    archive = read_json(checked(SOURCES["gates"]))
    plan = read_bound_plan(checked(started["preparation"]))
    prepared = Path(plan["sources"]["fineweb_prepared"]["path"]).parent
    dataset = load_prepared(prepared, partition="validation")
    model, tokenizer = initialize_model()
    base = state_digest(model)
    if (
        corpus_identity(dataset) != archive["corpus"]
        or base != started["base_state_sha256"]
        or torch.cuda.get_device_name() != started["gpu_name"]
        or str(torch.__version__) != started["torch"]
        or check_lm_prefix(model, dataset) != started["base_prefix"]
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    ):
        raise ValueError("Dense control identity or FineWeb scoring profile changed")
    report, checkpoint, step, item, codec = selected_checkpoint(arm)
    snapshot = torch.load(checked(checkpoint), weights_only=True, map_location="cpu")
    if arm == "independent":
        factors = ReferencedFactors((name, ref["path"]) for name, ref in plan["factors"].items())
        result, verification = checked_arm(
            model,
            tokenizer,
            dataset,
            base,
            {"task": arm},
            snapshot,
            factors,
            output / "fineweb",
            batch_size=4,
            prepared=prepared,
        )
    else:
        result, verification = score_lora(model, dataset, codec, snapshot, output / "fineweb", base)
    baseline = archive["base"]
    docs, record = record_arm(output / "fineweb", result, expected_mask=baseline["mask_sha256"])
    write_json(
        output / "summary.json",
        {
            **record,
            **verification,
            "arm": arm,
            "host": host,
            "gpu_uuid": uuid,
            "corpus": archive["corpus"],
            "dense": baseline["document_losses"],
            "against_dense": paired_interval(read_docs(baseline["document_losses"]), docs),
            "fever_accuracy": item["accuracy"],
            "selected_step": step,
            "trainable_parameters": 86016,
            "report": report,
            "checkpoint": checkpoint,
            "matched_experiment": MATCHED,
            "matched_adapter_codec": CODEC,
            "fineweb_archive": SOURCES["gates"],
            "source": reference(__file__),
        },
    )
