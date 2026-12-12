"""Score selected task gates on the original frozen FineWeb validation text.

A CPU preflight pins the published corpus, source weight and checkpoint
identities. The evaluation worker verifies active gates, scores paired
document losses with the maintained LM evaluator, and restores the base.
"""

import argparse
import json
import math
import platform
import socket
from pathlib import Path

import numpy as np
import torch

import qwen_gates as qg
from analyze_transfer_gates import normalized_gates
from base_evaluation import initialize_model, read_suite, state_digest
from evaluate_lm import check_lm_prefix, evaluate_lm
from fineweb_lm import load_prepared
from gate_evaluation import content_digest, file_digest, write_json
from referenced_factors import ReferencedFactors
from supervised_tasks import TASKS, checked
from transfer_campaign import load_plan, reference

ROOT = Path("/millcreek/home/sunil/nyu-artifacts/science-dl")
SUITE = Path(__file__).parent / "experiments/base-evaluation/suite-v1.json"
SUITE_SHA256 = "e395ce03030303f40bc1fa1e847866989031e520aad279ef3e557188cb42bb1e"
BASE_STATE = "f5ebe10ff579940eec07e0abfe85766351d4dd45fc69e16ecf86459ca4445298"
TRANSFER = ROOT / "ticket025/execution-v1/plan.json"
TRANSFER_ID = "ead78d4e28a1d4788c5cef84824dfbe949f380bf68941ca6fa5ce3962b01cf4b"
HISTORICAL_IDS = "afb158cf2089f4ec2d57bd39ba3cb64272322ae47b38457b0b58fb61a2407c4a"
HISTORICAL_CE = 3.0607116529915777
COUNTS = {"documents": 2048, "chunks": 3904, "valid_targets": 1430285}
TF_ROOT = ROOT / "scaling/truthfulqa-tf-followup-2026-11-01"
TF_NATIVE = TF_ROOT / "native-COREWEAVE-r1/0.6B-independent-B1gpu4-r1/fit/truthfulqa-tf-independent"
TF_REGISTRY = {
    "path": str(TF_NATIVE / "registry.json"),
    "sha256": "dd772be66e5c95ddf8b208129a2e574ad2efaccf8cb0151a0a1355c0191fd9c2",
}
TF_AUDIT = {
    "path": str(TF_ROOT / "029-audit/actual-native-0.6B-independent-B1gpu4-r1-r1/verdict.json"),
    "sha256": "a896c42dcc8ac5f5fef73263663f3c94331936791a802d1ea3a6d7bbaa27f612",
}
PATHS = [f"model.layers.{i}.mlp.{projection}" for i in range(28) for projection in qg.PROJECTIONS]


def read_json(path):
    return json.loads(Path(path).read_text())


def read_bound_plan(path):
    plan = read_json(path)
    digest = plan.pop("identity_sha256")
    if content_digest(plan) != digest:
        raise ValueError("FineWeb plan identity changed")
    for ref in plan["sources"].values():
        checked(ref)
    for name, ref in plan["implementation"].items():
        if file_digest(Path(__file__).parent / name) != ref["sha256"]:
            raise ValueError(f"FineWeb scorer source changed: {name}")
    plan["identity_sha256"] = digest
    return plan


def corpus_identity(dataset):
    """Verify complete token pairings against the published FineWeb reference."""
    ids = []
    document_targets = {}
    for row in dataset:
        ids.append(row["example_id"])
        document = row["group_id"]
        document_targets[document] = document_targets.get(document, 0) + row["valid_token_count"]
    observed = {
        "documents": len(document_targets),
        "chunks": len(ids),
        "valid_targets": sum(document_targets.values()),
    }
    if observed != COUNTS or len(set(ids)) != len(ids) or content_digest(ids) != HISTORICAL_IDS:
        raise ValueError("Frozen FineWeb validation membership changed")
    return {
        **observed,
        "ordered_ids_sha256": HISTORICAL_IDS,
        "document_target_counts_sha256": content_digest(document_targets),
    }


def snapshot_for(entry, references):
    report = read_json(checked(entry["report"]))
    if (
        report["status"] != "completed"
        or report["selection"] != entry["selection"]
        or report["job"]["formulation"] != "independent"
        or report["assessment_used_for_selection"] is not False
        or not all(report["checks"].values())
    ):
        raise ValueError(f"Selected supervised report failed verification: {entry['task']}")
    snapshot = torch.load(checked(entry["selected"]), weights_only=True, map_location="cpu")
    manifest = snapshot["manifest"]
    if (
        snapshot["version"] != 1
        or snapshot["format"] != "referenced-original-factors"
        or manifest["model"] != qg.MODEL
        or manifest["model_revision"] != qg.REVISION
        or manifest["module_paths"] != PATHS
        or set(snapshot["targets"]) != set(PATHS)
        or entry["factors"]["sources"] != references
    ):
        raise ValueError("Gate checkpoint lacks pinned original factor identities")
    for path in PATHS:
        gate = snapshot["targets"][path]
        if gate["formulation"] != "independent" or gate["factor_reference"] != references[path]:
            raise ValueError("Unexpected gate family or active factor identity")
        normalized_gates(gate, 1024)
    return snapshot


def prepare(output):
    """Freeze the exact baseline text, all eight verified sources and code."""
    if file_digest(SUITE) != SUITE_SHA256:
        raise ValueError("Ticket 018 frozen suite was modified")
    suite = read_suite(SUITE)
    transfer = load_plan(TRANSFER)
    if transfer["identity_sha256"] != TRANSFER_ID or suite["model"]["revision"] != qg.REVISION:
        raise ValueError("Historical model or registry identity mismatch")
    refs = transfer["factor_references"]
    if set(refs) != set(PATHS):
        raise ValueError("Expected all 84 original Qwen MLP factors")
    for ref in refs.values():
        checked(ref)
    entries = {
        job["source"]: job["registry_entry"]
        for job in transfer["jobs"]
        if job["family"] == "independent" and job.get("registry_entry")
    }
    registry = read_json(checked(TF_REGISTRY))
    audit = read_json(checked(TF_AUDIT))
    if (
        audit["verdict"] != "PASS_ACTUAL_NATIVE_FIT_OWN_SCOPE"
        or audit["report"] != registry["report"]
        or audit["selection"] != registry["selection"]
        or audit["selected_checkpoint"] != registry["selected"]
    ):
        raise ValueError("Accepted TruthfulQA T/F audit did not bind checkpoint")
    entries["truthfulqa"] = registry
    for task in TASKS:
        if entries[task]["task"] != task:
            raise ValueError("Unexpected source task")
        snapshot_for(entries[task], refs)
    fineweb = suite["fineweb"]
    manifest = checked(
        {"path": fineweb["prepared_manifest"], "sha256": fineweb["prepared_manifest_sha256"]}
    )
    dataset = load_prepared(manifest.parent, partition="validation")
    plan = {
        "model": suite["model"],
        "base_state": BASE_STATE,
        "batch_size": 4,
        "historical_base_ce": HISTORICAL_CE,
        "corpus": corpus_identity(dataset),
        "factors": refs,
        "entries": entries,
        "sources": {
            "suite": reference(SUITE),
            "transfer_plan": reference(TRANSFER),
            "fineweb_prepared": reference(manifest),
            "truthfulqa_tf_audit": TF_AUDIT,
            "truthfulqa_tf_registry": TF_REGISTRY,
        },
        "implementation": {
            name: reference(Path(__file__).parent / name)
            for name in (
                "evaluate_fineweb_retention.py",
                "evaluate_lm.py",
                "fineweb_lm.py",
                "referenced_factors.py",
                "qwen_gates.py",
                "spectral_gating.py",
            )
        },
    }
    plan["identity_sha256"] = content_digest(plan)
    with output.open("x") as stream:
        stream.write(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    print(plan["identity_sha256"], flush=True)


def document_sums(chunks):
    """Aggregate chunk NLLs with exact counts and retain the ordered mask identity."""
    docs, identity = {}, []
    for row in chunks:
        document = row["group_id"]
        count, nll = row["valid_targets"], row["nll_sum"]
        if type(count) is not int or count <= 0 or not math.isfinite(nll) or nll < 0:
            raise ValueError("Invalid chunk target count or NLL")
        identity.append(
            tuple(
                row[key]
                for key in (
                    "example_id",
                    "group_id",
                    "document_index",
                    "document_offset",
                    "input_tokens",
                    "valid_targets",
                )
            )
        )
        docs.setdefault(document, []).append((nll, count))
    if len({row[0] for row in identity}) != len(identity):
        raise ValueError("Duplicate LM chunks")
    output = [
        {
            "document": key,
            "nll_sum": math.fsum(v[0] for v in values),
            "valid_targets": sum(v[1] for v in values),
        }
        for key, values in docs.items()
    ]
    return output, content_digest(identity)


def paired_interval(base, intervention, *, seed=43, draws=10000):
    """Bootstrap paired documents and divide each replicate by its token count."""
    keys = [(row["document"], row["valid_targets"]) for row in base]
    if keys != [(row["document"], row["valid_targets"]) for row in intervention]:
        raise ValueError("Paired document identities or target counts differ")
    n = len(keys)
    counts = np.asarray([key[1] for key in keys], dtype=np.int64)
    deltas = np.asarray(
        [b["nll_sum"] - a["nll_sum"] for a, b in zip(base, intervention, strict=True)]
    )
    rng = np.random.default_rng(seed)
    replicates = np.empty(draws)
    for start in range(0, draws, 128):
        index = rng.integers(n, size=(min(128, draws - start), n))
        replicates[start : start + len(index)] = deltas[index].sum(axis=1) / counts[index].sum(
            axis=1
        )
    return {
        "seed": seed,
        "draws": draws,
        "delta_ce": math.fsum(deltas) / counts.sum(),
        "ci95": np.quantile(replicates, [0.025, 0.975]).tolist(),
    }


def checked_arm(
    model, tokenizer, dataset, base, entry, snapshot, codec, output, *, batch_size, prepared
):
    """Verify and optionally score an active adapter, then replay its exact prefix."""
    expanded = codec.expand(snapshot)
    handle = qg.load_gates(model, expanded)
    try:
        for path, module in handle.gated_modules().items():
            expected = snapshot["targets"][path]["state_dict"]["gate_logits"]
            if not torch.equal(module.gate_logits.detach().cpu(), expected):
                raise ValueError(f"Reload modified selected gate logits: {path}")
        before = state_digest(model)
        prefix = check_lm_prefix(model, dataset)
        if output is not None:
            result = evaluate_lm(
                model,
                tokenizer,
                prepared=prepared,
                output_dir=output,
                method="learned",
                handle=handle,
                batch_size=batch_size,
            )
        else:
            result = None
        if state_digest(model) != before:
            raise ValueError("Evaluation modified the gated model")
    finally:
        handle.restore()
    if state_digest(model) != base:
        raise ValueError("Restoring the dense model changed its state")
    reloaded = qg.load_gates(model, expanded)
    try:
        if state_digest(model) != before or check_lm_prefix(model, dataset) != prefix:
            raise ValueError(f"Selected gate prefix was not exactly repeatable: {entry['task']}")
    finally:
        reloaded.restore()
    if state_digest(model) != base:
        raise ValueError("Restoring the replayed dense model changed its state")
    return result, {
        "prefix": prefix,
        "gated_state_sha256": before,
        "exact_reload_prefix": True,
        "dense_restored": True,
    }


def record_arm(output, result, *, expected_mask=None):
    """Recompute the published scorer totals and save one paired loss per document."""
    chunks = output / "chunks.jsonl"
    docs, mask = document_sums([json.loads(line) for line in chunks.read_text().splitlines()])
    metrics = result["metrics"]
    nll = math.fsum(row["nll_sum"] for row in docs)
    if (
        {name: metrics[name] for name in COUNTS} != COUNTS
        or metrics["ordered_ids_sha256"] != HISTORICAL_IDS
        or sum(row["valid_targets"] for row in docs) != COUNTS["valid_targets"]
        or len(docs) != COUNTS["documents"]
        or not math.isclose(nll, metrics["nll_sum"], rel_tol=0.0, abs_tol=1e-7)
        or (expected_mask is not None and expected_mask != mask)
    ):
        raise ValueError("Scored FineWeb mask or document aggregation changed")
    path = output / "documents.jsonl"
    with path.open("x") as stream:
        for row in docs:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    return docs, {
        "metrics": metrics,
        "cost": result["cost"],
        "mask_sha256": mask,
        "chunk_losses": reference(chunks),
        "document_losses": reference(path),
        "evaluator_result": reference(output / "result.json"),
    }


def run(plan_path, output, *, qualify, expected_hostname, expected_uuid):
    plan = read_bound_plan(plan_path)
    if (
        socket.gethostname().split(".")[0] != expected_hostname
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        != expected_uuid.removeprefix("GPU-")
    ):
        raise ValueError("Expected the one explicitly assigned, visible GPU")
    prepared = Path(plan["sources"]["fineweb_prepared"]["path"]).parent
    dataset = load_prepared(prepared, partition="validation")
    if corpus_identity(dataset) != plan["corpus"]:
        raise ValueError("Worker FineWeb inputs differ from preflight")
    model, tokenizer = initialize_model()
    base = state_digest(model)
    if base != plan["base_state"]:
        raise ValueError("Loaded frozen state differs from the published dense model")
    codec = ReferencedFactors((name, ref["path"]) for name, ref in plan["factors"].items())
    if codec.references != plan["factors"]:
        raise ValueError("Original factor digest changed")
    output.mkdir(parents=True, exist_ok=False)
    base_prefix = check_lm_prefix(model, dataset)
    write_json(
        output / "started.json",
        {
            "hostname": expected_hostname,
            "gpu_uuid": expected_uuid,
            "gpu_name": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "python": platform.python_version(),
            "preparation": reference(plan_path),
            "base_prefix": base_prefix,
            "base_state_sha256": base,
            "corpus": plan["corpus"],
            "qualification": qualify,
        },
    )
    if qualify:
        task = "truthfulqa"
        entry = plan["entries"][task]
        _, verification = checked_arm(
            model,
            tokenizer,
            dataset,
            base,
            entry,
            snapshot_for(entry, codec.references),
            codec,
            None,
            batch_size=plan["batch_size"],
            prepared=prepared,
        )
        write_json(
            output / "qualification.json",
            {
                "status": "passed",
                "task": task,
                "checkpoint": entry["selected"],
                **verification,
                "full_scoring_performed": False,
            },
        )
        return
    base_result = evaluate_lm(
        model,
        tokenizer,
        prepared=prepared,
        output_dir=output / "base",
        batch_size=plan["batch_size"],
    )
    base_docs, base_record = record_arm(output / "base", base_result)
    if state_digest(model) != base:
        raise ValueError("Dense scoring changed model state")
    summaries = {}
    for task in TASKS:
        entry = plan["entries"][task]
        arm_output = output / task
        result, verification = checked_arm(
            model,
            tokenizer,
            dataset,
            base,
            entry,
            snapshot_for(entry, codec.references),
            codec,
            arm_output,
            batch_size=plan["batch_size"],
            prepared=prepared,
        )
        docs, record = record_arm(arm_output, result, expected_mask=base_record["mask_sha256"])
        summaries[task] = {
            **record,
            **verification,
            "selected_step": entry["selection"]["step"],
            "selection_metric": (
                "question-macro normalized correct-label T/F probability"
                if task == "truthfulqa"
                else "task-specific original validation metric"
            ),
            "checkpoint": entry["selected"],
            "training_report": entry["report"],
            "paired": paired_interval(base_docs, docs),
        }
        write_json(arm_output / "paired.json", summaries[task])
        print(task, summaries[task]["paired"], flush=True)
    write_json(
        output / "summary.json",
        {
            "status": "completed",
            "plan": reference(plan_path),
            "corpus": plan["corpus"],
            "base": base_record,
            "historical_base_ce": HISTORICAL_CE,
            "historical_base_used_as_control": False,
            "arms": summaries,
            "source": reference(__file__),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "qualify", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--hostname")
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepare(args.output)
    elif args.plan is None or not args.hostname or not args.gpu_uuid:
        parser.error("GPU scoring requires --plan, --hostname, and --gpu-uuid")
    else:
        run(
            args.plan,
            args.output,
            qualify=(args.mode == "qualify"),
            expected_hostname=args.hostname,
            expected_uuid=args.gpu_uuid,
        )


if __name__ == "__main__":
    main()
