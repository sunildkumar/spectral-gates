"""Evaluate selected Qwen task edits on the frozen FineWeb validation corpus.

Prepare binds verified source-task checkpoints to the corpus and model revisions.
Workers write full chunk and document losses for paired comparison to the dense
model; summarize checks complete coverage and computes document bootstrap deltas.
The model-spec-aware runtime is the immutable TruthfulQA campaign snapshot.
"""

import argparse
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import torch
from model_spec import load_spec

import qwen_gates as qg
from base_evaluation import state_digest
from evaluate_fineweb_retention import corpus_identity, paired_interval, record_arm
from evaluate_lm import check_lm_prefix, score_lm
from fineweb_lm import load_prepared
from gate_evaluation import content_digest, file_digest, write_json
from lora_adapters import LoRACheckpoints
from referenced_factors import ReferencedFactors
from supervised_campaign import lease
from supervised_tasks import TASKS, checked
from transfer_campaign import reference

ROOT = Path("/millcreek/home/sunil/nyu-artifacts/science-dl")
SCALING = ROOT / "scaling"
TF = SCALING / "truthfulqa-tf-followup-2026-11-01"
CORE_HEAD = "1cedfd5eac9e42ccbf686baa1618ac9fd20dc56c"
CORE = TF / "sources" / CORE_HEAD
CORE_MANIFEST = "3d3949d50f763f40814823ac5331093b499df15cb440c465770bc50fe9a31376"
CORPUS_PLAN = "27daadea2421f1adf5e4b6a0c44cadab3d24b94fc51dd3353671dfe0e58e36ca"
FAMILIES = ("independent", "lora")
TRANSFER = {
    "1.7B": {
        "independent": (
            "1.7B-independent64-B2two4090-r2",
            "0a4b53e6ebb3d9f39480d79cbaba23801aa2a8d54c57d6f35be76cc6e741445a",
        ),
        "lora": (
            "1.7B-cutoff-LoRA128-B2two4090-r2",
            "2bf46aeb93bd077a8c4675f8cea6f149ff0403f6714b96e9fe121bd3d3a24de8",
        ),
    },
    "4B": {
        "independent": (
            "4B-independent64-B2gpu0-batch4-r1",
            "e1950ab3304692fa247865195a1d5ab7649780ed435c55bbb589f894ebbf508c",
        ),
        "lora": (
            "4B-LoRA64-B1gpu0-batch4-r1",
            "1cb6c4beff0c9f1691ad77d4b104c76c310534e0a4d102f32755612da6d011c6",
        ),
    },
}
TF_AUDITS = {
    ("1.7B", "independent"): (
        "1.7B-independent-B1gpu0-r1",
        "d76dcd83ebe4790c0e9731a6eaaa833b56133a9d873d218aba3b4a5646b75c4f",
    ),
    ("1.7B", "lora"): (
        "1.7B-lora-B1gpu2-r1",
        "89da87b558f84085ad7721752568ab20f3a81cee496e6a9d7dc23c6713b0c57f",
    ),
    ("4B", "independent"): (
        "4B-independent-FC0-r1",
        "e4a142cc70cebe85003586f60deb140891109c994afb4633c8941bb1064ade5d",
    ),
    ("4B", "lora"): (
        "4B-lora-B2gpu1-r1",
        "24eb808f39a53b4a8a5a7ab821e84120ba194e3bc480f8776e83fb0ec91b2abd",
    ),
}
EXPECTED_CHECKS = ("all_state_unchanged", "original_restored", "complete_columns")
MODEL_SOURCE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def pinned(path, digest):
    return {"path": str(path), "sha256": digest}


def validate_core():
    manifest = read(checked(pinned(CORE / "source-manifest.json", CORE_MANIFEST)))
    if manifest["head"] != CORE_HEAD:
        raise ValueError("Runtime implementation revision changed")
    for name, digest in manifest["files"].items():
        checked(pinned(CORE / name, digest))
    for module in (qg, __import__("evaluate_lm"), __import__("fineweb_lm")):
        if Path(module.__file__).resolve().parent != CORE:
            raise ValueError(f"Loaded {module.__name__} from a different implementation")


def transfer_arms(size, family):
    dirname, digest = TRANSFER[size][family]
    root = SCALING / "transfer-execution" / dirname
    plan_ref = pinned(root / "plan.json", digest)
    plan = read(checked(plan_ref))
    queue = read(root / "queue.json")
    arms = {}
    for job in plan["jobs"]:
        task = job["source"]
        if not task or task == "truthfulqa" or job["family"] != family:
            continue
        report_ref = reference(root / "runs" / job["id"] / "report.json")
        report = read(checked(report_ref))
        if (
            report["job"] != job
            or report["plan"] != plan["identity_sha256"]
            or report["qualification_only"] is not False
            or queue[job["id"]]["status"] != "complete"
            or not all(report["checks"].get(key) is True for key in EXPECTED_CHECKS)
            or not all(value is True for value in report["checks"].values())
            or task in arms
        ):
            raise ValueError(f"Selected transfer source failed verification: {size}/{job['id']}")
        native = job.get("registry_entry")
        linked = job.get("linked_firstfit")
        if native is not None:
            selection = native["selection"]
            if native["selected"] != job["checkpoint"]:
                raise ValueError("Transfer source differs from its native selected checkpoint")
        elif linked is not None:
            for field in ("original_report", "acceptance", "supplement"):
                checked(linked[field])
            selection = linked["original_selection"]
        else:
            raise ValueError("Checkpoint lacks a native or linked selection")
        arms[task] = {
            "checkpoint": job["checkpoint"],
            "selection": selection,
            "evidence": report_ref,
        }
    return plan_ref, plan, arms


def truthful_arm(size, family, spec_ref):
    name, digest = TF_AUDITS[size, family]
    audit_ref = pinned(TF / "029-audit" / f"actual-native-{name}-r1" / "verdict.json", digest)
    audit = read(checked(audit_ref))
    paths = list((TF / "native-COREWEAVE-r1" / name / "fit").glob("*/registry.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one native TruthfulQA registry for {name}")
    registry_ref = reference(paths[0])
    registry = read(checked(registry_ref))
    if (
        audit["verdict"] != "PASS_ACTUAL_NATIVE_FIT_OWN_SCOPE"
        or audit["report"] != registry["report"]
        or audit["selection"] != registry["selection"]
        or audit["selected_checkpoint"] != registry["selected"]
        or registry["task"] != "truthfulqa"
        or registry["formulation"] != family
        or registry["model_spec"] != spec_ref
    ):
        raise ValueError(f"TruthfulQA checkpoint acceptance mismatch: {name}")
    checked(registry["report"])
    return {
        "checkpoint": registry["selected"],
        "selection": registry["selection"],
        "evidence": audit_ref,
        "registry": registry_ref,
    }


def bind_tokenizer(spec, dataset):
    tokenizer = dataset.manifest["tokenization"]
    required = {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"}
    archive = {name: entry["sha256"] for name, entry in tokenizer["artifacts"]["files"].items()}
    refs = {
        Path(ref["path"]).name: ref
        for ref in spec["files"]
        if ref["role"] == "tokenizer" and Path(ref["path"]).name in required
    }
    if set(refs) != required or any(ref["sha256"] != archive[name] for name, ref in refs.items()):
        raise ValueError("The model tokenizer differs from the frozen token IDs")
    for ref in refs.values():
        checked(ref)
    return {
        "files": refs,
        "eos_token_id": tokenizer["eos_token_id"],
        "pad_token_id": tokenizer["pad_token_id"],
    }


def prepare(size, output):
    validate_core()
    original = pinned(ROOT / "ticket043/plan-v3.json", CORPUS_PLAN)
    corpus_plan = read(checked(original))
    prepared = corpus_plan["sources"]["fineweb_prepared"]
    dataset = load_prepared(checked(prepared).parent, partition="validation")
    corpus = corpus_identity(dataset)
    if corpus != corpus_plan["corpus"]:
        raise ValueError("FineWeb corpus differs from the verified 0.6B run")
    refs = {}
    arms = {}
    spec_ref = None
    for family in FAMILIES:
        refs[family], transfer, entries = transfer_arms(size, family)
        if spec_ref is not None and spec_ref != transfer["model_spec"]:
            raise ValueError("The gate and LoRA plans use different model snapshots")
        spec_ref = transfer["model_spec"]
        entries["truthfulqa"] = truthful_arm(size, family, spec_ref)
        if set(entries) != set(TASKS):
            raise ValueError(f"Missing evaluation tasks: {family}")
        for task, arm in entries.items():
            checked(arm["checkpoint"])
            arms[f"{task}-{family}"] = arm
    spec = load_spec(checked(spec_ref))
    plan = {
        "size": size,
        "model": spec["model"],
        "model_spec": spec_ref,
        "tokenizer": bind_tokenizer(spec, dataset),
        "corpus_reference": original,
        "prepared": prepared,
        "corpus": corpus,
        "transfer_plans": refs,
        "arms": arms,
        "scorer": reference(__file__),
        "fineweb_helpers": reference(MODEL_SOURCE / "evaluate_fineweb_retention.py"),
        "core_source": pinned(CORE / "source-manifest.json", CORE_MANIFEST),
        "batch_size": 4,
    }
    plan["identity_sha256"] = content_digest(plan)
    with output.open("x") as stream:
        json.dump(plan, stream, indent=2, allow_nan=False)
    print(f"{size}: {len(arms)} checkpoint sources bound to frozen FineWeb", flush=True)


def load_plan(path):
    plan = read(path)
    identity = plan.pop("identity_sha256")
    if content_digest(plan) != identity:
        raise ValueError("FineWeb plan identity changed")
    for key in ("scorer", "fineweb_helpers", "core_source", "corpus_reference", "prepared"):
        checked(plan[key])
    if (
        file_digest(__file__) != plan["scorer"]["sha256"]
        or file_digest(MODEL_SOURCE / "evaluate_fineweb_retention.py")
        != plan["fineweb_helpers"]["sha256"]
    ):
        raise ValueError("FineWeb scorer source changed")
    return {**plan, "identity_sha256": identity}


def bind_checkpoint(model, spec, snapshot, family):
    paths = [target["module_path"] for target in spec["targets"]]
    if family == "independent":
        targets = snapshot["targets"]
        if set(targets) != set(paths) or any(
            item["formulation"] != family for item in targets.values()
        ):
            raise ValueError("Expected independent gates on every MLP projection")
        model.to("cpu")
        codec = ReferencedFactors(
            [(path, targets[path]["factor_reference"]["path"]) for path in paths],
            execution_device="cuda:0",
        )
        handle = codec.load(model, snapshot)
        model.to("cuda:0")
    else:
        codec = LoRACheckpoints(spec=spec)
        handle = codec.load(model, snapshot)
    if handle.module_paths != paths:
        handle.restore()
        raise ValueError("Checkpoint has different ordered MLP targets")
    model.eval().requires_grad_(False)
    return handle, codec


def verify_active(handle, codec, snapshot, family):
    loaded = codec.snapshot(handle)
    if content_digest(loaded["manifest"]) != content_digest(snapshot["manifest"]):
        raise ValueError("Checkpoint manifest did not reload exactly")
    if family == "independent":
        if set(loaded["targets"]) != set(snapshot["targets"]):
            raise ValueError("Checkpoint targets did not reload exactly")
        for path, saved in snapshot["targets"].items():
            active = loaded["targets"][path]
            if (
                active["factor_reference"] != saved["factor_reference"]
                or set(active["state_dict"]) != set(saved["state_dict"])
                or any(
                    not torch.equal(value, active["state_dict"][name])
                    for name, value in saved["state_dict"].items()
                )
            ):
                raise ValueError(f"Gate state did not reload exactly: {path}")
    elif set(loaded["adapters"]) != set(snapshot["adapters"]) or any(
        not torch.equal(value, loaded["adapters"][name])
        for name, value in snapshot["adapters"].items()
    ):
        raise ValueError("LoRA state did not reload exactly")


def score_arm(model, dataset, spec, base_state, base_prefix, plan, name, output, *, qualify):
    output.mkdir()
    record = {"plan": plan["identity_sha256"], "arm": name}
    if name == "base":
        if qualify:
            raise ValueError("Base is covered by each worker's dense prefix check")
        started = time.monotonic()
        metrics = score_lm(
            model, dataset, batch_size=plan["batch_size"], output=output / "chunks.jsonl"
        )
        record |= {"metrics": metrics, "cost": {"elapsed_seconds": time.monotonic() - started}}
    else:
        family = name.rsplit("-", 1)[-1]
        entry = plan["arms"][name]
        checked(entry["evidence"])
        snapshot = torch.load(checked(entry["checkpoint"]), map_location="cpu", weights_only=True)
        handle, codec = bind_checkpoint(model, spec, snapshot, family)
        try:
            verify_active(handle, codec, snapshot, family)
            active_state = state_digest(model)
            prefix = check_lm_prefix(model, dataset)
            if not qualify:
                started = time.monotonic()
                metrics = score_lm(
                    model, dataset, batch_size=plan["batch_size"], output=output / "chunks.jsonl"
                )
                record |= {
                    "metrics": metrics,
                    "cost": {"elapsed_seconds": time.monotonic() - started},
                }
            if state_digest(model) != active_state:
                raise ValueError("FineWeb scoring modified the active state")
        finally:
            handle.restore()
        if state_digest(model) != base_state:
            raise ValueError("Selected checkpoint failed base restoration")
        handle, codec = bind_checkpoint(model, spec, snapshot, family)
        try:
            verify_active(handle, codec, snapshot, family)
            if state_digest(model) != active_state or check_lm_prefix(model, dataset) != prefix:
                raise ValueError("A loaded intervention could not reproduce its exact prefix")
        finally:
            handle.restore()
        model.to("cuda:0")
        record |= {
            "checkpoint": entry["checkpoint"],
            "evidence": entry["evidence"],
            "selected_step": entry["selection"]["step"],
            "active_prefix": prefix,
            "active_state_sha256": active_state,
            "exact_reload": True,
        }
    if state_digest(model) != base_state or check_lm_prefix(model, dataset) != base_prefix:
        raise ValueError("FineWeb scoring failed dense restoration")
    record["dense_restored"] = True
    record["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
    write_json(output / "result.json", record)
    if not qualify:
        _, aggregate = record_arm(output, record)
        write_json(output / "verified.json", aggregate)
    print(name, "qualified" if qualify else "scored", flush=True)


def run(plan_path, output, names, host, uuid, *, qualify):
    plan = load_plan(plan_path)
    validate_core()
    if len(set(names)) != len(names) or not set(names) <= {"base", *plan["arms"]}:
        raise ValueError("Worker requested an unknown or duplicate arm")
    if (
        socket.gethostname().split(".")[0] != host
        or torch.cuda.device_count() != 1
        or str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        != uuid.removeprefix("GPU-")
    ):
        raise ValueError("Worker CUDA device differs from the leased physical UUID")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    spec = load_spec(checked(plan["model_spec"]))
    dataset = load_prepared(checked(plan["prepared"]).parent, partition="validation")
    if (
        corpus_identity(dataset) != plan["corpus"]
        or bind_tokenizer(spec, dataset) != plan["tokenizer"]
    ):
        raise ValueError("FineWeb input changed")
    model, tokenizer = qg.load_pretrained(spec=spec)
    tokenization = plan["tokenizer"]
    if tokenizer.eos_token_id != tokenization["eos_token_id"] or (
        tokenizer.pad_token_id not in (None, tokenization["pad_token_id"])
    ):
        raise ValueError("Resolved EOS or padding changed")
    model.to("cuda:0").eval().requires_grad_(False)
    base_state = state_digest(model)
    base_prefix = check_lm_prefix(model, dataset)
    write_json(
        output / "started.json",
        {
            "plan": plan["identity_sha256"],
            "base_state": base_state,
            "base_prefix": base_prefix,
            "host": host,
            "uuid": uuid,
            "hardware": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "arms": names,
            "qualification": qualify,
        },
    )
    for name in names:
        torch.cuda.reset_peak_memory_stats()
        score_arm(
            model,
            dataset,
            spec,
            base_state,
            base_prefix,
            plan,
            name,
            output / name,
            qualify=qualify,
        )
    write_json(output / "complete.json", {"arms": names, "qualification": qualify})


def leased_run(args):
    device = {"host": args.host, "uuid": args.uuid}
    ledger = SCALING / "device-leases"
    entry = read(ledger / "leases.json").get(f"{args.host}/{args.uuid}", {})
    if entry.get("status") != "released" or Path(f"/proc/{entry['pid']}").exists():
        raise ValueError(f"GPU predecessor has no verified release: {entry}")
    cmd = [
        "nvidia-smi",
        "-i",
        args.uuid,
        "--query-compute-apps=pid",
        "--format=csv,noheader,nounits",
    ]
    if subprocess.check_output(cmd, text=True).strip():
        raise ValueError("Leased physical GPU has a live compute process")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(
        args.output / "device-handoff.json",
        {"device": device, "previous": entry, "pid": os.getpid()},
    )
    with lease(ledger, device, f"043/scaling/{args.output.parent.name}/{args.output.name}"):
        run(args.plan, args.output, args.names, args.host, args.uuid, qualify=args.qualify)


def summarize(plan_path, workers, output):
    plan = load_plan(plan_path)
    records = {}
    shared = None
    for worker in workers:
        started = read(worker / "started.json")
        completed = read(worker / "complete.json")
        if started["plan"] != plan["identity_sha256"] or completed["qualification"]:
            raise ValueError(f"Expected completed production worker: {worker}")
        profile = tuple(started[key] for key in ("base_state", "base_prefix", "hardware", "torch"))
        if shared is not None and shared != profile:
            raise ValueError("Production workers differ in native base or scoring profile")
        shared = profile
        for name in completed["arms"]:
            path = worker / name
            result = read(path / "result.json")
            aggregate = read(path / "verified.json")
            if (
                name in records
                or result["arm"] != name
                or result["plan"] != plan["identity_sha256"]
                or not result["dense_restored"]
                or (
                    name != "base"
                    and (
                        not result["exact_reload"]
                        or result["checkpoint"] != plan["arms"][name]["checkpoint"]
                    )
                )
            ):
                raise ValueError(f"Duplicate or mismatched full result: {name}")
            docs = [
                json.loads(line)
                for line in checked(aggregate["document_losses"]).read_text().splitlines()
            ]
            checked(aggregate["chunk_losses"])
            records[name] = (docs, {**aggregate, "result": reference(path / "result.json")})
    if set(records) != {"base", *plan["arms"]}:
        raise ValueError(f"Found incomplete production scores: {sorted(records)}")
    base, dense = records["base"]
    if any(record["mask_sha256"] != dense["mask_sha256"] for _, record in records.values()):
        raise ValueError("FineWeb scored masks differ across arms")
    tasks = {}
    for task in TASKS:
        gate, gate_record = records[f"{task}-independent"]
        lora, lora_record = records[f"{task}-lora"]
        tasks[task] = {
            "independent": gate_record,
            "lora": lora_record,
            "gate_minus_dense": paired_interval(base, gate),
            "lora_minus_dense": paired_interval(base, lora),
            "gate_minus_lora": paired_interval(lora, gate),
        }
    write_json(
        output,
        {
            "size": plan["size"],
            "plan": reference(plan_path),
            "corpus": plan["corpus"],
            "base": dense,
            "tasks": tasks,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Bind verified selected checkpoints on CPU")
    prep.add_argument("size", choices=TRANSFER)
    prep.add_argument("output", type=Path)
    score = commands.add_parser(
        "run", help="Score or qualify a disjoint worker shard under its released UUID"
    )
    score.add_argument("plan", type=Path)
    score.add_argument("output", type=Path)
    score.add_argument("host")
    score.add_argument("uuid")
    score.add_argument("names", nargs="+")
    score.add_argument("--qualify", action="store_true")
    reports = commands.add_parser(
        "summarize", help="Compute paired results from every completed shard"
    )
    reports.add_argument("plan", type=Path)
    reports.add_argument("output", type=Path)
    reports.add_argument("workers", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.size, args.output)
    elif args.command == "run":
        leased_run(args)
    else:
        summarize(args.plan, args.workers, args.output)


if __name__ == "__main__":
    main()
