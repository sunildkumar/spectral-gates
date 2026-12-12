"""Score archived joint and specialist spectral gates on three zero-shot benchmarks.

The upstream harness owns prompts, requests, and scoring. Local Parquet inputs
bind the full labeled splits to immutable revisions. The archived gate reader
validates the original SVD factors and source weights on the first gate load.
"""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
from importlib import metadata
from pathlib import Path

ROOT = Path("/millcreek/home/sunil/nyu-artifacts/science-dl")
ARCHIVE = ROOT / "ticket036"
SOURCE = ARCHIVE / "source-1.7b-3d30923-r2"
INPUT = ARCHIVE / "unseen-eval-v1/data"
SPECS = {
    "0.6B": (
        "0.6b-fc2-r1",
        "f55c41601dbba02ac87acb8a13f957b985af0899d425786c0b7602dc5ea0287b",
        "a0bcbb801f20f47fcefe668fbf357d62baf4c6b4ee7f1326536de1626b7ee0d9",
    ),
    "1.7B": (
        "1.7b-fc0-r2",
        "ab2f158f981f3c08873ce6c7ac6b646add1cbdc46e0fd25ddf4a787f9ebe6e5c",
        "032d3ebda261960d8afb6668080b8d303a2147a06b31b7ae0d539f5fb076f471",
    ),
    "4B": (
        "4.0b-four-a100-r2",
        "0010f910ac1853417481670b5f07e9009741f75d371abad6dd69a72788d93d90",
        None,
    ),
}
BENCHMARKS = {
    "arc_easy": (
        "arc/arc_easy.yaml",
        "test",
        "acc_norm",
        2376,
        "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    ),
    "hellaswag": (
        "hellaswag/hellaswag.yaml",
        "validation",
        "acc_norm",
        10042,
        "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    ),
    "winogrande": (
        "winogrande/default.yaml",
        "validation",
        "acc",
        1267,
        "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1",
    ),
}
SPECIALISTS = (
    "counterfact",
    "fever",
    "bios_gender",
    "bios_profession",
    "epistemic",
    "hotpotqa",
    "wikidataqa",
    "truthfulqa",
)
WORKERS = (
    ("0.6B", ("dense", "joint", *SPECIALISTS[:3])),
    ("0.6B", SPECIALISTS[3:]),
    ("1.7B", ("dense", "joint", *SPECIALISTS[:3])),
    ("1.7B", SPECIALISTS[3:]),
    ("4B", ("dense", "joint")),
    ("4B", SPECIALISTS[:3]),
    ("4B", SPECIALISTS[3:6]),
    ("4B", SPECIALISTS[6:]),
)
DEVICE_UUIDS = (
    "GPU-9d7d0333-b823-a27a-69fc-70ce1a017cb4",
    "GPU-d6f4515f-7164-b3ca-620a-ac9b718e9219",
    "GPU-f5853a3d-11f2-4eb8-a689-e62bc471e8dc",
    "GPU-f7e4ab6a-cbae-86d5-300c-d0acd872e784",
)
FLOODCITY_UUIDS = (
    "GPU-99a8056a-a202-2247-a469-58244896e077",
    "GPU-f38c793b-d973-d002-d3fa-bf991b31a8c2",
    "GPU-8a91270a-7895-efc2-ee25-18d4439e055e",
    "GPU-92398c78-80cc-ead6-a07d-fd5a72dc152f",
)


def read(path, expected=None):
    path = Path(path)
    with path.open("rb") as stream:
        if expected is not None and hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected hash for {path}")
        stream.seek(0)
        return json.load(stream)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def specialists_4b(plan):
    transfer = read(
        ROOT / "scaling/transfer-execution/4B-independent64-B2gpu0-batch4-r1/plan.json",
        "e1950ab3304692fa247865195a1d5ab7649780ed435c55bbb589f894ebbf508c",
    )
    if transfer["model"] != plan["model"] or transfer["model_spec"] != plan["model_spec"]:
        raise ValueError("4B specialist plan uses a different base model")
    entries = {}
    for job in transfer["jobs"]:
        name = job["source"]
        if job["phase"] != "gates" or name not in SPECIALISTS or name == "truthfulqa":
            continue
        if name == "fever":
            linked = job["linked_firstfit"]
            ref = linked["acceptance"]
            acceptance = read(ref["path"], ref["sha256"])
            if not (
                acceptance["actual_finalization_accepted"]
                and acceptance["linked_firstfit_scientific_gate_satisfied"]
                and acceptance["original_report"] == linked["original_report"]
            ):
                raise ValueError("4B FEVER linked checkpoint is outside the accepted release")
            entries[name] = {
                "formulation": job["family"],
                "report": linked["original_report"],
                "selection": linked["original_selection"],
                "selected": job["checkpoint"],
            }
        else:
            entries[name] = job["registry_entry"]
    registry = ROOT / (
        "scaling/truthfulqa-tf-followup-2026-11-01/native-COREWEAVE-r1/"
        "4B-independent-FC0-r1/fit/truthfulqa-tf-independent-fit-lr0.3/registry.json"
    )
    truth = read(registry, "0b775c5cd68e0a3c1915d6f7e3ccb98c04d2f0ce319ae64e486f35e10e0e3b97")
    if truth["model"] != plan["model"] or truth["model_spec"] != plan["model_spec"]:
        raise ValueError("4B T/F specialist uses a different base model")
    entries["truthfulqa"] = truth
    return entries


def inputs(size, report_4b=None):
    directory, plan_hash, report_hash = SPECS[size]
    run = ARCHIVE / directory
    plan = read(run / "plan.json", plan_hash)
    if size == "4B":
        if report_4b is None or len(report_4b) != 64:
            raise ValueError("An accepted, pinned 4B joint-fit report is required")
        report_hash = report_4b
    report = read(run / "fit/report.json", report_hash)
    if (
        report["plan"] != plan["identity"]
        or not all(
            report[k]
            for k in ("selected_reload_verified", "original_restored", "optimization_checks")
        )
        or report["status"] != "completed"
        or report["assessment_used_for_selection"]
    ):
        raise ValueError("Joint report lacks verified validation selection")
    entries = {
        "joint": {
            "selected": {
                "path": str(
                    run / ("fit/best-gates.pt" if size == "4B" else "fit/fit/best/gates.pt")
                ),
                "sha256": report["selected_sha256"],
            },
            "selection": report["selection"],
        },
    }
    if size == "0.6B":
        original = read(
            ROOT / "ticket043/plan-v3.json",
            "27daadea2421f1adf5e4b6a0c44cadab3d24b94fc51dd3353671dfe0e58e36ca",
        )
        entries.update(original["entries"])
    elif size == "4B":
        entries.update(specialists_4b(plan))
    else:
        transfer = read(
            ROOT / "scaling/transfer-execution/1.7B-independent64-B2two4090-r2/plan.json",
            "0a4b53e6ebb3d9f39480d79cbaba23801aa2a8d54c57d6f35be76cc6e741445a",
        )
        entries.update(
            {
                job["source"]: job["registry_entry"]
                for job in transfer["jobs"]
                if job["phase"] == "gates" and job["source"] in SPECIALISTS
            }
        )
        registry = (
            ROOT
            / "scaling/truthfulqa-tf-followup-2026-11-01/native-COREWEAVE-r1/1.7B-independent-B1gpu0-r1/fit/truthfulqa-tf-independent-fit-lr0.3/registry.json"
        )
        truth = read(registry, "36a30746377cc2d24d456cfbce9616a16b8ea8603b4a7b0a09691fc2e117fad2")
        if (
            truth["selected"]["sha256"]
            != "f2d285cdc256be7b2101c3eabb7ad031ac85b2b42489e51db282b337aecc269f"
            or truth["model"] != plan["model"]
        ):
            raise ValueError("Expected the validation-selected normalized T/F specialist")
        entries["truthfulqa"] = truth
    if set(entries) != {"joint", *SPECIALISTS}:
        raise ValueError("Expected a joint and eight specialist checkpoints")
    for name in SPECIALISTS:
        entry = entries[name]
        ref = entry["report"]
        training = read(ref["path"], ref["sha256"])
        if training["selection"] != entry["selection"] or entry["formulation"] != "independent":
            raise ValueError(f"Invalid specialist selection: {name}")
    return plan, entries


def checkpoints(size, report_4b=None):
    import torch

    plan, entries = inputs(size, report_4b)
    snapshots = {}
    for name, entry in entries.items():
        selected = entry["selected"]
        if digest(selected["path"]) != selected["sha256"]:
            raise ValueError(f"Checkpoint digest differs for {name}")
        snapshot = torch.load(selected["path"], weights_only=True, map_location="cpu")
        manifest = snapshot["manifest"]
        if (
            manifest["model"] != plan["model"]["name"]
            or manifest["model_revision"] != plan["model"]["revision"]
        ):
            raise ValueError(f"Checkpoint model differs for {name}")
        snapshots[name] = snapshot
    return plan, entries, snapshots


def benchmark_tasks():
    import datasets
    import lm_eval
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.tasks._yaml_loader import load_yaml

    class FrozenZeroShotTask(ConfigurableTask):
        def download(self, dataset_kwargs=None, **kwargs):
            name = self.config.task
            _, split, _, _, expected = BENCHMARKS[name]
            path = INPUT / f"{name}.parquet"
            if digest(path) != expected:
                raise ValueError(f"Unexpected public benchmark file: {path}")
            self.dataset = datasets.load_dataset("parquet", data_files={split: str(path)})

        def fewshot_docs(self):
            return []

    root = Path(lm_eval.__file__).parent / "tasks"
    prepared = []
    for name, (yaml, split, _, count, _) in BENCHMARKS.items():
        config = load_yaml(root / yaml)
        if (
            config["task"] != name
            or (config.get("test_split") or config.get("validation_split")) != split
        ):
            raise ValueError(f"Unexpected upstream split for {name}")
        config["num_fewshot"] = 0
        task = FrozenZeroShotTask(config=config)
        if len(task.eval_docs) != count:
            raise ValueError(f"Unexpected example count for {name}")
        prepared.append(task)
    return prepared


def install_values(handle, canonical, snapshot, *, load=True):
    import torch

    if any(snapshot[k] != canonical[k] for k in ("version", "format", "manifest")):
        raise ValueError("Gate metadata differs across checkpoints")
    modules = handle.gated_modules()
    if set(snapshot["targets"]) != set(modules):
        raise ValueError("Unexpected gate target set")
    for path, module in modules.items():
        target = snapshot["targets"][path]
        reference = canonical["targets"][path]
        if any(target[k] != reference[k] for k in ("version", "formulation", "factor_reference")):
            raise ValueError(f"Checkpoint factor or formulation differs at {path}")
        values = target["state_dict"]
        if set(values) != {"gate_logits"}:
            raise ValueError(f"Unexpected state keys at {path}")
        saved = values["gate_logits"]
        if (
            saved.dtype != module.gate_logits.dtype
            or saved.shape != module.gate_logits.shape
            or not torch.isfinite(saved).all()
        ):
            raise ValueError(f"Invalid gate tensor at {path}")
        if load:
            with torch.no_grad():
                module.gate_logits.copy_(saved)
        if not torch.equal(module.gate_logits.detach().cpu(), saved):
            raise ValueError(f"Active gate differs from checkpoint at {path}")


def write(path, result):
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def score(model, tokenizer, tasks, output):
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM

    started = time.perf_counter()
    model.eval()
    result = evaluator.simple_evaluate(
        HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8),
        tasks=tasks,
        num_fewshot=0,
        bootstrap_iters=0,
        apply_chat_template=False,
        log_samples=True,
    )
    counts = {}
    for name, (_, _, metric, count, _) in BENCHMARKS.items():
        rows = result["samples"][name]
        if len(rows) != count or len({row["doc_id"] for row in rows}) != count:
            raise ValueError(f"Incomplete or duplicate examples for {name}")
        sample_keys = ("doc_id", "doc_hash", "prompt_hash", "target_hash", metric)
        with (output / f"{name}.jsonl").open("x") as stream:
            for row in rows:
                stream.write(
                    json.dumps({key: row[key] for key in sample_keys}, allow_nan=False) + "\n"
                )
        counts[name] = result["results"][name][f"{metric},none"]
    print(f"{output.name}: {counts}", flush=True)
    return {"accuracy": counts, "seconds": time.perf_counter() - started}


def worker(index, device, output, report_4b):
    import torch

    import qwen_gates as qg
    from base_evaluation import state_digest
    from referenced_factors import ReferencedFactors
    from supervised_campaign import lease

    size, arms = WORKERS[index]
    host = "floodcity" if size == "4B" else "bumbershoot1"
    uuid = (FLOODCITY_UUIDS if size == "4B" else DEVICE_UUIDS)[device]
    leases = ROOT / "scaling/device-leases"
    if socket.gethostname().split(".")[0] != host or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("Worker host or visible device assignment differs")
    previous = read(leases / "leases.json")[f"{host}/{uuid}"]
    if previous["status"] != "released" or Path(f"/proc/{previous['pid']}").exists():
        raise ValueError("Expected a released lease and exited previous worker")
    actual = subprocess.check_output(
        ["nvidia-smi", "-i", str(device), "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    busy = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if actual != uuid or busy:
        raise ValueError("Assigned physical GPU changed or has live compute processes")
    if (
        metadata.version("lm-eval") != "0.4.12"
        or torch.__version__ != "2.14.1+cu126"
        or metadata.version("transformers") != "5.20.2"
    ):
        raise ValueError("Harness or archived model runtime changed")
    plan, entries, snapshots = checkpoints(size, report_4b)
    tasks = benchmark_tasks()
    spec = plan["model_spec"]
    if spec:
        spec = read(spec["path"], spec["sha256"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with lease(leases, {"host": host, "uuid": uuid}, f"036/unseen-eval/{index}"):
        if torch.cuda.device_count() != 1 or str(
            torch.cuda.get_device_properties(0).uuid
        ).removeprefix("GPU-") != uuid.removeprefix("GPU-"):
            raise ValueError("Visible CUDA device identity changed")
        model, tokenizer = qg.load_pretrained(spec=spec)
        model.to("cuda:0").eval().requires_grad_(False)
        dense_digest = state_digest(model)
        report = {}
        if "dense" in arms:
            target = output / "dense"
            target.mkdir()
            report["dense"] = score(model, tokenizer, tasks, target)
        canonical = snapshots["joint"]
        codec = ReferencedFactors(
            (key, val["factor_reference"]["path"]) for key, val in canonical["targets"].items()
        )
        handle = codec.load(model, canonical)
        try:
            for arm in arms:
                if arm == "dense":
                    continue
                print(f"Starting {size} {arm}", flush=True)
                install_values(handle, canonical, snapshots[arm])
                target = output / arm
                target.mkdir()
                report[arm] = score(model, tokenizer, tasks, target) | {
                    "selected": entries[arm]["selected"],
                    "selection": entries[arm]["selection"],
                }
                install_values(handle, canonical, snapshots[arm], load=False)
        finally:
            handle.restore()
        if state_digest(model) != dense_digest:
            raise ValueError("Removing the gate failed to restore the exact dense model")
        write(
            output / "result.json",
            {
                "size": size,
                "host": host,
                "gpu": uuid,
                "model": plan["model"],
                "dense_restoration_sha256": dense_digest,
                "previous_lease": previous,
                "arms": report,
                "runtime": {
                    k: metadata.version(k)
                    for k in ("lm-eval", "torch", "transformers", "datasets", "pyarrow")
                },
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(len(WORKERS)))
    parser.add_argument("--device", type=int, choices=range(4))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report-4b", help="SHA-256 of the accepted final 4B joint-fit report")
    args = parser.parse_args()
    if args.worker is None:
        for size in SPECS:
            if size == "4B" and args.report_4b is None:
                continue
            _, _, snapshots = checkpoints(size, args.report_4b)
            assert all(
                snap["manifest"] == snapshots["joint"]["manifest"] for snap in snapshots.values()
            ), size
        for task in benchmark_tasks():
            print(task.config.task, len(task.eval_docs))
    else:
        if args.device is None or args.output is None:
            parser.error("--worker requires --device and --output")
        worker(args.worker, args.device, args.output, args.report_4b)


if __name__ == "__main__":
    main()
