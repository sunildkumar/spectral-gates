"""Independent LASER searches: one subprocess per visible CUDA device, no DDP."""

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "vendor/laser/src"
MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
RANKS = (0.9, 0.8, 0.6, 0.2, 0.1, 0.05, 0.01)
CUDA_ALLOCATOR_CONFIG = "expandable_segments:True"
# PR 53 dispatcher: only scheduling/resume bookkeeping changed in this update.
PREVIOUS_DISPATCHER_SHA256 = "5bcb7072dd64232aefdff5fb9ed43be13ae4993d9a3f823fd8c22a489fffec97"
DISPATCHER_PATH = "experiments/laser/parallel_search.py"


def schedule_jobs(jobs, layer_order):
    """Change execution order without changing grid identity or selection ties."""
    return sorted(jobs, key=lambda job: job["layer"], reverse=layer_order == "descending")


def resume_manifest(saved, current):
    """Keep existing record IDs for the known scheduling-only dispatcher upgrade."""
    compatible = json.loads(json.dumps(current))
    old_sources = saved.get("source_sha256", {})
    if old_sources.get(DISPATCHER_PATH) == PREVIOUS_DISPATCHER_SHA256:
        compatible["source_sha256"][DISPATCHER_PATH] = PREVIOUS_DISPATCHER_SHA256
        compatible["manifest_id"] = saved["manifest_id"]
    if saved != compatible:
        raise ValueError("Resume configuration/code/data differs from this run")
    return saved


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def candidate_id(layer, projection, fraction):
    return f"layer{layer:02d}-{projection}-rho{fraction}"


def matrix_jobs(layers, projections, ranks):
    if not layers or not projections or not ranks:
        raise ValueError("Layers, projections, and retained fractions must be nonempty")
    if len(set(layers)) != len(layers) or any(x < 0 or x >= 28 for x in layers):
        raise ValueError("Layers must be unique integers in [0, 27]")
    if len(set(projections)) != len(projections) or not set(projections) <= set(PROJECTIONS):
        raise ValueError("Projections must be unique Qwen MLP projections")
    if len(set(ranks)) != len(ranks) or any(not math.isfinite(x) or not 0 < x < 1 for x in ranks):
        raise ValueError("Retained fractions must be unique finite values in (0, 1)")
    return [{"layer": layer, "projection": projection, "ranks": list(ranks)}
            for layer in layers for projection in projections]


def visible_masks(value, count=None):
    if value is None:
        if not count:
            raise ValueError("No CUDA devices are visible")
        return [str(i) for i in range(count)]
    masks = [x.strip() for x in value.split(",")]
    if any(not x or x == "-1" for x in masks) or len(set(masks)) != len(masks):
        raise ValueError("Provide distinct CUDA device indices or UUIDs")
    if count is not None and len(masks) != count:
        raise ValueError("CUDA cannot see every requested device; check the visibility mask")
    return masks


def partition(jobs, masks):
    if not jobs or not masks:
        raise ValueError("At least one matrix job and device are required")
    active = masks[:min(len(masks), len(jobs))]
    return [{"slot": i, "device_mask": mask, "jobs": jobs[i::len(active)]}
            for i, mask in enumerate(active)]


def expected_candidates(manifest):
    return [{"candidate_id": candidate_id(job["layer"], job["projection"], fraction),
             "layer": job["layer"], "projection": job["projection"], "fraction": fraction}
            for job in manifest["jobs"] for fraction in job["ranks"]]


def checked_record(root, path, manifest, expected=None):
    record = read_json(path)
    if record["manifest_id"] != manifest["manifest_id"]:
        raise ValueError(f"Record belongs to another run: {path}")
    if record["metrics"]["examples"] != manifest["calibration_examples"]:
        raise ValueError(f"Example count mismatch: {path}")
    for key in ("accuracy", "answer_cross_entropy_token_mean",
                "prompt_plus_completion_accuracy_diagnostic", "seconds"):
        if not math.isfinite(record["metrics"][key]):
            raise ValueError(f"Nonfinite metric: {path}")
    if not 0 <= record["metrics"]["accuracy"] <= 1:
        raise ValueError(f"Invalid accuracy: {path}")
    kind = "baseline" if record.get("candidate_id") == "baseline" else "intervention"
    if record.get("kind") != kind:
        raise ValueError(f"Invalid record kind: {path}")
    if kind == "intervention" and record.get("restoration_exact") is not True:
        raise ValueError(f"Candidate did not record exact restoration: {path}")
    if expected and any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Candidate identity mismatch: {path}")
    rows = (root / record["examples_file"]).resolve()
    if not rows.is_relative_to(root.resolve()) or digest(rows) != record["examples_sha256"]:
        raise ValueError(f"Missing or corrupted per-example results: {path}")
    return record


def remaining_jobs(root, manifest):
    jobs = []
    for job in manifest["jobs"]:
        pending = []
        for fraction in job["ranks"]:
            expected = {"candidate_id": candidate_id(job["layer"], job["projection"], fraction),
                        "layer": job["layer"], "projection": job["projection"], "fraction": fraction}
            path = root / "candidates" / (expected["candidate_id"] + ".json")
            if path.exists():
                checked_record(root, path, manifest, expected)
            else:
                pending.append(fraction)
        if pending:
            jobs.append(dict(job, ranks=pending))
    return jobs


def collect(root, manifest):
    expected = expected_candidates(manifest)
    paths = {p.stem: p for p in (root / "candidates").glob("*.json")}
    if set(paths) != {x["candidate_id"] for x in expected}:
        raise ValueError("Search is incomplete or contains unexpected candidate files")
    baseline = checked_record(root, root / "baseline.json", manifest)
    if baseline["kind"] != "baseline":
        raise ValueError("Invalid unchanged-model baseline")
    candidates = [checked_record(root, paths[x["candidate_id"]], manifest, x) for x in expected]
    ordered = [baseline] + candidates
    selected = min(ordered, key=lambda x: (-x["metrics"]["accuracy"],
                                           x["metrics"]["answer_cross_entropy_token_mean"]))
    baselines = [checked_record(root, p, manifest) for p in sorted(root.glob("workers/*/*/baseline.json"))]
    summary = {"manifest_id": manifest["manifest_id"],
               "expected_candidates": len(expected), "completed_candidates": len(candidates),
               "full_calibration": manifest["full_calibration"], "test_evaluated": False,
               "worker_baselines": baselines,
               "worker_baseline_accuracy_agreement": all(
                   b["metrics"]["accuracy"] == baseline["metrics"]["accuracy"] for b in baselines),
               "selected_candidate_id": selected["candidate_id"]}
    atomic_json(root / "results.json", ordered)
    fields = ["candidate_id", "kind", "layer", "projection", "fraction", "retained_rank",
              "accuracy", "answer_cross_entropy_token_mean", "prompt_plus_completion_accuracy_diagnostic",
              "examples", "seconds", "worker_id", "device_mask"]
    temporary = root / "results.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in ordered:
            row = {key: record.get(key, "") for key in fields}
            row.update({key: record["metrics"][key] for key in fields if key in record["metrics"]})
            writer.writerow(row)
    temporary.replace(root / "results.csv")
    atomic_json(root / "selection.json", {"revision": manifest["revision"],
                "data_sha256": manifest["data_sha256"], "manifest_id": manifest["manifest_id"],
                "calibration_examples": manifest["calibration_examples"],
                "full_calibration": manifest["full_calibration"], "selected": selected})
    atomic_json(root / "summary.json", summary)
    return selected


def launch_workers(plans, worker_command=None):
    """Run subprocesses with isolated visibility; terminate siblings on any failure."""
    running = []
    try:
        for path in plans:
            plan = read_json(path)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=plan["device_mask"])
            env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", CUDA_ALLOCATOR_CONFIG)
            env.setdefault("OMP_NUM_THREADS", "4")
            env.setdefault("TOKENIZERS_PARALLELISM", "false")
            command = worker_command or [sys.executable, str(Path(__file__).resolve()), "--worker-plan"]
            log = path.with_name("console.txt").open("a")
            try:
                process = subprocess.Popen(command + [str(path)], env=env, stdout=log, stderr=subprocess.STDOUT)
            finally:
                log.close()
            running.append(process)
            print(f"Started {plan['worker_id']} on visible device {plan['device_mask']}", flush=True)
        while any(process.poll() is None for process in running):
            if any(process.poll() not in (None, 0) for process in running):
                raise RuntimeError("A worker failed; inspect workers/*/*/console.txt and resume")
            time.sleep(0.25)
        if any(process.returncode != 0 for process in running):
            raise RuntimeError("A worker failed; no complete summary or selection was published")
    finally:
        for process in running:
            if process.poll() is None:
                process.terminate()
        deadline = time.monotonic() + 10
        for process in running:
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def worker(plan_path):
    # CUDA visibility is narrowed by the parent before this fresh process imports torch.
    import random
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(SOURCE))
    from intervention_qwen3_counterfact import evaluate, fingerprints, load_data
    from laser.qwen3_laser import Qwen3SVD

    plan = read_json(plan_path)
    root = Path(plan["root"])
    manifest = read_json(root / "run.json")
    if torch.cuda.device_count() != 1 or os.environ["CUDA_VISIBLE_DEVICES"] != plan["device_mask"]:
        raise RuntimeError("Worker must see exactly its assigned GPU")
    versions = {name: importlib.metadata.version(name) for name in manifest["software"]}
    if versions != manifest["software"]:
        raise RuntimeError("Worker software differs from run manifest")
    random.seed(0)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    examples, split = load_data(plan["data"])
    if split["sha256"] != manifest["data_sha256"]:
        raise RuntimeError("Worker dataset differs from run manifest")
    examples = examples[:manifest["calibration_examples"]]
    tokenizer = AutoTokenizer.from_pretrained(plan["model_path"], local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(plan["model_path"], local_files_only=True,
                dtype=torch.float32, attn_implementation="eager").to("cuda:0").eval().requires_grad_(False)
    if model.config.num_hidden_layers != 28:
        raise RuntimeError("Unexpected Qwen3-0.6B architecture")
    metadata = {"worker_id": plan["worker_id"], "device_mask": plan["device_mask"],
                "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                "cuda_allocator_config": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
                "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version",
                                                   "--format=csv,noheader"], text=True).strip(),
                "software": versions, "manifest_id": manifest["manifest_id"]}
    atomic_json(Path(plan_path).with_name("metadata.json"), metadata)
    original = fingerprints(model)
    with torch.inference_mode():
        model(torch.tensor([[tokenizer.eos_token_id]], device="cuda:0"))

    def publish(identity, directory, extra=None):
        started = time.perf_counter()
        name = identity["candidate_id"]
        temporary = Path(plan_path).with_name(name + ".jsonl.partial")
        torch.cuda.reset_peak_memory_stats()
        metrics = evaluate(model, tokenizer, examples, temporary, manifest["batch_size"])
        directory.mkdir(parents=True, exist_ok=True)
        rows = directory / (name + ".jsonl")
        temporary.replace(rows)
        record = {**identity, "manifest_id": manifest["manifest_id"],
                  "worker_id": plan["worker_id"], "device_mask": plan["device_mask"],
                  "metrics": metrics, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "examples_file": str(rows.relative_to(root)), "examples_sha256": digest(rows),
                  "evaluation_and_publication_seconds": time.perf_counter() - started, **(extra or {})}
        return record

    baseline_path = Path(plan_path).with_name("baseline.json")
    baseline = publish({"candidate_id": "baseline", "kind": "baseline"}, Path(plan_path).parent)
    if fingerprints(model) != original:
        raise RuntimeError("Baseline changed model parameters")
    atomic_json(baseline_path, baseline)
    if plan["slot"] == 0 and not (root / "baseline.json").exists():
        atomic_json(root / "baseline.json", baseline)
    for job in plan["jobs"]:
        adapter = Qwen3SVD(model, job["layer"], job["projection"])
        for fraction in job["ranks"]:
            identity = {"candidate_id": candidate_id(job["layer"], job["projection"], fraction),
                        "kind": "intervention", "layer": job["layer"],
                        "projection": job["projection"], "fraction": fraction}
            destination = root / "candidates" / (identity["candidate_id"] + ".json")
            if destination.exists():
                checked_record(root, destination, manifest, identity)
                continue
            started = time.perf_counter()
            with adapter.candidate(fraction) as rank:
                torch.cuda.synchronize()
                edit_seconds = time.perf_counter() - started
                started = time.perf_counter()
                changed = [name for name, value in fingerprints(model).items() if value != original[name]]
                if changed != [adapter.name]:
                    raise RuntimeError(f"Unexpected changed matrices: {changed}")
                integrity_seconds = time.perf_counter() - started
                record = publish(identity, root / "candidates", {"retained_rank": rank,
                    "matrix": adapter.name, "svd_seconds": adapter.seconds,
                    "svd_driver": adapter.driver, "reconstruction_relative_error": adapter.relative_error,
                    "edit_seconds": edit_seconds})
            started = time.perf_counter()
            if fingerprints(model) != original or any(p.requires_grad for p in model.parameters()):
                raise RuntimeError("Frozen original model was not restored")
            record["integrity_seconds"] = integrity_seconds + time.perf_counter() - started
            record["restoration_exact"] = True
            # JSON is the commit marker: publish only after all integrity checks pass.
            atomic_json(destination, record)
            print(json.dumps({"completed": identity["candidate_id"], "metrics": record["metrics"]}), flush=True)
        del adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", help="CUDA indices/UUIDs; overrides CUDA_VISIBLE_DEVICES")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(28)))
    parser.add_argument("--projections", nargs="+", default=list(PROJECTIONS))
    parser.add_argument("--ranks", nargs="+", type=float, default=list(RANKS))
    parser.add_argument("--calibration-limit", type=int, help="Bounded validation only; omitted means full calibration")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--layer-order", choices=("ascending", "descending"), default="ascending",
                        help="Execution order only; resume and selection order remain unchanged")
    parser.add_argument("--offline", action="store_true", help="Require the pinned checkpoint in the local HF cache")
    parser.add_argument("--plan-only", action="store_true", help="Print assignments; no models, data, or GPU allocations")
    parser.add_argument("--worker-plan", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", CUDA_ALLOCATOR_CONFIG)
    if args.worker_plan:
        worker(args.worker_plan)
        return
    if args.batch_size < 1 or (args.calibration_limit is not None and args.calibration_limit < 1):
        parser.error("Batch size and calibration limit must be positive")
    jobs = matrix_jobs(args.layers, args.projections, args.ranks)
    mask = args.devices if args.devices is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        mask = ",".join(visible_masks(mask))
        os.environ["CUDA_VISIBLE_DEVICES"] = mask
    if args.plan_only and mask is not None:
        masks = visible_masks(mask)  # Explicit hypothetical devices need not exist for planning.
    else:
        import torch
        masks = visible_masks(mask, torch.cuda.device_count())
    assignments = partition(schedule_jobs(jobs, args.layer_order), masks)
    if args.plan_only:
        print(json.dumps({"devices_unverified": True, "workers": assignments,
                          "matrices": len(jobs), "candidates": sum(len(j["ranks"]) for j in jobs)}, indent=2))
        return
    if args.data is None or args.output is None:
        parser.error("Execution requires --data and --output")
    sys.path.insert(0, str(SOURCE))
    from intervention_qwen3_counterfact import load_data
    from huggingface_hub import snapshot_download
    root = args.output.resolve()
    if root.exists() and not args.resume:
        parser.error("Output exists; use --resume with the same scientific configuration")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another launcher is active in this output directory")
        _, split = load_data(args.data.resolve())
        count = min(args.calibration_limit or split["calibration_range"][1], split["calibration_range"][1])
        config = {"model": MODEL, "revision": REVISION, "tokenizer_revision": REVISION,
                  "data_sha256": split["sha256"], "calibration_examples": count,
                  "calibration_indices": [0, count], "full_calibration": count == split["calibration_range"][1],
                  "batch_size": args.batch_size, "jobs": jobs, "dtype": "float32", "svd_dtype": "float32",
                  "attention": "eager", "tf32": False, "seed": 0,
                  "cuda_allocator_config": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
                  "deterministic_algorithms": True, "svd_driver": "gesvd",
                  "generation": {"do_sample": False, "max_new_tokens": 10, "min_new_tokens": 1},
                  "selection_rule": "max completion-only accuracy; min token-mean answer CE; stable grid order",
                  "python": platform.python_version(),
                  "software": {p: importlib.metadata.version(p) for p in
                               ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")},
                  "source_sha256": {str(p.relative_to(PROJECT)): digest(p) for p in
                                    (Path(__file__), SOURCE / "intervention_qwen3_counterfact.py",
                                     SOURCE / "laser/qwen3_laser.py")}}
        config["manifest_id"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        manifest_path = root / "run.json"
        if manifest_path.exists():
            config = resume_manifest(read_json(manifest_path), config)
        else:
            atomic_json(manifest_path, config)
            atomic_json(root / "split.json", split)
        pending = schedule_jobs(remaining_jobs(root, config), args.layer_order)
        if pending:
            model_path = snapshot_download(MODEL, revision=REVISION, local_files_only=args.offline,
                        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
            attempts = root / "workers"
            attempts.mkdir(exist_ok=True)
            attempt = attempts / f"attempt{len(list(attempts.iterdir())):03d}"
            attempt.mkdir()
            plans = []
            for assignment in partition(pending, masks):
                directory = attempt / f"slot{assignment['slot']:03d}"
                directory.mkdir()
                path = directory / "plan.json"
                atomic_json(path, {**assignment, "worker_id": str(directory.relative_to(root)),
                                  "root": str(root), "data": str(args.data.resolve()),
                                  "model_path": model_path, "layer_order": args.layer_order,
                                  "dispatcher_sha256": digest(Path(__file__))})
                plans.append(path)
            def interrupted(signum, frame):
                raise KeyboardInterrupt(f"Signal {signum}")
            previous = signal.signal(signal.SIGTERM, interrupted)
            atomic_json(root / "status.json", {"state": "running", "manifest_id": config["manifest_id"]})
            try:
                launch_workers(plans)
            except BaseException as error:
                atomic_json(root / "status.json", {"state": "failed", "error": str(error),
                                                  "manifest_id": config["manifest_id"]})
                raise
            finally:
                signal.signal(signal.SIGTERM, previous)
        try:
            selected = collect(root, config)
        except BaseException as error:
            atomic_json(root / "status.json", {"state": "failed", "error": str(error),
                                              "manifest_id": config["manifest_id"]})
            raise
        atomic_json(root / "status.json", {"state": "complete", "manifest_id": config["manifest_id"]})
        print(f"Complete: {len(expected_candidates(config))} candidates. Results: {root / 'results.csv'}")
        print(f"Calibration selection: {selected['candidate_id']}; no test evaluation performed.")


if __name__ == "__main__":
    main()
