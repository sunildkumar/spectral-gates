"""Pin dense Qwen3 Base files and prepare reusable full-rank MLP SVD checkpoints.

Metadata resolves an immutable Hugging Face revision before any large download.
Download verifies local file bytes against published LFS SHA-256 identities.
Factors stream one original safetensors matrix at a time through the maintained
qwen_gates decomposition and checkpoint codec; no full backbone is materialized.
Preparation is separate from model-output and training qualification: generated
manifests never claim numerical acceptance without those downstream controls.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import resource
import shutil
import socket
import subprocess
import time
from pathlib import Path

MODELS = ("Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-4B-Base")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"}


def digest_file(path):
    """Hash files in bounded chunks, including multi-gigabyte weight shards."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write_json(path, value):
    """Publish a JSON record atomically without clobbering immutable evidence."""
    path = Path(path)
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(f"Refusing to replace existing artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x") as stream:
        stream.write(text)
    temporary.replace(path)


def fetch_json(url):
    """Fetch public metadata with bounded connection and retry behavior."""
    completed = subprocess.run(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--connect-timeout",
            "15",
            "--max-time",
            "60",
            url,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def expected_targets(config):
    """Describe oriented full thin matrices; actual tensors are checked on load."""
    if config["model_type"] != "qwen3" or config.get("quantization_config"):
        raise ValueError("Only dense Qwen3 Base checkpoints are supported")
    layers, hidden, intermediate = (
        config[key] for key in ("num_hidden_layers", "hidden_size", "intermediate_size")
    )
    if any(type(value) is not int or value < 1 for value in (layers, hidden, intermediate)):
        raise ValueError("Architecture dimensions must be positive integers")
    return [
        {
            "module_path": f"model.layers.{layer}.mlp.{projection}",
            "shape": [hidden, intermediate]
            if projection == "down_proj"
            else [intermediate, hidden],
            "rank": min(hidden, intermediate),
            "bias": False,
        }
        for layer in range(layers)
        for projection in PROJECTIONS
    ]


def gate_settings(rank, formulation):
    """Preserve cutoff temperature in fractional-rank coordinates across sizes."""
    if formulation == "independent":
        return {"initial_gates": 0.99}
    if formulation != "cutoff":
        raise ValueError("Unknown gate formulation")
    temperature = 32 * rank / 1024
    offset = temperature * math.log(99)
    return {
        "temperature": temperature,
        "initial_cutoff": rank + offset,
        "cutoff_bound": rank + 2 * offset,
    }


def storage_estimate(config, weight_bytes):
    """Estimate persistent FP32 factors and conservative per-matrix workspace.

    Workspace is an admission estimate, not measured LAPACK/cuSOLVER peak memory.
    It allows six matrix-sized arrays plus U/s/Vh and an eight-rank-square reserve.
    Full-model execution estimates omit activations and must be profiled separately.
    """
    targets = expected_targets(config)
    factor_bytes = sum(4 * t["rank"] * (sum(t["shape"]) + 1) for t in targets)
    matrix_bytes = max(4 * math.prod(t["shape"]) for t in targets)
    largest_factor = max(4 * t["rank"] * (sum(t["shape"]) + 1) for t in targets)
    workspace = 6 * matrix_bytes + largest_factor + 32 * max(t["rank"] for t in targets) ** 2
    return {
        "weight_download_bytes": weight_bytes,
        "fp32_factor_tensor_bytes": factor_bytes,
        "largest_matrix_fp32_bytes": matrix_bytes,
        "per_matrix_workspace_admission_bytes": workspace,
        "persistent_bytes_with_5pct_factor_serialization_margin": (
            weight_bytes + math.ceil(factor_bytes * 1.05)
        ),
        "fp32_backbone_estimate_bytes": weight_bytes * 2,
        "fp32_backbone_plus_factors_without_activations_bytes": weight_bytes * 2 + factor_bytes,
        "execution_memory_status": "unmeasured; activations/optimizer/original retention excluded",
    }


def metadata(model, root, api_path=None, config_path=None):
    if model not in MODELS:
        raise ValueError("Unsupported preparation model")
    api = (
        json.loads(Path(api_path).read_text())
        if api_path
        else fetch_json(f"https://huggingface.co/api/models/{model}?blobs=true")
    )
    revision = api["sha"]
    if api["id"] != model or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("API identity or immutable revision mismatch")
    config = (
        json.loads(Path(config_path).read_text())
        if config_path
        else fetch_json(f"https://huggingface.co/{model}/resolve/{revision}/config.json")
    )
    files = []
    for item in api["siblings"]:
        name = item["rfilename"]
        if name == "config.json" or name == "generation_config.json":
            role = "config"
        elif name in TOKENIZER_FILES:
            role = "tokenizer"
        elif name.endswith(".safetensors") or name == "model.safetensors.index.json":
            role = "weights"
        else:
            continue
        files.append(
            {
                "filename": name,
                "role": role,
                "size": item["size"],
                "published_lfs_sha256": item.get("lfs", {}).get("sha256"),
                "git_blob_id": item.get("blobId"),
            }
        )
    if not TOKENIZER_FILES <= {f["filename"] for f in files}:
        raise ValueError("Incomplete tokenizer metadata")
    weights = sum(f["size"] for f in files if f["filename"].endswith(".safetensors"))
    record = {
        "schema_version": 1,
        "model": {"name": model, "revision": revision},
        "config": config,
        "targets": expected_targets(config),
        "files": files,
        "storage_estimate": storage_estimate(config, weights),
        "cutoff_coordinate": {
            "positions": "1-based singular-component positions",
            "temperature_fraction_of_rank": 32 / 1024,
            "endpoint_gate": 0.99,
        },
        "qualification_status": "unqualified",
        "metadata_inputs": {
            "api_sha256": content_digest(api),
            "config_sha256": content_digest(config),
            "digest_format": "canonical parsed JSON, sorted keys, compact separators",
        },
    }
    write_json(root / "metadata.json", record)
    return record


def verify_files(record, snapshot):
    """Resolve snapshot symlinks and validate every declared checkpoint file."""
    result = []
    snapshot = Path(snapshot)
    for file in record["files"]:
        path = snapshot / file["filename"]
        if path.stat().st_size != file["size"]:
            raise ValueError(f"File size mismatch: {path}")
        digest = digest_file(path)
        if file["published_lfs_sha256"] and digest != file["published_lfs_sha256"]:
            raise ValueError(f"Published SHA-256 mismatch: {path}")
        if not file["published_lfs_sha256"]:
            git_blob = hashlib.sha1(
                f"blob {path.stat().st_size}\0".encode() + path.read_bytes()
            ).hexdigest()
            if git_blob != file["git_blob_id"]:
                raise ValueError(f"Published Git blob mismatch: {path}")
        result.append({"path": str(path.absolute()), "sha256": digest, "role": file["role"]})
    return result


def download(record, root, cache):
    """Download once to an existing shared hub cache, then verify published bytes."""
    from huggingface_hub import snapshot_download

    required = record["storage_estimate"]["persistent_bytes_with_5pct_factor_serialization_margin"]
    if shutil.disk_usage(cache).free < required + 10 * 2**30:
        raise RuntimeError("Insufficient NFS space including factors and a 10 GiB reserve")
    snapshot = snapshot_download(
        repo_id=record["model"]["name"],
        revision=record["model"]["revision"],
        cache_dir=cache,
        allow_patterns=[f["filename"] for f in record["files"]],
        max_workers=2,
    )
    files = verify_files(record, snapshot)
    write_json(root / "download.json", {"snapshot": snapshot, "files": files})


def validate_svd_settings(svd_compute_dtype, device, transpose_wide):
    """Keep optional FP64 factorization on CPU in the original matrix orientation."""
    if svd_compute_dtype not in ("float32", "float64"):
        raise ValueError("SVD compute dtype must be float32 or float64")
    if svd_compute_dtype == "float64" and (str(device) != "cpu" or transpose_wide):
        raise ValueError("FP64 SVD requires CPU and original orientation")


def checkpoint_for_matrix(
    record, target, weight, bias, *, transpose_wide=False, svd_compute_dtype="float32"
):
    """Wrap the maintained factor implementation in its existing single-target codec."""
    import torch
    from torch import nn

    import qwen_gates as qg
    from spectral_gating import SpectralLinear

    validate_svd_settings(svd_compute_dtype, weight.device, transpose_wide)
    path = target["module_path"]
    layer, projection = int(path.split(".")[2]), path.split(".")[-1]
    if list(weight.shape) != target["shape"] or (bias is not None) != target["bias"]:
        raise ValueError(f"Original tensor layout disagrees with target: {path}")
    original = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device="meta")
    original.weight = nn.Parameter(weight.to(torch.float32), requires_grad=False)
    if bias is not None:
        original.bias = nn.Parameter(bias.to(torch.float32), requires_grad=False)
    if svd_compute_dtype == "float64":
        if not torch.isfinite(original.weight).all():
            raise ValueError("SVD input must be finite FP32")
        with torch.no_grad():
            u, s, vh = torch.linalg.svd(original.weight.double(), full_matrices=False)
            state = {"U": u.float(), "s": s.float(), "Vh": vh.float(), "bias": original.bias}
            relative_error = float(
                torch.linalg.vector_norm(
                    (state["U"] * state["s"]) @ state["Vh"] - original.weight
                )
                / torch.linalg.vector_norm(original.weight).clamp_min(1e-30)
            )
        if not math.isfinite(relative_error) or relative_error > qg.SVD_RELATIVE_ERROR_TOLERANCE:
            raise RuntimeError(f"FP32 cast SVD reconstruction error too high: {relative_error}")
        artifact = {
            "state_dict": state,
            "provenance": {
                "driver": "default",
                "relative_error": relative_error,
                "dtype": "float32",
                "svd_compute_dtype": "float64",
                "factor_storage_dtype": "float32",
                "input_orientation": "original",
                "device": "cpu",
                "torch_version": str(torch.__version__),
                "spectrum_scale": 1.0,
                "source_weight_sha256": qg._digest(original.weight),
                "source_bias_sha256": qg._digest(original.bias),
                "factor_sha256": qg._factor_digests(state),
            },
        }
        qg._validate_artifact(original, artifact)
    elif transpose_wide and weight.shape[0] < weight.shape[1]:
        # An exact SVD of W.T is an exact SVD of W after swapping U and Vh.
        # Keep the maintained implementation, full rank and original tolerance.
        left, spectrum, right, provenance = qg.decompose(original.weight.T.contiguous())
        state = {
            "U": right.T.contiguous(),
            "s": spectrum,
            "Vh": left.T.contiguous(),
            "bias": original.bias,
        }
        relative_error = float(
            torch.linalg.vector_norm((state["U"] * spectrum) @ state["Vh"] - original.weight)
            / torch.linalg.vector_norm(original.weight).clamp_min(1e-30)
        )
        if not math.isfinite(relative_error) or relative_error > qg.SVD_RELATIVE_ERROR_TOLERANCE:
            raise RuntimeError(f"Reoriented SVD reconstruction error too high: {relative_error}")
        provenance.update(
            relative_error=relative_error,
            input_orientation="transpose-wide; swap U and Vh back to original orientation",
            source_weight_sha256=qg._digest(original.weight),
            source_bias_sha256=qg._digest(original.bias),
            factor_sha256=qg._factor_digests(state),
        )
        artifact = {"state_dict": state, "provenance": provenance}
    else:
        artifact = qg._make_artifact(original)
    module = SpectralLinear.from_factors(
        *(artifact["state_dict"][key] for key in ("U", "s", "Vh")),
        artifact["state_dict"].get("bias"),
        formulation="independent",
        initial_gates=0.99,
    )
    configured = qg.GateTarget(layer, projection, "independent", initial_gates=0.99)
    entry = qg._manifest_entry(
        qg.ResolvedTarget(configured, path), original, module, artifact["provenance"]
    )
    model = record["model"]
    return {
        "version": qg.CHECKPOINT_VERSION,
        "manifest": {
            "format_version": qg.CHECKPOINT_VERSION,
            "model": model["name"],
            "model_revision": model["revision"],
            "tokenizer": model["name"],
            "tokenizer_revision": model["revision"],
            "dtype": "float32",
            "module_paths": [path],
            "targets": [entry],
            "trainable_gate_parameters": target["rank"],
        },
        "targets": {path: module.checkpoint()},
    }


def resolved_config(record):
    """Record Transformers' resolved FP32/eager configuration for later validation.

    Published checkpoints spell storage precision as torch_dtype and enable KV
    caching. Loading resolves that alias to dtype and disables caching for fitting;
    keep the untouched published config separately in metadata and file hashes.
    """
    import torch
    from transformers import Qwen3Config

    config = Qwen3Config.from_dict(record["config"])
    config.dtype = torch.float32
    config.use_cache = False
    config._name_or_path = record["model"]["name"]
    config._commit_hash = record["model"]["revision"]
    return config.to_dict()


def verify_model_cpu(record, root, cache):
    """Check the actual loaded architecture and each factor against source weights."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import qwen_gates as qg

    torch.set_num_threads(8)
    spec = json.loads((root / "model-manifest.json").read_text())
    content = {key: value for key, value in spec.items() if key != "identity_sha256"}
    if content_digest(content) != spec["identity_sha256"] or spec["model"] != record["model"]:
        raise ValueError("Prepared model manifest identity mismatch")
    downloaded = json.loads((root / "download.json").read_text())
    if verify_files(record, downloaded["snapshot"]) != spec["files"]:
        raise ValueError("Model files changed after preparation")
    options = {"revision": spec["model"]["revision"], "cache_dir": cache, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(spec["model"]["name"], **options)
    model = (
        AutoModelForCausalLM.from_pretrained(
            spec["model"]["name"], dtype=torch.float32, attn_implementation="eager", **options
        )
        .eval()
        .requires_grad_(False)
    )
    model.config.use_cache = False
    # JSON manifests stringify integer mapping keys (e.g. default id2label).
    actual_config = json.loads(json.dumps(model.config.to_dict(), allow_nan=False))
    for key, value in spec["config"].items():
        if (
            key not in ("_name_or_path", "_commit_hash", "transformers_version")
            and actual_config.get(key) != value
        ):
            raise ValueError(f"Actual configuration mismatch: {key}")
    actual_paths = [
        path
        for path, module in model.named_modules()
        if ".mlp." in path and path.split(".")[-1] in PROJECTIONS
    ]
    if actual_paths != [target["module_path"] for target in spec["targets"]]:
        raise ValueError("Actual architecture has incomplete/reordered MLP placement")
    for target in spec["targets"]:
        path = target["module_path"]
        module = model.get_submodule(path)
        if (
            not isinstance(module, torch.nn.Linear)
            or list(module.weight.shape) != target["shape"]
            or (module.bias is not None) != target["bias"]
        ):
            raise ValueError(f"Actual target module mismatch: {path}")
        reference = spec["factors"][path]
        if digest_file(reference["path"]) != reference["sha256"]:
            raise ValueError(f"Factor file changed: {path}")
        checkpoint = torch.load(reference["path"], weights_only=True, map_location="cpu")
        if (
            checkpoint["manifest"]["model"] != spec["model"]["name"]
            or checkpoint["manifest"]["model_revision"] != spec["model"]["revision"]
            or checkpoint["manifest"]["module_paths"] != [path]
        ):
            raise ValueError(f"Factor model identity mismatch: {path}")
        qg._validate_artifact(
            module,
            {
                "state_dict": checkpoint["targets"][path]["state_dict"],
                "provenance": checkpoint["manifest"]["targets"][0]["provenance"],
            },
        )
    result = {
        "model_identity_sha256": spec["identity_sha256"],
        "actual_targets_verified": len(actual_paths),
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "source_backbone_bytes_fp32": sum(p.numel() * p.element_size() for p in model.parameters()),
        "independent_parameters": sum(target["rank"] for target in spec["targets"]),
        "cutoff_parameters": len(actual_paths),
        "rank_one_lora_parameters": sum(sum(t["shape"]) for t in spec["targets"]),
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "qualification_status": "architecture/source-factor identity passed; execution unqualified",
    }
    write_json(root / "actual-model-cpu.json", result)
    print(json.dumps(result), flush=True)


def prepare_factors(
    record, root, *, threads, device, limit=None, transpose_wide=False,
    svd_compute_dtype="float32",
):
    """Stream original full matrices, retaining immutable per-target cost evidence."""
    import torch
    from safetensors import safe_open

    validate_svd_settings(svd_compute_dtype, device, transpose_wide)
    torch.set_num_threads(threads)
    download_record = json.loads((root / "download.json").read_text())
    snapshot = Path(download_record["snapshot"])
    if verify_files(record, snapshot) != download_record["files"]:
        raise ValueError("Downloaded file identities changed")
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as stream:
            # safe_open exposes keys(), not the dictionary iteration protocol.
            weight_map = {key: "model.safetensors" for key in stream.keys()}  # noqa: SIM118
    factor_root = root / "original-factors-v1"
    factor_root.mkdir(exist_ok=True)
    started_all = time.perf_counter()
    references = {}
    for ordinal, target in enumerate(record["targets"]):
        if limit is not None and ordinal >= limit:
            break
        path = target["module_path"]
        destination = factor_root / (path + ".pt")
        evidence_path = destination.with_suffix(".json")
        if destination.exists():
            evidence = json.loads(evidence_path.read_text())
            if (
                evidence["sha256"] != digest_file(destination)
                or evidence["model"] != record["model"]
                or evidence["provenance"].get("svd_compute_dtype", "float32")
                != svd_compute_dtype
            ):
                raise ValueError(f"Immutable factor identity changed: {destination}")
            references[path] = {"path": str(destination.resolve()), "sha256": evidence["sha256"]}
            continue
        key = path + ".weight"
        with safe_open(snapshot / weight_map[key], framework="pt", device="cpu") as stream:
            weight = stream.get_tensor(key)
        bias_key = path + ".bias"
        bias = None
        if bias_key in weight_map:
            with safe_open(snapshot / weight_map[bias_key], framework="pt", device="cpu") as stream:
                bias = stream.get_tensor(bias_key)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        checkpoint = checkpoint_for_matrix(
            record,
            target,
            weight.to(device=device, dtype=torch.float32),
            None if bias is None else bias.to(device=device, dtype=torch.float32),
            transpose_wide=transpose_wide,
            svd_compute_dtype=svd_compute_dtype,
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        # Published tensor files stay CPU-portable; no duplicated GPU-resident artifact.
        envelope = checkpoint["targets"][path]
        envelope["state_dict"] = {
            k: v.cpu() if torch.is_tensor(v) else v for k, v in envelope["state_dict"].items()
        }
        temporary = destination.with_suffix(".tmp")
        if temporary.exists():
            raise FileExistsError(f"Preserved incomplete output needs inspection: {temporary}")
        torch.save(checkpoint, temporary)
        temporary.replace(destination)
        evidence = {
            "model": record["model"],
            "target": target,
            "sha256": digest_file(destination),
            "bytes": destination.stat().st_size,
            "elapsed_svd_seconds": elapsed,
            "device": device,
            "threads": threads,
            "torch_version": str(torch.__version__),
            "host": socket.gethostname(),
            "python_version": platform.python_version(),
            "cuda_version": torch.version.cuda,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "lapack_available": torch._C.has_lapack,
            "process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "source_sha256": {
                name: digest_file(Path(__file__).parent / name)
                for name in ("prepare_scaling_models.py", "qwen_gates.py", "spectral_gating.py")
            },
            "provenance": checkpoint["manifest"]["targets"][0]["provenance"],
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
            if device.startswith("cuda")
            else None,
        }
        write_json(evidence_path, evidence)
        destination.chmod(0o444)
        references[path] = {"path": str(destination.resolve()), "sha256": evidence["sha256"]}
        print(
            json.dumps({"target": path, "seconds": elapsed, "bytes": evidence["bytes"]}), flush=True
        )
        del checkpoint, envelope, weight
    if len(references) != len(record["targets"]):
        print(
            json.dumps(
                {"status": "partial", "prepared": len(references), "total": len(record["targets"])}
            ),
            flush=True,
        )
        return
    spec = {
        "schema_version": 1,
        "model": record["model"],
        "tokenizer": record["model"],
        "config": resolved_config(record),
        "targets": record["targets"],
        "files": download_record["files"],
        "factors": references,
        "execution": {"dtype": "float32", "attention": "eager"},
    }
    spec["identity_sha256"] = content_digest(spec)
    write_json(root / "model-manifest.json", spec)
    for formulation in ("independent", "cutoff"):
        entries = [
            {
                "module_path": t["module_path"],
                "factor_checkpoint": references[t["module_path"]]["path"],
                "formulation": formulation,
                **gate_settings(t["rank"], formulation),
            }
            for t in record["targets"]
        ]
        write_json(root / f"{formulation}-targets.json", entries)
    write_json(
        root / "preparation-complete.json",
        {
            "identity_sha256": spec["identity_sha256"],
            "factor_sources": references,
            "elapsed_this_invocation_seconds": time.perf_counter() - started_all,
            "qualification_status": "unqualified; model-output/training controls not yet run",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("metadata", "download", "factors", "verify-cpu"))
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--api-json", type=Path)
    parser.add_argument(
        "--config-json", type=Path, help="Pinned config for offline metadata import"
    )
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--snapshot", type=Path, help="Verify an existing pinned snapshot without download"
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--svd-compute-dtype", choices=("float32", "float64"), default="float32",
        help="SVD arithmetic only; float64 requires CPU/original orientation and stores FP32 factors",
    )
    parser.add_argument(
        "--transpose-wide",
        action="store_true",
        help="Use maintained SVD on W.T and reorient full factors for wide matrices",
    )
    parser.add_argument("--limit", type=int, help="Prepare only a prefix for cost estimation")
    args = parser.parse_args()
    try:
        validate_svd_settings(args.svd_compute_dtype, args.device, args.transpose_wide)
    except ValueError as error:
        parser.error(str(error))
    args.root = args.root.resolve()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Threads and limit must be positive")
    args.root.mkdir(parents=True, exist_ok=True)
    if args.phase == "metadata":
        result = metadata(args.model, args.root, args.api_json, args.config_json)
        print(json.dumps({"model": result["model"], "storage": result["storage_estimate"]}))
        return
    record = json.loads((args.root / "metadata.json").read_text())
    if record["model"]["name"] != args.model:
        parser.error("Model disagrees with preparation root")
    if args.phase == "download":
        if args.snapshot is not None:
            snapshot = args.snapshot.resolve()
            files = verify_files(record, snapshot)
            write_json(args.root / "download.json", {"snapshot": str(snapshot), "files": files})
            return
        if args.cache is None:
            parser.error("Download requires an explicit shared NFS --cache")
        args.cache.mkdir(parents=True, exist_ok=True)
        download(record, args.root, args.cache)
    elif args.phase == "verify-cpu":
        if args.cache is None or os.environ.get("CUDA_VISIBLE_DEVICES"):
            parser.error("CPU verification requires explicit --cache and hidden CUDA devices")
        verify_model_cpu(record, args.root, args.cache)
    else:
        if args.device != "cpu" and not os.environ.get("CUDA_VISIBLE_DEVICES"):
            parser.error("GPU factorization requires an explicit allocated CUDA_VISIBLE_DEVICES")
        with (args.root / ".preparation.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare_factors(
                record,
                args.root,
                threads=args.threads,
                device=args.device,
                limit=args.limit,
                transpose_wide=args.transpose_wide,
                svd_compute_dtype=args.svd_compute_dtype,
            )


if __name__ == "__main__":
    main()
