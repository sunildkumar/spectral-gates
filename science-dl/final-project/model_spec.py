"""Bind Qwen3 Base configurations and full MLP factors to immutable file identities.

The version-one manifest supplements existing single-matrix gate checkpoints;
it does not introduce a tensor format or a separate training path. Ordered dense
targets are discovered before adaptation so gates and rank-one PEFT use the same
placement even when layer counts and widths differ.
"""

import json
import math
import re
from pathlib import Path

from torch import nn

MODELS = tuple(f"Qwen/Qwen3-{size}-Base" for size in ("0.6B", "1.7B", "4B"))
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def near_open_settings(rank, formulation):
    """Preserve the historical cutoff profile in fractional-rank coordinates.

    SpectralLinear indexes components from 1 through rank. Temperature and cutoff
    are absolute component positions; dividing both by rank gives the same
    continuous profile at all ranks, with last-component attenuation 0.99.
    """
    if type(rank) is not int or rank < 1:
        raise ValueError("Expected a positive full spectral dimension")
    if formulation == "independent":
        return {"initial_gates": 0.99}
    if formulation != "cutoff":
        raise ValueError("Expected independent or cutoff")
    temperature = 32 * rank / 1024
    margin = temperature * math.log(99)
    return {
        "temperature": temperature,
        "initial_cutoff": rank + margin,
        "cutoff_bound": rank + 2 * margin,
    }


def model_identity(model):
    """Read a supported model's verified checkpoint identity without global state."""
    config = model.config
    name, revision = config._name_or_path, getattr(config, "_commit_hash", None)
    if (
        name not in MODELS
        or config.model_type != "qwen3"
        or not isinstance(revision, str)
        or re.fullmatch(r"[0-9a-f]{40}", revision) is None
    ):
        raise ValueError("Unsupported Qwen3 Base model identity/revision")
    return {"name": name, "revision": revision}


def discover_targets(model):
    """Validate complete ordered dense MLP coverage, shape orientation and bias."""
    layers = model.config.num_hidden_layers
    if type(layers) is not int or layers < 1 or len(model.model.layers) != layers:
        raise ValueError("Configured and actual layer counts disagree")
    targets, weights = [], set()
    for layer in range(layers):
        modules = {}
        for projection in PROJECTIONS:
            path = f"model.layers.{layer}.mlp.{projection}"
            module = model.get_submodule(path)
            if not isinstance(module, nn.Linear):
                raise TypeError(f"Expected dense linear MLP target: {path}")
            if id(module.weight) in weights:
                raise ValueError("MLP targets share weights")
            weights.add(id(module.weight))
            if list(module.weight.shape) != [module.out_features, module.in_features]:
                raise ValueError(f"Linear shape metadata disagrees: {path}")
            if module.bias is not None and tuple(module.bias.shape) != (module.out_features,):
                raise ValueError(f"Linear bias shape disagrees: {path}")
            modules[projection] = module
            targets.append(
                {
                    "module_path": path,
                    "shape": list(module.weight.shape),
                    "rank": min(module.weight.shape),
                    "bias": module.bias is not None,
                }
            )
        gate, up, down = (modules[p] for p in PROJECTIONS)
        if (
            gate.weight.shape != up.weight.shape
            or tuple(down.weight.shape) != (gate.in_features, gate.out_features)
            or gate.in_features != getattr(model.config, "hidden_size", gate.in_features)
            or gate.out_features != getattr(model.config, "intermediate_size", gate.out_features)
        ):
            raise ValueError("MLP gate/up/down orientation disagrees with configuration")
    return targets


def checked_file(reference):
    from gate_evaluation import file_digest

    path = Path(reference["path"])
    if not path.is_absolute() or file_digest(path) != reference["sha256"]:
        raise ValueError("Model/factor file path or byte identity mismatch")
    return path


def validate_files(spec):
    """Require the complete tokenizer and actual safetensors shard file set."""
    by_name = {Path(r["path"]).name: r for r in spec["files"]}
    if (
        len(by_name) != len(spec["files"])
        or not {"config.json", "tokenizer_config.json", "tokenizer.json"} <= by_name.keys()
    ):
        raise ValueError("Incomplete or duplicate loaded model/tokenizer files")
    for name, role in (
        ("config.json", "config"),
        ("tokenizer_config.json", "tokenizer"),
        ("tokenizer.json", "tokenizer"),
    ):
        if by_name[name]["role"] != role:
            raise ValueError("Loaded file role mismatch")
    for reference in spec["files"]:
        checked_file(reference)
    snapshot = Path(by_name["config.json"]["path"]).parent
    if snapshot.name != spec["model"]["revision"] or snapshot.parent.name != "snapshots":
        raise ValueError("Model files must retain their immutable hub snapshot paths")
    if any(Path(r["path"]).parent != snapshot for r in spec["files"]):
        raise ValueError("Model files must belong to one immutable snapshot")
    weights = {n for n, r in by_name.items() if r["role"] == "weights"}
    if "model.safetensors.index.json" in weights:
        index = json.loads((snapshot / "model.safetensors.index.json").read_text())
        required = set(index["weight_map"].values()) | {"model.safetensors.index.json"}
    else:
        required = {"model.safetensors"}
    if weights != required:
        raise ValueError("Manifest must bind every loaded safetensors shard and index")
    return snapshot


def load_spec(path):
    """Read and hash-check a complete prepared model/factor manifest."""
    from gate_evaluation import content_digest

    spec = json.loads(Path(path).read_text())
    identity = spec.pop("identity_sha256")
    if spec.get("schema_version") != 1 or content_digest(spec) != identity:
        raise ValueError("Model manifest version/identity mismatch")
    spec["identity_sha256"] = identity
    for key in ("model", "tokenizer"):
        value = spec[key]
        if value["name"] not in MODELS or re.fullmatch(r"[0-9a-f]{40}", value["revision"]) is None:
            raise ValueError("Manifest requires supported immutable model/tokenizer identity")
    if spec["tokenizer"] != spec["model"]:
        raise ValueError("Tokenizer must match the checkpoint")
    config = spec["config"]
    if config["model_type"] != "qwen3":
        raise ValueError("Expected resolved Qwen3 configuration")
    expected = [
        f"model.layers.{i}.mlp.{p}" for i in range(config["num_hidden_layers"]) for p in PROJECTIONS
    ]
    if [t["module_path"] for t in spec["targets"]] != expected:
        raise ValueError("Incomplete or reordered target manifest")
    for target in spec["targets"]:
        shape = (
            [config["hidden_size"], config["intermediate_size"]]
            if target["module_path"].endswith("down_proj")
            else [config["intermediate_size"], config["hidden_size"]]
        )
        if (
            target["shape"] != shape
            or target["rank"] != min(shape)
            or type(target["bias"]) is not bool
        ):
            raise ValueError("Target shape, full spectral dimension or bias mismatch")
    if set(spec["factors"]) != set(expected):
        raise ValueError("Incomplete factor coverage")
    if {r["role"] for r in spec["files"]} != {"config", "tokenizer", "weights"}:
        raise ValueError("Config, tokenizer and weight file identities are required")
    validate_files(spec)
    for reference in spec["factors"].values():
        checked_file(reference)
    if spec["execution"] != {"dtype": "float32", "attention": "eager"}:
        raise ValueError("Only FP32/eager execution is supported until precision qualification")
    return spec


def validate_resolved(model, spec):
    """Compare actual loaded architecture and identity with its prepared manifest."""
    if model_identity(model) != spec["model"] or discover_targets(model) != spec["targets"]:
        raise ValueError("Resolved model/targets disagree with prepared manifest")
    actual = json.loads(json.dumps(model.config.to_dict()))
    # HF adds transport metadata during loading; architectural values must match.
    for key, value in spec["config"].items():
        if (
            key not in ("_name_or_path", "_commit_hash", "transformers_version", "use_cache")
            and actual.get(key) != value
        ):
            raise ValueError(f"Resolved configuration mismatch: {key}")
