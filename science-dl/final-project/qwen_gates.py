"""Add trainable spectral gates to selected Qwen3 MLP projections.

Each selected weight matrix W is replaced by U diag(s * g) Vh, where U, s,
and Vh are fixed singular value decomposition (SVD) factors and g contains
learned attenuation values.
The rest of the model stays frozen. Targets can use independent component
gates or a smooth spectral cutoff, with separate settings for each matrix.

This module validates target configurations, installs and restores gated
layers, and saves their factors and learned parameters for reuse. Its command
line interface checks reconstruction of a pretrained model on ordinary and
padded token sequences and writes a JSON report. See QWEN_GATES.md for API
examples, commands, and interpretation of the numerical results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from model_spec import MODELS, model_identity, validate_resolved
from spectral_gating import LayerFormulation, SpectralLinear

MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
SVD_RELATIVE_ERROR_TOLERANCE = 1e-5
CHECKPOINT_VERSION = 1
# Weight errors use a relative Frobenius norm; output errors use atol + rtol * abs(reference).
DIAGNOSTIC_TOLERANCES = {"weight_relative": 1e-5, "output_atol": 1e-4, "output_rtol": 1e-4}


def _pretrained_identity_options(spec, allow_download):
    """Bind model and tokenizer loaders to the same verified immutable snapshot."""
    from transformers.utils.hub import cached_file, extract_commit_hash

    identity = {"name": MODEL, "revision": REVISION} if spec is None else spec["model"]
    name, revision = identity["name"], identity["revision"]
    if name not in MODELS or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Expected supported checkpoint and immutable revision")
    options = {"revision": revision, "local_files_only": not allow_download}
    if spec is not None:
        from model_spec import validate_files

        snapshot = validate_files(spec)
        options["cache_dir"] = str(snapshot.parents[2])
        for reference in spec["files"]:
            # validate_files has just checked every reference's full byte hash.
            expected = Path(reference["path"])
            actual = cached_file(name, expected.name, **options)
            if Path(actual).resolve() != expected.resolve():
                raise ValueError("Loaded cache files differ from the prepared model manifest")
    for filename in ("config.json", "tokenizer_config.json"):
        path = cached_file(name, filename, **options)
        if extract_commit_hash(path, None) != revision:
            raise ValueError(f"Resolved {filename} does not match immutable revision")
    return identity, options


def load_tokenizer(*, allow_download=False, spec=None):
    """Load the verified tokenizer alone for CPU task/shape preparation."""
    from transformers import AutoTokenizer

    identity, options = _pretrained_identity_options(spec, allow_download)
    tokenizer = AutoTokenizer.from_pretrained(identity["name"], **options)
    tokenizer._nyu_model_identity = dict(identity)
    return tokenizer


def load_pretrained(*, allow_download=False, spec=None):
    """Load FP32/eager Qwen and its tokenizer from verified immutable files on CPU.

    Both cache resolution and the resolved architecture are checked against the
    prepared manifest. Transformers 5 no longer sets config._commit_hash, so
    the verified revision is attached for the factor/checkpoint contract.
    Loading is cache-only unless downloads are explicitly enabled.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    identity, options = _pretrained_identity_options(spec, allow_download)
    name, revision = identity["name"], identity["revision"]
    tokenizer = AutoTokenizer.from_pretrained(name, **options)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32, attn_implementation="eager", **options
    )
    if model.config._name_or_path != name or model.config.model_type != "qwen3":
        raise ValueError("Loaded model identity disagrees with the pinned checkpoint")
    model.config._commit_hash = revision
    model.config.use_cache = False
    if spec is not None:
        validate_resolved(model, spec)
    tokenizer._nyu_model_identity = dict(identity)
    return model, tokenizer


@dataclass(frozen=True)
class GateTarget:
    """Select one MLP matrix and specify how its spectral gates are initialized.

    ``layer`` is a zero-based transformer layer index. ``projection`` is
    gate_proj, up_proj, or down_proj. Independent gates require initial_gates
    in (0, 1); cutoff gates require an interior initial_cutoff measured in
    singular-component positions and a positive temperature. Projected gates
    use explicit bounds and an initial effective gate value.
    """

    layer: int
    projection: str
    formulation: LayerFormulation
    initial_gates: float | None = None
    initial_cutoff: float | None = None
    temperature: float | None = None
    cutoff_bound: float | None = None
    gate_bounds: tuple[float, float] | None = None


@dataclass(frozen=True)
class ResolvedTarget:
    """Pair a validated gate configuration with its exact model module path."""

    target: GateTarget
    module_path: str


def _walk(model: nn.Module, path: str) -> nn.Module:
    try:
        return model.get_submodule(path)
    except (AttributeError, TypeError) as error:
        raise ValueError(f"Model has no module at path: {path}") from error


def _replace_module(model: nn.Module, path: str, module: nn.Module) -> None:
    parent_path, name = path.rsplit(".", 1)
    setattr(_walk(model, parent_path), name, module)


def _digest(tensor: Tensor | None) -> str | None:
    if tensor is None:
        return None
    value = tensor.detach().cpu().contiguous()
    header = f"{value.dtype}:{tuple(value.shape)}:".encode()
    return hashlib.sha256(header + value.numpy().tobytes()).hexdigest()


def _factor_digests(state: Mapping) -> dict:
    return {name: _digest(state.get(name)) for name in ("U", "s", "Vh", "bias")}


def _validate_model(model: nn.Module, revision: str) -> None:
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Model revision must be an immutable 40-character commit hash")
    config = getattr(model, "config", None)
    if (
        getattr(config, "model_type", None) != "qwen3"
        or getattr(config, "_name_or_path", None) not in MODELS
        or getattr(config, "_commit_hash", None) != revision
    ):
        raise ValueError("Base model identity/revision does not match the declared Qwen checkpoint")
    tensors = list(model.parameters()) + list(model.buffers())
    if not tensors or any(
        t.is_complex() or (t.is_floating_point() and t.dtype != torch.float32) for t in tensors
    ):
        raise ValueError("Gate integration requires uniformly FP32 model parameters and buffers")
    if any(isinstance(module, SpectralLinear) for module in model.modules()):
        raise ValueError(
            "Model already contains spectral gates; overlapping integrations are rejected"
        )


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _gate_kwargs(target: GateTarget, rank: int) -> dict:
    if target.formulation != "projected" and target.gate_bounds is not None:
        raise ValueError("gate_bounds requires projected gates")
    if target.formulation == "projected":
        if any(
            v is not None for v in (target.initial_cutoff, target.temperature, target.cutoff_bound)
        ):
            raise ValueError("Projected targets cannot include cutoff settings")
        bounds = target.gate_bounds
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("Projected targets require two gate bounds")
        bounds = tuple(_finite_number(v, "gate bound") for v in bounds)
        value = _finite_number(target.initial_gates, "initial_gates")
        lo, hi = torch.tensor(bounds, dtype=torch.float32)
        initial = torch.tensor(value, dtype=torch.float32)
        if not (torch.isfinite(lo) and torch.isfinite(hi) and lo <= 0 and hi >= 1):
            raise ValueError("Gate bounds must contain [0, 1] and be finite in FP32")
        if not (torch.isfinite(initial) and lo <= initial <= hi):
            raise ValueError("Projected initial_gates must be finite and inside gate_bounds")
        return {"formulation": "projected", "initial_gates": value, "gate_bounds": bounds}
    if target.formulation == "independent":
        if (
            target.initial_cutoff is not None
            or target.temperature is not None
            or target.cutoff_bound is not None
        ):
            raise ValueError("Independent targets require only initial_gates")
        value = _finite_number(target.initial_gates, "initial_gates")
        cast = torch.tensor(value, dtype=torch.float32)
        if not 0 < cast < 1:
            raise ValueError("initial_gates must be strictly inside (0, 1) in FP32")
        return {"formulation": target.formulation, "initial_gates": value}
    if target.formulation != "cutoff":
        raise ValueError(f"Unknown formulation: {target.formulation!r}")
    if target.initial_gates is not None:
        raise ValueError("Cutoff targets require initial_cutoff and temperature only")
    cutoff = _finite_number(target.initial_cutoff, "initial_cutoff")
    temperature = _finite_number(target.temperature, "temperature")
    cast_cutoff = torch.tensor(cutoff, dtype=torch.float32)
    cast_temp = torch.tensor(temperature, dtype=torch.float32)
    bound = (
        rank + 1
        if target.cutoff_bound is None
        else _finite_number(target.cutoff_bound, "cutoff_bound")
    )
    cast_bound = torch.tensor(bound, dtype=torch.float32)
    if (
        not torch.isfinite(cast_bound)
        or not cast_bound > 0
        or not 0 < cast_cutoff < cast_bound
        or not torch.isfinite(torch.logit(cast_cutoff / cast_bound))
    ):
        raise ValueError("initial_cutoff must be strictly interior and representable in FP32")
    if not torch.isfinite(cast_temp) or not cast_temp > 0:
        raise ValueError("temperature must be finite and positive in FP32")
    return {
        "formulation": target.formulation,
        "initial_cutoff": cutoff,
        "temperature": temperature,
        **({"cutoff_bound": bound} if target.cutoff_bound is not None else {}),
    }


def resolve_targets(model: nn.Module, targets: list[GateTarget]) -> list[ResolvedTarget]:
    """Return target module paths in configuration order without changing the model.

    Reject empty selections, invalid layers or projections, shared weights,
    non-linear modules, and gate settings outside their supported ranges.
    """
    if not isinstance(targets, list) or not targets:
        raise ValueError("Gate configuration must be a nonempty list; selects no targets")
    layers = getattr(getattr(model, "config", None), "num_hidden_layers", None)
    if type(layers) is not int or layers < 1:
        raise ValueError("Model must expose a positive config.num_hidden_layers")
    seen: set[str] = set()
    resolved = []
    for target in targets:
        if not isinstance(target, GateTarget):
            raise TypeError("Each target must be a GateTarget")
        if type(target.layer) is not int or not 0 <= target.layer < layers:
            raise ValueError(f"Layer {target.layer!r} out of range [0, {layers}) or not an integer")
        if target.projection not in PROJECTIONS:
            raise ValueError(
                f"Unsupported projection {target.projection!r}; expected {PROJECTIONS}"
            )
        path = f"model.layers.{target.layer}.mlp.{target.projection}"
        if path in seen:
            raise ValueError(f"Duplicate or overlapping target: {path}")
        seen.add(path)
        module = _walk(model, path)
        if not isinstance(module, nn.Linear):
            raise TypeError(
                f"Resolved module at {path} is not an nn.Linear (possibly already gated)"
            )
        if any(module.weight is _walk(model, entry.module_path).weight for entry in resolved):
            raise ValueError(f"Overlapping targets share a weight: {path}")
        _gate_kwargs(target, min(module.weight.shape))
        resolved.append(ResolvedTarget(target, path))
    return resolved


def decompose(weight: Tensor) -> tuple[Tensor, Tensor, Tensor, dict]:
    """Return reduced FP32 SVD factors and their reconstruction metadata.

    Returns (U, s, Vh, provenance), with rank min(weight.shape) and
    weight approximately equal to U diag(s) Vh.
    Uses the QR-based gesvd driver on CUDA, matching the Qwen LASER adapter.
    Raise RuntimeError if the relative Frobenius reconstruction error exceeds
    SVD_RELATIVE_ERROR_TOLERANCE or is nonfinite.
    """
    if weight.dtype != torch.float32 or not torch.isfinite(weight).all():
        raise ValueError("SVD input must be finite FP32")
    driver = "gesvd" if weight.device.type == "cuda" else None
    with torch.no_grad():
        u, s, vh = torch.linalg.svd(weight.detach(), full_matrices=False, driver=driver)
        error = float(
            torch.linalg.vector_norm((u * s) @ vh - weight)
            / torch.linalg.vector_norm(weight).clamp_min(1e-30)
        )
    if not math.isfinite(error) or error > SVD_RELATIVE_ERROR_TOLERANCE:
        raise RuntimeError(f"SVD reconstruction error too high: {error}")
    return (
        u,
        s,
        vh,
        {
            "driver": driver or "default",
            "relative_error": error,
            "dtype": "float32",
            "device": str(weight.device),
            "torch_version": str(torch.__version__),
            "spectrum_scale": 1.0,
        },
    )


def scale_factor_artifact(artifact: dict, scale: float) -> dict:
    """Copy saved factors and multiply their singular values by a positive scale.

    Update the recorded scale and factor hashes so the result can be validated
    against the same original matrix. For example, doubling the spectrum makes
    independent gates of 0.5 reproduce the original weight, providing a known
    target for testing gate optimization.
    """
    _finite_number(scale, "spectrum scale")
    if scale <= 0:
        raise ValueError("Spectrum scale must be positive")
    result = deepcopy(artifact)
    result["state_dict"]["s"] *= scale
    result["provenance"]["spectrum_scale"] *= scale
    result["provenance"]["factor_sha256"] = _factor_digests(result["state_dict"])
    return result


def _make_artifact(original: nn.Linear) -> dict:
    u, s, vh, provenance = decompose(original.weight)
    state = {"U": u, "s": s, "Vh": vh, "bias": original.bias}
    provenance.update(
        source_weight_sha256=_digest(original.weight),
        source_bias_sha256=_digest(original.bias),
        factor_sha256=_factor_digests(state),
    )
    return {"state_dict": state, "provenance": provenance}


def _validate_artifact(original: nn.Linear, artifact: dict) -> None:
    state, provenance = artifact["state_dict"], artifact["provenance"]
    rank = min(original.weight.shape)
    if (
        state["U"].shape != (original.out_features, rank)
        or state["s"].shape != (rank,)
        or state["Vh"].shape != (rank, original.in_features)
        or (state.get("bias") is None) != (original.bias is None)
        or (state.get("bias") is not None and state["bias"].shape != original.bias.shape)
    ):
        raise ValueError("Checkpoint factors do not match target shape/bias")
    if any(t.dtype != torch.float32 for t in state.values() if t is not None):
        raise ValueError("Checkpoint factors must be FP32")
    if (
        provenance["source_weight_sha256"] != _digest(original.weight)
        or provenance["source_bias_sha256"] != _digest(original.bias)
        or provenance["factor_sha256"] != _factor_digests(state)
        or _digest(state.get("bias")) != _digest(original.bias)
    ):
        raise ValueError("Factor provenance or base weight/bias digest mismatch")
    scale = _finite_number(provenance["spectrum_scale"], "spectrum scale")
    if scale <= 0:
        raise ValueError("Spectrum scale must be positive")
    # Divide out recovery scaling to compare the saved basis with its source weight.
    with torch.no_grad():
        u, s, vh = (state[name].to(original.weight.device) for name in ("U", "s", "Vh"))
        error = float(
            torch.linalg.vector_norm((u * (s / scale)) @ vh - original.weight)
            / torch.linalg.vector_norm(original.weight).clamp_min(1e-30)
        )
    if not math.isfinite(error) or error > SVD_RELATIVE_ERROR_TOLERANCE:
        raise ValueError(f"Supplied factors fail base reconstruction: {error}")


class GatedModelHandle:
    """Manage a model's gated layers, checkpoints, and original linear modules.

    Retains the original module objects and parameter trainability flags so
    restore() can undo the integration. Checkpoints copy factors and gate
    parameters; they can be loaded into another copy of the base model without
    retaining this handle.
    """

    def __init__(self, model, resolved, originals, replacements, trainability, manifest):
        self.model = model
        self.resolved = resolved
        self.originals = originals
        self._replacements = replacements
        self._trainability = trainability
        self.manifest = manifest
        self._active = True

    @property
    def module_paths(self) -> list[str]:
        """Return selected module paths in configuration order."""
        return [entry.module_path for entry in self.resolved]

    def gated_modules(self) -> dict[str, SpectralLinear]:
        """Return the active gated layers, checking that none was replaced externally."""
        if not self._active:
            raise RuntimeError("Gated model handle has been restored")
        if any(
            _walk(self.model, path) is not module for path, module in self._replacements.items()
        ):
            raise RuntimeError("Owned gated modules have been replaced externally")
        return dict(self._replacements)

    def gate_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """Return ordered (full name, parameter) pairs for the selected gates."""
        parameters = []
        for path, module in self.gated_modules().items():
            name, parameter = module.named_gate_parameter()
            parameters.append((f"{path}.{name}", parameter))
        return parameters

    def project_gates_(self) -> None:
        """Project effective-value gates immediately after an optimizer update."""
        for module in self.gated_modules().values():
            if module.formulation == "projected":
                module.project_gates_()

    def restore(self) -> nn.Module:
        """Restore original linear modules and requires_grad flags, and return the model.

        Repeated calls are harmless. After restoration, this handle can no
        longer provide gated modules or create gate checkpoints. It releases
        replaced factors even when a trainer retains the inactive handle.
        """
        if self._active:
            self.gated_modules()
            for path, module in self.originals.items():
                _replace_module(self.model, path, module)
            for parameter, flag in self._trainability:
                parameter.requires_grad_(flag)
            self._active = False
            # Inactive handles can remain referenced by a Trainer during reload.
            # Their replaced modules must not retain a second full GPU basis.
            self._replacements.clear()
        return self.model

    def checkpoint(self) -> dict:
        """Copy the manifest, frozen factors, and learned gate state into a checkpoint.

        The checkpoint contains one SpectralLinear checkpoint per target.
        Unselected backbone weights are supplied by the base model on loading.
        """
        return {
            "version": CHECKPOINT_VERSION,
            "manifest": deepcopy(self.manifest),
            "targets": {path: module.checkpoint() for path, module in self.gated_modules().items()},
        }

    def save(self, path: str | Path) -> None:
        """Write checkpoint() to a file with torch.save."""
        torch.save(self.checkpoint(), path)

    def factor_artifacts(self) -> dict[str, dict]:
        """Copy each target's frozen factors, bias, and provenance, keyed by module path.

        Pass these artifacts to apply_gates to compare different gate settings
        in the same spectral basis without recomputing the SVD.
        """
        modules = self.gated_modules()
        return {
            entry["module_path"]: {
                "state_dict": {
                    name: getattr(modules[entry["module_path"]], name).detach().clone()
                    if getattr(modules[entry["module_path"]], name) is not None
                    else None
                    for name in ("U", "s", "Vh", "bias")
                },
                "provenance": deepcopy(entry["provenance"]),
            }
            for entry in self.manifest["targets"]
        }


def _install(model, resolved, replacements, manifest) -> GatedModelHandle:
    originals = {entry.module_path: _walk(model, entry.module_path) for entry in resolved}
    trainability = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    swapped = []
    try:
        # Freeze originals before removing them from the registered model parameters.
        model.requires_grad_(False)
        for path, module in replacements.items():
            module.train(originals[path].training)
            _replace_module(model, path, module)
            swapped.append(path)
        for module in replacements.values():
            module.named_gate_parameter()[1].requires_grad_(True)
    except Exception:
        for path in swapped:
            _replace_module(model, path, originals[path])
        for parameter, flag in trainability:
            parameter.requires_grad_(flag)
        raise
    return GatedModelHandle(model, resolved, originals, replacements, trainability, manifest)


def _manifest_entry(entry, original, module, provenance):
    target = asdict(entry.target)
    if target["cutoff_bound"] is None:
        target.pop("cutoff_bound")  # Keep legacy manifests byte-for-value compatible.
    if target["gate_bounds"] is None:
        target.pop("gate_bounds")
    else:
        target["gate_bounds"] = list(target["gate_bounds"])
    return {
        "module_path": entry.module_path,
        "shape": list(original.weight.shape),
        "target": target,
        "formulation": module.formulation,
        "trainable_gate_parameters": module.named_gate_parameter()[1].numel(),
        "provenance": deepcopy(provenance),
    }


def apply_gates(
    model: nn.Module,
    targets: list[GateTarget],
    *,
    model_revision: str | None = None,
    factor_artifacts: dict[str, dict] | None = None,
) -> GatedModelHandle:
    """Replace the configured linear layers with spectral gates and return their handle.

    The base model must be FP32 and match model_revision. Each target uses one
    reduced SVD unless factor_artifacts supplies saved factors for every target.
    Supplied factors are checked against the source weights and recorded hashes;
    their spectrum may have been scaled with scale_factor_artifact.

    All replacements are constructed before installation. Only their gate
    logits remain trainable. A failure during installation restores the original
    modules and requires_grad flags.
    """
    identity = model_identity(model)
    if model_revision is None:
        model_revision = REVISION if identity["name"] == MODEL else identity["revision"]
    _validate_model(model, model_revision)
    resolved = resolve_targets(model, targets)
    paths = [entry.module_path for entry in resolved]
    if factor_artifacts is not None and set(factor_artifacts) != set(paths):
        raise ValueError("Supplied factor artifacts must match all configured target paths exactly")
    replacements, entries = {}, []
    for entry in resolved:
        original = _walk(model, entry.module_path)
        artifact = (
            _make_artifact(original)
            if factor_artifacts is None
            else factor_artifacts[entry.module_path]
        )
        if factor_artifacts is not None:
            _validate_artifact(original, artifact)
        state = artifact["state_dict"]
        module = SpectralLinear.from_factors(
            *(state[name].to(original.weight.device) for name in ("U", "s", "Vh")),
            None if state.get("bias") is None else state["bias"].to(original.weight.device),
            **_gate_kwargs(entry.target, min(original.weight.shape)),
        )
        replacements[entry.module_path] = module
        entries.append(_manifest_entry(entry, original, module, artifact["provenance"]))
    manifest = {
        "format_version": CHECKPOINT_VERSION,
        "model": identity["name"],
        "model_revision": model_revision,
        "tokenizer": identity["name"],
        "tokenizer_revision": model_revision,
        "dtype": "float32",
        "module_paths": paths,
        "targets": entries,
        "trainable_gate_parameters": sum(entry["trainable_gate_parameters"] for entry in entries),
    }
    return _install(model, resolved, replacements, manifest)


def verify_projected_manifest(expected: dict, checkpoint: dict) -> None:
    """Bind saved projected gates to the configured arm before restoring them."""
    saved = checkpoint.get("manifest") or {}
    if saved != expected and any(
        entry.get("formulation") == "projected"
        for manifest in (expected, saved)
        for entry in manifest.get("targets", [])
    ):
        raise ValueError("Checkpoint projected gate manifest differs from the configured arm")


def load_gates(
    model: nn.Module, checkpoint: dict, *, expected_revision: str | None = None
) -> GatedModelHandle:
    """Install saved factors and learned gates into an ungated copy of the base model.

    ``checkpoint`` is a dictionary returned by GatedModelHandle.checkpoint().
    Load a file with torch.load(..., weights_only=True, map_location='cpu').
    The base model must match expected_revision and the recorded source weights.
    Each restored layer is moved to its destination linear's device.

    Validate and construct every replacement before changing the model. Loading
    reuses the exact saved factors and does not compute an SVD.
    """
    identity = model_identity(model)
    if expected_revision is None:
        expected_revision = REVISION if identity["name"] == MODEL else identity["revision"]
    _validate_model(model, expected_revision)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported gate checkpoint version")
    manifest = checkpoint["manifest"]
    if any(
        manifest.get(key) != expected
        for key, expected in {
            "format_version": CHECKPOINT_VERSION,
            "model": identity["name"],
            "model_revision": expected_revision,
            "tokenizer": identity["name"],
            "tokenizer_revision": expected_revision,
            "dtype": "float32",
        }.items()
    ):
        raise ValueError("Checkpoint model/tokenizer identity, revision, format or dtype mismatch")
    targets = [GateTarget(**entry["target"]) for entry in manifest["targets"]]
    resolved = resolve_targets(model, targets)
    paths = [entry.module_path for entry in resolved]
    envelopes = checkpoint["targets"]
    if manifest["module_paths"] != paths or set(envelopes) != set(paths):
        raise ValueError("Checkpoint paths disagree with the target manifest")
    replacements, entries = {}, []
    for entry, saved in zip(resolved, manifest["targets"], strict=True):
        original = _walk(model, entry.module_path)
        envelope = envelopes[entry.module_path]
        _validate_artifact(
            original, {"state_dict": envelope["state_dict"], "provenance": saved["provenance"]}
        )
        if envelope["formulation"] != entry.target.formulation:
            raise ValueError("Checkpoint formulation disagrees with the target manifest")
        module = SpectralLinear.from_checkpoint(envelope).to(original.weight.device)
        if not torch.isfinite(module.named_gate_parameter()[1]).all():
            raise ValueError("Checkpoint gate parameters must be finite")
        if module.formulation == "projected" and not torch.equal(
            module.gate_bounds, module.s.new_tensor(entry.target.gate_bounds)
        ):
            raise ValueError("Checkpoint gate bounds disagree with the target manifest")
        if (
            module.formulation == "cutoff"
            and module.temperature.item()
            != torch.tensor(entry.target.temperature, dtype=torch.float32).item()
        ):
            raise ValueError("Checkpoint temperature disagrees with the target manifest")
        actual_bound = getattr(module, "cutoff_bound", None)
        expected_bound = entry.target.cutoff_bound
        if (actual_bound is None) != (expected_bound is None) or (
            actual_bound is not None
            and actual_bound.item() != torch.tensor(expected_bound, dtype=torch.float32).item()
        ):
            raise ValueError("Checkpoint cutoff bound disagrees with the target manifest")
        rebuilt = _manifest_entry(entry, original, module, saved["provenance"])
        if rebuilt != saved:
            raise ValueError("Checkpoint target metadata disagrees with its envelope")
        replacements[entry.module_path] = module
        entries.append(rebuilt)
    if manifest["trainable_gate_parameters"] != sum(
        e["trainable_gate_parameters"] for e in entries
    ):
        raise ValueError("Checkpoint trainable parameter count mismatch")
    return _install(model, resolved, replacements, deepcopy(manifest))


def _run_model(model, input_ids, attention_mask, paths):
    outputs = {}
    with ExitStack() as stack:
        for path in paths:
            hook = _walk(model, path).register_forward_hook(
                lambda module, args, output, path=path: outputs.update({path: output.detach()})
            )
            stack.callback(hook.remove)
        result = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return result.logits.detach(), outputs


def _output_comparison(actual, reference, mask):
    if mask is not None:
        actual, reference = actual[mask.bool()], reference[mask.bool()]
    difference = (actual - reference).abs()
    atol, rtol = DIAGNOSTIC_TOLERANCES["output_atol"], DIAGNOSTIC_TOLERANCES["output_rtol"]
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(reference).all())
    return {
        "max_abs_diff": float(difference.max()),
        "relative_error": float(
            torch.linalg.vector_norm(difference)
            / torch.linalg.vector_norm(reference).clamp_min(1e-30)
        ),
        "passed": finite and bool((difference <= atol + rtol * reference.abs()).all()),
    }


@torch.no_grad()
def verify_all_open(
    handle: GatedModelHandle, input_ids: Tensor, attention_mask: Tensor | None = None
) -> dict:
    """Measure reconstruction errors with all selected gates set to one.

    Run the original linear modules and the gated modules on identical inputs.
    Return per-target weight/output errors and full-model logit errors. The
    aggregate ``passed`` flag checks every output position, including padding;
    ``valid_logits`` and ``valid_layer_output`` separately report positions
    selected by attention_mask.

    All selected gates are open simultaneously. Restore the patched modules,
    individual training modes, hooks, and learned gate values after the check,
    including when a forward pass fails.
    """
    if attention_mask is not None and (
        attention_mask.shape != input_ids.shape
        or not ((attention_mask == 0) | (attention_mask == 1)).all()
        or not attention_mask.any()
    ):
        raise ValueError("attention_mask must be binary, match input_ids and include valid tokens")
    model, modules = handle.model, handle.gated_modules()
    modes = {module: module.training for module in model.modules()}
    modes.update({module: module.training for module in handle.originals.values()})
    try:
        model.eval()
        try:
            for path, original in handle.originals.items():
                original.eval()
                _replace_module(model, path, original)
            reference_logits, reference_outputs = _run_model(
                model, input_ids, attention_mask, modules
            )
        finally:
            for path, module in modules.items():
                _replace_module(model, path, module)
        with ExitStack() as stack:
            for module in modules.values():
                stack.enter_context(module.all_open())
            logits, outputs = _run_model(model, input_ids, attention_mask, modules)
        targets = {}
        for path, module in modules.items():
            original = handle.originals[path]
            error = float(
                torch.linalg.vector_norm((module.U * module.s) @ module.Vh - original.weight)
                / torch.linalg.vector_norm(original.weight).clamp_min(1e-30)
            )
            targets[path] = {
                "weight_relative_error": error,
                "weight_passed": math.isfinite(error)
                and error <= DIAGNOSTIC_TOLERANCES["weight_relative"],
                "layer_output": _output_comparison(outputs[path], reference_outputs[path], None),
                "valid_layer_output": _output_comparison(
                    outputs[path], reference_outputs[path], attention_mask
                ),
            }
        report = {
            "tolerances": dict(DIAGNOSTIC_TOLERANCES),
            "per_target": targets,
            "logits": _output_comparison(logits, reference_logits, None),
            "valid_logits": _output_comparison(logits, reference_logits, attention_mask),
        }
        report["passed"] = report["logits"]["passed"] and all(
            entry["weight_passed"] and entry["layer_output"]["passed"] for entry in targets.values()
        )
        return report
    finally:
        for module, training in modes.items():
            module.training = training


def load_config(path: str | Path) -> list[GateTarget]:
    """Read a JSON object containing a targets list of GateTarget field dictionaries."""
    data = json.loads(Path(path).read_text())
    if (
        not isinstance(data, dict)
        or set(data) != {"targets"}
        or not isinstance(data["targets"], list)
    ):
        raise ValueError("Configuration must contain only a 'targets' list")
    try:
        return [GateTarget(**entry) for entry in data["targets"]]
    except TypeError as error:
        raise ValueError(f"Invalid target configuration: {error}") from error


def main(argv=None) -> None:
    """Write pretrained reconstruction measurements for one or two selected matrices.

    Evaluate a fixed ordinary sequence and two masked batches with left and
    right padding. The JSON report includes token IDs, SVD provenance, numerical
    settings, and reconstruction errors. Exit unsuccessfully if the all-position
    check fails; valid-token results are recorded separately.
    """
    parser = argparse.ArgumentParser(
        description="Measure how closely all-open spectral gates reproduce pretrained Qwen outputs.",
        epilog="The JSON report includes weight, projection-output, and logit errors for ordinary and padded inputs.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="JSON file selecting MLP matrices and gate settings",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination JSON reconstruction report"
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        choices=("cuda:0", "cuda:1"),
        help="Logical device index within CUDA_VISIBLE_DEVICES",
    )
    parser.add_argument(
        "--allow-pretrained-cuda",
        action="store_true",
        help="Load the pretrained model and run the reconstruction checks on CUDA",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow pretrained downloads; default uses local cache only",
    )
    args = parser.parse_args(argv)
    if not args.allow_pretrained_cuda:
        parser.error("Pretrained CUDA verification requires explicit --allow-pretrained-cuda")
    targets = load_config(args.config)
    if not targets or len(targets) > 2:
        parser.error("Bounded verification requires one or two targets")
    import transformers

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = load_pretrained(allow_download=args.allow_download)
    model = model.to(args.device).eval()
    # Fixed small inputs; exercise ordinary, left-padded and right-padded batches.
    texts = ["The capital of France is", "A small fixed input for spectral reconstruction."]
    tokenizer.pad_token = tokenizer.eos_token
    handle = apply_gates(model, targets)
    report = {
        "status": "completed",
        "manifest": handle.manifest,
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "numerical_settings": {
            "dtype": "float32",
            "attention_implementation": "eager",
            "seed": 0,
            "deterministic_algorithms": True,
            "tf32": False,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        },
        "device": args.device,
        "allow_download": args.allow_download,
        "cases": {},
    }
    try:
        for side in ("left", "right"):
            tokenizer.padding_side = side
            batch = tokenizer(texts, padding=True, return_tensors="pt").to(args.device)
            case = verify_all_open(handle, batch.input_ids, batch.attention_mask)
            case["input_ids"] = batch.input_ids.cpu().tolist()
            case["attention_mask"] = batch.attention_mask.cpu().tolist()
            report["cases"][f"{side}_padding"] = case
        batch = tokenizer(texts[0], return_tensors="pt").to(args.device)
        case = verify_all_open(handle, batch.input_ids, batch.attention_mask)
        case["input_ids"] = batch.input_ids.cpu().tolist()
        case["attention_mask"] = batch.attention_mask.cpu().tolist()
        report["cases"]["ordinary"] = case
        report["passed"] = all(case["passed"] for case in report["cases"].values())
    finally:
        handle.restore()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit("Pretrained reconstruction failed declared tolerances; see report")


if __name__ == "__main__":
    main()
