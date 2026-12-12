"""Inject Hugging Face PEFT LoRA into a frozen, revision-bound Qwen model.

PEFT owns adapter initialization, forward execution and adapter state loading.
The integration handle supplies the existing trainer's parameter/restore
interface. Its small checkpoint envelope binds PEFT's adapter-only state to every
frozen tensor and ordered target shape, without embedding pretrained weights.
"""

import hashlib
from copy import deepcopy

import torch
from torch import nn

import qwen_gates as qg
from model_spec import discover_targets, model_identity

PEFT_VERSION = "0.21.0"
ADAPTER = "default"


def peft_library():
    """Require the tested maintained adapter release without altering the runtime."""
    import peft

    if peft.__version__ != PEFT_VERSION:
        raise ValueError(f"Expected peft=={PEFT_VERSION}, got {peft.__version__}")
    return peft


def backbone_digest(model):
    """Hash frozen state with canonical pre-wrapper names, without a model copy."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if ".lora_A." in name or ".lora_B." in name:
            continue
        name = name.replace(".base_layer.", ".")
        digest.update(f"{name}:{tensor.dtype}:{list(tensor.shape)}".encode())
        flat = tensor.detach().reshape(-1)
        for start in range(0, flat.numel(), 262144):
            digest.update(flat[start : start + 262144].cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class LoRAHandle:
    """Own all installed adapters and restore original modules and gradient flags."""

    def __init__(self, model, modules, originals, flags, manifest):
        self.model, self.modules, self.flags, self.manifest = model, modules, flags, manifest
        self.originals = originals
        self.module_paths = list(modules)
        self.active = True

    def adapter_parameters(self):
        if not self.active or any(
            self.model.get_submodule(path) is not module for path, module in self.modules.items()
        ):
            raise RuntimeError("Owned LoRA modules are no longer installed")
        return [
            (f"{path}.{name}.{ADAPTER}.weight", getattr(module, name)[ADAPTER].weight)
            for path, module in self.modules.items()
            for name in ("lora_A", "lora_B")
        ]

    def gate_parameters(self):
        """Implement the shared trainer's legacy trainable-parameter interface."""
        return self.adapter_parameters()

    def training_diagnostics(self, before, gradients):
        return {
            key: value
            for name, parameter in self.adapter_parameters()
            for key, value in (
                (f"{name}/gradient_norm", gradients[name]),
                (f"{name}/update_norm", float((parameter.detach() - before[name]).norm())),
                (f"{name}/parameter_norm", float(parameter.detach().norm())),
            )
        }

    def restore(self):
        if self.active:
            self.adapter_parameters()
            for path, original in self.originals.items():
                self.model.set_submodule(path, original)
            del self.model.peft_config
            for parameter, flag in self.flags:
                parameter.requires_grad_(flag)
            self.active = False
        return self.model


def install_lora(model, *, spec=None, require_pinned_shapes=True, rank=1, target_paths=None):
    """Freeze the backbone and adapt the declared gate/up/down MLP projections.

    Omit the target list to adapt every MLP projection in layer order.

    A prepared manifest validates production shapes across supported model sizes.
    Legacy callers retain the historical 0.6B shape check; tiny fixtures can
    explicitly waive that check. PEFT still owns all adapter mathematics.
    """
    if type(rank) is not int or rank < 1:
        raise ValueError("LoRA rank must be a positive integer")
    if hasattr(model, "peft_config"):
        raise ValueError("Model already contains LoRA")
    identity_model = model_identity(model)
    qg._validate_model(
        model,
        qg.REVISION
        if spec is None and identity_model["name"] == qg.MODEL
        else identity_model["revision"],
    )
    peft = peft_library()
    targets = discover_targets(model)
    if spec is not None and (identity_model != spec["model"] or targets != spec["targets"]):
        raise ValueError("LoRA model/target manifest mismatch")
    eligible = [t["module_path"] for t in targets]
    paths = eligible if target_paths is None else list(target_paths)
    if not paths or len(paths) != len(set(paths)) or not set(paths) <= set(eligible):
        raise ValueError("LoRA targets must be a nonempty list of distinct full MLP paths")
    originals = {path: model.get_submodule(path) for path in paths}
    if any(not isinstance(module, nn.Linear) for module in originals.values()):
        raise ValueError("All LoRA targets must be dense linear modules")
    shapes = {path: list(module.weight.shape) for path, module in originals.items()}
    count = sum(sum(shape) for shape in shapes.values())
    if (
        spec is None
        and require_pinned_shapes
        and (
            len(eligible) != 84
            or count != 4096 * len(paths)
            or any(
                shape != ([1024, 3072] if path.endswith("down_proj") else [3072, 1024])
                for path, shape in shapes.items()
            )
        )
    ):
        raise ValueError(
            "Expected the 84 pinned MLP locations and 4096 rank-one parameters per target"
        )
    count *= rank
    identity = {
        "family": "lora",
        "implementation": "huggingface-peft",
        "peft_version": PEFT_VERSION,
        "model": identity_model["name"],
        "revision": identity_model["revision"],
        "base_sha256": backbone_digest(model),
        "rank": rank,
        "alpha": rank,
        "scaling": 1,
        "dropout": 0,
        "initialization": "kaiming-uniform-A-zero-B",
        "trainable_parameters": count,
    }
    manifest = {
        "adaptation_identity": identity,
        "targets": [
            {
                "module_path": path,
                "shape": shape,
                "target": {"family": "lora", "rank": rank, "alpha": rank, "dropout": 0},
            }
            for path, shape in shapes.items()
        ],
    }
    config = peft.LoraConfig(
        r=rank,
        lora_alpha=rank,
        lora_dropout=0,
        target_modules=paths,
        bias="none",
        modules_to_save=None,
        init_lora_weights=True,
        use_rslora=False,
        use_dora=False,
        fan_in_fan_out=False,
    )
    # PEFT's low-level injection preserves the original model object and paths,
    # which the shared trainer needs when restoring and resuming checkpoints.
    flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in flags:
        p.grad = None
    try:
        peft.inject_adapter_in_model(config, model, adapter_name=ADAPTER)
        modules = {path: model.get_submodule(path) for path in paths}
        handle = LoRAHandle(model, modules, originals, flags, manifest)
        expected = {id(p) for _, p in handle.adapter_parameters()}
        if {id(p) for p in model.parameters() if p.requires_grad} != expected:
            raise ValueError("PEFT trainability differs from the declared A/B tensors")
        if any(
            module.r[ADAPTER] != rank or module.scaling[ADAPTER] != 1 for module in modules.values()
        ):
            raise ValueError("PEFT rank/scaling mismatch")
    except BaseException:
        for path, original in originals.items():
            model.set_submodule(path, original)
        if hasattr(model, "peft_config"):
            del model.peft_config
        for p, flag in flags:
            p.requires_grad_(flag)
        raise
    return handle


class LoRACheckpoints:
    """Load adapter-only state after verifying the exact frozen model identity."""

    def __init__(self, *, spec=None, require_pinned_shapes=True, rank=1, target_paths=None):
        self.require_pinned_shapes = require_pinned_shapes
        self.rank = rank
        self.target_paths = None if target_paths is None else tuple(target_paths)
        self.spec = spec

    def snapshot(self, handle):
        handle.adapter_parameters()
        state = peft_library().get_peft_model_state_dict(
            handle.model, adapter_name=ADAPTER, save_embedding_layers=False
        )
        return {
            "version": 2,
            "format": "qwen-mlp-peft-lora",
            "manifest": deepcopy(handle.manifest),
            "adapters": {name: p.detach().cpu().clone() for name, p in state.items()},
        }

    def load(self, model, snapshot):
        if snapshot.get("version") != 2 or snapshot.get("format") != "qwen-mlp-peft-lora":
            raise ValueError("Unsupported LoRA checkpoint")
        # Reload must not consume the training RNG during fresh A initialization.
        devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
        with torch.random.fork_rng(devices=devices):
            handle = install_lora(
                model,
                require_pinned_shapes=self.require_pinned_shapes,
                rank=self.rank,
                target_paths=self.target_paths,
                spec=self.spec,
            )
        try:
            if handle.manifest != snapshot["manifest"]:
                raise ValueError("LoRA frozen model, targets or adaptation identity mismatch")
            parameters = self.snapshot(handle)["adapters"]
            if parameters.keys() != snapshot["adapters"].keys():
                raise ValueError("LoRA checkpoint parameter coverage mismatch")
            for name, parameter in parameters.items():
                value = snapshot["adapters"][name]
                if (
                    value.shape != parameter.shape
                    or value.dtype != parameter.dtype
                    or not bool(value.isfinite().all())
                ):
                    raise ValueError("Invalid LoRA tensor shape, dtype or value")
            result = peft_library().set_peft_model_state_dict(
                model, snapshot["adapters"], adapter_name=ADAPTER
            )
            if result.unexpected_keys or any(
                ".lora_A." in key or ".lora_B." in key for key in result.missing_keys
            ):
                raise ValueError("PEFT adapter state was not fully restored")
        except BaseException:
            handle.restore()
            raise
        return handle
