"""Apply rank-one additive MLP adapters to a frozen, revision-bound Qwen model.

The forward path is W x + B(A x), with random A, zero B, unit scaling and no
dropout. Small adapter-only checkpoints bind every frozen tensor and ordered
target shape, and plug into the shared trainer's checkpoint codec. No pretrained
weights, optimizer state or task data are embedded in adapter artifacts.
"""

import hashlib
import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

import qwen_gates as qg


def backbone_digest(model):
    """Hash frozen state with canonical pre-wrapper names, without a model copy."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.endswith((".lora_A", ".lora_B")):
            continue
        name = name.replace(".base.", ".")
        digest.update(f"{name}:{tensor.dtype}:{list(tensor.shape)}".encode())
        flat = tensor.detach().reshape(-1)
        for start in range(0, flat.numel(), 262144):
            digest.update(flat[start : start + 262144].cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class LoRALinear(nn.Module):
    """Keep a dense projection frozen and add an identity-initialized rank-one update."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(base.weight.new_empty((1, base.in_features)))
        self.lora_B = nn.Parameter(base.weight.new_zeros((base.out_features, 1)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.train(base.training)

    def forward(self, inputs):
        return self.base(inputs) + F.linear(F.linear(inputs, self.lora_A), self.lora_B)


class LoRAHandle:
    """Own all installed adapters and restore original modules and gradient flags."""

    def __init__(self, model, modules, flags, manifest):
        self.model, self.modules, self.flags, self.manifest = model, modules, flags, manifest
        self.module_paths = list(modules)
        self.active = True

    def adapter_parameters(self):
        if not self.active or any(
            self.model.get_submodule(path) is not module for path, module in self.modules.items()
        ):
            raise RuntimeError("Owned LoRA modules are no longer installed")
        return [
            (f"{path}.{name}", getattr(module, name))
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
            for path, module in self.modules.items():
                self.model.set_submodule(path, module.base)
            for parameter, flag in self.flags:
                parameter.requires_grad_(flag)
            self.active = False
        return self.model


def install_lora(model, *, require_pinned_shapes=True):
    """Freeze the backbone and adapt every gate/up/down MLP projection.

    Production requires the pinned 28-layer, 1024/3072-dimensional architecture.
    Tiny Qwen fixtures may explicitly waive only that shape/count check.
    """
    qg._validate_model(model, qg.REVISION)
    if any(isinstance(module, LoRALinear) for module in model.modules()):
        raise ValueError("Model already contains LoRA")
    paths = [
        f"model.layers.{layer}.mlp.{projection}"
        for layer in range(model.config.num_hidden_layers)
        for projection in qg.PROJECTIONS
    ]
    originals = {path: model.get_submodule(path) for path in paths}
    if any(not isinstance(module, nn.Linear) for module in originals.values()):
        raise ValueError("All LoRA targets must be dense linear modules")
    shapes = {path: list(module.weight.shape) for path, module in originals.items()}
    count = sum(sum(shape) for shape in shapes.values())
    if require_pinned_shapes and (
        len(paths) != 84
        or count != 344064
        or any(
            shape != ([1024, 3072] if path.endswith("down_proj") else [3072, 1024])
            for path, shape in shapes.items()
        )
    ):
        raise ValueError("Expected all 84 pinned MLP shapes and 344064 rank-one parameters")
    identity = {
        "family": "lora",
        "implementation": "native-torch-rank-one-v1",
        "model": qg.MODEL,
        "revision": qg.REVISION,
        "base_sha256": backbone_digest(model),
        "rank": 1,
        "alpha": 1,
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
                "target": {"family": "lora", "rank": 1, "alpha": 1, "dropout": 0},
            }
            for path, shape in shapes.items()
        ],
    }
    # Resolve and validate every target before mutating any model module.
    modules = {path: LoRALinear(module) for path, module in originals.items()}
    flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in flags:
        p.requires_grad_(False)
        p.grad = None
    for path, module in modules.items():
        model.set_submodule(path, module)
    return LoRAHandle(model, modules, flags, manifest)


class LoRACheckpoints:
    """Load adapter-only state after verifying the exact frozen model identity."""

    def __init__(self, *, require_pinned_shapes=True):
        self.require_pinned_shapes = require_pinned_shapes

    def snapshot(self, handle):
        return {
            "version": 1,
            "format": "qwen-mlp-lora",
            "manifest": deepcopy(handle.manifest),
            "adapters": {name: p.detach().cpu().clone() for name, p in handle.adapter_parameters()},
        }

    def load(self, model, snapshot):
        if snapshot.get("version") != 1 or snapshot.get("format") != "qwen-mlp-lora":
            raise ValueError("Unsupported LoRA checkpoint")
        # Reload must not consume the training RNG during fresh A initialization.
        devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
        with torch.random.fork_rng(devices=devices):
            handle = install_lora(model, require_pinned_shapes=self.require_pinned_shapes)
        try:
            if handle.manifest != snapshot["manifest"]:
                raise ValueError("LoRA frozen model, targets or adaptation identity mismatch")
            parameters = dict(handle.adapter_parameters())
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
            with torch.no_grad():
                for name, parameter in parameters.items():
                    parameter.copy_(snapshot["adapters"][name])
        except BaseException:
            handle.restore()
            raise
        return handle
