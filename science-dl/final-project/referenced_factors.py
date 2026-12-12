"""Store gate-only snapshots bound to immutable original single-matrix factors.

The optional Trainer codec preserves the ordinary Qwen manifest and validates
source byte hashes/provenance before expanding factors for the existing loader.
Its interface and envelope follow ticket 020's ReferencedFactors implementation
at 6086e783bd1fd6635835c83e8bbed28662f64b7f; no LM policy is included here.
"""

from copy import deepcopy
from pathlib import Path

import torch

import qwen_gates as qg
from gate_training import file_digest


class ReferencedFactors:
    """Store only learned gates and small buffers beside hashed original factors."""

    def __init__(self, sources, *, expected_manifest=None, execution_device=None):
        self.execution_device = execution_device
        self.references = {
            path: {"path": str(Path(file).resolve()), "sha256": file_digest(file)}
            for path, file in sources
        }
        self.expected_manifest = deepcopy(expected_manifest)

    def snapshot(self, handle):
        if set(handle.module_paths) != set(self.references):
            raise ValueError("Factor reference targets disagree")
        targets = {}
        for path, module in handle.gated_modules().items():
            envelope = module.checkpoint(include_factors=False)
            envelope["factor_reference"] = self.references[path]
            envelope["state_dict"] = {
                name: tensor.cpu() for name, tensor in envelope["state_dict"].items()
            }
            targets[path] = envelope
        return {
            "version": 1,
            "format": "referenced-original-factors",
            "manifest": deepcopy(handle.manifest),
            "targets": targets,
        }

    def expand(self, snapshot):
        if snapshot.get("format") != "referenced-original-factors" or snapshot["version"] != 1:
            raise ValueError("Unsupported referenced gate checkpoint")
        if set(snapshot["targets"]) != set(self.references):
            raise ValueError("Checkpoint reference target mismatch")
        envelopes = {}
        provenance = {e["module_path"]: e["provenance"] for e in snapshot["manifest"]["targets"]}
        for path, envelope in snapshot["targets"].items():
            reference = envelope["factor_reference"]
            if (
                reference != self.references[path]
                or file_digest(reference["path"]) != reference["sha256"]
            ):
                raise ValueError("Original factor reference changed")
            source = torch.load(reference["path"], map_location="cpu", weights_only=True)
            if (
                source["manifest"]["module_paths"] != [path]
                or source["manifest"]["targets"][0]["provenance"] != provenance[path]
                or provenance[path]["spectrum_scale"] != 1
                or provenance[path].get("diagnostic_only", False)
            ):
                raise ValueError("Original factor provenance mismatch")
            state = source["targets"][path]["state_dict"]
            envelopes[path] = {
                "version": envelope["version"],
                "formulation": envelope["formulation"],
                "state_dict": {
                    name: tensor
                    for name, tensor in state.items()
                    if name in ("U", "s", "Vh", "bias")
                }
                | envelope["state_dict"],
            }
        return {
            "version": qg.CHECKPOINT_VERSION,
            "manifest": snapshot["manifest"],
            "targets": envelopes,
        }

    def load(self, model, snapshot):
        if self.expected_manifest is not None:
            qg.verify_projected_manifest(self.expected_manifest, snapshot)
        handle = qg.load_gates(model, self.expand(snapshot))
        try:
            if self.execution_device is not None:
                for module in handle.gated_modules().values():
                    module.to(self.execution_device)
        except BaseException:
            handle.restore()
            raise
        return handle
