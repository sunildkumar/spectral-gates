"""Adapt document-isolated text and LM-only selection to the shared gate Trainer.

Training batches reuse FineWeb's positional masks without changing the frozen
evaluation implementation. Compact checkpoints bind gate values to immutable
original factor files by byte hash; loading validates both the references and
the ordinary Qwen gate manifest. LM validation alone controls selection and
patience, while the existing suite journal retains downstream diagnostics.
"""

import math
from copy import deepcopy
from pathlib import Path

import torch

import qwen_gates as qg
from fineweb_lm import NextTokenCollator
from gate_training import content_digest, file_digest
from validation_monitor import ValidationMonitor


class PreparedTrainingDataset:
    """Keep tokens mmap-backed and identify them through a verified manifest."""

    def __init__(self, dataset, manifest_path):
        if dataset.partition != "train":
            raise ValueError("Training requires the training partition")
        self.dataset = dataset
        self.manifest_path = Path(manifest_path)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]

    def training_identity(self):
        ids = []
        for index in self.dataset.indices:
            chunk = self.dataset.chunks[index]
            doc = self.dataset.manifest["documents"][int(chunk["document"])]
            ids.append(f"{doc['document_id']}:{int(chunk['offset'])}")
        return ids, content_digest(
            {
                "manifest_sha256": file_digest(self.manifest_path),
                "partition": "train",
                "ordered_ids": ids,
            }
        )


class TrainingNextTokenCollator(NextTokenCollator):
    """Add identity metadata for the Trainer without modifying evaluation batches."""

    def __call__(self, rows):
        return super().__call__(rows) | {"example_ids": [row["example_id"] for row in rows]}


class ReferencedFactors:
    """Store only learned gates and small buffers beside hashed original factors."""

    def __init__(self, sources):
        self.references = {
            path: {"path": str(Path(file).resolve()), "sha256": file_digest(file)}
            for path, file in sources
        }

    def snapshot(self, handle):
        if set(handle.module_paths) != set(self.references):
            raise ValueError("Factor reference targets disagree")
        return {
            "version": 1,
            "format": "referenced-original-factors",
            "manifest": deepcopy(handle.manifest),
            "targets": {
                path: {
                    "version": 2 if hasattr(module, "cutoff_bound") else 1,
                    "formulation": module.formulation,
                    "factor_reference": self.references[path],
                    "state_dict": {
                        name: value.detach().cpu().clone()
                        for name, value in module.state_dict().items()
                        if name not in ("U", "s", "Vh", "bias")
                    },
                }
                for path, module in handle.gated_modules().items()
            },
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
        return qg.load_gates(model, self.expand(snapshot))


class LMSelectionMonitor(ValidationMonitor):
    """Select minimum LM CE and stop after three sub-threshold measurements.

    Step zero is eligible, and exact ties retain the earlier step. Patience uses
    a separate anchor: reset only when CE improves at least 0.1% relative to
    that anchor. Smaller best-CE improvements still select checkpoints. Three
    consecutive misses stop at or after 300 updates. All state is saved in the
    shared Trainer's runner checkpoint; a reused event never increments patience.
    """

    def __init__(self, *args, minimum_steps=300, patience=3, relative_delta=0.001, **kwargs):
        super().__init__(*args, **kwargs)
        self.rule = {
            "minimum_steps": minimum_steps,
            "patience": patience,
            "relative_delta": relative_delta,
        }

    def measure(self, **kwargs):
        events = super().measure(**kwargs)
        if kwargs.get("phase", "training") != "training" or "lm" not in events:
            return events
        trainer = self.trainer
        step = kwargs.get("step", trainer.state.global_step)
        state = trainer.control_state.setdefault("lm_selection", {"rule": self.rule})
        if state["rule"] != self.rule:
            raise ValueError("LM stopping rule changed across resume")
        if state.get("last_step") == step:
            return events
        if step < state.get("last_step", -1):
            raise ValueError("LM measurements must advance monotonically")
        ce = events["lm"]["result"]["metrics"]["token_mean_ce"]
        if not math.isfinite(ce) or ce <= 0:
            raise ValueError("LM CE must be finite and positive")
        if trainer.selection is None or ce < trainer.selection["token_mean_ce"]:
            trainer.selection = {"step": step, "token_mean_ce": ce}
            trainer.selection_gates = trainer.gate_snapshot()
            trainer._save_selection()
        if (
            "anchor" not in state
            or (state["anchor"] - ce) / state["anchor"] >= self.rule["relative_delta"]
        ):
            state.update(anchor=ce, bad_measurements=0)
        else:
            state["bad_measurements"] += 1
        state.update(last_step=step, last_ce=ce)
        state["stopped"] = (
            step >= self.rule["minimum_steps"]
            and state["bad_measurements"] >= self.rule["patience"]
        )
        return events

    def on_train_begin(self, args, state, control, **kwargs):
        super().on_train_begin(args, state, control, **kwargs)
        if self.trainer.control_state["lm_selection"].get("stopped"):
            control.should_training_stop = True

    def on_step_end(self, args, state, control, **kwargs):
        super().on_step_end(args, state, control, **kwargs)
        if self.trainer.control_state.get("lm_selection", {}).get("stopped"):
            control.should_training_stop = True
