"""Reuse duplicate measurements within one fit after exact state verification.

Selected validation evidence binds its result archive, saved codec checkpoint,
frozen backbone and evaluation profile. Reload verification compares the saved,
in-memory selected and reloaded snapshots exactly. Assessment reuse is limited
to the same intervention graph and role. Missing or incompatible evidence
returns a reason for full rescoring; it never establishes baseline equivalence.
"""

import copy
import hashlib
import json
import time
from pathlib import Path

import torch

from gate_training import content_digest
from reporting_rng import exact_equal
from validation_monitor import preserve_evaluation_state


def reference(path):
    path = Path(path)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_bound(ref):
    if reference(ref["path"]) != ref:
        raise ValueError("archive_bytes_changed")
    return json.loads(Path(ref["path"]).read_text())


def graph_identity(model):
    """Compare ordinary codec module layouts; hooked/overridden forwards rescore."""
    hooks = torch.nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        raise ValueError("global_forward_hooks_require_rescore")
    modules = []
    for name, module in model.named_modules():
        if module._forward_pre_hooks or module._forward_hooks or "forward" in vars(module):
            raise ValueError("hooked_or_overridden_forward_requires_rescore")
        switches = {}
        for key in (
            "active_adapters",
            "disable_adapters",
            "merged_adapters",
            "scaling",
            "r",
            "lora_alpha",
            "gradient_checkpointing",
        ):
            if hasattr(module, key):
                value = getattr(module, key)
                if not callable(value):
                    switches[key] = copy.deepcopy(value)
        modules.append(
            {
                "name": name,
                "class": f"{type(module).__module__}.{type(module).__qualname__}",
                "repr": module.extra_repr(),
                "training": module.training,
                "switches": switches,
            }
        )
    return {
        "modules": modules,
        "config": model.config.to_dict(),
        "generation": model.generation_config.to_dict(),
        "attention": model.config._attn_implementation,
    }


def evaluation_state(model, snapshot, frozen_digest, profile, *, verified_backbone=None):
    """Capture exact intervention state and a complete caller-bound score profile."""
    with preserve_evaluation_state(model):
        graph, bound_profile = graph_identity(model), copy.deepcopy(profile())
        return {
            "snapshot": copy.deepcopy(snapshot),
            "backbone_sha256": (
                frozen_digest(model) if verified_backbone is None else verified_backbone
            ),
            "graph": graph,
            "profile": bound_profile,
        }


class SelectedValidationEvidence:
    """Keep only the current selected validation witness, scoped to one fit."""

    def __init__(self, *, snapshot, frozen_digest, expected_backbone, profile, metrics):
        self.snapshot = snapshot
        self.frozen_digest = frozen_digest
        self.expected_backbone = expected_backbone
        self.profile = profile
        self.metrics = metrics
        self.latest = self.bound = None
        self.recording = True
        self.observer_seconds = self.seal_seconds = 0.0
        self.unavailable_reason = "no_selected_validation_witness"

    def finish_training(self):
        """Detach observation while retaining the hash-bound selected evidence."""
        self.recording = False

    def observe(self, model, step, result):
        if not self.recording:
            return
        started = time.perf_counter()
        try:
            self.latest = {
                "step": step,
                "result": copy.deepcopy(result),
                "snapshot": self.snapshot(),
                "profile": copy.deepcopy(self.profile()),
                "observer_seconds": time.perf_counter() - started,
            }
        except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
            self.latest = self.bound = None
            self.unavailable_reason = f"observation_unavailable: {error}"
        finally:
            self.observer_seconds += time.perf_counter() - started

    def seal(self, trainer, directory):
        """Bind evidence immediately after the Trainer saves a new best checkpoint."""
        started = time.perf_counter()
        self.bound = None
        try:
            latest = self.latest
            if latest is None or latest["step"] != trainer.selection["step"]:
                raise ValueError(self.unavailable_reason or "selection_observation_missing")
            if latest["result"]["identity"]["role"] != "selection_validation":
                raise ValueError("selection_role_mismatch")
            saved = Path(directory) / "gates.pt"
            state = evaluation_state(
                trainer.model,
                self.snapshot(),
                self.frozen_digest,
                self.profile,
                verified_backbone=self.expected_backbone,
            )
            if state["backbone_sha256"] != self.expected_backbone:
                raise ValueError("frozen_backbone_changed")
            if state["profile"] != latest["profile"]:
                raise ValueError("validation_profile_changed")
            if not all(
                exact_equal(state["snapshot"], candidate)
                for candidate in (
                    latest["snapshot"],
                    trainer.selection_gates,
                    torch.load(saved, map_location="cpu", weights_only=True),
                )
            ):
                raise ValueError("selected_snapshot_mismatch")
            metrics = self.metrics(latest["result"])
            if any(metrics[k] != v for k, v in trainer.selection.items() if k != "step"):
                raise ValueError("selected_metrics_mismatch")
            result_path = Path(directory) / "validation-result.json"
            result_path.write_text(json.dumps(latest["result"], allow_nan=False) + "\n")
            witness = {
                "selection": trainer.selection,
                "checkpoint": reference(saved),
                "result": reference(result_path),
                "state_sha256": content_digest(state),
                "backbone_proof": "requires_verified_training_and_selected_reload_invariants",
                "witness_seconds": time.perf_counter() - started,
                "observer_seconds": latest["observer_seconds"],
            }
            path = Path(directory) / "validation-witness.json"
            path.write_text(json.dumps(witness, allow_nan=False) + "\n")
            self.bound = reference(path)
            self.unavailable_reason = None
        except (ValueError, OSError, KeyError, TypeError) as error:
            self.unavailable_reason = str(error)
        finally:
            self.seal_seconds += time.perf_counter() - started

    def reuse(
        self,
        model,
        selected_snapshot,
        saved_path,
        selection,
        reloaded_snapshot,
        *,
        training_backbone,
        selected_backbone,
        frozen_invariants,
    ):
        """Return verified prior metrics, or None plus an explicit rescore reason."""
        verified_selected = None
        try:
            if self.bound is None:
                raise ValueError(self.unavailable_reason)
            if training_backbone != self.expected_backbone or not all(
                frozen_invariants.get(key) is True
                for key in (
                    "frozen_training",
                    "optimizer_only_gates",
                )
            ):
                raise ValueError("frozen_invariants_not_verified")
            witness = read_bound(self.bound)
            if witness["checkpoint"] != reference(saved_path):
                raise ValueError("selected_archive_changed")
            saved = torch.load(saved_path, map_location="cpu", weights_only=True)
            current = reloaded_snapshot
            if not exact_equal(saved, selected_snapshot) or not exact_equal(saved, current):
                raise ValueError("reloaded_selected_snapshot_mismatch")
            state = evaluation_state(
                model,
                current,
                self.frozen_digest,
                self.profile,
                verified_backbone=self.expected_backbone,
            )
            if content_digest(state) != witness["state_sha256"]:
                raise ValueError("state_or_profile_mismatch")
            result = read_bound(witness["result"])
            if result["identity"]["role"] != "selection_validation":
                raise ValueError("selection_role_mismatch")
            metrics = self.metrics(result)
            if selection != witness["selection"] or any(
                metrics[k] != v for k, v in selection.items() if k != "step"
            ):
                raise ValueError("selection_decision_mismatch")
            # Reject incompatible evidence before requesting the existing
            # selected-backbone scan. Fallback keeps its post-rescore check.
            verified_selected = (
                selected_backbone() if callable(selected_backbone) else selected_backbone
            )
            if verified_selected != self.expected_backbone:
                raise ValueError("selected_frozen_backbone_changed")
            return metrics, {
                "verification_mode": "exact_state_and_reused_validation",
                "full_rescore_performed": False,
                "witness": self.bound,
                "source_result": witness["result"],
                "witness_seconds": witness["witness_seconds"],
                "observer_seconds": witness["observer_seconds"],
                "backbone_proof": witness["backbone_proof"],
                "selected_backbone_sha256": verified_selected,
            }
        except (ValueError, OSError, KeyError, TypeError) as error:
            return None, {
                "verification_mode": "full_rescore_required",
                "full_rescore_performed": False,
                "reuse_rejection": str(error),
                "selected_backbone_sha256": verified_selected,
            }


def reuse_assessment(previous, prior_state, current_state, *, identity, measurement):
    """Reuse one bound assessment archive only for the exact same within-fit state."""
    try:
        required = {"snapshot", "backbone_sha256", "graph", "profile"}
        if not all(
            isinstance(state, dict) and required <= state.keys()
            for state in (prior_state, current_state)
        ):
            raise ValueError("assessment_state_evidence_missing")
        if not exact_equal(prior_state, current_state):
            raise ValueError("assessment_state_or_profile_mismatch")
        if identity["role"] != "assessment":
            raise ValueError("assessment_role_mismatch")
        result = read_bound({k: previous[k] for k in ("path", "sha256")})
        if result["identity"] != identity or result["measurement_configuration"] != measurement:
            raise ValueError("assessment_identity_or_measurement_mismatch")
        if previous["identity"] != result["identity"] or previous["metrics"] != result["metrics"]:
            raise ValueError("assessment_archive_metadata_mismatch")
        return result, {
            "verification_mode": "exact_state_and_reused_assessment",
            "full_rescore_performed": False,
            "source_result": {k: previous[k] for k in ("path", "sha256")},
        }
    except (ValueError, OSError, KeyError, TypeError) as error:
        return None, {
            "verification_mode": "full_rescore_required",
            "full_rescore_performed": False,
            "reuse_rejection": str(error),
        }
