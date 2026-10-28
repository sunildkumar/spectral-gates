"""Bind learned-gate diagnostics to frozen task and language-model baselines.

SuiteEvaluator reuses the standalone scorers with the trainer's current handle.
EvaluationJournal supplies append-only attempts and content-checked reuse for
ValidationMonitor. It keeps incomplete task evidence and never substitutes a
partial macro score. Checkpoint selection belongs to the training objective;
these downstream measurements are diagnostics. See MULTIDATASET_EVALUATION.md.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import platform
import time
import uuid
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import torch

from base_evaluation import PRIMARY, SECONDARY, aggregate_tasks, read_suite, state_digest
from gate_evaluation import _validate_identity, content_digest, file_digest
from validation_monitor import preserve_evaluation_state

DEPENDENCY_HEAD = "e69a25a744bd9b39227a7aba1362582f67672205"


def runtime_identity():
    """Use the same software fields as the frozen task results."""
    return {
        name: version(name)
        for name in ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")
    } | {"python": platform.python_version(), "cuda_runtime": torch.version.cuda}


def _write_new(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _reference(path):
    return {"path": str(Path(path).resolve()), "sha256": file_digest(path)}


def _verify_reference(reference):
    return file_digest(reference["path"]) == reference["sha256"]


def source_model_digest(handle):
    """Hash the untouched backbone with each installed target's original module.

    This binds all actual source weights, beyond configuration revision markers,
    without swapping modules or changing the active intervention.
    """
    digest, emitted = hashlib.sha256(), set()
    originals = handle.originals
    for name, tensor in handle.model.state_dict().items():
        target = next((p for p in originals if name.startswith(p + ".")), None)
        if target is not None:
            if target in emitted:
                continue
            emitted.add(target)
            entries = [(f"{target}.{n}", t) for n, t in originals[target].state_dict().items()]
        else:
            entries = [(name, tensor)]
        for key, value in entries:
            digest.update(key.encode())
            digest.update(str((tuple(value.shape), value.dtype)).encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class EvaluationIncomplete(RuntimeError):
    """A diagnostic failed; its attempt and partial outputs remain available."""


class SuiteEvaluator:
    """Evaluate the fixed suite/LM holdout using caller-owned active gate handles.

    ``registry`` optionally overrides task names or ``lm`` with callables accepting
    the standalone scorer's keyword arguments. Their source hashes participate in
    event identity. Runtime, manifests and full ordered coverage must still match.
    """

    channels = ("lm", "downstream")

    def __init__(
        self,
        tokenizer,
        *,
        suite_path,
        baseline_path,
        baseline_sha256,
        artifact_id,
        output_dir,
        registry=None,
        batch_size=4,
        lm_batch_size=4,
    ):
        from evaluate_lm import evaluate_lm
        from suite_scoring import evaluate_manifest

        if any(type(n) is not int or n < 1 for n in (batch_size, lm_batch_size)):
            raise ValueError("Batch sizes must be positive integers")
        self.tokenizer = tokenizer
        self.suite_path, self.baseline_path = Path(suite_path), Path(baseline_path)
        self.suite = read_suite(suite_path)
        if file_digest(baseline_path) != baseline_sha256:
            raise ValueError("Baseline byte hash mismatch")
        self.baseline = json.loads(self.baseline_path.read_text())
        body = {k: v for k, v in self.baseline.items() if k != "artifact_id"}
        if (
            self.baseline["artifact_id"] != artifact_id
            or artifact_id != "base-evaluation-" + content_digest(body)
            or self.baseline["suite"]["sha256"] != file_digest(suite_path)
            or self.baseline["suite"]["identity_sha256"] != self.suite["identity_sha256"]
            or self.baseline["verification"]["status"] != "passed"
        ):
            raise ValueError("Baseline/suite artifact identity mismatch")
        if (
            self.suite["primary_tasks"] != list(PRIMARY)
            or self.suite["secondary_variants"] != list(SECONDARY)
            or set(self.suite["tasks"]) != set(PRIMARY + SECONDARY)
            or self.suite["subset"] != "monitoring"
            or self.suite["numerics"] != {"dtype": "float32", "attention": "eager", "tf32": False}
            or any(
                self.suite["tasks"][task]["weight"] != (1 / 8 if task in PRIMARY else 0)
                for task in PRIMARY + SECONDARY
            )
        ):
            raise ValueError("Frozen suite membership/weights/numerics mismatch")
        self.output_dir = Path(output_dir)
        self.batch_size, self.lm_batch_size = batch_size, lm_batch_size
        self.registry = dict.fromkeys(PRIMARY + SECONDARY, evaluate_manifest) | {"lm": evaluate_lm}
        if registry:
            if set(registry) - self.registry.keys():
                raise ValueError("Unknown evaluator registry keys")
            self.registry.update(registry)
        self.runtime = runtime_identity()
        self.deterministic = self.baseline["tasks"]["counterfact"]["identity"]["numerics"][
            "deterministic_algorithms"
        ]
        for task in PRIMARY + SECONDARY:
            base = self.baseline["tasks"][task]
            self._validate_task(task, {"metrics": base["metrics"], "metadata": base["identity"]})
        expected = self.baseline["aggregate"]
        actual = aggregate_tasks(
            self.suite,
            {
                task: {"metrics": b["metrics"], "metadata": b["identity"]}
                for task, b in self.baseline["tasks"].items()
            },
        )
        if actual != expected:
            raise ValueError("Baseline aggregate mismatch")
        self._validate_lm(self.baseline["lm"])
        self.identity = {
            "suite": _reference(suite_path),
            "baseline": _reference(baseline_path),
            "artifact_id": artifact_id,
            "runtime": self.runtime,
            "deterministic_algorithms": self.deterministic,
            "batch_size": batch_size,
            "lm_batch_size": lm_batch_size,
            "registry": {
                task: {
                    "source_sha256": file_digest(inspect.getsourcefile(fn)),
                    "callable": f"{fn.__module__}.{fn.__qualname__}",
                }
                for task, fn in self.registry.items()
            },
            "implementation_sha256": {
                name: file_digest(Path(__file__).parent / name)
                for name in (
                    "multidataset_evaluation.py",
                    "validation_monitor.py",
                    "suite_scoring.py",
                    "evaluate_lm.py",
                    "fineweb_lm.py",
                    "gate_data.py",
                    "gate_evaluation.py",
                    "qwen_gates.py",
                    "spectral_gating.py",
                    "vendor/laser/src/intervention_qwen3_counterfact.py",
                )
            },
        }

    def _validate_task(self, task, result):
        entry = self.suite["tasks"][task]
        metrics, metadata = result["metrics"], result["metadata"]
        if (
            metrics["examples"] != entry["rows"]
            or metrics["groups"] != entry["groups"]
            or metrics["coverage"] != 1.0
            or not math.isfinite(metrics["primary_score"])
            or not 0 <= metrics["primary_score"] <= 1
            or metadata["manifest_sha256"] != entry["manifest_sha256"]
            or metadata["protocol_sha256"] != entry["protocol_sha256"]
            or metadata["example_ids_sha256"] != entry["ordered_ids_sha256"]
            or metadata["model"] != self.suite["model"]
            or metadata["software"] != self.runtime
            or metadata["settings"] != {"batch_size": self.batch_size, "max_length": 2048}
            or metadata["scorer_sha256"] != file_digest(Path(__file__).parent / "suite_scoring.py")
            or metadata["numerics"]["dtype"] != "float32"
            or metadata["numerics"]["attention"] != "eager"
            or metadata["numerics"]["tf32_matmul"]
            or metadata["numerics"]["tf32_cudnn"]
            or metadata["numerics"]["deterministic_algorithms"] != self.deterministic
        ):
            raise ValueError(f"Task coverage/protocol/model/runtime mismatch: {task}")
        for value in metrics.values():
            if isinstance(value, (float, int)) and not math.isfinite(value):
                raise ValueError(f"Nonfinite task metric: {task}")

    def _validate_lm(self, result):
        meta, metrics = result["metadata"], result["metrics"]
        baseline = self.baseline["lm"]
        if (
            meta["prepared_manifest_sha256"] != self.suite["fineweb"]["prepared_manifest_sha256"]
            or meta["model"] != self.suite["model"]
            or meta["tokenization"] != self.suite["fineweb"]["tokenization"]
            or meta["partition"] != "validation"
            or meta["batch_size"] != self.lm_batch_size
            or meta["implementation_sha256"]
            != file_digest(Path(__file__).parent / "evaluate_lm.py")
            or meta["collator_sha256"] != file_digest(Path(__file__).parent / "fineweb_lm.py")
            or meta["software"]
            != {k: self.runtime[k] for k in ("torch", "transformers", "numpy", "python")}
            | {"cuda": self.runtime["cuda_runtime"]}
            or any(
                meta["numerics"][key] != value
                for key, value in {
                    "dtype": "float32",
                    "attention": "eager",
                    "tf32_matmul": False,
                    "tf32_cudnn": False,
                }.items()
            )
            or any(
                metrics[key] != baseline["metrics"][key]
                for key in (
                    "chunks",
                    "documents",
                    "valid_targets",
                    "ordered_ids_sha256",
                    "coverage",
                )
            )
            or metrics["coverage"] != 1
            or metrics["valid_targets"] <= 0
            or not math.isfinite(metrics["nll_sum"])
            or metrics["nll_sum"] < 0
            or metrics["token_mean_ce"] != metrics["nll_sum"] / metrics["valid_targets"]
        ):
            raise ValueError("LM coverage/protocol/model/runtime/arithmetic mismatch")
        loss = metrics["token_mean_ce"]
        expected = math.exp(loss) if loss <= math.log(__import__("sys").float_info.max) else None
        if metrics["perplexity"] != expected:
            raise ValueError("LM perplexity mismatch")

    def validate_inputs(self, model, handle):
        """Reject changed inputs before either reuse or starting a fresh event."""
        _validate_identity(model, self.tokenizer, self.suite)
        if source_model_digest(handle) != self.baseline["model_state_sha256"]:
            raise ValueError("Actual source backbone differs from baseline")
        if runtime_identity() != self.runtime:
            raise ValueError("Runtime changed after evaluator construction")
        for task, fn in self.registry.items():
            if self.identity["registry"][task] != {
                "source_sha256": file_digest(inspect.getsourcefile(fn)),
                "callable": f"{fn.__module__}.{fn.__qualname__}",
            }:
                raise ValueError(f"Evaluator registry changed after construction: {task}")
        for reference in (self.identity["suite"], self.identity["baseline"]):
            if not _verify_reference(reference):
                raise ValueError("Frozen suite/baseline changed")
        for task, entry in self.suite["tasks"].items():
            if file_digest(entry["manifest"]) != entry["manifest_sha256"]:
                raise ValueError(f"Frozen manifest changed: {task}")
            from suite_scoring import load_pool

            load_pool(entry["manifest"])
        lm = self.suite["fineweb"]
        if file_digest(lm["prepared_manifest"]) != lm["prepared_manifest_sha256"]:
            raise ValueError("Frozen LM manifest changed")
        from fineweb_lm import load_prepared

        load_prepared(Path(lm["prepared_manifest"]).parent, partition="validation")

    @contextmanager
    def numerical_context(self):
        """Use the baseline algorithm flag, restoring the caller's training policy."""
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(self.deterministic)
            yield
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)

    def evaluate(self, channel, model, handle, output):
        """Retain every task's error and score; never publish a partial average."""
        if channel == "lm":
            result = self.registry["lm"](
                model,
                self.tokenizer,
                prepared=Path(self.suite["fineweb"]["prepared_manifest"]).parent,
                output_dir=output / "lm",
                method="learned",
                handle=handle,
                batch_size=self.lm_batch_size,
            )
            self._validate_lm(result)
            return {
                "status": "completed",
                "metrics": result["metrics"]
                | {
                    "token_mean_ce_delta": result["metrics"]["token_mean_ce"]
                    - self.baseline["lm"]["metrics"]["token_mean_ce"],
                },
                "cost": result["cost"],
            }
        results, errors, tasks = {}, {}, {}
        for task, entry in self.suite["tasks"].items():
            started = time.perf_counter()
            try:
                result = self.registry[task](
                    model,
                    self.tokenizer,
                    manifest_path=entry["manifest"],
                    output_dir=output / task,
                    subset="monitoring",
                    method="learned",
                    handle=handle,
                    batch_size=self.batch_size,
                )
                self._validate_task(task, result)
                results[task] = result
                tasks[task] = {
                    "metrics": result["metrics"],
                    "primary_metric": entry["primary_metric"],
                    "protocol_sha256": entry["protocol_sha256"],
                    "weight": entry["weight"],
                    "primary_score_delta": result["metrics"]["primary_score"]
                    - self.baseline["tasks"][task]["metrics"]["primary_score"],
                    "metric_deltas": {
                        key: value - self.baseline["tasks"][task]["metrics"][key]
                        for key, value in result["metrics"].items()
                        if isinstance(value, (float, int))
                        and key in self.baseline["tasks"][task]["metrics"]
                    },
                    "duration_seconds": time.perf_counter() - started,
                }
            except Exception as error:  # noqa: BLE001 - retain every task failure; interrupts propagate.
                errors[task] = f"{type(error).__name__}: {error}"
                tasks[task] = {
                    "error": errors[task],
                    "duration_seconds": time.perf_counter() - started,
                }
        aggregate = aggregate_tasks(self.suite, results)
        # A failed secondary variant also makes the required suite event incomplete.
        if errors:
            aggregate["macro_task_score"] = None
        macro = aggregate["macro_task_score"]
        return {
            "status": "incomplete" if errors else "completed",
            "metrics": aggregate
            | {
                "macro_task_score_delta": None
                if macro is None
                else macro - self.baseline["aggregate"]["macro_task_score"],
                "completed_tasks": len(results),
                "required_tasks": len(self.suite["tasks"]),
            },
            "tasks": tasks,
            "errors": errors,
        }


class EvaluationJournal:
    """Persist started/terminal records and unique attempts across trainer resumes."""

    def __init__(self, path):
        self.path = Path(path)

    def append(self, record):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def read(self):
        if not self.path.exists():
            return []
        raw = self.path.read_bytes()
        rows, damaged = [], False
        # A killed append can leave an invalid final line. Preserve its exact bytes,
        # delimit it, and record the damage; never rewrite any previous evidence.
        lines = raw.split(b"\n")
        for i, line in enumerate(lines):
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except (ValueError, UnicodeDecodeError):
                if i != len(lines) - 1:
                    # Previously recorded fragments are skipped only with their
                    # byte-identical damage record immediately following.
                    if i + 1 < len(lines):
                        try:
                            damage = json.loads(lines[i + 1])
                            if damage.get("damaged_line_hex") == line.hex():
                                continue
                        except (ValueError, UnicodeDecodeError):
                            pass
                    raise ValueError("Malformed evaluation history; preserve and investigate")
                with self.path.open("ab") as stream:
                    stream.write(b"\n")
                damage = {"status": "history_damage", "damaged_line_hex": line.hex()}
                self.append(damage)
                rows.append(damage)
                damaged = True
        if raw and not raw.endswith(b"\n") and lines[-1] and not damaged:
            # Valid JSON without its delimiter is also a recoverable interrupted append.
            with self.path.open("ab") as stream:
                stream.write(b"\n")
        return rows

    def measure(self, evaluator, trainer, *, phase, step, channels, checkpoint):
        from gate_training import content_digest as training_digest

        preflight_started = time.perf_counter()
        if type(step) is not int or step < 0:
            raise ValueError("Optimizer step must be a nonnegative integer")
        if phase not in ("training", "selected_reload"):
            raise ValueError("Unknown evaluation phase")
        if (
            not channels
            or len(set(channels)) != len(channels)
            or set(channels) - set(evaluator.channels)
        ):
            raise ValueError("Invalid evaluation channels")
        handle = trainer.handle  # Resolve after checkpoint reload, never capture an old handle.
        if handle.model is not trainer.model:
            raise ValueError("Active gate handle does not own trainer model")
        handle.gated_modules()
        evaluator.validate_inputs(trainer.model, handle)
        model_sha = state_digest(trainer.model)
        gate_sha = training_digest(
            {
                "manifest": handle.manifest,
                "gates": dict(handle.gate_parameters()),
            }
        )
        checkpoint_ref = None if checkpoint is None else _reference(checkpoint)
        preflight_seconds = time.perf_counter() - preflight_started
        records = {}
        for channel in channels:
            key = {
                "channel": channel,
                "phase": phase,
                "step": step,
                "gate_sha256": gate_sha,
                "model_state_sha256": model_sha,
                "evaluation": evaluator.identity,
                "checkpoint": checkpoint_ref,
            }
            history = self.read()
            terminal = {
                (content_digest(row["key"]), row["attempt"])
                for row in history
                if "key" in row and row["status"] != "started"
            }
            for row in history:
                if (
                    row["status"] == "started"
                    and (content_digest(row["key"]), row["attempt"]) not in terminal
                ):
                    self.append(
                        {
                            **row,
                            "status": "interrupted",
                            "reason": "Started attempt has no terminal record; current state is evaluated independently",
                        }
                    )
            previous = [
                row for row in history if row.get("key") == key and row["status"] == "completed"
            ]
            reusable = None
            for row in reversed(previous):
                try:
                    if all(_verify_reference(ref) for ref in row["artifacts"]):
                        reusable = row
                        break
                except OSError:
                    pass
            if reusable is not None:
                # Re-emit after a crash between durable completion and sink delivery.
                self.deliver(trainer, reusable, history)
                records[channel] = reusable
                continue
            attempt = sum(row.get("key") == key and row["status"] == "started" for row in history)
            output = (
                evaluator.output_dir
                / content_digest(key)
                / f"attempt-{attempt:03d}-{uuid.uuid4().hex}"
            )
            output.mkdir(parents=True, exist_ok=False)
            self.append(
                {
                    "key": key,
                    "attempt": attempt,
                    "status": "started",
                    "output_dir": str(output),
                }
            )
            started = time.perf_counter()
            position = trainer.data_position()
            optimizer = (
                training_digest(trainer.optimizer.state_dict()) if trainer.optimizer else None
            )
            try:
                with preserve_evaluation_state(trainer.model), evaluator.numerical_context():
                    try:
                        result = evaluator.evaluate(channel, trainer.model, handle, output)
                    finally:
                        if trainer.data_position() != position:
                            raise RuntimeError("Evaluation changed training data position")
                        if optimizer != (
                            training_digest(trainer.optimizer.state_dict())
                            if trainer.optimizer
                            else None
                        ):
                            raise RuntimeError("Evaluation changed optimizer state")
                        if state_digest(trainer.model) != model_sha:
                            raise RuntimeError("Evaluation changed parameters or buffers")
                _write_new(output / "event.json", result)
                record = {
                    "key": key,
                    "attempt": attempt,
                    "status": result["status"],
                    "duration_seconds": time.perf_counter() - started,
                    "preflight_seconds": preflight_seconds,
                    "result": result,
                    "artifacts": [_reference(p) for p in sorted(output.rglob("*")) if p.is_file()],
                    "output_dir": str(output),
                }
                self.append(record)
            except BaseException as error:
                self.append(
                    {
                        "key": key,
                        "attempt": attempt,
                        "status": "failed",
                        "error": f"{type(error).__name__}: {error}",
                        "duration_seconds": time.perf_counter() - started,
                        "output_dir": str(output),
                    }
                )
                raise
            self.deliver(trainer, record, history)
            records[channel] = record
            if record["status"] != "completed":
                raise EvaluationIncomplete(f"Incomplete {channel} evaluation: {output}")
        return records

    def deliver(self, trainer, record, history):
        """Avoid routine duplicate sink samples while retrying interrupted delivery."""
        if any(
            row.get("key") == record["key"]
            and row.get("attempt") == record["attempt"]
            and row["status"] == "emitted"
            for row in history
        ):
            return
        self.emit(trainer, record)
        self.append(
            {
                "key": record["key"],
                "attempt": record["attempt"],
                "status": "emitted",
                "event_status": record["status"],
            }
        )

    @staticmethod
    def emit(trainer, record):
        key, result = record["key"], record["result"]
        prefix = f"evaluation/{key['phase']}/{key['channel']}"
        metrics = {
            f"{prefix}/step": key["step"],
            f"{prefix}/complete": int(record["status"] == "completed"),
            f"{prefix}/duration_seconds": record["duration_seconds"],
            f"{prefix}/preflight_seconds": record["preflight_seconds"],
            f"{prefix}/gate_sha256": key["gate_sha256"],
            f"{prefix}/baseline_sha256": key["evaluation"]["baseline"]["sha256"],
            f"{prefix}/suite_sha256": key["evaluation"]["suite"]["sha256"],
            f"{prefix}/checkpoint_sha256": (
                key["checkpoint"]["sha256"] if key["checkpoint"] else None
            ),
        }
        metrics.update(
            {
                f"{prefix}/{name}": value
                for name, value in result["metrics"].items()
                if value is None or isinstance(value, (int, float))
            }
        )
        metrics.update(
            {
                f"{prefix}/cost/{name}": value
                for name, value in result.get("cost", {}).items()
                if value is None or isinstance(value, (int, float))
            }
        )
        for task, item in result.get("tasks", {}).items():
            metrics[f"{prefix}/{task}/complete"] = int("error" not in item)
            metrics[f"{prefix}/{task}/duration_seconds"] = item["duration_seconds"]
            for name, value in item.get("metrics", {}).items():
                if isinstance(value, (int, float)):
                    metrics[f"{prefix}/{task}/{name}"] = value
            if "primary_score_delta" in item:
                metrics[f"{prefix}/{task}/primary_score_delta"] = item["primary_score_delta"]
                metrics[f"{prefix}/{task}/protocol_sha256"] = item["protocol_sha256"]
            for name, value in item.get("metric_deltas", {}).items():
                metrics[f"{prefix}/{task}/{name}_delta"] = value
        trainer.emit(metrics)
