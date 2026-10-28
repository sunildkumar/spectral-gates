"""Monitor held-out behavior without selecting gates or changing training state.

The shared partition evaluator supplies answer CE and greedy accuracy. Completed
measurements are reusable only for identical gates and evaluator inputs; failed
attempt records and evaluator output directories are retained across resume.
"""

import hashlib
import json
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from transformers import TrainerCallback


@contextmanager
def preserve_evaluation_state(model):
    """Restore module modes and Python/NumPy/CPU/CUDA RNG, including on failure."""
    modes = [(module, module.training) for module in model.modules()]
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            model.eval()
            with torch.no_grad():
                yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for module, training in modes:
            module.training = training


class ValidationMonitor(TrainerCallback):
    """Log validation at start, intervals and end, independently of selection.

    Bind a GateTrainer using ``bind(trainer)`` after construction. The evaluator's
    handle must be callable and resolve ``trainer.handle`` after every resume.
    Selected-checkpoint reloads use ``measure(phase="selected_reload")``.
    """

    def __init__(
        self, evaluator, *, history_path, interval=100, lm_interval=None, downstream_interval=None
    ):
        import gate_evaluation as ge

        self.channels = getattr(evaluator, "channels", None)
        if self.channels is not None:
            from multidataset_evaluation import EvaluationJournal

            self.evaluator, self.trainer = evaluator, None
            self.history_path = Path(history_path)
            self.intervals = {
                "lm": interval if lm_interval is None else lm_interval,
                "downstream": interval if downstream_interval is None else downstream_interval,
            }
            if any(type(n) is not int or n < 1 for n in self.intervals.values()):
                raise ValueError("Evaluation intervals must be positive integers")
            self.journal = EvaluationJournal(self.history_path)
            return
        if type(interval) is not int or interval < 1:
            raise ValueError("interval must be a positive integer")
        self.evaluator, self.interval = evaluator, interval
        self.history_path = Path(history_path)
        self.trainer = None
        self.identity = {
            "manifest_sha256": hashlib.sha256(
                Path(evaluator.manifest_path).read_bytes()
            ).hexdigest(),
            "dataset_sha256": hashlib.sha256(Path(evaluator.dataset_path).read_bytes()).hexdigest(),
            "settings": evaluator.settings,
            "evaluator_sha256": hashlib.sha256(
                Path(__import__("gate_evaluation").__file__).read_bytes()
            ).hexdigest(),
            "scorer_sha256": ge.file_digest(ge.EVALUATOR_SOURCE),
            "implementation_sha256": {
                name: ge.file_digest(Path(__file__).parent / name)
                for name in ("spectral_gating.py", "qwen_gates.py", "gate_data.py")
            },
        }

    def bind(self, trainer):
        self.trainer = trainer
        return self

    def _append(self, record):
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def measure(self, *, phase="training", step=None, channels=None, checkpoint=None):
        trainer = self.trainer
        if trainer is None:
            raise RuntimeError("Bind the monitor to its active trainer")
        step = trainer.state.global_step if step is None else step
        if self.channels is not None:
            return self.journal.measure(
                self.evaluator,
                trainer,
                phase=phase,
                step=step,
                channels=self.channels if channels is None else channels,
                checkpoint=checkpoint,
            )
        digest = hashlib.sha256()
        digest.update(json.dumps(trainer.handle.manifest, sort_keys=True).encode())
        for name, parameter in trainer.handle.gate_parameters():
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        key = {
            "phase": phase,
            "step": step,
            "gate_sha256": digest.hexdigest(),
            "evaluation": self.identity,
        }
        history = (
            [json.loads(line) for line in self.history_path.read_text().splitlines()]
            if self.history_path.exists()
            else []
        )
        for record in reversed(history):
            if record["key"] == key and record["status"] == "completed":
                result_path = Path(record["result_path"])
                if result_path.is_file():
                    try:
                        if json.loads(result_path.read_text())["metrics"] == record["metrics"]:
                            return record
                    except (json.JSONDecodeError, KeyError):
                        pass
        attempt = sum(record["key"] == key and record["status"] == "started" for record in history)
        self._append({"key": key, "attempt": attempt, "status": "started"})
        started = time.perf_counter()
        position = trainer.data_position()
        try:
            with preserve_evaluation_state(trainer.model):
                metrics = self.evaluator(trainer.model, step)
            if trainer.data_position() != position:
                raise RuntimeError("Validation changed training data position")
            record = {
                "key": key,
                "attempt": attempt,
                "status": "completed",
                "metrics": metrics,
                "duration_seconds": time.perf_counter() - started,
                "result_path": str(self.evaluator.last_result_path.resolve()),
            }
            self._append(record)
            prefix = "validation" if phase == "training" else phase
            trainer.emit(
                {
                    f"{prefix}/step": step,
                    **{
                        f"{prefix}/{name}": value
                        for name, value in metrics.items()
                        if isinstance(value, (float, int))
                    },
                    f"{prefix}/duration_seconds": record["duration_seconds"],
                }
            )
            return record
        except BaseException as error:
            self._append(
                {
                    "key": key,
                    "attempt": attempt,
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                    "duration_seconds": time.perf_counter() - started,
                }
            )
            raise

    def on_train_begin(self, args, state, control, **kwargs):
        self.measure()

    def on_step_end(self, args, state, control, **kwargs):
        if self.channels is not None:
            due = [name for name in self.channels if state.global_step % self.intervals[name] == 0]
            if due:
                self.measure(channels=due)
            return
        if state.global_step % self.interval == 0:
            self.measure()

    def on_train_end(self, args, state, control, **kwargs):
        self.measure()
