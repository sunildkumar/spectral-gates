"""Train spectral gates while keeping a causal language model's backbone frozen.

Hugging Face Trainer performs single-device FP32 updates using answer-token
cross-entropy or masked output-matching losses normalized over complete
accumulation windows. Deterministic sampling, gate diagnostics, validation
selection and gate-only checkpoints support reproducible interruption/resume
without serializing the frozen backbone. Model construction and answer batches
come from qwen_gates and gate_data; see GATE_TRAINING.md for their integration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Sampler
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from gate_data import AnswerOnlyCollator, answer_loss, load_manifest, load_partition
from qwen_gates import (
    MODEL,
    REVISION,
    apply_gates,
    load_config,
    load_gates,
    load_pretrained,
    verify_projected_manifest,
)
from validation_monitor import preserve_evaluation_state


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_single_device():
    """Require one explicitly exposed CUDA device; allocation is the caller's policy."""
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not value or "," in value or not (value.isdecimal() or value.startswith(("GPU-", "MIG-"))):
        raise ValueError("Select exactly one CUDA device with CUDA_VISIBLE_DEVICES")
    return value


def content_digest(value):
    """Bind actual fitting contents, including cached recovery tensors."""

    def encode(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            return {
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
            }
        if isinstance(item, dict):
            return {key: encode(val) for key, val in item.items()}
        if isinstance(item, (tuple, list)):
            return [encode(val) for val in item]
        return item

    data = json.dumps(encode(value), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class RunConfig:
    initialization_seed: int
    training_seed: int
    shuffle_seed: int
    learning_rate: float
    scheduler: str
    microbatch_size: int
    accumulation_steps: int
    max_steps: int
    optimizer: str = "adam"
    warmup_steps: int = 0
    max_grad_norm: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    save_steps: int = 1
    validation_steps: int = 0
    logging_steps: int = 1
    save_total_limit: int | None = None
    gradient_checkpointing: bool = False

    def __post_init__(self):
        if type(self.gradient_checkpointing) is not bool:
            raise ValueError("gradient_checkpointing must be boolean")
        if self.save_total_limit is not None and (
            type(self.save_total_limit) is not int or self.save_total_limit < 1
        ):
            raise ValueError("save_total_limit must be a positive integer or None")
        for name in (
            "microbatch_size",
            "accumulation_steps",
            "max_steps",
            "save_steps",
            "logging_steps",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "initialization_seed",
            "training_seed",
            "shuffle_seed",
            "warmup_steps",
            "validation_steps",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.optimizer not in ("adam", "sgd"):
            raise ValueError("optimizer must be adam or sgd")
        if self.scheduler not in ("constant", "linear", "cosine"):
            raise ValueError("scheduler must be constant, linear, or cosine")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm < 0:
            raise ValueError("max_grad_norm must be nonnegative and finite")
        if not (0 <= self.adam_beta1 < 1 and 0 <= self.adam_beta2 < 1):
            raise ValueError("Adam betas must be in [0, 1)")
        if not math.isfinite(self.adam_epsilon) or self.adam_epsilon <= 0:
            raise ValueError("Adam epsilon must be positive and finite")

    def arguments(self, output_dir, *, cpu=False):
        return TrainingArguments(
            output_dir=str(output_dir),
            use_cpu=cpu,
            per_device_train_batch_size=self.microbatch_size,
            gradient_accumulation_steps=self.accumulation_steps,
            max_steps=self.max_steps,
            learning_rate=self.learning_rate,
            lr_scheduler_type=self.scheduler,
            warmup_steps=self.warmup_steps,
            max_grad_norm=self.max_grad_norm,
            weight_decay=0,
            seed=self.training_seed,
            data_seed=self.shuffle_seed,
            save_strategy="steps",
            save_steps=self.save_steps,
            save_total_limit=self.save_total_limit,
            logging_steps=self.logging_steps,
            report_to=[],
            remove_unused_columns=False,
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            gradient_checkpointing=self.gradient_checkpointing,
            gradient_checkpointing_kwargs=(
                {"use_reentrant": False, "preserve_rng_state": True}
                if self.gradient_checkpointing
                else None
            ),
            fp16=False,
            bf16=False,
            tf32=False,
            full_determinism=True,
            disable_tqdm=True,
            # Selection is lexicographic and owned by the validation hook.
            load_best_model_at_end=False,
            accelerator_config={"use_seedable_sampler": False},
        )

    def configure_model(self, model):
        """Apply explicit checkpoint mode without requiring frozen embedding outputs' grads."""
        if self.gradient_checkpointing:
            # Transformers may install this hook even for non-reentrant mode.
            # Remove a previous hook before enabling, then remove the new hook:
            # non-reentrant autograd reaches adapters with frozen inputs.
            model.disable_input_require_grads()
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": True}
            )
            model.disable_input_require_grads()
        elif getattr(model, "is_gradient_checkpointing", False):
            model.gradient_checkpointing_disable()
            model.disable_input_require_grads()
        model.config.use_cache = False


class AnswerCrossEntropy:
    """Sum answer-token NLL; divide by answer tokens across the update window."""

    name = "answer_cross_entropy"

    def count(self, batch):
        return sum(batch["answer_lengths"])

    def loss_sum(self, model, batch):
        inputs = AnswerOnlyCollator.model_inputs(batch)
        # Do not also compute the model's independently normalized built-in loss.
        inputs.pop("labels")
        logits = model(**inputs, use_cache=False).logits
        return answer_loss(logits, batch)["per_example_sum"].sum()


class LayerOutputMSE:
    """Cached projection inputs/targets: mean over valid output scalar elements."""

    name = "layer_output_mse"

    def __init__(self, module_path):
        self.module_path = module_path

    def count(self, batch):
        return int(batch["valid_mask"].sum()) * batch["target_outputs"].shape[-1]

    def loss_sum(self, model, batch):
        actual = model.get_submodule(self.module_path)(batch["layer_inputs"])
        return masked_squared_error(actual, batch["target_outputs"], batch["valid_mask"])


class FullModelOutputMSE:
    """Precomputed teacher logits: mean over valid token/vocabulary elements."""

    name = "full_model_output_mse"

    def count(self, batch):
        return int(batch["attention_mask"].sum()) * batch["target_logits"].shape[-1]

    def loss_sum(self, model, batch):
        actual = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
        ).logits
        return masked_squared_error(actual, batch["target_logits"], batch["attention_mask"])


def masked_squared_error(actual, target, mask):
    if actual.shape != target.shape or mask.shape != actual.shape[:-1]:
        raise ValueError("Matching objective shapes disagree")
    if target.requires_grad or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Targets must be detached and masks binary")
    # Select valid positions before reduction; padding cannot contribute NaNs.
    return (actual[mask.bool()] - target[mask.bool()]).square().sum()


class EpochSampler(Sampler):
    """Independent persisted shuffle convention, without consuming training RNG."""

    def __init__(self, size, seed):
        self.size, self.seed, self.epoch = size, seed, 0

    def order(self, epoch):
        order = list(range(self.size))
        random.Random(self.seed + epoch).shuffle(order)
        return order

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        return iter(self.order(self.epoch))

    def __len__(self):
        return self.size


class EpochDataLoader(DataLoader):
    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)


class TrainingDiagnostics(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.before = None
        self.gradient_norm = None
        self.target_gradient_norms = {}
        self.learning_rate = None

    def on_epoch_begin(self, args, state, control, **kwargs):
        # In Transformers 5, a resumed plain loader is wrapped for skipping
        # before set_epoch is considered. Set our owned sampler explicitly.
        self.trainer.order_sampler.set_epoch(math.floor(state.epoch or 0))

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.learning_rate = self.trainer.optimizer.param_groups[0]["lr"]
        parameters = self.trainer.handle.gate_parameters()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for _, p in parameters):
            raise RuntimeError("Missing or nonfinite gate gradient")
        self.before = {name: p.detach().clone() for name, p in parameters}
        self.target_gradient_norms = {name: float(p.grad.detach().norm()) for name, p in parameters}
        self.gradient_norm = float(
            sum(p.grad.detach().square().sum() for _, p in parameters).sqrt()
        )

    def on_optimizer_step(self, args, state, control, **kwargs):
        project = getattr(self.trainer.handle, "project_gates_", None)
        if project is not None:
            project()

    def on_step_end(self, args, state, control, **kwargs):
        trainer = self.trainer
        trainer.committed_examples += len(trainer.pending_ids)
        trainer.data_trace.extend(trainer.pending_ids)
        trainer.pending_ids.clear()
        record = {
            "train/step": state.global_step,
            "train/loss": trainer.window_sum / trainer.window_count,
            "train/learning_rate": self.learning_rate,
            "train/gradient_norm": self.gradient_norm,
            "train/examples_seen": trainer.committed_examples,
        }
        diagnostic_modules = (
            {}
            if hasattr(trainer.handle, "training_diagnostics")
            else trainer.handle.gated_modules()
        )
        if hasattr(trainer.handle, "training_diagnostics"):
            record.update(
                trainer.handle.training_diagnostics(self.before, self.target_gradient_norms)
            )
        for path, module in diagnostic_modules.items():
            gates = module.gates.detach()
            name, parameter = module.named_gate_parameter()
            key = f"{path}.{name}"
            record.update(
                {
                    f"{path}/gate_mean": float(gates.mean()),
                    f"{path}/gate_min": float(gates.min()),
                    f"{path}/gate_max": float(gates.max()),
                    f"{path}/gate_mass": float(gates.sum()),
                    f"{path}/gradient_norm": self.target_gradient_norms[key],
                    f"{path}/update_norm": float((parameter.detach() - self.before[key]).norm()),
                }
            )
            if module.formulation == "projected":
                lower, upper = module.gate_bounds.unbind()
                record[f"{path}/gate_fraction_at_lower_bound"] = float(
                    (gates == lower).float().mean()
                )
                record[f"{path}/gate_fraction_at_upper_bound"] = float(
                    (gates == upper).float().mean()
                )
            if module.formulation == "cutoff":
                record[f"{path}/cutoff"] = float(module.cutoff.detach())
        if any(
            not math.isfinite(value) for value in record.values() if isinstance(value, (int, float))
        ):
            raise RuntimeError("Nonfinite gate update or training diagnostic")
        elapsed = time.perf_counter() - trainer.started
        record.update(
            {
                "train/examples_per_second": trainer.session_examples / elapsed,
                "train/input_tokens_per_second": trainer.input_tokens / elapsed,
                "train/answer_tokens_per_second": trainer.answer_tokens / elapsed,
            }
        )
        if args.device.type == "cuda":
            record.update(
                {
                    "train/peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
                    "train/peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
                }
            )
        if state.global_step % trainer.run_config.logging_steps == 0:
            trainer.emit(record)
        trainer.last_record = record
        trainer.window_sum, trainer.window_count = 0.0, 0
        if (
            trainer.validation_hook is not None
            and trainer.run_config.validation_steps
            and (
                state.global_step % trainer.run_config.validation_steps == 0
                or (
                    trainer.score_progress is not None
                    and (control.should_training_stop or state.global_step == args.max_steps)
                )
            )
        ):
            trainer.validate()
            if trainer.score_progress is not None and control.should_training_stop:
                control.should_save = True

    def on_train_begin(self, args, state, control, **kwargs):
        trainer = self.trainer
        if trainer.run_config.gradient_checkpointing:
            # Trainer enables checkpointing again immediately before this event.
            # Keep its embedding-gradient hook out of the adapter-only graph.
            trainer.run_config.configure_model(trainer.model)
        if trainer.score_progress is not None:
            if trainer.score_progress.state["stop_reason"]:
                raise ValueError("Checkpoint already reached validation-score stopping criterion")
            if trainer.score_progress.state["last_step"] is None:
                trainer.validate()

    def on_train_end(self, args, state, control, **kwargs):
        trainer = self.trainer
        if (
            trainer.score_progress is not None
            and trainer.score_progress.state["last_step"] != state.global_step
        ):
            trainer.validate()
        if state.global_step % trainer.run_config.logging_steps and trainer.last_record:
            trainer.emit(trainer.last_record)


class GateTrainer(Trainer):
    """Trainer controls updates; small hooks own objectives and gate-only persistence.

    Validation hook: callable(model, optimizer_step) -> metrics dictionary.
    Selection uses named primary-score and CE metrics; legacy defaults are
    primary_accuracy and token_mean_answer_loss. Supervised stopping is opt-in.
    """

    def __init__(
        self,
        *,
        handle,
        run_config,
        train_dataset,
        data_collator,
        output_dir,
        objective=None,
        metadata=None,
        validation_hook=None,
        metric_sink=None,
        cpu=False,
        callbacks=None,
        selection_metric="primary_accuracy",
        selection_policy=None,
        selection_loss_metric="token_mean_answer_loss",
        checkpoint_io=None,
        order_sampler=None,
        selection_observer=None,
    ):
        if not cpu:
            require_single_device()
        if not train_dataset:
            raise ValueError("Training data must be nonempty")
        self.handle = handle
        self.run_config = run_config
        self.objective = objective or AnswerCrossEntropy()
        self.metadata = metadata or {}
        self.validation_hook, self.metric_sink = validation_hook, metric_sink
        self.selection = None
        self.selection_gates = None
        self.checkpoint_io = checkpoint_io
        self.selection_observer = selection_observer
        self.selection_metric = selection_metric
        self.selection_loss_metric = selection_loss_metric
        if selection_policy is not None:
            from supervised_training import ScoreProgress

            if validation_hook is None or not run_config.validation_steps:
                raise ValueError("Supervised stopping requires validation and a cadence")
            self.score_progress = ScoreProgress(selection_policy, len(train_dataset))
        else:
            self.score_progress = None
        self.committed_examples = 0
        self.data_trace, self.pending_ids = [], []
        self.session_examples = self.input_tokens = self.answer_tokens = 0
        self.prior_input_tokens = self.prior_answer_tokens = 0
        self.prior_seen_ids = set()
        self.window_sum, self.window_count = 0.0, 0
        self.last_record = None
        self.prior_metrics = b""
        metrics_path = Path(output_dir) / "metrics.jsonl"
        self.metrics_offset = metrics_path.stat().st_size if metrics_path.exists() else 0
        self.started = time.perf_counter()
        self.order_sampler = (
            EpochSampler(len(train_dataset), run_config.shuffle_seed)
            if order_sampler is None
            else order_sampler
        )
        self.example_ids = [row["example_id"] for row in train_dataset]
        self.data_digest = content_digest(list(train_dataset))
        if len(set(self.example_ids)) != len(self.example_ids):
            raise ValueError("Training example IDs must be unique")
        self._assert_trainability()
        # Honor the declared numerical mode even for a caller-supplied model.
        run_config.configure_model(handle.model)
        super().__init__(
            model=handle.model,
            args=run_config.arguments(output_dir, cpu=cpu),
            train_dataset=train_dataset,
            data_collator=data_collator,
            callbacks=callbacks,
        )
        if self.args.world_size != 1 or self.args.n_gpu > 1:
            raise ValueError("Only a single visible device is supported")
        # compute_loss consumes an update-window denominator itself. Never pass
        # num_items_in_batch to Qwen or let Trainer divide by accumulation again.
        self.model_accepts_loss_kwargs = False
        self.loss_is_scaled_for_ga = True
        if self.accelerator.gradient_accumulation_steps != 1:
            raise ValueError("Unexpected Accelerate loss scaling")
        self.add_callback(TrainingDiagnostics(self))
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        run_path = Path(output_dir) / "run.json"
        if run_path.exists():
            if not self._compatible_identity(json.loads(run_path.read_text())):
                raise ValueError("Existing output directory has a different run identity")
        else:
            write_json(run_path, self.identity())
        if self.args.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.args.device)

    def identity(self):
        objective = {"name": self.objective.name}
        if isinstance(self.objective, LayerOutputMSE):
            objective["module_path"] = self.objective.module_path
        config = asdict(self.run_config)
        identity = {
            "version": 2,
            "config": config,
            "objective": objective,
            "metadata": self.metadata,
            "example_ids": self.example_ids,
            "data_content_sha256": self.data_digest,
            "targets": [
                {key: entry[key] for key in ("module_path", "shape", "target")}
                for entry in self.handle.manifest["targets"]
            ],
            "software": {
                name: version(name) for name in ("torch", "transformers", "accelerate", "wandb")
            }
            | {"python": platform.python_version()},
            "numerics": {
                "dtype": "float32",
                "use_cache": False,
                "gradient_checkpointing": self.run_config.gradient_checkpointing,
                **(
                    {
                        "gradient_checkpointing_kwargs": {
                            "use_reentrant": False,
                            "preserve_rng_state": True,
                        }
                    }
                    if self.run_config.gradient_checkpointing
                    else {}
                ),
                "tf32": False,
                "deterministic": True,
            },
        }
        if self.selection_metric != "primary_accuracy" or self.score_progress is not None:
            identity["supervised_selection"] = {
                "primary_metric": self.selection_metric,
                "policy": asdict(self.score_progress.policy) if self.score_progress else None,
            }
        if self.selection_loss_metric != "token_mean_answer_loss":
            identity.setdefault("supervised_selection", {})["loss_metric"] = (
                self.selection_loss_metric
            )
        if "adaptation_identity" in self.handle.manifest:
            identity["adaptation"] = self.handle.manifest["adaptation_identity"]
        return identity

    def _compatible_identity(self, saved):
        """Older runners omitted unlimited retention and disabled checkpointing."""
        saved = dict(saved)
        saved["config"] = {
            "save_total_limit": None,
            "gradient_checkpointing": False,
            **saved["config"],
        }
        return saved == self.identity()

    def _assert_trainability(self):
        declared = {id(p) for _, p in self.handle.gate_parameters()}
        actual = {id(p) for p in self.handle.model.parameters() if p.requires_grad}
        if declared != actual or not declared:
            raise ValueError("Trainable parameters must be exactly the declared gates")
        if any(
            t.is_floating_point() and t.dtype != torch.float32
            for t in self.handle.model.state_dict().values()
        ):
            raise ValueError("Training requires FP32")

    def create_optimizer(self):
        if self.optimizer is None:
            self._assert_trainability()
            parameters = [p for _, p in self.handle.gate_parameters()]
            c = self.run_config
            if c.optimizer == "adam":
                self.optimizer = torch.optim.Adam(
                    parameters,
                    lr=c.learning_rate,
                    betas=(c.adam_beta1, c.adam_beta2),
                    eps=c.adam_epsilon,
                    weight_decay=0,
                )
            else:
                self.optimizer = torch.optim.SGD(parameters, lr=c.learning_rate, weight_decay=0)
        return self.optimizer

    def get_train_dataloader(self):
        # A dedicated generator prevents iterator creation from consuming the
        # training RNG; sampler order is an explicit function of seed and epoch.
        loader = EpochDataLoader(
            self.train_dataset,
            batch_size=self.run_config.microbatch_size,
            sampler=self.order_sampler,
            collate_fn=self.data_collator,
            num_workers=0,
            generator=torch.Generator().manual_seed(self.run_config.shuffle_seed),
        )
        # Single-device Trainer moves inputs in _prepare_inputs. Avoid wrapping
        # in DataLoaderShard: Accelerate's skip_first_batches creates a new shard
        # whose iteration defaults to zero and resets a resumed epoch's sampler.
        return loader

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches = []
        for _ in range(num_batches):
            try:
                batches.append(next(epoch_iterator))
            except StopIteration:
                break
        count = sum(self.objective.count(batch) for batch in batches)
        if batches and count <= 0:
            raise ValueError("Objective has no valid elements")
        return batches, count

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("Use the validation hook; vocabulary logits are not collected")
        count = self.objective.count(inputs)
        denominator = num_items_in_batch if num_items_in_batch is not None else count
        total = self.objective.loss_sum(model, inputs)
        if total.ndim or not torch.isfinite(total):
            raise RuntimeError("Objective must return a finite scalar sum")
        self.window_sum += float(total.detach())
        self.window_count += count
        ids = inputs["example_ids"]
        self.pending_ids.extend(ids)
        self.session_examples += len(ids)
        if "attention_mask" in inputs:
            self.input_tokens += int(inputs["attention_mask"].sum())
        if "answer_lengths" in inputs:
            self.answer_tokens += sum(inputs["answer_lengths"])
        return total / denominator

    def emit(self, metrics):
        with (Path(self.args.output_dir) / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metrics, allow_nan=False) + "\n")
        if self.metric_sink:
            self.metric_sink(metrics)

    def validate(self):
        with preserve_evaluation_state(self.model):
            metrics = self.validation_hook(self.model, self.state.global_step)
            if not isinstance(metrics, dict) or any(
                not isinstance(v, (int, float)) or not math.isfinite(v) for v in metrics.values()
            ):
                raise ValueError("Validation hook must return finite scalar metrics")
            prefix = (
                "fitting"
                if self.metadata.get("evaluation_partition") == "fitting"
                else "validation"
            )
            self.emit(
                {f"{prefix}/step": self.state.global_step}
                | {f"{prefix}/{key}": value for key, value in metrics.items()}
            )
            if (
                self.score_progress is not None
                and not {self.selection_metric, self.selection_loss_metric} <= metrics.keys()
            ):
                raise ValueError("Supervised validation is missing selection metrics")
            if {self.selection_metric, self.selection_loss_metric} <= metrics.keys():
                candidate = {
                    "step": self.state.global_step,
                    self.selection_metric: metrics[self.selection_metric],
                    self.selection_loss_metric: metrics[self.selection_loss_metric],
                }
                key = lambda item: (
                    -item[self.selection_metric],
                    item[self.selection_loss_metric],
                    item["step"],
                )
                if self.selection is None or key(candidate) < key(self.selection):
                    self.selection = candidate
                    self.selection_gates = self.gate_snapshot()
                    # Codecs own their envelope and must return detached CPU state.
                    if self.checkpoint_io is None:
                        for envelope in self.selection_gates["targets"].values():
                            envelope["state_dict"] = {
                                name: tensor.cpu()
                                for name, tensor in envelope["state_dict"].items()
                            }
                    self._save_selection()
                if self.score_progress is not None and self.score_progress.observe(
                    metrics[self.selection_metric],
                    self.committed_examples,
                    self.state.global_step,
                ):
                    self.control.should_training_stop = True
        return metrics

    def _save_selection(self):
        """Publish the selected gate artifact independently of the current step."""
        path = Path(self.args.output_dir) / "best"
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.selection_gates, path / "gates.pt")
        write_json(path / "selection.json", self.selection)
        write_json(path / "run.json", self.identity())
        if self.selection_observer is not None:
            self.selection_observer(self, path)

    def gate_snapshot(self):
        """Use an optional factor-reference codec for compact immutable-basis saves."""
        return (
            self.checkpoint_io.snapshot(self.handle)
            if self.checkpoint_io is not None
            else self.handle.checkpoint()
        )

    def load_gate_snapshot(self, snapshot):
        return (
            self.checkpoint_io.load(self.model, snapshot)
            if self.checkpoint_io is not None
            else load_gates(self.model, snapshot)
        )

    def data_position(self):
        epoch, cursor = divmod(self.committed_examples, len(self.example_ids))
        return {
            "epoch": epoch,
            "cursor": cursor,
            "order": self.order_sampler.order(epoch),
            "committed_examples": self.committed_examples,
        }

    def metrics_history(self):
        """Return the checkpoint prefix plus this session, preserving old raw logs."""
        path = Path(self.args.output_dir) / "metrics.jsonl"
        session = path.read_bytes()[self.metrics_offset :] if path.exists() else b""
        return self.prior_metrics + session

    def _resume_metrics(self, checkpoint, saved):
        """Restore portable history, accepting older checkpoints with adjacent logs."""
        reference = saved.get("metrics_history")
        if reference is not None:
            path = checkpoint / "metrics-history.jsonl"
            if (
                reference["file"] != path.name
                or not path.is_file()
                or file_digest(path) != reference["sha256"]
            ):
                raise ValueError("Checkpoint metric history missing or changed")
            history = path.read_bytes()
        else:
            # Older checkpoints did not carry logs. Keep only the committed
            # prefix, since the source run may have advanced beyond this save.
            path = checkpoint.parent / "metrics.jsonl"
            if not path.exists() and self.score_progress is not None:
                raise ValueError("Resume requires checkpoint metric history or original metrics")
            validation_boundary = saved.get("supervised_control", {}).get(
                "last_step", saved["global_step"]
            )
            records = []
            if path.exists():
                with path.open("rb") as stream:
                    for line in stream:
                        row = json.loads(line)
                        if any(
                            row[key] > saved["global_step"]
                            for key in ("train/step", "validation/step", "fitting/step")
                            if key in row
                        ):
                            break
                        if "validation/step" in row and (
                            validation_boundary is None
                            or row["validation/step"] > validation_boundary
                        ):
                            continue
                        records.append(line)
            history = b"".join(records)
        # Do not truncate or overwrite an interrupted run's original metrics.
        path = Path(self.args.output_dir) / "metrics.jsonl"
        self.prior_metrics = history
        self.metrics_offset = path.stat().st_size if path.exists() else 0

    def save_model(self, output_dir=None, _internal_call=False):
        if self.pending_ids:
            raise RuntimeError("Gate snapshots must be saved at an optimizer boundary")
        # Trainer's checkpoint path calls this method instead of save_pretrained.
        path = Path(output_dir or self.args.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.gate_snapshot(), path / "gates.pt")
        if self.selection is not None:
            torch.save(self.selection_gates, path / "selected_gates.pt")
        write_json(path / "run.json", self.identity())
        history = path / "metrics-history.jsonl"
        history.write_bytes(self.metrics_history())
        write_json(
            path / "runner.json",
            {
                "selection": self.selection,
                "data_position": self.data_position(),
                "global_step": self.state.global_step,
                "metrics_history": {"file": history.name, "sha256": file_digest(history)},
                "cumulative_exposure": {
                    "input_tokens": self.prior_input_tokens + self.input_tokens,
                    "answer_tokens": self.prior_answer_tokens + self.answer_tokens,
                    "seen_ids": sorted(self.prior_seen_ids | set(self.data_trace)),
                },
                **(
                    {"supervised_control": self.score_progress.state}
                    if self.score_progress is not None
                    else {}
                ),
            },
        )

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        path = Path(resume_from_checkpoint)
        required = (
            "gates.pt",
            "run.json",
            "runner.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
            "trainer_state.json",
        )
        if any(not (path / name).is_file() for name in required):
            raise ValueError("Incomplete training checkpoint; full resume state is required")
        if not self._compatible_identity(json.loads((path / "run.json").read_text())):
            raise ValueError("Resume settings, objective, data, metadata or software mismatch")
        saved = json.loads((path / "runner.json").read_text())
        if self.score_progress is not None:
            if "supervised_control" not in saved:
                raise ValueError("Missing supervised stopping state")
            if saved["supervised_control"]["stop_reason"]:
                raise ValueError("Checkpoint already reached validation-score stopping criterion")
            self.score_progress.state = saved["supervised_control"]
        selected = None
        if saved["selection"] is not None:
            if not (path / "selected_gates.pt").is_file():
                raise ValueError("Incomplete training checkpoint; selected gates are missing")
            selected = torch.load(path / "selected_gates.pt", weights_only=True, map_location="cpu")
            verify_projected_manifest(self.handle.manifest, selected)
        current = torch.load(path / "gates.pt", weights_only=True, map_location="cpu")
        verify_projected_manifest(self.handle.manifest, current)
        if (
            saved["global_step"]
            != json.loads((path / "trainer_state.json").read_text())["global_step"]
        ):
            raise ValueError("Runner and Trainer checkpoint steps disagree")
        if saved["global_step"] >= self.run_config.max_steps:
            raise ValueError("Checkpoint has already reached the optimizer-step budget")
        self.committed_examples = saved["data_position"]["committed_examples"]
        exposure = saved.get("cumulative_exposure", {})
        self.prior_input_tokens = exposure.get("input_tokens", 0)
        self.prior_answer_tokens = exposure.get("answer_tokens", 0)
        self.prior_seen_ids = set(exposure.get("seen_ids", []))
        if saved["data_position"] != self.data_position():
            raise ValueError("Saved data permutation/cursor mismatch")
        c = self.run_config
        batches = math.ceil(len(self.example_ids) / c.microbatch_size)
        updates = math.ceil(batches / c.accumulation_steps)
        epochs, within = divmod(saved["global_step"], updates)
        expected_examples = epochs * len(self.example_ids) + min(
            within * c.accumulation_steps * c.microbatch_size, len(self.example_ids)
        )
        if expected_examples != self.committed_examples:
            raise ValueError("Data position does not match Trainer's resume skip position")
        self._resume_metrics(path, saved)
        self.handle.restore()
        if selected is not None:
            # Validate the selected snapshot through the same base/factor
            # contract as the current model, without recomputing an SVD.
            selected_handle = self.load_gate_snapshot(selected)
            selected_handle.restore()
        self.handle = self.load_gate_snapshot(current)
        self.selection = saved["selection"]
        self.selection_gates = selected
        if self.selection is not None:
            self._save_selection()
        self.optimizer = self.lr_scheduler = None
        self._assert_trainability()

    def _load_best_model(self):
        raise RuntimeError("Use load_gates on the explicit best gate artifact")

    def evaluate(self, *args, **kwargs):
        if self.validation_hook is None:
            raise ValueError("No validation hook supplied")
        return self.validate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--partition", choices=("fitting", "diagnostics"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--wandb-project", default="qwen-gate-training")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        parser.error("This execution requires physical GPU 1 only: CUDA_VISIBLE_DEVICES=1")
    if args.output.exists() and not args.resume:
        parser.error("Use a new output directory")
    config = RunConfig(**json.loads(args.run_config.read_text()))
    examples = load_partition(args.manifest, args.dataset, args.partition)
    manifest = load_manifest(args.manifest)
    if manifest["model"] != {"name": MODEL, "revision": REVISION, "tokenizer_revision": REVISION}:
        parser.error("Dataset manifest does not match the agreed model/tokenizer revision")
    import wandb

    set_seed(config.initialization_seed)
    model, tokenizer = load_pretrained(allow_download=args.allow_download)
    model = model.to("cuda:0")
    if args.resume:
        handle = load_gates(
            model, torch.load(args.resume / "gates.pt", weights_only=True, map_location="cpu")
        )
        if [entry.target for entry in handle.resolved] != load_config(args.targets):
            raise ValueError("Requested targets disagree with the resume checkpoint")
    else:
        handle = apply_gates(model, load_config(args.targets))
    collator = AnswerOnlyCollator(tokenizer, revision=REVISION, max_length=args.max_length)
    metadata = {
        "manifest_sha256": file_digest(args.manifest),
        "dataset_sha256": manifest["dataset"]["sha256"],
        "partition": args.partition,
        "tokenization": collator.tokenization_metadata(),
        "target_manifest": handle.manifest,
    }
    wandb_dir = Path(__file__).resolve().parents[2] / ".build" / "wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=args.wandb_project,
        group="gate-training",
        job_type="gate-training",
        config=asdict(config) | metadata,
        mode=args.wandb_mode,
        dir=str(wandb_dir),
        settings=wandb.Settings(disable_code=True),
    )
    run.define_metric("train/step")
    run.define_metric("*", step_metric="train/step")
    try:
        trainer = GateTrainer(
            handle=handle,
            run_config=config,
            train_dataset=examples,
            data_collator=collator,
            output_dir=args.output,
            metadata=metadata,
            metric_sink=run.log,
        )
        trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
        trainer.save_model(args.output / "final")
    finally:
        run.finish()


if __name__ == "__main__":
    main()
