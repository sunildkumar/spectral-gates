"""Compare two one-update LoRA resumes from an immutable campaign checkpoint.

Reproduce its original two identity forwards, fixed128 fitting-loss forwards
and two smoke-candidate forwards before each saved-step-one resume. This tests
a pre-fit lifecycle hypothesis; it does not reconstruct the later full fit.
Load the original campaign implementation and its unchanged run configuration.
Each relocated branch stops by callback after the next complete checkpoint;
the scheduler horizon remains the original max_steps. No tracking SDK starts.
Use the maintained PEFT LoRA codec and backbone digest, without spectral factors.
Compare every recovery payload field and raw RNG stream between branches, and
every payload field against the historical next update. Historical RNG failure
remains visible even if the controlled branches agree. This script neither
relabels the original run nor performs its missing assessment/finalization.
"""

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from functools import partial
from pathlib import Path

from reporting_rng import compare_payloads, exact_equal, rng_components


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_hashes(root):
    return {
        str(path.relative_to(root)): sha(path)
        for path in sorted(Path(root).rglob("*"))
        if path.is_file()
    }


def verify_inputs(plan):
    """Reject changed immutable inputs before acquiring a lease or loading a model."""
    for path, expected in plan["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError(f"Input changed: {path}")
    if tree_hashes(plan["checkpoint"]) != plan["checkpoint_sha256"]:
        raise ValueError("Saved checkpoint changed")
    if plan["optimizer_update_budget"] != 2:
        raise ValueError("Expected exactly two one-update branches")


def install_replay_adapter(model, spec):
    """Use the original native PEFT installation and checkpoint codec."""
    from lora_adapters import LoRACheckpoints, install_lora

    return install_lora(model, spec=spec), LoRACheckpoints(spec=spec)


def normalize_saved_rng(path):
    """Read only a hash-bound trusted Trainer checkpoint, including NumPy state."""
    import torch

    raw = torch.load(path, weights_only=False, map_location="cpu")
    cuda, numpy = raw.get("cuda", []), raw["numpy"]
    return {
        "torch": raw["cpu"],
        "cuda": [cuda] if torch.is_tensor(cuda) else cuda,
        "python": raw["python"],
        "numpy": [numpy[0], numpy[1].tolist(), *numpy[2:]],
    }


def cpu_copy(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(item) for item in value)
    return value


def callable_description(function):
    if isinstance(function, partial):
        return {
            "function": callable_description(function.func),
            "args": list(function.args),
            "keywords": function.keywords,
        }
    return {
        "module": getattr(function, "__module__", type(function).__module__),
        "name": getattr(function, "__qualname__", type(function).__qualname__),
    }


def capture_state(model, path, *, codec=None, handle=None, trainer=None):
    """Persist read-only replay-entry state without hooks, forwards or RNG draws."""
    import torch
    from lora_adapters import backbone_digest

    before = rng_components()
    modes = [module.training for module in model.modules()]
    state = {
        "backbone_sha256": backbone_digest(model),
        "adapters": codec.snapshot(handle) if codec is not None else None,
        "optimizer": cpu_copy(trainer.optimizer.state_dict())
        if trainer is not None and trainer.optimizer is not None
        else None,
        "scheduler": cpu_copy(trainer.lr_scheduler.state_dict())
        if trainer is not None and trainer.lr_scheduler is not None
        else None,
        "buffers": {name: cpu_copy(value) for name, value in model.named_buffers()},
        "parameter_flags": {name: value.requires_grad for name, value in model.named_parameters()},
        "config": model.config.to_dict(),
        "execution_config": {
            "attention": model.config._attn_implementation,
            "experts": getattr(model.config, "_experts_implementation", None),
            "revision": getattr(model.config, "_commit_hash", None),
            "gradient_checkpointing": bool(model.is_gradient_checkpointing),
        },
        "generation_config": model.generation_config.to_dict(),
        "modules": [],
        "backend": {
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        },
        "numerical_environment": {
            name: os.environ.get(name)
            for name in (
                "CUBLAS_WORKSPACE_CONFIG",
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                "PYTORCH_CUDA_ALLOC_CONF",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_DYNAMIC",
                "MKL_DYNAMIC",
                "OMP_THREAD_LIMIT",
                "MKL_DOMAIN_NUM_THREADS",
                "PYTHONHASHSEED",
            )
        },
        "rng": before,
    }
    for name, module in model.named_modules():
        state["modules"].append(
            {
                "name": name,
                "class": f"{type(module).__module__}.{type(module).__qualname__}",
                "training": module.training,
                "nonpersistent_buffers": sorted(module._non_persistent_buffers_set),
                "switches": {
                    key: cpu_copy(getattr(module, key))
                    for key in (
                        "active_adapters",
                        "disable_adapters",
                        "merged_adapters",
                        "scaling",
                        "r",
                        "lora_alpha",
                        "gradient_checkpointing",
                    )
                    if hasattr(module, key) and not callable(getattr(module, key))
                },
                "checkpoint_function": callable_description(module._gradient_checkpointing_func)
                if hasattr(module, "_gradient_checkpointing_func")
                else None,
                "forward_hooks": [callable_description(f) for f in module._forward_hooks.values()],
                "forward_pre_hooks": [
                    callable_description(f) for f in module._forward_pre_hooks.values()
                ],
                "backward_hooks": [
                    callable_description(f) for f in module._backward_hooks.values()
                ],
                "backward_pre_hooks": [
                    callable_description(f) for f in module._backward_pre_hooks.values()
                ],
                "forward_override": callable_description(vars(module)["forward"])
                if "forward" in vars(module)
                else None,
            }
        )
    torch.save(state, path)
    if not exact_equal(before, rng_components()) or modes != [m.training for m in model.modules()]:
        raise RuntimeError("State instrumentation changed RNG or model modes")
    return state


def verify_prefix_plan(plan):
    """Reject cold/wrong-case/unbounded proposals before acquiring a lease."""
    original = json.loads(Path(plan["original_plan"]).read_text())
    job = next((job for job in original["jobs"] if job["id"] == plan["job_id"]), None)
    if job is None or job["id"] != "fever-lora-fit-lr0.001" or job["formulation"] != "lora":
        raise ValueError("Expected the exact original LoRA FEVER case")
    for name in ("prefix_proposal", "prefix_acceptance"):
        reference = plan[name]
        if sha(reference["path"]) != reference["sha256"]:
            raise ValueError("Reviewed prefix proposal/acceptance changed")
    acceptance = json.loads(Path(plan["prefix_acceptance"]["path"]).read_text())
    if (
        not acceptance["CPU_code_preparation_approved"]
        or acceptance["proposal"] != plan["prefix_proposal"]
    ):
        raise ValueError("Wrong/missing independent prefix preparation acceptance")
    config = job["run_config"]
    required = {
        "initialization_seed": 11,
        "training_seed": 13,
        "shuffle_seed": 17,
        "learning_rate": 0.001,
        "microbatch_size": 1,
        "accumulation_steps": 128,
        "max_steps": 288,
        "gradient_checkpointing": True,
    }
    if plan["original_run_config"] != config or any(
        config.get(k) != v for k, v in required.items()
    ):
        raise ValueError("Original run configuration changed")
    limits = plan.get("prefix", {})
    if limits.get("mode") != "original_prefit_132" or any(
        limits.get(k) != v
        for k, v in {
            "prefix_forwards_per_branch": 132,
            "training_forwards_per_branch": 128,
            "top_level_forward_budget": 520,
            "optimizer_updates": 2,
            "full_selection_forwards": 0,
            "assessment_forwards": 0,
        }.items()
    ):
        raise ValueError("Expected the reviewed132-prefix/520-forward budget and no extra roles")
    output = Path(job["output"])
    if (
        Path(plan["checkpoint"]) != output / "resume-input"
        or Path(plan["original_next"]) != output / "next.pt"
        or Path(plan["original_replayed"]) != output / "replayed.pt"
        or Path(plan["original_replay_rng"]) != output / "recovery/checkpoint-2/rng_state.pth"
        or Path(plan["original_initial"]) != output / "initial-gates.pt"
    ):
        raise ValueError("Historical references do not bind this original case")
    runner = json.loads((Path(plan["checkpoint"]) / "runner.json").read_text())
    if runner["global_step"] != 1 or runner["supervised_control"]["last_step"] != 0:
        raise ValueError("Saved step1/stepzero validation state is required")


def bind_prefix_roles(fitting, selection, job, binding, canonical_digest):
    """Bind only the original first128 fitting rows and first two-candidate smoke group."""
    if (
        fitting.task != "fever"
        or selection.task != "fever"
        or fitting.identity["role"] != "fitting"
        or selection.identity["role"] != "selection_validation"
        or selection.protocol["kind"] != "candidate"
        or job["fitting_diagnostic_limit"] != 128
        or job["evaluation_batch"] != 1
    ):
        raise ValueError("Prefix roles/scorer/batches differ from the original FEVER prefix")
    rows = fitting.supervised[:128]
    smoke = [
        row
        for row in selection.evaluation
        if row["group_id"] == selection.evaluation[0]["group_id"]
    ]
    actual = {
        "fitting_first128_ids_sha256": canonical_digest([row["example_id"] for row in rows]),
        "fitting_first128_content_sha256": canonical_digest(rows),
        "selection_ids_sha256": canonical_digest(
            [row["example_id"] for row in selection.evaluation]
        ),
        "smoke_ids_sha256": canonical_digest([row["example_id"] for row in smoke]),
        "smoke_rows": len(smoke),
        "smoke_candidate_forwards": sum(len(row["candidates"]) for row in smoke),
    }
    if (
        len(rows) != 128
        or len(smoke) != 1
        or actual["smoke_candidate_forwards"] != 2
        or actual != binding
    ):
        raise ValueError("Frozen prefix membership/candidate count changed")
    return rows


def initialize_prefix(model, spec, expected_initial):
    """Perform exactly the original dense and zero-LoRA identity forwards."""
    import torch

    identity_inputs = torch.tensor([[1, 2, 3, 4]], device=next(model.parameters()).device)
    with torch.inference_mode():
        original_logits = model(identity_inputs, use_cache=False).logits.cpu()
    handle, codec = install_replay_adapter(model, spec)
    try:
        with torch.inference_mode():
            initial_logits = model(identity_inputs, use_cache=False).logits.cpu()
        if not torch.equal(original_logits, initial_logits):
            raise ValueError("Dense/zero-LoRA identity differs")
        if not exact_equal(codec.snapshot(handle), expected_initial):
            raise ValueError("Fresh native LoRA initialization differs from original snapshot")
    except BaseException:
        handle.restore()
        raise
    return handle, codec


def observe_prefit(trainer, task, tokenizer, fitting, selection, rows, campaign):
    """Use original maintained prefix functions without any optimizer or selection call."""
    if (
        trainer.optimizer is not None
        or trainer.lr_scheduler is not None
        or trainer.state.global_step != 0
    ):
        raise ValueError("Prefix must precede every optimizer update")
    if len(rows) != 128:
        raise ValueError("Expected exactly128 frozen fitting rows")
    before = trainer.gate_snapshot()
    result = {
        "initial_fitting": campaign.fitting_loss(trainer.model, rows, task.collator, 1),
        "adapter_smoke": campaign.adapter_smoke(trainer.model, tokenizer, fitting, selection),
        "identity_forwards": 2,
        "fitting_forwards": len(rows),
        "smoke_forwards": 2,
    }
    if (
        trainer.optimizer is not None
        or trainer.lr_scheduler is not None
        or trainer.state.global_step != 0
        or not exact_equal(before, trainer.gate_snapshot())
    ):
        raise RuntimeError("Prefix changed the adapter or created/advanced an optimizer")
    result["top_level_forwards"] = 132
    return result


def observed_trainer_class(base):
    """Hash the actual collated window while returning the unchanged base result."""

    class ObservedTrainer(base):
        def get_batch_samples(self, *args, **kwargs):
            import torch
            from gate_training import content_digest

            if hasattr(self, "observed_window"):
                raise RuntimeError("A second training window exceeds the one-update budget")
            result = super().get_batch_samples(*args, **kwargs)
            before = rng_components()
            batches, _count = result
            if len(batches) != 128 or sum(len(batch["example_ids"]) for batch in batches) != 128:
                raise RuntimeError("Expected exactly128 micro1 batches")
            snapshot = cpu_copy(batches)
            self.observed_window = {
                "batches": 128,
                "examples": 128,
                "tensor_content_sha256": content_digest(snapshot),
            }
            torch.save(snapshot, Path(self.args.output_dir).parent / "actual-next-window.pt")
            if not exact_equal(before, rng_components()):
                raise RuntimeError("Input observation consumed RNG")
            return result

    return ObservedTrainer


def strict_historical_comparison(historical, original_replayed, payloads, raw_original, components):
    next_checks = [compare_payloads(historical, payload) for payload in payloads]
    replay_checks = [compare_payloads(original_replayed, payload) for payload in payloads]
    raw_checks = [compare_payloads(raw_original, component) for component in components]
    required = {
        "gates",
        "optimizer",
        "position",
        "scheduler",
        "exposure",
        "selection",
        "patience",
        "selected_snapshot_sha256",
        "tokenization",
        "rng_sha256",
    }
    if any(set(payload) != required for payload in [historical, original_replayed, *payloads]):
        raise ValueError("A historical/control payload omitted scientific fields")
    if any(set(raw) != {"torch", "cuda", "python", "numpy"} for raw in [raw_original, *components]):
        raise ValueError("Raw RNG component coverage changed")
    passed = all(
        value for checks in next_checks for key, value in checks.items() if key != "rng_sha256"
    ) and all(all(checks.values()) for checks in replay_checks + raw_checks)
    return next_checks, replay_checks, raw_checks, passed


def execute(plan):
    import torch
    from transformers import set_seed

    source = Path(plan["source"])
    # Import only the reviewed frozen campaign, never a workspace replacement.
    sys.path.insert(0, str(source))
    import supervised_campaign as campaign
    from gate_training import GateTrainer, RunConfig
    from lora_adapters import backbone_digest
    from supervised_training import ExposurePolicy

    import qwen_gates as qg

    for module in (campaign, sys.modules["gate_training"], qg):
        if Path(module.__file__).resolve().parent != source.resolve():
            raise ValueError("Campaign module was imported from a different source")
    original = json.loads(Path(plan["original_plan"]).read_text())
    campaign.verify_snapshot(
        original | {"runtime": plan["runtime"], "runtime_manifest": plan["runtime_manifest"]}
    )
    original_runtime = json.loads(campaign.checked(original["runtime_manifest"]).read_text())
    diagnostic_runtime = json.loads(campaign.checked(plan["runtime_manifest"]).read_text())
    if any(
        original_runtime[key] != diagnostic_runtime[key]
        for key in ("python", "packages", "peft_sources")
    ):
        raise ValueError("Diagnostic runtime differs from original implementation")
    job = next(job for job in original["jobs"] if job["id"] == plan["job_id"])
    if job["formulation"] != "lora" or job["id"] != "fever-lora-fit-lr0.001":
        raise ValueError("Expected the original LoRA FEVER job")
    config = RunConfig(**job["run_config"])
    if config.max_steps != 288 or not config.gradient_checkpointing:
        raise ValueError("Expected unchanged 288-step checkpointed configuration")
    checkpoint = Path(plan["checkpoint"])
    step = json.loads((checkpoint / "runner.json").read_text())["global_step"]
    if step != 1 or plan["optimizer_update_budget"] != 2:
        raise ValueError("Only two resumes of the saved step-one checkpoint are supported")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before process startup")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != plan["device"]["uuid"]:
        raise ValueError("Expose only the reviewed device UUID")
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    before = tree_hashes(checkpoint)
    verify_prefix_plan(plan)
    set_seed(config.initialization_seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    class Probe(campaign.RecoveryProbe):
        def on_step_end(self, *args, **kwargs):
            super().on_step_end(*args, **kwargs)
            campaign.write_json(
                self.output / "update-progress.json",
                {
                    "global_step": self.trainer.state.global_step,
                    "new_optimizer_updates": self.trainer.state.global_step - 1,
                    "new_examples": self.trainer.session_examples,
                },
            )

        def on_step_begin(self, *args, **kwargs):
            super().on_step_begin(*args, **kwargs)
            if hasattr(self, "entry_state"):
                raise RuntimeError("Second optimizer update is outside the reviewed budget")
            self.entry_state = capture_state(
                self.trainer.model,
                self.output / "restored-pre-update.pt",
                codec=self.trainer.checkpoint_io,
                handle=self.trainer.handle,
                trainer=self.trainer,
            )
            restored = torch.load(checkpoint / "gates.pt", weights_only=True, map_location="cpu")
            if (
                self.trainer.state.global_step != 1
                or self.entry_state["backbone_sha256"] != frozen
                or not exact_equal(self.entry_state["adapters"], restored)
                or not exact_equal(
                    self.entry_state["optimizer"],
                    torch.load(checkpoint / "optimizer.pt", weights_only=True, map_location="cpu"),
                )
                or not exact_equal(
                    self.entry_state["scheduler"],
                    torch.load(checkpoint / "scheduler.pt", weights_only=True, map_location="cpu"),
                )
                or not exact_equal(
                    self.entry_state["rng"], normalize_saved_rng(checkpoint / "rng_state.pth")
                )
            ):
                raise RuntimeError("Restored pre-update state differs from original savedstep1")

        def on_save(self, *args, **kwargs):
            try:
                super().on_save(*args, **kwargs)
            except campaign.RecoveryComplete:
                components = rng_components()
                payload = torch.load(
                    self.output / "replayed.pt", weights_only=True, map_location="cpu"
                )
                if campaign.tensor_content_digest(components) != payload["rng_sha256"]:
                    raise RuntimeError("RNG observer disagrees with RecoveryProbe")
                torch.save(components, self.output / "rng-components.pt")
                if not exact_equal(components, rng_components()):
                    raise RuntimeError("RNG observer consumed a random stream")
                raise

    with campaign.lease(plan["lease_root"], plan["device"], "two-branch-saved-replay"):
        hardware = campaign.hardware(plan["device"])
        manifest, pools = campaign.load_contract(campaign.checked(original["contract"]))
        if manifest["identity_sha256"] != original["manifest_identity_sha256"]:
            raise ValueError("Original data contract changed")
        spec = campaign.plan_model_spec(original)
        fitting = campaign.task_data(manifest, pools, job["task"], "fitting")
        selection = campaign.task_data(manifest, pools, job["task"], "selection_validation")
        rows = bind_prefix_roles(
            fitting, selection, job, plan["prefix_roles"], campaign.content_digest
        )
        payloads, components, snapshots, runners, branches = [], [], [], [], []
        for name in ("a", "b"):
            branch = output / name
            branch.mkdir()
            relocated = branch / "resume-input"
            shutil.copytree(checkpoint, relocated)
            set_seed(config.initialization_seed)
            model, tokenizer = qg.load_pretrained(spec=spec)
            model.to("cpu").eval().requires_grad_(False)
            original_model_digest = backbone_digest(model)
            # Match the original LoRA path: move the dense model before PEFT injection.
            model.to("cuda:0").eval().requires_grad_(False)
            original_modules = {
                target["module_path"]: model.get_submodule(target["module_path"])
                for target in spec["targets"]
            }
            capture_state(model, branch / "pre-prefix.pt")
            handle, codec = initialize_prefix(
                model,
                spec,
                torch.load(plan["original_initial"], weights_only=True, map_location="cpu"),
            )
            frozen = backbone_digest(model)
            live = {}
            evidence = campaign.SelectedValidationEvidence(
                snapshot=lambda codec=codec, live=live: codec.snapshot(live["trainer"].handle),
                frozen_digest=backbone_digest,
                expected_backbone=frozen,
                profile=partial(
                    campaign.evaluation_profile,
                    tokenizer,
                    selection,
                    job["evaluation_batch"],
                    plan=original,
                    hardware=hardware,
                    scope=branch,
                    spec=spec,
                ),
                metrics=campaign.validation_metrics,
            )
            task = campaign.build_task(
                fitting,
                selection,
                tokenizer,
                branch / "validation.jsonl",
                batch_size=job["evaluation_batch"],
                spec=spec,
                validation_observer=evidence,
            )
            task.identity.update(
                campaign_plan=original["identity_sha256"],
                source_head=original["source_head"],
                factor_configuration=original.get("factor_configuration", {}),
            )
            probe = Probe(branch, boundary=1, replay=True)
            trainer = observed_trainer_class(GateTrainer)(
                handle=handle,
                run_config=config,
                output_dir=branch / "fit",
                **task.trainer_kwargs(),
                selection_policy=ExposurePolicy(**job["policy"]),
                callbacks=[probe],
                checkpoint_io=codec,
                selection_observer=evidence.seal,
            )
            probe.trainer = trainer
            live["trainer"] = trainer
            prefix_result = observe_prefit(
                trainer, task, tokenizer, fitting, selection, rows, campaign
            )
            campaign.write_json(branch / "prefix.json", prefix_result)
            post_prefix = capture_state(
                model, branch / "post-prefix.pt", codec=codec, handle=handle, trainer=trainer
            )
            if post_prefix["backbone_sha256"] != frozen:
                raise RuntimeError("Prefix changed the frozen backbone")

            def forbid_full_selection(*args, **kwargs):
                raise RuntimeError("Full selection is outside the fixed prefix budget")

            trainer.validation_hook = forbid_full_selection
            try:
                trainer.train(resume_from_checkpoint=str(relocated))
            except campaign.RecoveryComplete:
                pass
            else:
                raise RuntimeError("Branch exceeded its one-update callback")
            if trainer.state.global_step != 2 or len(probe.update_seconds) != 1:
                raise RuntimeError("Branch did not perform exactly one optimizer update")
            if backbone_digest(model) != frozen:
                raise RuntimeError("Frozen model changed")
            snapshot_path = branch / "selected-snapshot.pt"
            torch.save(trainer.selection_gates, snapshot_path)
            snapshots.append(torch.load(snapshot_path, weights_only=True, map_location="cpu"))
            runners.append(json.loads((branch / "fit/checkpoint-2/runner.json").read_text()))
            payloads.append(
                torch.load(branch / "replayed.pt", weights_only=True, map_location="cpu")
            )
            components.append(
                torch.load(branch / "rng-components.pt", weights_only=True, map_location="cpu")
            )
            if trainer.observed_window["examples"] != 128:
                raise RuntimeError("Unexpected training window exposure")
            branches.append(
                {
                    "branch": name,
                    "optimizer_updates": 1,
                    "frozen_unchanged": True,
                    "prefix_forwards": 132,
                    "training_forwards": 128,
                    "actual_window": trainer.observed_window,
                }
            )
            trainer.handle.restore()
            live.clear()
            del trainer, probe, handle, live
            model.to("cpu")
            if (
                backbone_digest(model) != original_model_digest
                or hasattr(model, "peft_config")
                or any(
                    model.get_submodule(path) is not module
                    for path, module in original_modules.items()
                )
                or any(parameter.requires_grad for parameter in model.parameters())
            ):
                raise RuntimeError("Branch did not restore the exact frozen dense model")
            del model, tokenizer, task, codec, evidence
            gc.collect()
            torch.cuda.empty_cache()
        historical = torch.load(plan["original_next"], weights_only=True, map_location="cpu")
        branch_checks = compare_payloads(*payloads)
        rng_checks = compare_payloads(*components)
        original_checks, original_replayed_checks, historical_raw_checks, original_non_rng = (
            strict_historical_comparison(
                historical,
                torch.load(plan["original_replayed"], weights_only=True, map_location="cpu"),
                payloads,
                normalize_saved_rng(plan["original_replay_rng"]),
                components,
            )
        )
        window_exact = exact_equal(
            torch.load(output / "a/actual-next-window.pt", weights_only=True, map_location="cpu"),
            torch.load(output / "b/actual-next-window.pt", weights_only=True, map_location="cpu"),
        )
        unchanged = before == tree_hashes(checkpoint)
        immutable_inputs_unchanged = all(
            sha(path) == expected for path, expected in plan["input_sha256"].items()
        )
        # Metric history contains elapsed-time observations; compare scientific
        # runner fields separately and retain both complete histories on disk.
        runner_checks = compare_payloads(
            {k: v for k, v in runners[0].items() if k != "metrics_history"},
            {k: v for k, v in runners[1].items() if k != "metrics_history"},
        )
        snapshots_equal = exact_equal(*snapshots)
        result = {
            "formulation": "lora",
            "checkpoint_codec": "LoRACheckpoints",
            "original_run_status": "failed_resume_extended_state",
            "historical_caller_identified": False,
            "tracking_sdk_started": False,
            "hardware": hardware,
            "branches": branches,
            "scheduler_max_steps": config.max_steps,
            "branch_payload_checks": branch_checks,
            "branch_rng_components": rng_checks,
            "branch_runner_scientific_fields": runner_checks,
            "branch_selected_snapshot_exact": snapshots_equal,
            "original_next_checks": original_checks,
            "original_replayed_checks": original_replayed_checks,
            "original_replayed_raw_rng_checks": historical_raw_checks,
            "actual_next_window_exact": window_exact,
            "prefit_prefix": "original_prefit_132",
            "top_level_forwards": sum(
                branch["prefix_forwards"] + branch["training_forwards"] for branch in branches
            ),
            "checkpoint_unchanged": unchanged,
            "immutable_inputs_unchanged": immutable_inputs_unchanged,
            "controlled_comparison_passed": (
                all(branch_checks.values())
                and all(rng_checks.values())
                and original_non_rng
                and unchanged
                and immutable_inputs_unchanged
                and all(runner_checks.values())
                and snapshots_equal
                and window_exact
            ),
            "original_rng_failure_reclassified": False,
            "finalization_performed": False,
        }
        (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
        if not result["controlled_comparison_passed"]:
            raise RuntimeError("Controlled replay comparison failed; retain all evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--approved-plan-sha256", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if sha(args.plan) != args.approved_plan_sha256:
        parser.error("Plan bytes differ from reviewed digest")
    plan = json.loads(args.plan.read_text())
    try:
        verify_inputs(plan)
        verify_prefix_plan(plan)
    except ValueError as error:
        parser.error(str(error))
    if not args.execute:
        print("Inputs verified; no model loaded, no GPU execution")
        return
    started_unix, started = time.time(), time.perf_counter()
    try:
        execute(plan)
    finally:
        output = Path(plan["output"])
        if output.is_dir():
            prefixes, updates, partial_ceiling = [], [], 0
            for name in ("a", "b"):
                branch = output / name
                if (branch / "prefix.json").is_file():
                    prefixes.append(json.loads((branch / "prefix.json").read_text()))
                elif branch.is_dir():
                    partial_ceiling += 132
                if (branch / "update-progress.json").is_file():
                    updates.append(json.loads((branch / "update-progress.json").read_text()))
            (output / "execution-cost.json").write_text(
                json.dumps(
                    {
                        "started_unix": started_unix,
                        "finished_unix": time.time(),
                        "elapsed_seconds": time.perf_counter() - started,
                        "completed_prefix_forwards": sum(
                            item["top_level_forwards"] for item in prefixes
                        ),
                        "partial_prefix_forward_upper_bound": partial_ceiling,
                        "completed_new_optimizer_updates": sum(
                            item["new_optimizer_updates"] for item in updates
                        ),
                        "reported_new_training_examples": sum(
                            item["new_examples"] for item in updates
                        ),
                        "maximum_top_level_forwards": 520,
                        "maximum_new_updates": 2,
                        "scope": "Wall time includes loading/hashing/observations. Partial-phase counts are bounded, not inferred exact forwards.",
                    },
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
