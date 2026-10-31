"""Compare two one-update LoRA resumes from an immutable campaign checkpoint.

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
import hashlib
import json
import os
import shutil
import sys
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
    set_seed(config.initialization_seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    class Probe(campaign.RecoveryProbe):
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
        model, tokenizer = qg.load_pretrained(spec=spec)
        model.to("cpu").eval().requires_grad_(False)
        original_model_digest = backbone_digest(model)
        payloads, components, snapshots, runners, branches = [], [], [], [], []
        for name in ("a", "b"):
            branch = output / name
            branch.mkdir()
            relocated = branch / "resume-input"
            shutil.copytree(checkpoint, relocated)
            # Match the original LoRA path: move the dense model before PEFT injection.
            model.to("cuda:0").eval().requires_grad_(False)
            handle, codec = install_replay_adapter(model, spec)
            frozen = backbone_digest(model)
            task = campaign.build_task(
                campaign.task_data(manifest, pools, job["task"], "fitting"),
                campaign.task_data(manifest, pools, job["task"], "selection_validation"),
                tokenizer,
                branch / "validation.jsonl",
                batch_size=job["evaluation_batch"],
                spec=spec,
            )
            task.identity.update(
                campaign_plan=original["identity_sha256"],
                source_head=original["source_head"],
                factor_configuration=original.get("factor_configuration", {}),
            )
            probe = Probe(branch, boundary=1, replay=True)
            trainer = GateTrainer(
                handle=handle,
                run_config=config,
                output_dir=branch / "fit",
                **task.trainer_kwargs(),
                selection_policy=ExposurePolicy(**job["policy"]),
                callbacks=[probe],
                checkpoint_io=codec,
            )
            probe.trainer = trainer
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
            branches.append({"branch": name, "optimizer_updates": 1, "frozen_unchanged": True})
            trainer.handle.restore()
            del trainer, probe, handle
            model.to("cpu")
            if backbone_digest(model) != original_model_digest:
                raise RuntimeError("Branch did not restore the original model")
        historical = torch.load(plan["original_next"], weights_only=True, map_location="cpu")
        branch_checks = compare_payloads(*payloads)
        rng_checks = compare_payloads(*components)
        original_checks = [compare_payloads(historical, payload) for payload in payloads]
        original_non_rng = all(
            value
            for checks in original_checks
            for key, value in checks.items()
            if key != "rng_sha256"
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
    except ValueError as error:
        parser.error(str(error))
    if not args.execute:
        print("Inputs verified; no model loaded, no GPU execution")
        return
    execute(plan)


if __name__ == "__main__":
    main()
