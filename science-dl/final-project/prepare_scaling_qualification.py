"""Freeze task, shape and exposure inputs for the shared scaling qualification worker.

Preparation tokenizes only frozen fitting/selection roles and writes immutable
references for three-update fit/recovery checks on two tasks, three methods and
two microbatches per GPU class. Final execution plans require the independently
accepted numerical artifact. Optimization, scoring, checkpoints, device leases
and execution remain in supervised_campaign; this file launches no GPU work.
"""

import argparse
import json
import subprocess
from importlib.metadata import distribution
from pathlib import Path

from gate_data import AnswerOnlyCollator
from gate_evaluation import content_digest, file_digest
from gate_training import RunConfig
from model_spec import load_spec
from qwen_gates import load_tokenizer
from supervised_campaign import (
    configure_model_plan,
    expected_exposure,
    make_plan,
    qualification_selection,
    snapshot_sources,
    write_json,
)
from supervised_tasks import TASKS, checked, load_contract, task_data

METHODS = ("independent", "cutoff", "lora")


def qualification_shape_inputs(settings):
    """Separate audited campaign coverage from the padded memory probe."""
    fixtures = settings["fixtures"]
    limit = fixtures["tokenization"]["max_length"]
    supported = settings["max_supported_length"]
    padded = settings.get("padding_stress_length", supported)
    if (
        type(supported) is not int
        or type(padded) is not int
        or not fixtures["longest_shape"]["tokens"] <= supported <= padded <= limit
    ):
        raise ValueError("Shape lengths must cover actual rows within the tokenizer limit")
    audit_ref = settings.get("sequence_length_audit")
    if supported < limit and audit_ref is None:
        raise ValueError("Reduced campaign support requires a bound sequence-length audit")
    if audit_ref is not None:
        audit = json.loads(checked(audit_ref).read_text())
        spec = load_spec(checked(settings["model_spec"]))
        if (
            audit["model_identity_sha256"] != spec["identity_sha256"]
            or audit["contract"] != settings["contract"]
            or max(audit["maximum"]["tokens"], audit["supervised_maximum"]) > supported
        ):
            raise ValueError("Sequence-length audit exceeds support or binds different inputs")
    return {
        "representative": fixtures["representative_shapes"],
        "longest_observed": fixtures["longest_shape"],
        "padded": fixtures["longest_shape"] | {"padded_length": padded},
    }


def reference(path):
    return {"path": str(Path(path).resolve()), "sha256": file_digest(path)}


def fixture_inputs(manifest, pools, tokenizer, declaration):
    """Bind full fitting coverage, declared selection groups and actual update order."""
    if declaration["assessment_access"] or declaration["effective_batch"] != 128:
        raise ValueError("Qualification requires fitting/selection only and effective batch 128")
    entries = {entry["task"]: entry for entry in declaration["tasks"]}
    if set(entries) != set(TASKS) or declaration["actual_update_tasks"] != ["counterfact", "fever"]:
        raise ValueError("Expected eight frozen adapters and the declared QA/classification tasks")
    collator = AnswerOnlyCollator(tokenizer)
    audit, shapes, exposure = {}, {}, {}
    longest = None
    for task in TASKS:
        fitting = task_data(manifest, pools, task, "fitting")
        selection = qualification_selection(
            task_data(manifest, pools, task, "selection_validation"), 4
        )
        entry = entries[task]
        if (
            selection.identity["qualification_groups"] != entry["selection_group_ids"]
            or [r["example_id"] for r in selection.evaluation] != entry["selection_example_ids"]
            or [r["example_id"] for r in fitting.supervised[:2]]
            != entry["first_fitting_example_ids"]
        ):
            raise ValueError("Declared fitting/selection membership changed")
        tokens, maximum, target_tokens = 0, 0, 0
        for row in fitting.supervised:
            prompt, answer, _ = collator.encode(row)
            length = len(prompt) + len(answer)
            tokens += length
            target_tokens += len(answer)
            maximum = max(maximum, length)
            record = {
                "task": task,
                "example_id": row["example_id"],
                "row_sha256": content_digest(row),
                "tokens": length,
            }
            if longest is None or length > longest["tokens"]:
                longest = record
        first = fitting.supervised[0]
        shapes[task] = {
            "task": task,
            "example_id": first["example_id"],
            "row_sha256": content_digest(first),
        }
        audit[task] = {
            "fitting_rows": len(fitting.supervised),
            "ordered_fitting_ids_sha256": content_digest(
                [r["example_id"] for r in fitting.supervised]
            ),
            "actual_input_tokens": tokens,
            "target_tokens": target_tokens,
            "longest_tokens": maximum,
            "truncation": "reject; no rows excluded",
            "selection": selection.identity,
        }
        if task in declaration["actual_update_tasks"]:
            config = RunConfig(11, 13, 17, 0.3, "cosine", 1, 128, 3)
            actual = expected_exposure(fitting.supervised, collator, config, 3)
            exposure[task] = actual | {"ordered_ids_sha256": content_digest(actual["ids"])}
    return {
        "tokenization": collator.tokenization_metadata(),
        "audit": audit,
        "representative_shapes": shapes,
        "longest_shape": longest,
        "training_exposure": exposure,
    }


def prepare(args):
    """Prepare all available inputs; leave numerical acceptance as an explicit gate."""
    spec = load_spec(args.model_spec)
    declaration = json.loads(args.fixtures.read_text())
    manifest, pools = load_contract(checked(declaration["contract"]))
    tokenizer = load_tokenizer(spec=spec)
    fixtures = fixture_inputs(manifest, pools, tokenizer, declaration)
    args.output.mkdir(parents=True, exist_ok=False)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source = snapshot_sources(args.output / "sources" / head, head)
    settings = {
        "schema_version": 1,
        "state": "CPU prepared; numerical acceptance and exact launch review required",
        "source_head": head,
        "source_snapshot": source,
        "model_spec": reference(args.model_spec),
        "model": spec["model"],
        "contract": declaration["contract"],
        "fixture_declaration": reference(args.fixtures),
        "factors_root": str(args.model_spec.parent.resolve()),
        "runtime": str(args.runtime.resolve()),
        "artifact_root": str(args.output.resolve()),
        "lease_root": str(args.lease_root.resolve()),
        "devices": json.loads(args.devices.read_text()),
        "microbatches": [1, 2],
        "methods": list(METHODS),
        "update_tasks": declaration["actual_update_tasks"],
        "steps_per_job": 3,
        "recovery_steps_per_job": 1,
        "effective_batch": 128,
        "qualification_jobs": 24,
        "fitting_optimizer_steps": 72,
        "recovery_optimizer_steps": 24,
        "max_supported_length": args.supported_length,
        "originals_on_cpu": True,
        "required_numerical_acceptance": str(
            args.model_spec.parent.resolve() / "scientific-numerical-acceptance-v2.json"
        ),
        "fixtures": fixtures,
    }
    if args.padding_stress_length is not None:
        settings["padding_stress_length"] = args.padding_stress_length
    if args.sequence_length_audit is not None:
        settings["sequence_length_audit"] = reference(args.sequence_length_audit)
    qualification_shape_inputs(settings)
    if len(settings["devices"]) != 2 or {d["model"] for d in settings["devices"]} != {
        "RTX 3090",
        "RTX 4090",
    }:
        raise ValueError("Declare one proposed HOST+UUID for each GPU class")
    settings["identity_sha256"] = content_digest(settings)
    write_json(args.output / "settings.json", settings)
    print(json.dumps({"settings": reference(args.output / "settings.json")}))


def freeze(settings_path, acceptance_path):
    """Create exact existing-worker plans after the numerical artifact is accepted."""
    settings = json.loads(Path(settings_path).read_text())
    identity = settings.pop("identity_sha256")
    if content_digest(settings) != identity:
        raise ValueError("Qualification settings changed")
    spec = load_spec(checked(settings["model_spec"]))
    checked(settings["fixture_declaration"])
    checked(settings["source_snapshot"])
    if Path(acceptance_path).resolve() != Path(settings["required_numerical_acceptance"]):
        raise ValueError("Unexpected scientific numerical acceptance path")
    acceptance = json.loads(Path(acceptance_path).read_text())
    if not acceptance["accepted_roundoff"] or acceptance["factor_sources"] != spec["factors"]:
        raise ValueError("Required original-factor scientific acceptance remains unresolved")
    shapes = qualification_shape_inputs(settings)
    from lora_campaign import runtime_manifest

    manifest, _ = load_contract(checked(settings["contract"]))
    core_site = Path(distribution("torch").locate_file("")).resolve()
    runtime = runtime_manifest(core_site.parents[2])
    runtime["execution_runtime"] = settings["runtime"]
    runtime["resolved_torch_site_packages"] = str(core_site)
    plans = []
    for device in settings["devices"]:
        for micro in settings["microbatches"]:
            root = (
                Path(settings["artifact_root"])
                / f"{device['model'].replace(' ', '').lower()}-micro{micro}"
            )
            if root.exists():
                raise FileExistsError(root)
            base = make_plan(
                manifest,
                contract=settings["contract"]["path"],
                factors=settings["factors_root"],
                artifact_root=root,
                source_head=settings["source_head"],
                runtime=settings["runtime"],
            )
            execution = {
                "stage": "qualify",
                "devices": [device],
                "originals_on_cpu": True,
                "lease_root": settings["lease_root"],
                "jobs": [
                    {
                        "task": task,
                        "formulation": family,
                        "microbatch_size": micro,
                        "evaluation_batch": 1,
                        "learning_rates": [0.0003 if family == "lora" else 0.3],
                        "device_index": 0,
                        "resource_requirements": {
                            "dtype": "float32",
                            "attention": "eager",
                            "device_memory_gib": 24,
                        },
                    }
                    for task in TASKS
                    for family in METHODS
                ],
            }
            plan = configure_model_plan(base, settings["model_spec"]["path"], execution)
            plan.pop("identity_sha256")
            plan["jobs"] = [j for j in plan["jobs"] if j["task"] in settings["update_tasks"]]
            for job in plan["jobs"]:
                job.update(
                    fitting_diagnostic_limit=32,
                    qualification_training=settings["fixtures"]["training_exposure"][job["task"]],
                    qualification_shapes={
                        "representative": shapes["representative"][job["task"]],
                        "longest_observed": shapes["longest_observed"],
                        f"supported_{shapes['padded']['padded_length']}": shapes["padded"],
                    },
                    campaign_supported_length=settings["max_supported_length"],
                )
            runtime_path = root / "runtime.json"
            write_json(runtime_path, runtime)
            plan.update(
                source_snapshot=settings["source_snapshot"],
                configuration_generator=reference(__file__),
                runtime_manifest=reference(runtime_path),
                qualification_settings=reference(settings_path),
                fixture_declaration=settings["fixture_declaration"],
                wandb_mode="disabled",
                model_cache=str(Path(spec["files"][0]["path"]).parents[4]),
            )
            plan["identity_sha256"] = content_digest(plan)
            write_json(root / "plan.json", plan)
            write_json(
                root / "queue.json",
                {
                    "plan": plan["identity_sha256"],
                    "jobs": {
                        j["id"]: {"status": "queued", "device": j["device"], "output": j["output"]}
                        for j in plan["jobs"]
                    },
                },
            )
            plans.append(
                reference(root / "plan.json") | {"identity_sha256": plan["identity_sha256"]}
            )
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ("model-spec", "fixtures", "devices", "runtime", "lease-root", "output"):
        prep.add_argument("--" + name, type=Path, required=True)
    prep.add_argument("--supported-length", type=int, default=2048)
    prep.add_argument("--padding-stress-length", type=int)
    prep.add_argument("--sequence-length-audit", type=Path)
    final = commands.add_parser("freeze")
    final.add_argument("--settings", type=Path, required=True)
    final.add_argument("--acceptance", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        print(json.dumps(freeze(args.settings, args.acceptance)))


if __name__ == "__main__":
    main()
