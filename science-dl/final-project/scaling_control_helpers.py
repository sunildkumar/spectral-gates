"""Run immutable, zero-update model controls through existing Qwen/task helpers.

Source, reconstructed dense, full spectral and maintained PEFT forms execute
sequentially. Replaced source matrices and cached original factors stay on CPU,
so a 4B control never retains several execution forms on the GPU. This module
owns orchestration, provenance and comparisons; encoding, loss, scoring, spectral
gates and LoRA remain the maintained project implementations.
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn

import lora_adapters as la
import qwen_gates as qg
from gate_data import AnswerOnlyCollator, answer_loss
from prepare_scaling_models import content_digest, digest_file, gate_settings, write_json
from qwen_recovery import frozen_digest
from supervised_tasks import TASKS, TaskData, evaluate_task, task_data

FORMS = (
    "source",
    "source_repeat",
    "dense_svd",
    "factorized_open",
    "independent_near_open",
    "cutoff_near_open",
    "lora_zero",
)


def collator_for(tokenizer, spec, *, require_metadata=False):
    """Use the shared encoder and bind audits to the actual checkpoint revision."""
    options = {"revision": spec["tokenizer"]["revision"], "max_length": 2048}
    if "model_name" in inspect.signature(AnswerOnlyCollator).parameters:
        options["model_name"] = spec["tokenizer"]["name"]
    collator = AnswerOnlyCollator(tokenizer, **options)
    metadata = collator.tokenization_metadata()
    if require_metadata and (
        metadata["model"] != spec["tokenizer"]["name"]
        or metadata["tokenizer_revision"] != spec["tokenizer"]["revision"]
    ):
        raise ValueError("Shared collator must record the actual model/tokenizer identity")
    return collator


def resolve_fixture_bundle(spec, numerical, declaration, manifest, pools):
    """Resolve only the declared fitting rows and complete selection groups."""
    if numerical["role"] != "fitting" or numerical["contract"] != declaration["contract"]:
        raise ValueError("Fitting/selection fixture contract mismatch")
    if manifest["identity_sha256"] != declaration["contract"]["identity_sha256"]:
        raise ValueError("Fixture data contract identity changed")
    if [entry["task"] for entry in declaration["tasks"]] != list(TASKS):
        raise ValueError("Expected every task once in frozen task order")
    known = {}
    tasks = {}
    for entry in declaration["tasks"]:
        task = entry["task"]
        fitting = task_data(manifest, pools, task, "fitting")
        selection = task_data(manifest, pools, task, "selection_validation")
        for row in fitting.supervised:
            if row["example_id"] in known and known[row["example_id"]] != row:
                raise ValueError("Ambiguous fitting fixture identity")
            known[row["example_id"]] = row
        groups = entry["selection_group_ids"]
        if len(groups) != len(set(groups)) or not groups:
            raise ValueError("Invalid declared selection groups")
        evaluation = [row for row in selection.evaluation if row["group_id"] in groups]
        supervised = [row for row in selection.supervised if row["group_id"] in groups]
        if (
            [row["example_id"] for row in evaluation] != entry["selection_example_ids"]
            or list(dict.fromkeys(row["group_id"] for row in evaluation)) != groups
            or not supervised
        ):
            raise ValueError("Selection fixture rows/groups changed or are incomplete")
        subset = replace(
            selection,
            supervised=supervised,
            evaluation=evaluation,
            identity=selection.identity
            | {
                "control_parent_identity_sha256": content_digest(selection.identity),
                "control_groups": groups,
                "control_supervised_ids_sha256": content_digest(
                    [row["example_id"] for row in supervised]
                ),
                "control_evaluation_ids_sha256": content_digest(
                    [row["example_id"] for row in evaluation]
                ),
            },
        )
        tasks[task] = asdict(subset)
    examples = numerical["examples"]
    if not examples or len({row["example_id"] for row in examples}) != len(examples):
        raise ValueError("Missing or duplicated numerical fitting rows")
    if any(known.get(row["example_id"]) != row for row in examples):
        raise ValueError("Numerical fixture is not an exact frozen fitting row")
    bundle = {
        "schema_version": 1,
        "model": spec["model"],
        "model_identity_sha256": spec["identity_sha256"],
        "contract": declaration["contract"],
        "numerical_examples": examples,
        "tasks": tasks,
        "forms": list(FORMS),
        "optimizer_steps": 0,
        "information_access": "declared fitting rows and selection-validation groups only",
    }
    bundle["identity_sha256"] = content_digest(bundle)
    return bundle


def validate_bundle(bundle, spec):
    content = {key: value for key, value in bundle.items() if key != "identity_sha256"}
    if (
        bundle.get("schema_version") != 1
        or content_digest(content) != bundle["identity_sha256"]
        or bundle["model"] != spec["model"]
        or bundle["model_identity_sha256"] != spec["identity_sha256"]
        or bundle["forms"] != list(FORMS)
        or bundle["optimizer_steps"] != 0
        or list(bundle["tasks"]) != list(TASKS)
        or not bundle["numerical_examples"]
    ):
        raise ValueError("Frozen control bundle identity/coverage mismatch")
    for task in TASKS:
        data = bundle["tasks"][task]
        if (
            data["task"] != task
            or data["role"] != "selection_validation"
            or not data["supervised"]
            or not data["evaluation"]
        ):
            raise ValueError("Control scorer must use the declared selection role")


def numerical_batches(collator, examples):
    rows = [[example] for example in examples]
    if len(examples) > 1:
        rows.append(examples)
    batches = [collator(part) for part in rows]
    for batch in batches:
        if not all(length > 0 for length in batch["answer_lengths"]) or int(
            batch["labels"].ne(-100).sum()
        ) != sum(batch["answer_lengths"]):
            raise ValueError("Target mask/count disagreement")
        for index, (prompt, target) in enumerate(
            zip(batch["prompt_lengths"], batch["answer_lengths"], strict=True)
        ):
            labels, mask = batch["labels"][index], batch["attention_mask"][index]
            if (
                not bool(labels[:prompt].eq(-100).all())
                or not bool(labels[prompt : prompt + target].ne(-100).all())
                or not bool(labels[prompt + target :].eq(-100).all())
                or not bool(mask[: prompt + target].eq(1).all())
                or not bool(mask[prompt + target :].eq(0).all())
            ):
                raise ValueError("Prompt/target/padding position mask changed")
    return batches


def audit_records(collator, bundle, spec):
    """Retain exact encodings without reimplementing token boundaries or scores."""
    for task, payload in bundle["tasks"].items():
        data = TaskData(**payload)
        continuations = [("supervised", row) for row in data.supervised]
        for row in data.evaluation:
            if "answer" in row:
                continuations.append(("scorer", row))
            else:
                continuations.extend(
                    (
                        "scorer-candidate",
                        row
                        | {
                            "example_id": f"{row['example_id']}:{index}",
                            "answer": answer,
                        },
                    )
                    for index, answer in enumerate(row["candidates"])
                )
        for role, row in continuations:
            prompt, answer, boundary = collator.encode(row)
            if role == "scorer" and data.protocol["kind"] == "generation":
                context = min(
                    collator.max_length,
                    spec.get("config", {}).get("max_position_embeddings", collator.max_length),
                )
                if len(prompt) + data.protocol["max_new_tokens"] > context:
                    raise ValueError("Declared generation fixture exceeds the original context")
            yield {
                "task": task,
                "role": role,
                "model": spec["tokenizer"],
                "example_id": row["example_id"],
                "group_id": row["group_id"],
                "input_ids": prompt + answer,
                "labels": [-100] * len(prompt) + answer,
                "prompt_tokens": len(prompt),
                "target_tokens": len(answer),
                "boundary": boundary,
                "truncation": "reject",
            }


def load_artifacts(model, spec):
    """Validate original checkpoints with the maintained loader and cache on CPU."""
    artifacts = {}
    for target in spec["targets"]:
        path = target["module_path"]
        reference = spec["factors"][path]
        if digest_file(reference["path"]) != reference["sha256"]:
            raise ValueError(f"Original factor file changed: {path}")
        checkpoint = torch.load(reference["path"], map_location="cpu", weights_only=True)
        handle = qg.load_gates(model, checkpoint, expected_revision=spec["model"]["revision"])
        try:
            if handle.module_paths != [path]:
                raise ValueError("Factor file must select exactly its declared target")
            artifact = handle.factor_artifacts()[path]
            provenance = artifact["provenance"]
            if provenance["spectrum_scale"] != 1 or provenance.get("diagnostic_only", False):
                raise ValueError("Only immutable original unscaled factors are permitted")
            if artifact["state_dict"]["s"].numel() != target["rank"]:
                raise ValueError("Original factor spectral dimension mismatch")
            artifacts[path] = artifact
        finally:
            handle.restore()
    return artifacts


def artifacts_unchanged(artifacts):
    return all(
        qg._factor_digests(artifact["state_dict"]) == artifact["provenance"]["factor_sha256"]
        for artifact in artifacts.values()
    )


@contextmanager
def installed_form(model, spec, artifacts, form, *, test_shapes=False, materialize_device="cpu"):
    """Keep source originals on CPU and restore before entering the next form."""
    if form not in FORMS:
        raise ValueError("Unknown control form")
    if any(t.device.type != "cpu" for t in model.parameters()):
        raise ValueError("Install each control on CPU before moving its execution model")
    handle, originals = None, {}
    try:
        if form == "dense_svd":
            for target in spec["targets"]:
                path = target["module_path"]
                original = model.get_submodule(path)
                state = artifacts[path]["state_dict"]
                left, spectrum, right = (
                    state[key].to(materialize_device) for key in ("U", "s", "Vh")
                )
                # Match the execution-device dense-SVD diagnostic with only one
                # matrix's scratch tensors, never another full GPU model form.
                with torch.no_grad():
                    weight = ((left * spectrum) @ right).cpu()
                del left, spectrum, right
                module = nn.Linear(
                    original.in_features,
                    original.out_features,
                    bias=original.bias is not None,
                    device="meta",
                )
                module.weight = nn.Parameter(weight, requires_grad=False)
                if original.bias is not None:
                    module.bias = nn.Parameter(state["bias"].clone(), requires_grad=False)
                originals[path] = original
                qg._replace_module(model, path, module)
        elif form in ("factorized_open", "independent_near_open", "cutoff_near_open"):
            family = "cutoff" if form == "cutoff_near_open" else "independent"
            targets = [
                qg.GateTarget(
                    int(target["module_path"].split(".")[2]),
                    target["module_path"].split(".")[-1],
                    family,
                    **gate_settings(target["rank"], family),
                )
                for target in spec["targets"]
            ]
            handle = qg.apply_gates(
                model,
                targets,
                model_revision=spec["model"]["revision"],
                factor_artifacts=artifacts,
            )
        elif form == "lora_zero":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(11)
                if "spec" in inspect.signature(la.install_lora).parameters:
                    handle = la.install_lora(
                        model, spec=spec, require_pinned_shapes=not test_shapes
                    )
                else:
                    if spec["model"]["name"] != qg.MODEL:
                        raise ValueError(
                            "Larger LoRA controls require the reviewed generalized API"
                        )
                    handle = la.install_lora(model, require_pinned_shapes=not test_shapes)
        with ExitStack() as stack:
            if form == "factorized_open":
                for module in handle.gated_modules().values():
                    stack.enter_context(module.all_open())
            yield handle, originals
    finally:
        # Restore source references only after the entire installed form is off GPU.
        model.to("cpu")
        if handle is not None:
            handle.restore()
        for path, original in originals.items():
            qg._replace_module(model, path, original)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def adapter_digest(handle):
    values = (
        {}
        if handle is None
        else {name: qg._digest(parameter) for name, parameter in handle.gate_parameters()}
    )
    return content_digest(values)


@torch.no_grad()
def adaptation_checks(model, handle, form, spec):
    parameters = [] if handle is None else handle.gate_parameters()
    expected = {id(parameter) for _, parameter in parameters}
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    count = sum(parameter.numel() for _, parameter in parameters)
    expected_count = (
        sum(sum(target["shape"]) for target in spec["targets"])
        if form == "lora_zero"
        else len(spec["targets"])
        if form == "cutoff_near_open"
        else sum(target["rank"] for target in spec["targets"])
        if handle is not None
        else 0
    )
    report = {
        "trainable_parameters": count,
        "expected_trainable_parameters": expected_count,
        "adapter_only_trainability": actual == expected,
        "no_gradients_created": all(parameter.grad is None for parameter in model.parameters()),
        "finite_adapters": all(bool(parameter.isfinite().all()) for _, parameter in parameters),
        "target_paths": [] if handle is None else handle.module_paths,
        "initialization_seed": 11,
    }
    if handle is not None and handle.module_paths != [
        target["module_path"] for target in spec["targets"]
    ]:
        raise ValueError("Control adaptation target coverage changed")
    if form == "lora_zero":
        b = [parameter for name, parameter in parameters if ".lora_B." in name]
        report["all_B_exact_zero"] = len(b) == len(spec["targets"]) and all(
            int(torch.count_nonzero(parameter)) == 0 for parameter in b
        )
    elif handle is not None:
        report["gate_profiles"] = {
            path: {
                "components": module.s.numel(),
                "min": float(module.gates.min()),
                "max": float(module.gates.max()),
                "first": float(module.gates[0]),
                "last": float(module.gates[-1]),
                "sha256": qg._digest(module.gates),
            }
            for path, module in handle.gated_modules().items()
        }
        report["attenuation_only"] = all(
            math.isfinite(profile["min"]) and 0 <= profile["min"] <= profile["max"] <= 1
            for profile in report["gate_profiles"].values()
        )
        profile_checks = []
        for path, module in handle.gated_modules().items():
            profile = report["gate_profiles"][path]
            if form == "factorized_open":
                profile_checks.append(profile["min"] == profile["max"] == 1)
            elif form == "independent_near_open":
                profile_checks.append(
                    abs(profile["min"] - 0.99) < 1e-6 and abs(profile["max"] - 0.99) < 1e-6
                )
            else:
                profile["temperature"] = float(module.temperature)
                profile["temperature_fraction"] = float(module.temperature) / module.s.numel()
                profile_checks.append(
                    abs(profile["last"] - 0.99) < 1e-6
                    and profile["temperature_fraction"] == 32 / 1024
                )
        report["initialization_profile_passed"] = all(profile_checks)
    report["passed"] = (
        count == expected_count
        and actual == expected
        and report["no_gradients_created"]
        and report["finite_adapters"]
        and report.get("all_B_exact_zero", True)
        and report.get("attenuation_only", True)
        and report.get("initialization_profile_passed", True)
    )
    return report


@torch.no_grad()
def capture_numerics(model, batches, paths, device):
    captures = []
    for batch in batches:
        live = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        logits, layers = qg._run_model(model, live["input_ids"], live["attention_mask"], paths)
        loss = answer_loss(logits, live)
        captures.append(
            {
                "example_ids": list(batch["example_ids"]),
                "input_ids": batch["input_ids"].cpu(),
                "attention_mask": batch["attention_mask"].cpu(),
                "labels": batch["labels"].cpu(),
                "answer_lengths": list(batch["answer_lengths"]),
                "logits": logits.cpu().clone(),
                "layers": {path: values.cpu().clone() for path, values in layers.items()},
                "answer_nll": loss["per_example_sum"].cpu().tolist(),
                "answer_tokens": loss["answer_lengths"].cpu().tolist(),
            }
        )
        captures[-1]["finite"] = all(
            bool(value.isfinite().all())
            for value in (captures[-1]["logits"], *captures[-1]["layers"].values())
        ) and all(math.isfinite(value) for value in captures[-1]["answer_nll"])
        del logits, layers, loss, live
    return captures


def compare_numerics(actual, reference):
    """Apply maintained strict comparisons while retaining token and loss effects."""
    if len(actual) != len(reference):
        raise ValueError("Numerical batch coverage changed")
    comparisons = []
    for observed, expected in zip(actual, reference, strict=True):
        for key in ("example_ids", "answer_lengths", "answer_tokens"):
            if observed[key] != expected[key]:
                raise ValueError(f"Numerical fixture/count mismatch: {key}")
        for key in ("input_ids", "attention_mask", "labels"):
            if not torch.equal(observed[key], expected[key]):
                raise ValueError(f"Numerical encoding/mask mismatch: {key}")
        mask = expected["attention_mask"]
        pairs = [("logits", observed["logits"], expected["logits"])] + [
            (path, observed["layers"][path], tensor) for path, tensor in expected["layers"].items()
        ]
        row = {
            "example_ids": expected["example_ids"],
            "answer_tokens": expected["answer_tokens"],
            "answer_nll_difference": [
                a - b for a, b in zip(observed["answer_nll"], expected["answer_nll"], strict=True)
            ],
            "max_token_mean_CE_difference": max(
                abs(a - b) / tokens
                for a, b, tokens in zip(
                    observed["answer_nll"],
                    expected["answer_nll"],
                    expected["answer_tokens"],
                    strict=True,
                )
            ),
            "outputs": {
                name: {
                    "valid_tokens": qg._output_comparison(a, b, mask),
                    "all_positions": qg._output_comparison(a, b, None),
                    "exact_all_positions": torch.equal(a, b),
                }
                for name, a, b in pairs
            },
            "valid_token_argmax_changes": int(
                (
                    (observed["logits"].argmax(-1) != expected["logits"].argmax(-1)) & mask.bool()
                ).sum()
            ),
        }
        comparisons.append(row)
    return comparisons


def compare_scores(actual, reference):
    """Compare scorer outputs without recomputing any task's metric."""
    if list(actual) != list(reference):
        raise ValueError("Task coverage changed")
    comparison = {}
    for task in reference:
        rows, base = actual[task]["rows"], reference[task]["rows"]
        if [r["example_id"] for r in rows] != [r["example_id"] for r in base]:
            raise ValueError("Task scorer row coverage changed")
        paired = []
        for row, previous in zip(rows, base, strict=True):
            for key in ("group_id", "answer_tokens", "candidate_tokens", "boundary_encoding"):
                if row.get(key) != previous.get(key):
                    raise ValueError(f"Task scorer counts/group/boundary changed: {task}/{key}")
            key = "completion" if "completion" in previous else "prediction_index"
            paired.append(
                {
                    "example_id": row["example_id"],
                    "group_id": row["group_id"],
                    "prediction_equal": row[key] == previous[key],
                    "primary_score_difference": row["primary_score"] - previous["primary_score"],
                    "token_mean_CE_difference": (row["answer_nll"] - previous["answer_nll"])
                    / row["answer_tokens"],
                    "candidate_logprob_differences": [
                        a - b
                        for a, b in zip(
                            row.get("candidate_logprobs", []),
                            previous.get("candidate_logprobs", []),
                            strict=True,
                        )
                    ],
                }
            )
        comparison[task] = {
            "rows": paired,
            "selection_ce_difference": actual[task]["metrics"]["selection_ce"]
            - reference[task]["metrics"]["selection_ce"],
            "primary_score_difference": actual[task]["metrics"]["primary_score"]
            - reference[task]["metrics"]["primary_score"],
            "exact_scores": actual[task] == reference[task],
        }
    return comparison


def comparison_checks(numerics, tasks, *, exact=False, relative_limit=1e-4):
    """Retain strict flags and predeclared floor criteria as separate decisions."""
    if not numerics or set(tasks) != set(TASKS):
        raise ValueError("Incomplete numerical/task comparison coverage")
    outputs = [v for case in numerics for v in case["outputs"].values()]
    paired = [row for task in tasks.values() for row in task["rows"]]
    if not outputs or not paired or any(not task["rows"] for task in tasks.values()):
        raise ValueError("Empty control comparison")
    return {
        "finite_loss_and_score_effects": all(
            math.isfinite(case["max_token_mean_CE_difference"]) for case in numerics
        )
        and all(
            math.isfinite(row[key])
            for row in paired
            for key in ("token_mean_CE_difference", "primary_score_difference")
        )
        and all(math.isfinite(task["selection_ce_difference"]) for task in tasks.values()),
        "strict_all_valid_outputs": all(v["valid_tokens"]["passed"] for v in outputs),
        "strict_all_positions_outputs": all(v["all_positions"]["passed"] for v in outputs),
        "exact_all_positions_outputs": all(v["exact_all_positions"] for v in outputs),
        "valid_output_relative_floor": all(
            v["valid_tokens"]["relative_error"] < relative_limit for v in outputs
        ),
        "answer_CE_floor": all(case["max_token_mean_CE_difference"] < 1e-4 for case in numerics),
        "all_task_predictions_equal": all(row["prediction_equal"] for row in paired),
        "all_task_CE_floor": all(abs(row["token_mean_CE_difference"]) < 1e-4 for row in paired)
        and all(abs(task["selection_ce_difference"]) < 1e-4 for task in tasks.values()),
        "all_task_primary_floor": all(
            abs(row["primary_score_difference"]) < 1e-4 for row in paired
        ),
        "exact_all_task_scores": all(task["exact_scores"] for task in tasks.values()),
        "expected_exact_identity": exact,
    }


def candidate_passed(checks):
    required = (
        ("exact_all_positions_outputs", "exact_all_task_scores")
        if checks["expected_exact_identity"]
        else (
            "valid_output_relative_floor",
            "answer_CE_floor",
            "all_task_predictions_equal",
            "all_task_CE_floor",
            "all_task_primary_floor",
        )
    )
    return checks["finite_loss_and_score_effects"] and all(checks[name] for name in required)


def comparison_can_continue(checks, *, collect_ce_violations=False):
    """Collect CE-floor failures only; retain false criteria and all hard stops."""
    if candidate_passed(checks):
        return True
    if not collect_ce_violations or checks["expected_exact_identity"]:
        return False
    return all(
        checks[name]
        for name in (
            "finite_loss_and_score_effects",
            "valid_output_relative_floor",
            "all_task_predictions_equal",
            "all_task_primary_floor",
        )
    )


def run_control_forms(
    model,
    tokenizer,
    spec,
    artifacts,
    bundle,
    output,
    *,
    device="cpu",
    forms=FORMS,
    test_shapes=False,
    declaration=None,
    collect_ce_violations=False,
):
    """Execute phased forms and retain zero-update evidence for independent review."""
    validate_bundle(bundle, spec)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if declaration is not None:
        write_json(output / "run-declaration.json", declaration)
    collator = collator_for(tokenizer, spec, require_metadata=not test_shapes)
    batches = numerical_batches(collator, bundle["numerical_examples"])
    torch.save(batches, output / "numerical-batches.pt")
    with (output / "token-audit.jsonl").open("x") as stream:
        for row in audit_records(collator, bundle, spec):
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    paths = [target["module_path"] for target in spec["targets"]]
    model.to("cpu").eval().requires_grad_(False)
    original_backbone = la.backbone_digest(model)
    reports, score_results, captures, comparison_results = {}, {}, {}, {}
    for form in forms:
        destination = output / form
        destination.mkdir(exist_ok=False)
        started = time.perf_counter()
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        with installed_form(
            model, spec, artifacts, form, test_shapes=test_shapes, materialize_device=device
        ) as installed:
            handle, dense_originals = installed
            before = frozen_digest(model)
            before_adapter = adapter_digest(handle)
            model.to(device).eval()
            adaptation = adaptation_checks(model, handle, form, spec)
            if not adaptation["passed"]:
                raise ValueError(f"Invalid control adaptation: {form}")
            references = dense_originals
            if handle is not None and hasattr(handle, "gated_modules"):
                references = handle.originals
            residency = {
                "unused_originals_cpu": all(
                    t.device.type == "cpu"
                    for module in references.values()
                    for t in (*module.parameters(), *module.buffers())
                ),
                "cached_original_factors_cpu": all(
                    t.device.type == "cpu"
                    for artifact in artifacts.values()
                    for t in artifact["state_dict"].values()
                    if t is not None
                ),
                "execution_model_tensor_bytes": sum(
                    t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers())
                ),
                "unused_original_tensor_bytes": sum(
                    t.numel() * t.element_size()
                    for module in references.values()
                    for t in (*module.parameters(), *module.buffers())
                ),
            }
            if (
                not residency["unused_originals_cpu"]
                or not residency["cached_original_factors_cpu"]
            ):
                raise ValueError("Reference/factor cache residency changed")
            captures[form] = capture_numerics(model, batches, paths, device)
            torch.save(captures[form], destination / "numerical-outputs.pt")
            finite = all(case["finite"] for case in captures[form])
            write_json(destination / "finite-check.json", {"finite_outputs_and_losses": finite})
            if not finite:
                raise ValueError(f"Nonfinite outputs retained for review: {form}")
            score_results[form] = {}
            with (destination / "task-rows.jsonl").open("x") as stream:
                for task in TASKS:
                    data = TaskData(**bundle["tasks"][task])
                    result = evaluate_task(model, tokenizer, data, batch_size=1)
                    score_results[form][task] = result
                    for row in result["rows"]:
                        stream.write(
                            json.dumps(
                                {"task": task, **row}, allow_nan=False, separators=(",", ":")
                            )
                            + "\n"
                        )
            write_json(
                destination / "task-results.json",
                {
                    task: {key: value for key, value in result.items() if key != "rows"}
                    for task, result in score_results[form].items()
                },
            )
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            reports[form] = {
                "adaptation": adaptation,
                "residency": residency,
                "installed_frozen_unchanged": before == frozen_digest(model),
                "adapter_state_unchanged": before_adapter == adapter_digest(handle),
                "no_gradients_created": all(p.grad is None for p in model.parameters()),
                "optimizer_steps": 0,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated()
                if str(device).startswith("cuda")
                else None,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved()
                if str(device).startswith("cuda")
                else None,
            }
        del handle, dense_originals, installed, references
        reports[form]["execution_tensors_restored_to_cpu"] = all(
            tensor.device.type == "cpu" for tensor in (*model.parameters(), *model.buffers())
        )
        reports[form]["source_backbone_restored_unchanged"] = (
            original_backbone == la.backbone_digest(model)
        )
        reports[form]["elapsed_seconds"] = time.perf_counter() - started
        reports[form]["numerical_output_sha256"] = digest_file(destination / "numerical-outputs.pt")
        write_json(destination / "state-and-cost.json", reports[form])
        if not all(
            reports[form][key]
            for key in (
                "installed_frozen_unchanged",
                "adapter_state_unchanged",
                "no_gradients_created",
                "source_backbone_restored_unchanged",
                "execution_tensors_restored_to_cpu",
            )
        ):
            raise ValueError(f"Frozen/control state changed: {form}")
        if form != "source" and form not in ("independent_near_open", "cutoff_near_open"):
            if "source" not in captures:
                raise ValueError("Source control must precede identity/reconstruction controls")
            numerical_comparison = compare_numerics(captures[form], captures["source"])
            task_comparison = compare_scores(score_results[form], score_results["source"])
            checks = comparison_checks(
                numerical_comparison,
                task_comparison,
                exact=form in ("source_repeat", "lora_zero"),
            )
            checks["candidate_passed"] = candidate_passed(checks)
            comparison_results[form + "_vs_source"] = checks
            write_json(
                destination / "comparison-versus-source.json",
                {
                    "numerics": numerical_comparison,
                    "tasks": task_comparison,
                    "checks": checks,
                },
            )
            if not comparison_can_continue(checks, collect_ce_violations=collect_ce_violations):
                raise ValueError(f"Required numerical/prediction control failed: {form}")
        if form == "factorized_open":
            if "dense_svd" not in captures:
                raise ValueError("Dense control must precede factorized control")
            numerical_comparison = compare_numerics(captures[form], captures["dense_svd"])
            task_comparison = compare_scores(score_results[form], score_results["dense_svd"])
            checks = comparison_checks(numerical_comparison, task_comparison, relative_limit=1e-5)
            checks["candidate_passed"] = candidate_passed(checks)
            comparison_results["factorized_vs_dense"] = checks
            write_json(
                destination / "comparison-versus-dense.json",
                {
                    "numerics": numerical_comparison,
                    "tasks": task_comparison,
                    "checks": checks,
                },
            )
            if not comparison_can_continue(checks, collect_ce_violations=collect_ce_violations):
                raise ValueError("Required factorized/dense control failed")
        print(
            json.dumps({"form": form, "status": "recorded; scientific review pending"}), flush=True
        )
    comparisons = {}
    if "source" in captures:
        for form in forms:
            comparisons[form] = {
                "versus_source_numerics": compare_numerics(captures[form], captures["source"]),
                "versus_source_tasks": compare_scores(score_results[form], score_results["source"]),
                "expected_role": "intentional initialization effect"
                if "near_open" in form
                else "exact identity"
                if form in ("source", "source_repeat", "lora_zero")
                else "floating-point reconstruction",
            }
        if "dense_svd" in captures and "factorized_open" in captures:
            comparisons["factorized_vs_dense"] = {
                "numerics": compare_numerics(captures["factorized_open"], captures["dense_svd"]),
                "tasks": compare_scores(
                    score_results["factorized_open"], score_results["dense_svd"]
                ),
            }
    unchanged_factors = artifacts_unchanged(artifacts)
    summary = {
        "model_identity_sha256": spec["identity_sha256"],
        "bundle_identity_sha256": bundle["identity_sha256"],
        "forms": reports,
        "comparisons": comparisons,
        "complete_form_coverage": list(forms) == list(FORMS),
        "all_original_cpu_factors_unchanged": unchanged_factors,
        "optimizer_steps": 0,
        "accepted_roundoff": False,
        "collect_ce_violations": collect_ce_violations,
        "original_comparison_checks": comparison_results,
        "roundoff_candidate_checks_passed": (
            list(forms) == list(FORMS)
            and unchanged_factors
            and all(checks["candidate_passed"] for checks in comparison_results.values())
        ),
        "status": "control evidence only; independent/root numerical acceptance required",
    }
    write_json(output / "controls.json", summary)
    if not summary["all_original_cpu_factors_unchanged"]:
        raise ValueError("Cached original factors changed")
    return summary
