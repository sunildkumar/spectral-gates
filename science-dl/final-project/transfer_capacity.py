"""Bind real assessment shapes and measure batch-four transfer capacity.

These helpers extend the existing transfer qualifier. CPU preparation audits the
pinned tokenizer over every destination, keeps complete generation groups, and
selects four real likelihood sequences at the maximum observed padded length.
Scoring stays unchanged. Separate unscored generation calls suppress early EOS
until the declared cap to witness the entire cached decoding horizon; their
outputs are capacity evidence, never assessment metrics.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import torch
from transformers import GenerationConfig

from gate_data import AnswerOnlyCollator
from gate_evaluation import content_digest
from suite_scoring import _likelihoods, padded_inputs
from supervised_tasks import TASKS, checked, evaluate_task
from validation_monitor import preserve_evaluation_state

GENERATION = {"counterfact": 10, "hotpotqa": 15, "wikidataqa": 10}
BATCH = 4
CONTEXT = 2048


def tokenizer_digest(tokenizer):
    return content_digest(json.loads(tokenizer.backend_tokenizer.to_str()))


def whole_groups(data, groups):
    """Keep each complete group, in the explicitly frozen group order."""
    evaluation = [r for g in groups for r in data.evaluation if r["group_id"] == g]
    supervised = [r for g in groups for r in data.supervised if r["group_id"] == g]
    if len(set(groups)) != len(groups) or {r["group_id"] for r in evaluation} != set(groups):
        raise ValueError("Unknown or duplicate capacity group")
    return replace(data, evaluation=evaluation, supervised=supervised)


def likelihood_rows(data):
    """Mirror the existing scorer's candidate and extra supervised CE inputs."""
    for row in data.evaluation:
        if data.protocol["kind"] == "generation":
            yield row
        else:
            for i, answer in enumerate(row["candidates"]):
                yield {
                    "example_id": f"{row['example_id']}:{i}",
                    "question": row["question"],
                    "answer": answer,
                }
    if data.task == "truthfulqa" and data.protocol["kind"] in ("mc1", "mc2"):
        yield from data.supervised


def build_manifest(data, tokenizer):
    """CPU-only audit and deterministic bounded fixture selection; no model calls."""
    if {k for k, d in data.items() if d.protocol["kind"] == "generation"} != set(GENERATION):
        raise ValueError("Expected all three generation protocols")
    collator = AnswerOnlyCollator(tokenizer, max_length=CONTEXT)
    audit, fixtures, longest = {}, {}, []
    for key, dest in data.items():
        lengths = []
        for row in likelihood_rows(dest):
            prompt, target, _ = collator.encode(row)
            n = len(prompt) + len(target)
            lengths.append((row["example_id"], len(prompt), len(target)))
            longest.append((n, key, row))
        audit[key] = {
            "identity": dest.identity,
            "sequence_count": len(lengths),
            "max_teacher_forcing_length": max(p + t for _, p, t in lengths),
            "ordered_lengths_sha256": content_digest(lengths),
        }
        groups = list(dict.fromkeys(r["group_id"] for r in dest.evaluation))
        selected = groups[:1]
        if key in GENERATION:
            cap = dest.protocol["max_new_tokens"]
            if cap != GENERATION[key]:
                raise ValueError("Generation cap changed")
            prompts = {r["example_id"]: len(collator.encode(r)[0]) for r in dest.evaluation}
            maximum = max(prompts.values())
            if maximum + cap > CONTEXT:
                raise ValueError("Generation prompt plus cap exceeds context")
            anchor = next(r for r in dest.evaluation if prompts[r["example_id"]] == maximum)
            selected = [anchor["group_id"]]
            for group in groups:
                fixture = whole_groups(dest, selected)
                first = fixture.evaluation[:BATCH]
                if len(first) == BATCH and len({prompts[r["example_id"]] for r in first}) > 1:
                    break
                if group not in selected:
                    selected.append(group)
            fixture = whole_groups(dest, selected)
            first = fixture.evaluation[:BATCH]
            if (
                len(first) != BATCH
                or len({prompts[r["example_id"]] for r in first}) < 2
                or max(prompts[r["example_id"]] for r in first) != maximum
            ):
                raise ValueError("Need real full4 generation with padding at maximum prompt")
            audit[key].update(
                max_prompt_length=maximum,
                cap=cap,
                prompt_lengths_sha256=content_digest(list(prompts.items())),
            )
        fixture = whole_groups(dest, selected)
        fixtures[key] = {
            "groups": selected,
            "evaluation_ids": [r["example_id"] for r in fixture.evaluation],
            "supervised_ids": [r["example_id"] for r in fixture.supervised],
        }
        if key in GENERATION:
            fixtures[key]["horizon_prompt_lengths"] = [
                len(collator.encode(r)[0]) for r in fixture.evaluation[:BATCH]
            ]
    longest.sort(key=lambda item: (-item[0], item[1], item[2]["example_id"]))
    # Distinct (column, id) preserves real candidate/supervised lineage.
    teacher = [{"column": k, "row": r, "length": n} for n, k, r in longest[:BATCH]]
    if len(teacher) != BATCH:
        raise ValueError("Four real teacher-forcing sequences required")
    manifest = {
        "version": 1,
        "batch_size": BATCH,
        "context": CONTEXT,
        "tokenizer_sha256": tokenizer_digest(tokenizer),
        "audit": audit,
        "fixtures": fixtures,
        "teacher_capacity": teacher,
        "horizon_policy": {
            "capacity_only": True,
            "min_new_tokens": "equal cap",
            "scoring_min_new_tokens": 1,
            "caps": GENERATION,
        },
    }
    manifest["budget_per_model"] = budget(data, manifest)
    manifest["identity_sha256"] = content_digest(manifest)
    return manifest


def budget(data, manifest):
    likelihood, generation, cap_steps, rows = 0, 0, 0, 0
    for key, frozen in manifest["fixtures"].items():
        fixture = whole_groups(data[key], frozen["groups"])
        rows += len(fixture.evaluation)
        if key in GENERATION:
            batches = math.ceil(len(fixture.evaluation) / BATCH)
            generation += batches
            cap_steps += batches * GENERATION[key]
            likelihood += batches
        else:
            likelihood += sum(math.ceil(len(r["candidates"]) / BATCH) for r in fixture.evaluation)
        if fixture.task == "truthfulqa" and fixture.protocol["kind"] in ("mc1", "mc2"):
            likelihood += math.ceil(len(fixture.supervised) / BATCH)
    return {
        "evaluate_task_calls": 2 * len(data),
        "scoring_row_visits": 2 * rows,
        "likelihood_forwards": 2 * likelihood + 2,
        "scoring_generation_invocations": 2 * generation,
        "scoring_generation_iteration_cap": 2 * cap_steps,
        "capacity_only_horizon_invocations": 2 * len(GENERATION),
        "capacity_only_horizon_forward_iterations": 2 * sum(GENERATION.values()),
        "extra_teacher_capacity_forwards": 2,
        "optimizer_updates": 0,
        "full_columns": 0,
    }


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite capacity/scorer result")
    if isinstance(value, dict):
        for child in value.values():
            finite(child)
    if isinstance(value, (list, tuple)):
        for child in value:
            finite(child)


def validate_manifest(manifest, data, tokenizer):
    body = dict(manifest)
    identity = body.pop("identity_sha256")
    if content_digest(body) != identity or body != {
        k: v for k, v in build_manifest(data, tokenizer).items() if k != "identity_sha256"
    }:
        raise ValueError("Capacity manifest/data/tokenizer identity changed")


def cached_horizon(model, tokenizer, fixture, cap):
    """Witness four real left-padded prompts through every cached decoding step."""
    collator = AnswerOnlyCollator(tokenizer, max_length=CONTEXT)
    encoded = [collator.encode(r)[0] for r in fixture.evaluation[:BATCH]]
    if len(encoded) != BATCH or len({len(p) for p in encoded}) < 2:
        raise ValueError("Full4 varied real prompts required")
    width = max(map(len, encoded))
    if width + cap > CONTEXT or width + cap > model.config.max_position_embeddings:
        raise ValueError("Capacity horizon exceeds model context")
    ids, mask = padded_inputs(
        encoded, tokenizer.eos_token_id, next(model.parameters()).device, left=True
    )
    trace = []

    def observe(module, args, kwargs):
        values = kwargs.get("input_ids")
        if values is None:
            raise ValueError("Expected explicit generation input_ids")
        past = kwargs.get("past_key_values")
        trace.append(
            {
                "batch": values.shape[0],
                "input_width": values.shape[1],
                "attention_width": kwargs["attention_mask"].shape[1],
                "past_length": 0 if past is None else int(past.get_seq_length()),
            }
        )

    def observe_logits(module, args, kwargs, output):
        if not bool(torch.isfinite(output.logits).all()):
            raise ValueError("Nonfinite cached-horizon logits")

    hook = model.register_forward_pre_hook(observe, with_kwargs=True)
    logits_hook = model.register_forward_hook(observe_logits, with_kwargs=True)
    try:
        with preserve_evaluation_state(model), torch.inference_mode():
            generated = model.generate(
                input_ids=ids,
                attention_mask=mask,
                generation_config=GenerationConfig(
                    do_sample=False,
                    max_new_tokens=cap,
                    min_new_tokens=cap,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                ),
            )
    finally:
        hook.remove()
        logits_hook.remove()
    expected = [
        {
            "batch": BATCH,
            "input_width": width if i == 0 else 1,
            "attention_width": width + i,
            "past_length": 0 if i == 0 else width + i - 1,
        }
        for i in range(cap)
    ]
    if trace != expected or generated.shape != (BATCH, width + cap):
        raise ValueError("Incomplete full4 cached horizon")
    return {
        "prompt_lengths": list(map(len, encoded)),
        "left_padding": True,
        "initial_attention_mask": mask.cpu().tolist(),
        "trace": trace,
        "generated_ids": generated[:, width:].cpu().tolist(),
        "capacity_only": True,
        "finite_logits": True,
        "min_new_tokens": cap,
        "max_new_tokens": cap,
    }


def qualify(model, tokenizer, data, manifest):
    """Run bounded scoring and capacity witnesses inside the transfer qualifier."""
    validate_manifest(manifest, data, tokenizer)
    fixtures, evidence = (
        {},
        {
            "manifest_identity": manifest["identity_sha256"],
            "horizons": {},
            "teacher": {},
            "raw_scores": {},
        },
    )
    for key, frozen in manifest["fixtures"].items():
        fixture = whole_groups(data[key], frozen["groups"])
        first = evaluate_task(model, tokenizer, fixture, batch_size=BATCH)
        second = evaluate_task(model, tokenizer, fixture, batch_size=BATCH)
        finite(first)
        finite(second)
        if first != second:
            raise ValueError("Capacity scorer repeat differs")
        if [r["example_id"] for r in first["rows"]] != frozen["evaluation_ids"]:
            raise ValueError("Capacity scorer row coverage differs")
        evidence["raw_scores"][key] = first
        fixtures[key] = {
            "groups": frozen["groups"],
            "rows": len(fixture.evaluation),
            "exact": True,
            "result_sha256": content_digest(first),
        }
        if key in GENERATION:
            first = cached_horizon(model, tokenizer, fixture, GENERATION[key])
            if first != cached_horizon(model, tokenizer, fixture, GENERATION[key]):
                raise ValueError("Cached horizon repeat differs")
            evidence["horizons"][key] = first
    collator = AnswerOnlyCollator(tokenizer, max_length=CONTEXT)
    rows = [item["row"] for item in manifest["teacher_capacity"]]
    with preserve_evaluation_state(model), torch.inference_mode():
        first = _likelihoods(model, collator, rows)
        second = _likelihoods(model, collator, rows)
    finite(first)
    finite(second)
    if first != second:
        raise ValueError("Maximum-context teacher repeat differs")
    evidence["teacher"] = {
        "lengths": [item["length"] for item in manifest["teacher_capacity"]],
        "nll": first[0],
        "tokens": first[1],
        "exact": True,
    }
    evidence["exact"] = True
    return fixtures, evidence


def require_report(manifest, report, plan):
    """Reject missing or mismatched capacity evidence before full scoring."""
    evidence = report.get("capacity", {})
    if (
        evidence.get("manifest_identity") != manifest["identity_sha256"]
        or not evidence.get("exact")
        or plan["devices"] != [plan["capacity_device"]]
        or report["device"] != plan["capacity_device"]
        or report["measurement_configuration"] != plan["capacity_measurement_configuration"]
        or set(evidence.get("horizons", {})) != set(GENERATION)
        or set(evidence.get("raw_scores", {})) != set(manifest["fixtures"])
    ):
        raise ValueError("Capacity report hardware/profile/coverage mismatch")
    finite(evidence)
    for key, cap in GENERATION.items():
        h = evidence["horizons"][key]
        lengths = manifest["fixtures"][key]["horizon_prompt_lengths"]
        width = max(lengths)
        mask = h.get("initial_attention_mask")
        expected_mask = [[0] * (width - length) + [1] * length for length in lengths]
        if (
            not isinstance(mask, list)
            or len(mask) != BATCH
            or any(not isinstance(row, list) or len(row) != width for row in mask)
            or any(type(value) is not int or value not in (0, 1) for row in mask for value in row)
            or mask != expected_mask
        ):
            raise ValueError("Missing or incorrect frozen full4 left-padding mask")
        expected = [
            {
                "batch": BATCH,
                "input_width": width if i == 0 else 1,
                "attention_width": width + i,
                "past_length": 0 if i == 0 else width + i - 1,
            }
            for i in range(cap)
        ]
        if (
            h["trace"] != expected
            or h["prompt_lengths"] != manifest["fixtures"][key]["horizon_prompt_lengths"]
            or len(h["prompt_lengths"]) != BATCH
            or not h.get("finite_logits")
            or h["min_new_tokens"] != cap
            or h["max_new_tokens"] != cap
            or not h["capacity_only"]
            or not h["left_padding"]
            or len(h["generated_ids"]) != BATCH
            or any(len(ids) != cap for ids in h["generated_ids"])
        ):
            raise ValueError("Missing full4 cached-horizon evidence")
    if not evidence["teacher"].get("exact") or evidence["teacher"]["lengths"] != [
        r["length"] for r in manifest["teacher_capacity"]
    ]:
        raise ValueError("Missing maximum-context teacher capacity")
    for key, raw in evidence["raw_scores"].items():
        fixture = manifest["fixtures"][key]
        if (
            raw["identity"] != manifest["audit"][key]["identity"]
            or [r["example_id"] for r in raw["rows"]] != fixture["evaluation_ids"]
            or content_digest(raw) != report["repeat_fixtures"][key]["result_sha256"]
        ):
            raise ValueError("Capacity raw-score identity/coverage/hash mismatch")
    if (
        len(evidence["teacher"]["nll"]) != BATCH
        or len(evidence["teacher"]["tokens"]) != BATCH
        or any(n <= 0 for n in evidence["teacher"]["tokens"])
    ):
        raise ValueError("Missing full4 teacher likelihoods")


def bind_plan(plan, config_ref):
    """Attach reviewed capacity inputs only to a complete declared family scope."""
    config = json.loads(checked(config_ref).read_text())
    manifest = json.loads(checked(config["capacity_qualification"]).read_text())
    families = plan.get("source_families", ["independent", "cutoff", "lora"])
    selected = [(j["source"], j["family"]) for j in plan["jobs"] if j["source"] is not None]
    expected = {(task, family) for task in TASKS for family in families}
    if (
        not families
        or len(set(families)) != len(families)
        or not set(families) <= {"independent", "cutoff", "lora"}
        or len(selected) != len(expected)
        or set(selected) != expected
        or config["source_families"] != families
        or plan["batch_size"] != BATCH
        or manifest["batch_size"] != BATCH
        or plan["model"] != config["model"]
        or plan["contract"] != config["contract"]
        or plan["devices"] != [config["capacity_device"]]
        or config["capacity_measurement_configuration"]["batch_size"] != BATCH
        or {k: v["identity"] for k, v in plan["audit"]["columns"].items()}
        != {k: v["identity"] for k, v in manifest["audit"].items()}
    ):
        raise ValueError("Capacity configuration requires exact complete family/model/data/profile")
    for key in ("capacity_qualification", "capacity_device", "capacity_measurement_configuration"):
        plan[key] = config[key]
    plan["capacity_config"] = config_ref
