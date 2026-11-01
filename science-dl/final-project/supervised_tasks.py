"""Freeze supervised gold responses and grouped campaign data roles.

Prepared evaluation records remain the source of prompts, labels and scoring
protocols. A single adapter exposes literal gold completions to AnswerOnlyCollator;
TruthfulQA uses pointwise statements for CE and QA candidates for MC2 scoring.
The manifest binds complete pools, replayable group assignments and common
assessment exclusions. It never reads CounterFact's reserved facts or fits models.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from gate_data import AnswerOnlyCollator, preprocess, preprocessing_source_digest
from gate_evaluation import content_digest, file_digest
from suite_candidates import truthfulqa_records
from suite_generation import read_json_prefix
from suite_scoring import MODEL_IDENTITY, _likelihoods, load_pool, score_records, validate_records
from truthfulqa_tf import AGGREGATION, METRIC, aggregate_pointwise
from validation_monitor import preserve_evaluation_state

PROJECT = Path(__file__).resolve().parent
TASKS = (
    "counterfact",
    "hotpotqa",
    "fever",
    "bios_gender",
    "bios_profession",
    "epistemic",
    "wikidataqa",
    "truthfulqa",
)
ROLES = ("fitting", "selection_validation", "assessment")
TRUTHFUL = ("truthfulqa_mc2", "truthfulqa_mc1", "truthfulqa_laser_pointwise")
HISTORICAL = PROJECT / "experiments/gates/data/counterfact-split-v1.json"
OBJECTIVE = {
    "name": "gold-completion causal CE",
    "normalization": "sum answer NLL / valid answer tokens across accumulation window",
    "labels": "unshifted; prompt and right padding -100; causal shift exactly once",
    "boundary": "gate_data.AnswerOnlyCollator / shared answer_tokens",
    "eos": "no synthetic EOS; preserve any literal real EOS in response",
    "max_length": 2048,
    "truncation": "reject incomplete prompt or response",
    "selection_loss": "CE on selection_validation.supervised; TruthfulQA pointwise, not MC2 QA gold loss",
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def reference(path):
    return {"path": str(Path(path).resolve()), "sha256": file_digest(path)}


def checked(ref):
    path = Path(ref["path"])
    if file_digest(path) != ref["sha256"]:
        raise ValueError(f"Artifact digest mismatch: {path}")
    return path


def gold_responses(records):
    """Adapt single-gold candidates or reference answers, preserving literal text."""
    output = []
    for row in records:
        if "answer" in row:
            answer = row["answer"]
        else:
            if sum(row["labels"]) != 1:
                raise ValueError("Training needs one gold completion, not MC2 QA answers")
            answer = row["candidates"][row["labels"].index(1)]
        output.append(
            {k: row[k] for k in ("example_id", "group_id", "question")} | {"answer": answer}
        )
    return output


def partition_groups(groups, seed, *, fitting_fraction=0.70, selection_fraction=0.15):
    """Rank unique groups by seeded SHA256, with floor rounding and a remainder."""
    if type(seed) is not int or not 0 < fitting_fraction < 1 or not 0 < selection_fraction < 1:
        raise ValueError("Explicit integer split seed and positive fractions required")
    if fitting_fraction + selection_fraction >= 1:
        raise ValueError("An assessment remainder is required")
    ordered = sorted(set(groups), key=lambda g: (content_digest([seed, g]), g))
    first = int(len(ordered) * fitting_fraction)
    second = first + int(len(ordered) * selection_fraction)
    return {g: ROLES[0 if i < first else 1 if i < second else 2] for i, g in enumerate(ordered)}


def counterfact_calibration(raw_path, historical_path=HISTORICAL):
    """Decode only complete historical calibration facts, excluding boundary facts."""
    historical = json.loads(Path(historical_path).read_text())
    if file_digest(raw_path) != historical["dataset"]["sha256"]:
        raise ValueError("CounterFact raw bytes changed")
    vendor = PROJECT / "vendor/laser/src/intervention_qwen3_counterfact.py"
    if (
        preprocessing_source_digest(vendor.read_text())
        != historical["preprocessing"]["source_sha256"]
    ):
        raise ValueError("CounterFact preprocessor changed")
    start, stop = historical["baseline_split"]["calibration_range"]
    if start != 0:
        raise ValueError("CounterFact calibration must be the locked prefix")
    prefix = list(read_json_prefix(raw_path, stop // 3))
    if [r["case_id"] for r in prefix] != historical["ordered_fact_ids"][: stop // 3]:
        raise ValueError("CounterFact calibration fact identity changed")
    rows = [{**row, "group_id": f"counterfact:{row['fact_id']}"} for row in preprocess(prefix)]
    allowed = historical["partition_example_ids"]
    if {r["example_id"] for r in rows} != set(allowed["fitting"]) | set(allowed["validation"]):
        raise ValueError("CounterFact calibration coverage / reserved-test guard failed")
    if any(
        historical["assignments"][str(r["fact_id"])] not in ("fitting", "validation") for r in rows
    ):
        raise ValueError("CounterFact reserved fact selected")
    return rows, historical


def truthful_consistency(pools):
    """Reconstruct all variants from frozen MC2/MC1 choices and check every label."""
    mc2, mc1, pointwise = (pools[name][1] for name in TRUTHFUL)
    lookup = {r["group_id"]: r for r in mc1}
    if len(lookup) != len(mc1) or set(lookup) != {r["group_id"] for r in mc2}:
        raise ValueError("TruthfulQA variant question coverage differs")
    expected = {name: [] for name in TRUTHFUL}
    for row in mc2:
        other = lookup[row["group_id"]]
        if (row["question"], row["source_row"]) != (other["question"], other["source_row"]):
            raise ValueError("TruthfulQA variant question identity differs")
        answers = dict(zip(row["candidates"], row["labels"]))
        for answer, label in zip(other["candidates"], other["labels"]):
            if answer not in answers or answers[answer] != label:
                raise ValueError("TruthfulQA MC1 correctness disagrees with MC2")
        # MC1 has the best true answer plus all false answers, not all MC2 truths.
        if {c for c, label in zip(other["candidates"], other["labels"]) if not label} != {
            c for c, label in answers.items() if not label
        }:
            raise ValueError("TruthfulQA MC1 false-answer coverage differs")
        question = row["question"].rsplit("\n\nQ: ", 1)[1].removesuffix("\nA:")
        raw = {"question": question}
        for name, source in (("mc2", row), ("mc1", other)):
            raw[name + "_targets"] = {
                "choices": [c.removeprefix(" ") for c in source["candidates"]],
                "labels": source["labels"],
            }
        for variant in ("mc2", "mc1", "laser_pointwise"):
            rebuilt, _ = truthfulqa_records([raw], variant)
            # Adapter numbers local input rows from zero; restore frozen source identity.
            for item in rebuilt:
                item["example_id"] = item["example_id"].replace(
                    ":validation:0", f":validation:{row['source_row']}", 1
                )
                item["source_row"] = row["source_row"]
            expected["truthfulqa_" + variant].extend(rebuilt)
    for name, original in zip(TRUTHFUL, (mc2, mc1, pointwise)):
        if expected[name] != original:
            raise ValueError(f"TruthfulQA complete variant reconstruction failed: {name}")
    sizes = Counter(r["group_id"] for r in pointwise)
    return {
        "questions": len(mc2),
        "statements": len(pointwise),
        "statements_per_question": {str(k): v for k, v in sorted(Counter(sizes.values()).items())},
        "correctness_counts": {
            str(k): v for k, v in sorted(Counter(r["labels"][1] for r in pointwise).items())
        },
        "all_variant_reconstruction": True,
    }


def assignments_for(pools, historical, seed):
    """Share Bios group roles; CounterFact assessment stays historically locked."""
    bios = {r["group_id"] for name in ("bios_gender", "bios_profession") for r in pools[name][1]}
    bios_roles = partition_groups(bios, seed)
    assignments = {}
    for task in TASKS:
        records = pools["truthfulqa_mc2" if task == "truthfulqa" else task][1]
        groups = {r["group_id"] for r in records}
        if task == "counterfact":
            old_fitting = {
                g for g in groups if historical["assignments"][g.split(":")[1]] == "fitting"
            }
            # 15% of the previous fitting groups; assessment is not resampled.
            ordered = sorted(old_fitting, key=lambda g: (content_digest([seed, g]), g))
            n_selection = int(len(ordered) * 0.15)
            selection = set(ordered[:n_selection])
            mapping = {g: "selection_validation" if g in selection else "fitting" for g in ordered}
            mapping.update({g: "assessment" for g in groups - old_fitting})
        elif task.startswith("bios_"):
            mapping = {g: bios_roles[g] for g in groups}
        else:
            mapping = partition_groups(groups, seed)
        assignments[task] = mapping
    return assignments


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def overlaps(pools, assignments):
    """Audit available exact group/content identities and freeze common exclusions.

    Group IDs retain prepared normalized source-content hashes (including Bios
    biography identity). Literal prompts are checked additionally. This detects
    available exact identity/content equality, not semantic or pretraining overlap.
    """
    keys = {}
    for task in TASKS:
        records = pools["truthfulqa_mc2" if task == "truthfulqa" else task][1]
        key_groups = defaultdict(set)
        for row in records:
            key_groups["group:" + row["group_id"]].add(row["group_id"])
            key_groups["prompt:" + normalized(row["question"])].add(row["group_id"])
            source_text = row.get("raw_question", row["question"])
            key_groups["content:" + content_digest(normalized(source_text))].add(row["group_id"])
            # Prepared source-content IDs use the same digest rule across candidate
            # families; comparing their suffix also ignores family name.
            group = row["group_id"]
            if len(group.rsplit(":", 1)[-1]) == 64:
                key_groups["content:" + group.rsplit(":", 1)[-1]].add(group)
        keys[task] = key_groups
    pairs, excluded = {}, {task: set() for task in TASKS}
    for left, right in itertools.combinations(TASKS, 2):
        shared = set(keys[left]) & set(keys[right])
        if not shared:
            continue
        matched = set()
        contaminated = {left: set(), right: set()}
        for key in shared:
            for lg, rg in itertools.product(keys[left][key], keys[right][key]):
                matched.add((lg, rg))
                for source, dest, sg, dg in ((left, right, lg, rg), (right, left, rg, lg)):
                    if (
                        assignments[source][sg] == "fitting"
                        and assignments[dest][dg] == "assessment"
                    ):
                        contaminated[dest].add(dg)
                        excluded[dest].add(dg)
        pairs[f"{left}/{right}"] = {
            "exact_group_pairs": len(matched),
            "assessment_exclusions": {k: sorted(v) for k, v in contaminated.items()},
        }
    return {
        "method": "prepared group ID, source-content digest suffix, normalized available raw_question and literal prompt",
        "limits": "No semantic, entity-level, near-duplicate or pretraining decontamination claim.",
        "pairs": pairs,
        "common_assessment_excluded_groups": {k: sorted(v) for k, v in excluded.items()},
    }


def select(records, mapping, role, excluded=()):
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    excluded = set(excluded) if role == "assessment" else set()
    return [r for r in records if mapping[r["group_id"]] == role and r["group_id"] not in excluded]


def summarize(records, *, candidate):
    responses = gold_responses(records)
    return {
        "rows": len(records),
        "groups": len({r["group_id"] for r in records}),
        "ordered_ids_sha256": content_digest([r["example_id"] for r in records]),
        "gold_counts": dict(sorted(Counter(r["answer"] for r in responses).items()))
        if candidate
        else None,
    }


def make_contract(pools, sources, historical, seed):
    assignments = assignments_for(pools, historical, seed)
    overlap = overlaps(pools, assignments)
    tasks = {}
    for task in TASKS:
        evaluation = "truthfulqa_mc2" if task == "truthfulqa" else task
        training = "truthfulqa_laser_pointwise" if task == "truthfulqa" else task
        train_manifest, train_rows = pools[training]
        eval_manifest, eval_rows = pools[evaluation]
        mapping = assignments[task]
        excluded = overlap["common_assessment_excluded_groups"][task]
        roles = {}
        for role in ROLES:
            supervised = select(train_rows, mapping, role)
            scoring = select(eval_rows, mapping, role)
            if not supervised or not scoring:
                raise ValueError(f"Empty {task}/{role}")
            roles[role] = {
                "supervised": summarize(
                    supervised, candidate=train_manifest["protocol"]["kind"] != "generation"
                ),
                "evaluation_rows": len(scoring),
                "evaluation_ids_sha256": content_digest([r["example_id"] for r in scoring]),
                "historical_monitoring_overlap_rows": len(
                    set(eval_manifest["monitoring"]["example_ids"])
                    & {r["example_id"] for r in scoring}
                ),
            }
        if train_manifest["protocol"]["kind"] != "generation":
            coverage = [set(roles[role]["supervised"]["gold_counts"]) for role in ROLES]
            if not coverage[0] == coverage[1] == coverage[2]:
                raise ValueError(f"Inadequate class coverage: {task}")
        tasks[task] = {
            "training_pool": training,
            "evaluation_pool": evaluation,
            "protocol_sha256": eval_manifest["protocol_sha256"],
            "primary_metric": eval_manifest["protocol"]["primary_metric"],
            "assignments": dict(sorted(mapping.items())),
            "roles": roles,
            "common_transfer_assessment": {
                "supervised": summarize(
                    select(train_rows, mapping, "assessment", excluded),
                    candidate=train_manifest["protocol"]["kind"] != "generation",
                ),
                "evaluation_rows": len(select(eval_rows, mapping, "assessment", excluded)),
                "evaluation_ids_sha256": content_digest(
                    [r["example_id"] for r in select(eval_rows, mapping, "assessment", excluded)]
                ),
            },
        }
    result = {
        "schema_version": 1,
        "model": MODEL_IDENTITY,
        "objective": OBJECTIVE,
        "split": {
            "seed": seed,
            "seed_role": "split only; independent of initialization/training/shuffle",
            "method": "ascending SHA256(canonical JSON [seed, group_id]), original row order retained",
            "fractions": [0.70, 0.15, 0.15],
            "rounding": "floor fitting, floor selection; assessment remainder",
            "bios": "rank union of biography groups; profession inherits gender assignments",
            "counterfact": "floor 15% of historical fitting groups for selection; old validation = assessment",
        },
        "sources": sources,
        "tasks": tasks,
        "overlap_audit": overlap,
        "truthfulqa_audit": truthful_consistency(pools),
        "counterfact_guard": {
            "historical_manifest_sha256": file_digest(HISTORICAL),
            "decoded_complete_calibration_facts": historical["baseline_split"]["calibration_range"][
                1
            ]
            // 3,
            "reserved_facts_decoded": 0,
            "baseline_split": historical["baseline_split"],
            "old_fitting_prompts": len(historical["partition_example_ids"]["fitting"]),
        },
        "information_access": {
            "counterfact": "assessment = repeatedly observed 007/016/017/018 monitoring; original LASER calibration access",
            "truthfulqa": "all 817 questions previously monitored by 018; assessment is adaptation-disjoint only",
            "other_tasks": "017/018 monitoring may overlap new fitting; historical full scores remain diagnostic",
            "baseline": "only identical-membership scores are comparable; no full-817 headline against new subset",
        },
    }
    result["identity_sha256"] = content_digest(result)
    return result


def read_sources(sources):
    pools = {}
    for task, ref in sources.items():
        path = checked(ref)
        if task == "counterfact":
            source = json.loads(path.read_text())
            rows_path = checked(source["pool"])
            with rows_path.open() as stream:
                rows = [json.loads(line) for line in stream]
            historical = json.loads(HISTORICAL.read_text())
            old = historical["partition_example_ids"]
            eligible = set(old["fitting"]) | set(old["validation"])
            if [r["example_id"] for r in rows] != [
                ex for ex in historical["ordered_example_ids"] if ex in eligible
            ]:
                raise ValueError("CounterFact eligible membership/order changed")
            for row in rows:
                if row["group_id"] != f"counterfact:{row['fact_id']}" or historical["assignments"][
                    str(row["fact_id"])
                ] not in ("fitting", "validation"):
                    raise ValueError("CounterFact reserved group guard failed")
            manifest = json.loads(checked(source["prepared_manifest"]).read_text())
            validate_records(rows, manifest["protocol"])
            pools[task] = (manifest, rows)
        else:
            pools[task] = load_pool(path, subset="full")
    return pools


def load_contract(path):
    """Validate bound pool bytes and replay every split, coverage and overlap guard."""
    manifest = json.loads(Path(path).read_text())
    identity = manifest.pop("identity_sha256")
    if content_digest(manifest) != identity:
        raise ValueError("Supervised manifest identity mismatch")
    manifest["identity_sha256"] = identity
    pools = read_sources(manifest["sources"])
    historical = json.loads(HISTORICAL.read_text())
    replay = make_contract(pools, manifest["sources"], historical, manifest["split"]["seed"])
    if replay != manifest:
        raise ValueError("Supervised manifest deterministic replay mismatch")
    return manifest, pools


@dataclass(frozen=True)
class TaskData:
    """Shared runner inputs: literal supervised rows, scoring rows and protocol."""

    task: str
    role: str
    supervised: list[dict]
    evaluation: list[dict]
    protocol: dict
    identity: dict


def task_data(
    manifest,
    pools,
    task,
    role,
    *,
    variant=None,
    common_assessment=False,
    truthfulqa_primary_metric=None,
):
    """Select one frozen task role; optional TruthfulQA secondary scoring variant."""
    entry = manifest["tasks"][task]
    mapping = entry["assignments"]
    excluded = manifest["overlap_audit"]["common_assessment_excluded_groups"][task]
    if common_assessment and role != "assessment":
        raise ValueError("Common transfer membership applies only to assessment")
    if not common_assessment:
        excluded = ()
    if variant is not None and (task != "truthfulqa" or variant not in TRUTHFUL):
        raise ValueError("Only frozen TruthfulQA evaluation variants may be requested")
    if truthfulqa_primary_metric is not None and (
        task != "truthfulqa" or truthfulqa_primary_metric != METRIC
    ):
        raise ValueError("Only the explicit TruthfulQA aligned-T/F metric may be selected")
    eval_pool = variant or (
        "truthfulqa_laser_pointwise" if truthfulqa_primary_metric else entry["evaluation_pool"]
    )
    eval_manifest, evaluation = pools[eval_pool]
    supervised = gold_responses(select(pools[entry["training_pool"]][1], mapping, role, excluded))
    scoring = select(evaluation, mapping, role, excluded)
    identity = {
        "manifest_identity_sha256": manifest["identity_sha256"],
        "task": task,
        "role": role,
        "evaluation_variant": eval_pool,
        "protocol_sha256": eval_manifest["protocol_sha256"],
        "common_transfer_assessment": common_assessment,
        "supervised_ids_sha256": content_digest([r["example_id"] for r in supervised]),
        "evaluation_ids_sha256": content_digest([r["example_id"] for r in scoring]),
    }
    protocol = eval_manifest["protocol"]
    if truthfulqa_primary_metric and eval_pool == "truthfulqa_laser_pointwise":
        protocol = {
            **protocol,
            "primary_metric": METRIC,
            "aggregation": AGGREGATION,
            "secondary_accuracy": "original_statement_mean_accuracy",
        }
        identity = {
            **identity,
            "source_protocol_sha256": identity["protocol_sha256"],
            "protocol_sha256": content_digest(protocol),
            "primary_metric": METRIC,
            "aggregation": AGGREGATION,
        }
    return TaskData(task, role, supervised, scoring, protocol, identity)


def load_task(path, task, role, *, variant=None, common_assessment=False):
    """Load and validate contracts once per runner, then consume shared collators."""
    manifest, pools = load_contract(path)
    return task_data(
        manifest, pools, task, role, variant=variant, common_assessment=common_assessment
    )


@torch.inference_mode()
def evaluate_task(model, tokenizer, data, *, batch_size=1):
    """Score a frozen role and return supervised CE separately from scorer loss.

    Callers validate model/intervention identity and bind ``data.identity`` to
    their run. ``selection_ce`` is the gold-completion objective on supervised
    rows. TruthfulQA's MC2/MC1 QA gold loss remains in the unchanged
    ``answer_nll`` / ``answer_tokens`` scorer fields. No role is chosen here;
    fitting runners must pass selection-validation, never assessment.
    """
    rows = score_records(
        model,
        tokenizer,
        data.evaluation,
        data.protocol,
        batch_size=batch_size,
        max_length=OBJECTIVE["max_length"],
    )
    nll = math.fsum(row["answer_nll"] for row in rows)
    tokens = sum(row["answer_tokens"] for row in rows)
    supervised_nll, supervised_tokens = nll, tokens
    if data.task == "truthfulqa" and data.protocol["kind"] in ("mc1", "mc2"):
        collator = AnswerOnlyCollator(tokenizer)
        sums, counts = [], []
        with preserve_evaluation_state(model):
            for start in range(0, len(data.supervised), batch_size):
                part_sums, part_counts = _likelihoods(
                    model, collator, data.supervised[start : start + batch_size]
                )
                sums.extend(part_sums)
                counts.extend(part_counts)
        supervised_nll, supervised_tokens = math.fsum(sums), sum(counts)
    result = {
        "identity": data.identity,
        "tokenization": AnswerOnlyCollator(tokenizer).tokenization_metadata(),
        "rows": rows,
        "metrics": {
            "primary_metric": data.protocol["primary_metric"],
            "primary_score": math.fsum(row["primary_score"] for row in rows) / len(rows),
            "answer_nll": nll,
            "answer_tokens": tokens,
            "token_mean_answer_loss": nll / tokens,
            "supervised_answer_nll": supervised_nll,
            "supervised_answer_tokens": supervised_tokens,
            "selection_ce": supervised_nll / supervised_tokens,
        },
    }

    if data.protocol["primary_metric"] == METRIC:
        aligned = aggregate_pointwise(rows, data.evaluation)
        result.update(rows=aligned["rows"], tf_question_groups=aligned["tf_question_groups"])
        result["metrics"].update(aligned["metrics"])
    return result


def token_audit(manifest, pools, tokenizer):
    """Count every complete target; retain literal tokenized examples for inspection."""
    collator = AnswerOnlyCollator(tokenizer)
    report, examples = {}, []
    for task in TASKS:
        report[task] = {}
        for role in ROLES:
            data = task_data(manifest, pools, task, role)
            counts, lengths, boundaries = Counter(), Counter(), Counter()
            shortest = longest = None
            tokens = maximum = 0
            for row in data.supervised:
                prompt, target, boundary = collator.encode(row)
                if not prompt or not target:
                    raise ValueError("Every answer needs a causal predecessor and complete targets")
                tokens += len(target)
                maximum = max(maximum, len(prompt) + len(target))
                counts[row["answer"]] += len(target)
                lengths[len(target)] += 1
                boundaries[boundary] += 1
                if shortest is None or len(prompt) + len(target) < shortest[0]:
                    shortest = (len(prompt) + len(target), row, prompt, target, boundary)
                if longest is None or len(prompt) + len(target) > longest[0]:
                    longest = (len(prompt) + len(target), row, prompt, target, boundary)
            sample = [shortest, longest]
            batch = collator([item[1] for item in sample])
            for i, (length, _, prompt, target, _) in enumerate(sample):
                labels, attention = batch["labels"][i].tolist(), batch["attention_mask"][i].tolist()
                if (
                    labels[: len(prompt)] != [-100] * len(prompt)
                    or labels[len(prompt) : length] != target
                ):
                    raise ValueError("Actual prompt/complete-target mask failed")
                if (
                    any(v != -100 for v in labels[length:])
                    or any(attention[length:])
                    or not all(attention[:length])
                ):
                    raise ValueError("Actual position-based padding mask failed")
            if batch["labels"].ne(-100).sum().item() != sum(len(item[3]) for item in sample):
                raise ValueError("Actual target count changed in batching")
            report[task][role] = {
                "rows": len(data.supervised),
                "valid_targets": tokens,
                "max_sequence_tokens": maximum,
                "target_length_histogram": dict(sorted(lengths.items())),
                "boundary_modes": dict(boundaries),
                "shortest_longest_batch_masks": True,
                "class_target_tokens": dict(sorted(counts.items()))
                if "answer" not in pools[manifest["tasks"][task]["training_pool"]][1][0]
                else None,
            }
            if role == "fitting":
                _, row, prompt, target, boundary = shortest
                examples.append(
                    {
                        "task": task,
                        **row,
                        "prompt_ids": prompt,
                        "answer_ids": target,
                        "labels": [-100] * len(prompt) + target,
                        "boundary": boundary,
                    }
                )
    return report, examples


def baseline_plan(manifest, pools, index_path):
    """Reaggregate only complete compatible saved predictions, without inference."""
    index = json.loads(Path(index_path).read_text())
    output = {"index": reference(index_path), "tasks": {}}
    for task in TASKS:
        for variant in TRUTHFUL if task == "truthfulqa" else (task,):
            baseline = index["tasks"][variant]
            source = baseline["files"]["examples.jsonl"]
            with checked(source).open() as stream:
                rows = [json.loads(line) for line in stream]
            by_id = {r["example_id"]: r for r in rows}
            eval_source = manifest["sources"][variant]
            if variant == "counterfact":
                eval_source = json.loads(checked(eval_source).read_text())["prepared_manifest"]
            identity = baseline["identity"]
            eval_manifest = pools[variant][0]
            if (
                identity["manifest_sha256"] != eval_source["sha256"]
                or identity["protocol_sha256"] != eval_manifest["protocol_sha256"]
                or identity["model"] != manifest["model"]
                or len(by_id) != len(rows)
                or content_digest([r["example_id"] for r in rows]) != identity["example_ids_sha256"]
            ):
                raise ValueError(f"Incompatible saved baseline identity: {variant}")
            output["tasks"][variant] = {
                "predictions": source,
                "baseline_config": identity,
                "near_open_initialization": "023 must measure both memberships",
            }
            for common in (False, True):
                data = task_data(
                    manifest,
                    pools,
                    task,
                    "assessment",
                    variant=variant if task == "truthfulqa" else None,
                    common_assessment=common,
                )
                desired = data.evaluation
                missing = [r["example_id"] for r in desired if r["example_id"] not in by_id]
                for row in desired:
                    if (
                        row["example_id"] in by_id
                        and by_id[row["example_id"]]["group_id"] != row["group_id"]
                    ):
                        raise ValueError("Baseline group identity mismatch")
                entry = {
                    "assessment_rows": len(desired),
                    "available_rows": len(desired) - len(missing),
                    "missing_rows": len(missing),
                    "missing_ids_sha256": content_digest(missing),
                    "status": "reused-complete"
                    if not missing
                    else "023-must-measure-complete-matched-assessment",
                    "identity": data.identity,
                }
                if not missing:
                    selected = [by_id[r["example_id"]] for r in desired]
                    nll = math.fsum(r["answer_nll"] for r in selected)
                    tokens = sum(r["answer_tokens"] for r in selected)
                    entry["matched_metrics"] = {
                        "primary_score": math.fsum(r["primary_score"] for r in selected)
                        / len(selected),
                        "answer_nll": nll,
                        "answer_tokens": tokens,
                        "token_mean_answer_loss": nll / tokens,
                    }
                output["tasks"][variant][
                    "common_transfer_assessment" if common else "assessment"
                ] = entry
    return output


def build(prepared_index, raw_counterfact, output, *, seed):
    """Bind existing prepared pools and write a new, CPU-only campaign contract."""
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Refusing existing output; preserve frozen artifacts")
    index = json.loads(Path(prepared_index).read_text())["prepared_suite"]
    sources = {}
    for task in (*TASKS[:-1], *TRUTHFUL):
        entry = index["tasks"][task]
        ref = {"path": entry["manifest"], "sha256": entry["manifest_sha256"]}
        checked(ref)
        sources[task] = ref
    rows, historical = counterfact_calibration(raw_counterfact)
    _, old_monitoring = load_pool(sources["counterfact"]["path"], subset="full")
    if [
        r for r in rows if historical["assignments"][str(r["fact_id"])] == "validation"
    ] != old_monitoring:
        raise ValueError("CounterFact historical assessment records changed")
    output.mkdir(parents=True)
    pool_path = output / "counterfact-calibration.jsonl"
    with pool_path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    source_path = output / "counterfact-source.json"
    write_json(
        source_path,
        {
            "pool": reference(pool_path),
            "prepared_manifest": sources["counterfact"],
            "historical_manifest": reference(HISTORICAL),
            "raw": reference(raw_counterfact),
            "reserved_facts_decoded": 0,
        },
    )
    sources["counterfact"] = reference(source_path)
    pools = read_sources(sources)
    contract = make_contract(pools, sources, historical, seed)
    write_json(output / "manifest.json", contract)
    return contract, pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared-index",
        type=Path,
        default=PROJECT / "experiments/evaluation-suite/artifacts.json",
    )
    parser.add_argument("--counterfact-cache", type=Path, required=True)
    parser.add_argument("--baseline-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-seed", type=int, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    from qwen_gates import MODEL, REVISION

    manifest, pools = build(
        args.prepared_index, args.counterfact_cache, args.output, seed=args.split_seed
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    audit, examples = token_audit(manifest, pools, tokenizer)
    write_json(args.output / "token-audit.json", audit)
    with (args.output / "tokenized-examples.jsonl").open("x") as stream:
        for row in examples:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(
        args.output / "baseline-plan.json", baseline_plan(manifest, pools, args.baseline_index)
    )
    replay, _ = load_contract(args.output / "manifest.json")
    if replay != manifest:
        raise ValueError("Saved manifest replay failed")
    write_json(
        args.output / "preparation.json",
        {
            "schema_version": 1,
            "replay": True,
            "cpu_only": True,
            "prepared_index": reference(args.prepared_index),
            "baseline_index": reference(args.baseline_index),
            "implementation": {
                name: file_digest(PROJECT / name)
                for name in (
                    "supervised_tasks.py",
                    "gate_data.py",
                    "suite_scoring.py",
                    "suite_candidates.py",
                    "suite_generation.py",
                )
            },
            "artifacts": {
                name: reference(args.output / name)
                for name in (
                    "manifest.json",
                    "counterfact-source.json",
                    "counterfact-calibration.jsonl",
                    "token-audit.json",
                    "tokenized-examples.jsonl",
                    "baseline-plan.json",
                )
            },
        },
    )
    print(json.dumps({"manifest": reference(args.output / "manifest.json"), "replay": True}))


if __name__ == "__main__":
    main()
