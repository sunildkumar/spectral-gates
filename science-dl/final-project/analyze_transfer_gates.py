"""Compare task-specific gate changes on the same original spectral coordinates.

After the complete three-family transfer report passes its audit, reconstruct
normalized gate outputs on CPU from the selected gate-only checkpoints. Compare
initialization-centered magnitudes, raw and RMS-normalized pair distances,
layer/projection/rank-quartile concentration, and descriptive associations with
paired directional transfer. Zero-change controls have no normalized direction.
Tasks and their overlapping pairs are not independent replications.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from spectral_gating import BoundedCutoff
from summarize_transfer import evaluation_work_evidence
from supervised_campaign import write_json
from supervised_tasks import TASKS, checked
from transfer_campaign import content_digest, reference

FAMILIES = ("independent", "cutoff")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def normalized_gates(envelope, rank):
    """Reconstruct the SpectralLinear output formula in its saved FP32 dtype."""
    state = envelope["state_dict"]
    logits = state["gate_logits"]
    if logits.dtype != torch.float32 or not bool(logits.isfinite().all()):
        raise ValueError("Expected finite FP32 gate logits")
    if envelope["formulation"] == "independent":
        if logits.shape != (rank,):
            raise ValueError("Independent component count mismatch")
        values = logits.sigmoid()
    elif envelope["formulation"] == "cutoff":
        if logits.ndim or (envelope["version"] == 2) != ("cutoff_bound" in state):
            raise ValueError("Cutoff shape/version mismatch")
        temperature = state["temperature"]
        if temperature.ndim or not bool(temperature.isfinite()) or not temperature > 0:
            raise ValueError("Invalid cutoff temperature")
        bound = state.get("cutoff_bound", rank + 1)
        if not bool(torch.as_tensor(bound).isfinite()) or not bound > 0:
            raise ValueError("Invalid saved cutoff bound")
        cutoff = BoundedCutoff.value(logits, bound)
        indices = torch.arange(1, rank + 1, dtype=logits.dtype)
        values = torch.sigmoid((cutoff - indices) / temperature)
    else:
        raise ValueError("Unknown gate family")
    if not bool(values.isfinite().all()) or not bool(((values >= 0) & (values <= 1)).all()):
        raise ValueError("Normalized gates must be finite attenuation-only values")
    return values.double().numpy()


def target_geometry(plan):
    """Read ordered target geometry from small hash-bound manifest metadata."""
    spec_ref = plan.get("model_spec")
    if spec_ref is None:
        if plan["model"]["name"] != "Qwen/Qwen3-0.6B-Base":
            raise ValueError("Scaling geometry requires a pinned model manifest")
        layers, rank = 28, 1024
        targets = [
            {"module_path": f"model.layers.{i}.mlp.{p}", "shape": None, "rank": rank}
            for i in range(layers)
            for p in PROJECTIONS
        ]
    else:
        spec = json.loads(checked(spec_ref).read_text())
        body = dict(spec)
        identity = body.pop("identity_sha256")
        if spec["schema_version"] != 1 or content_digest(body) != identity:
            raise ValueError("Model manifest canonical identity mismatch")
        if spec["model"] != plan["model"] or spec["tokenizer"] != plan["model"]:
            raise ValueError("Geometry model/tokenizer identity mismatch")
        config, targets = spec["config"], spec["targets"]
        layers = config["num_hidden_layers"]
        if type(layers) is not int or layers < 1 or config["model_type"] != "qwen3":
            raise ValueError("Expected positive Qwen3 layer count")
        if spec["factors"] != plan["factor_references"]:
            raise ValueError("Geometry original-basis references mismatch")
        expected = [f"model.layers.{i}.mlp.{p}" for i in range(layers) for p in PROJECTIONS]
        if [t["module_path"] for t in targets] != expected:
            raise ValueError("Incomplete or reordered geometry targets")
        for target in targets:
            shape = [config["hidden_size"], config["intermediate_size"]]
            if not target["module_path"].endswith("down_proj"):
                shape.reverse()
            if (
                any(type(n) is not int or n < 1 for n in shape)
                or target["shape"] != shape
                or target["rank"] != min(shape)
            ):
                raise ValueError("Target orientation/full-rank geometry mismatch")
        ranks = {t["rank"] for t in targets}
        if len(ranks) != 1:
            raise ValueError("Gate comparison requires equal target ranks")
        rank = next(iter(ranks))
    if type(rank) is not int or rank < 4 or rank % 4:
        raise ValueError("Four equal original-rank quartiles required")
    if set(plan["factor_references"]) != {target["module_path"] for target in targets}:
        raise ValueError("Incomplete or unexpected original-basis references")
    return {
        "layers": layers,
        "target_count": len(targets),
        "rank": rank,
        "component_count": len(targets) * rank,
        "targets": targets,
        "model_spec": spec_ref,
        "factor_references": plan["factor_references"],
    }


def checkpoint_outputs(ref, family, factors, geometry):
    if family not in FAMILIES or factors != geometry["factor_references"]:
        raise ValueError("Gate family or original basis mapping mismatch")
    snapshot = torch.load(checked(ref), map_location="cpu", weights_only=True)
    if snapshot.get("format") != "referenced-original-factors" or snapshot["version"] != 1:
        raise ValueError("Expected referenced-original-factor gate checkpoint")
    paths = [target["module_path"] for target in geometry["targets"]]
    if snapshot["manifest"]["module_paths"] != paths or set(snapshot["targets"]) != set(paths):
        raise ValueError("Expected the exact ordered model-manifest MLP targets")
    entries = {entry["module_path"]: entry for entry in snapshot["manifest"]["targets"]}
    if (
        len(snapshot["manifest"]["targets"]) != len(paths)
        or len(entries) != len(paths)
        or set(entries) != set(paths)
    ):
        raise ValueError("Duplicate or missing checkpoint target descriptors")
    outputs = []
    for target in geometry["targets"]:
        path = target["module_path"]
        envelope = snapshot["targets"][path]
        if envelope["formulation"] != family or envelope["factor_reference"] != factors[path]:
            raise ValueError("Gate family or original basis reference mismatch")
        rank = min(entries[path]["shape"])
        if (
            rank != target["rank"]
            or entries[path]["provenance"]["spectrum_scale"] != 1
            or (target["shape"] is not None and entries[path]["shape"] != target["shape"])
        ):
            raise ValueError("Checkpoint/model-manifest unscaled basis geometry mismatch")
        outputs.append(normalized_gates(envelope, rank))
    return np.stack(outputs)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def energy_profile(gates, initial):
    """Give every original component equal weight and retain no-op undefined shares."""
    if gates.ndim != 2 or gates.shape != initial.shape:
        raise ValueError("Gate/initial geometry must match")
    matrices, rank = gates.shape
    projections = len(PROJECTIONS)
    if matrices < projections or matrices % projections or rank < 4 or rank % 4:
        raise ValueError("Complete layer/projection targets and four equal rank quartiles required")
    delta = gates - initial
    energy = np.square(delta).reshape(matrices // projections, projections, rank)
    total = float(energy.sum())

    def shares(values):
        return None if total == 0 else (values / total).tolist()

    profiles = {
        "layer": shares(energy.sum(axis=(1, 2))),
        "projection": shares(energy.sum(axis=(0, 2))),
        "rank_quartile": shares(energy.reshape(matrices, 4, rank // 4).sum(axis=(0, 2))),
    }
    effective = {}
    for name, values in profiles.items():
        effective[name] = (
            None
            if values is None
            else math.exp(-math.fsum(p * math.log(p) for p in values if p > 0))
        )
    return {
        "delta_rms": rms(delta),
        "mean_gate": float(gates.mean()),
        "minimum_gate": float(gates.min()),
        "maximum_gate": float(gates.max()),
        "mean_delta": float(delta.mean()),
        "attenuation_rms_from_all_open": rms(1 - gates),
        "no_op": total == 0,
        "squared_change_energy_share": profiles,
        "effective_units_by_entropy": effective,
        "delta_rms_by_layer": np.sqrt(energy.mean(axis=(1, 2))).tolist(),
        "delta_rms_by_projection": np.sqrt(energy.mean(axis=(0, 2))).tolist(),
        "normalized_gate_outputs_sha256": content_digest(gates.tolist()),
    }


def average_ranks(values):
    values = np.asarray(values)
    ranks = np.empty(len(values), dtype=float)
    order = np.argsort(values, kind="stable")
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return ranks


def correlation(left, right):
    if len(left) < 3 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def associations(pairs):
    """Report all predeclared distance/outcome views without independence p-values."""
    records = []
    for distance in ("raw_rmse", "pattern_rmse", "absolute_delta_rms_difference"):
        for outcome in ("symmetric_mean_transfer_delta_initial", "absolute_transfer_asymmetry"):
            valid = [pair for pair in pairs if pair[distance] is not None]
            left, right = [p[distance] for p in valid], [p[outcome] for p in valid]
            records.append(
                {
                    "distance": distance,
                    "outcome": outcome,
                    "pairs": len(valid),
                    "pearson": correlation(left, right),
                    "spearman": correlation(average_ranks(left), average_ranks(right)),
                    "inference": "Descriptive; pairs share tasks, no independence p-value or seed-robustness inference.",
                }
            )
    return records


def selected_step(job):
    """Read native or accepted linked selection without manufacturing a registry."""
    has_registry = "registry_entry" in job
    has_linked = "linked_firstfit" in job
    if has_registry == has_linked:
        raise ValueError("Expected exactly one native or linked selection source")
    if has_linked:
        linked = job["linked_firstfit"]
        if linked.get("kind") != "linked_firstfit" or job["source"] != "fever":
            raise ValueError("Invalid linked first-fit selection source")
        selection = linked["original_selection"]
    else:
        selection = job["registry_entry"]["selection"]
    step = selection["step"]
    if type(step) is not int or step < 0:
        raise ValueError("Selected step must be a nonnegative integer")
    return step


def read_analysis_inputs(plan_path, summary_path):
    """Bind an already audited complete report to its original plans and controls.

    Only small plan/spec/report metadata is read here. Factor bytes stay under
    their prior immutable qualification binding; fresh stat/read-only checks are
    change guards, not another hash validation or scientific acceptance.
    """
    plan_path, summary_path = Path(plan_path), Path(summary_path)
    artifacts = json.loads((summary_path.parent / "artifacts.json").read_text())
    if checked(artifacts["summary.json"]).resolve() != summary_path.resolve():
        raise ValueError("Completed report artifact mismatch")
    summary = json.loads(summary_path.read_text())
    root_ref = reference(plan_path)
    if type(summary["selected_cells"]) is not int or summary["selected_cells"] != 192:
        raise ValueError("All three verified 8x8 transfer matrices are required")
    if summary["plan"] != root_ref or "cells.jsonl" not in artifacts:
        raise ValueError("Incomplete reporting entrypoint or transfer cell archive")
    cells = [
        json.loads(line) for line in checked(artifacts["cells.jsonl"]).read_text().splitlines()
    ]
    expected = {(f, s, d) for f in (*FAMILIES, "lora") for s in TASKS for d in TASKS}
    if (
        len(cells) != 192
        or {(c["family"], c["source"], c["destination"]) for c in cells} != expected
    ):
        raise ValueError("Incomplete transfer cell archive")
    joined = "execution_plans" in summary
    listed = summary["execution_plans"] if joined else [root_ref]
    if not listed or len({str(Path(r["path"]).resolve()) for r in listed}) != len(listed):
        raise ValueError("Incomplete or duplicate original execution plans")
    pending, scopes, seen = [root_ref], {}, {}
    while pending:
        ref = pending.pop(0)
        path = str(Path(ref["path"]).resolve())
        if path in seen:
            if seen[path] != ref:
                raise ValueError("Conflicting original execution-plan references")
            continue
        plan = json.loads(checked(ref).read_text())
        body = dict(plan)
        identity = body.pop("identity_sha256")
        if content_digest(body) != identity or identity in scopes:
            raise ValueError("Original plan canonical identity mismatch or alias")
        seen[path] = ref
        scopes[identity] = {"reference": ref, "plan": plan, "reports": {}, "report_refs": {}}
        pending.extend(plan.get("previous_plans", []))
    if {str(Path(r["path"]).resolve()): r for r in listed} != seen:
        raise ValueError("Original execution-plan graph closure differs from summary")
    # Parent edges must form a graph of original scopes, never a cycle.
    for scope in scopes.values():
        stack = [(scope["reference"], set())]
        while stack:
            ref, ancestors = stack.pop()
            path = str(Path(ref["path"]).resolve())
            if path in ancestors:
                raise ValueError("Cyclic original execution-plan graph")
            node = next(s for s in scopes.values() if s["reference"] == seen[path])
            stack.extend((r, ancestors | {path}) for r in node["plan"].get("previous_plans", []))
    first = next(iter(scopes.values()))["plan"]
    owners, families, expected_reports = {}, {}, {}
    for identity, scope in scopes.items():
        plan = scope["plan"]
        if any(
            plan.get(k) != first.get(k)
            for k in ("model", "model_spec", "contract", "batch_size", "audit", "truthful_primary")
        ):
            raise ValueError("Incompatible model or common assessment scope")
        jobs = plan["jobs"]
        if len({j["id"] for j in jobs}) != len(jobs):
            raise ValueError("Duplicate original job identifiers")
        selected = [j for j in jobs if j["source"] is not None]
        present = {j["family"] for j in selected}
        if not present or not present <= {*FAMILIES, "lora"}:
            raise ValueError("Incomplete or unknown source family")
        if "source_families" in plan and set(plan["source_families"]) != present:
            raise ValueError("Declared source families disagree with original jobs")
        if set(FAMILIES) & present:
            scope["geometry"] = target_geometry(plan)
        for family in present:
            family_jobs = [j for j in selected if j["family"] == family]
            if (
                family in families
                or len(family_jobs) != 8
                or {j["source"] for j in family_jobs} != set(TASKS)
            ):
                raise ValueError("Incomplete or overlapping source-family owner")
            families[family] = scope
        controls = {"base", *(f + "-initial" for f in FAMILIES if f in present)}
        if {j["id"] for j in jobs if j["source"] is None} != controls:
            raise ValueError("Incomplete own-scope baseline/initial controls")
        qualified = plan.get("capacity_measurement_configuration")
        qualification_refs = []
        if qualified is None:
            # Older plans bind qualification through the audited summary rather
            # than carrying the profile in the plan itself. Never infer it from
            # the full scoring reports being validated.
            for name in (
                "base",
                *("counterfact-" + f for f in (*FAMILIES, "lora") if f in present),
            ):
                qualification_key = identity + "/" + name if joined else name
                qref = summary["qualification_costs"][qualification_key]["report"]
                qpath = Path(plan["artifact_root"]) / "qualification" / name / "report.json"
                if Path(qref["path"]).resolve() != qpath.resolve():
                    raise ValueError("Legacy qualification profile is outside its own scope")
                q = json.loads(checked(qref).read_text())
                planned = next(j for j in jobs if j["id"] == name)
                if (
                    q["plan"] != identity
                    or q["job"] != planned
                    or q["qualification_only"] is not True
                    or not q["checks"]
                    or any(
                        q["checks"].get(k) is not True
                        for k in ("all_state_unchanged", "original_restored", "complete_columns")
                    )
                    or any(v is not True for v in q["checks"].values())
                    or q["device"] not in plan["devices"]
                ):
                    raise ValueError(
                        "Legacy qualification lacks exact original plan/job/device checks"
                    )
                profile = q["measurement_configuration"]
                if qualified is not None and qualified != profile:
                    raise ValueError("Legacy qualified measurement profiles disagree")
                qualified = profile
                qualification_refs.append(qref)
        runtime = json.loads(checked(plan["runtime_manifest"]).read_text())
        source = json.loads(checked(plan["source_snapshot"]).read_text())
        if (
            qualified is None
            or qualified["model"] != plan["model"]
            or qualified["batch_size"] != plan["batch_size"]
            or qualified["python"] != runtime["python"]
            or qualified["software"]
            != {
                name: runtime["packages"][name]
                for name in ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")
            }
            or qualified["scorer_sha256"] != source["files"]["suite_scoring.py"]
        ):
            raise ValueError("Qualified profile differs from bound model/runtime/scorer/batch")
        scope["qualified_profile"] = qualified
        scope["qualification_profile_evidence"] = qualification_refs
        for job in jobs:
            if job["source"] is not None:
                key = (job["family"], job["source"])
                if key in owners:
                    raise ValueError("Duplicate logical selected-model owner")
                owners[key] = (scope, job)
            elif job["family"] != (
                "base" if job["id"] == "base" else job["id"].removesuffix("-initial")
            ):
                raise ValueError("Control family differs from original job")
            key = identity + "/" + job["id"] if joined else job["id"]
            expected_reports[key] = (scope, job)
    if set(owners) != {(f, s) for f in (*FAMILIES, "lora") for s in TASKS}:
        raise ValueError("Exactly24 logical selected-model owners required")
    basis_scope = families["independent"]
    basis = basis_scope["plan"]["factor_references"]
    for scope in scopes.values():
        if "geometry" not in scope:
            # LoRA has no spectral-coordinate representation or own factors.
            # Its exact common model_spec was bound above; retain native None.
            if scope["plan"].get("factor_references") not in (None, {}, basis):
                raise ValueError("LoRA-only scope has inconsistent unused basis references")
            scope["geometry"] = basis_scope["geometry"]
            scope["geometry_source_plan"] = basis_scope["reference"]
    if set(summary["reports"]) != set(expected_reports):
        raise ValueError("Incomplete selected-model and own-scope control reports")
    work_records = {}
    for key, (scope, job) in expected_reports.items():
        plan = scope["plan"]
        ref = summary["reports"][key]
        expected_path = Path(plan["artifact_root"]) / "runs" / job["id"] / "report.json"
        if Path(ref["path"]).resolve() != expected_path.resolve():
            raise ValueError("Raw report is outside its own original job")
        report = json.loads(checked(ref).read_text())
        checks = report["checks"]
        if (
            report["job"] != job
            or report["plan"] != plan["identity_sha256"]
            or report["qualification_only"] is not False
            or not checks
            or any(
                checks.get(k) is not True
                for k in ("all_state_unchanged", "original_restored", "complete_columns")
            )
            or any(v is not True for v in checks.values())
            or set(report["columns"]) != set(plan["audit"]["columns"])
        ):
            raise ValueError("Required original full scoring verification failed")
        measurement = report["measurement_configuration"]
        if (
            measurement != scope["qualified_profile"]
            or measurement["model"] != plan["model"]
            or measurement["batch_size"] != plan["batch_size"]
            or ("measurement" in scope and scope["measurement"] != measurement)
            or report["device"] not in plan["devices"]
        ):
            raise ValueError("Raw report differs from own model/device/measurement profile")
        scope["measurement"] = measurement
        scope["reports"][job["id"]] = report
        scope["report_refs"][job["id"]] = ref
        # Use the reviewed consumer's validator; do not invent reuse/cost policy.
        work_records[key] = evaluation_work_evidence(plan, job, report)
    if any(
        scope["measurement"] != next(iter(scopes.values()))["measurement"]
        for scope in scopes.values()
    ):
        raise ValueError("Incompatible measurement configuration across original scopes")
    if "evaluation_work" in summary:
        if summary["evaluation_work"] != work_records:
            raise ValueError("Accepted consumer evaluation-work evidence differs")
    elif any(w["mode"] != "unreported_legacy" for w in work_records.values()):
        raise ValueError("Native evaluation work lacks accepted consumer evidence")
    for cell in cells:
        scope, job = owners[cell["family"], cell["source"]]
        plan, reports, refs = scope["plan"], scope["reports"], scope["report_refs"]
        dest = (
            plan["truthful_primary"] if cell["destination"] == "truthfulqa" else cell["destination"]
        )
        initial = None if cell["family"] == "lora" else cell["family"] + "-initial"
        bindings = {
            "execution_plan": scope["reference"],
            "report_evidence": refs[job["id"]],
            "base_report_evidence": refs["base"],
            "base_evidence": reports["base"]["columns"][dest],
            "initial_evidence": None if initial is None else reports[initial]["columns"][dest],
        }
        if (
            "measurement_configuration" in cell
            and cell["measurement_configuration"] != scope["qualified_profile"]
        ):
            raise ValueError("Cell measurement profile differs from its qualified scope")
        if cell["evidence"] != reports[job["id"]]["columns"][dest] or any(
            (joined or k in cell) and cell.get(k) != v for k, v in bindings.items()
        ):
            raise ValueError("Cell selected/base/initial evidence crosses original scope")
        if initial is None and (
            any(
                cell.get(k) is not None
                for k in ("initial", "delta_initial", "paired_initial", "initial_evidence")
            )
            or cell.get("initialization_status") != "unmeasured"
        ):
            raise ValueError("LoRA initialization must remain null and unmeasured")
        if initial is not None and (
            any(cell.get(k) is None for k in ("initial", "delta_initial", "paired_initial"))
            or (
                (joined or "initialization_status" in cell)
                and cell.get("initialization_status") != "measured"
            )
        ):
            raise ValueError("Gate initialization must retain its measured own-scope comparison")
    basis_guards = []
    for ref in basis.values():
        stat = Path(ref["path"]).stat()
        if stat.st_mode & 0o222:
            raise ValueError("Previously qualified original basis is no longer read-only")
        basis_guards.append(
            {
                "reference": ref,
                "stat": {
                    k: getattr(stat, k)
                    for k in (
                        "st_dev",
                        "st_ino",
                        "st_size",
                        "st_mtime_ns",
                        "st_ctime_ns",
                        "st_mode",
                    )
                },
            }
        )
    return {
        "plan": first,
        "plan_ref": root_ref,
        "summary": summary,
        "cells": cells,
        "execution_plans": listed,
        "scopes": scopes,
        "owners": owners,
        "families": families,
        "evaluation_work": work_records,
        "basis_stat_guards": basis_guards,
    }


def analyze(plan_path, summary_path, output):
    """Require the audited 192-cell report before inspecting learned gate patterns."""
    inputs = read_analysis_inputs(plan_path, summary_path)
    plan, cells = inputs["plan"], inputs["cells"]
    summary_path, output = Path(summary_path), Path(output)
    geometry = next(iter(inputs["scopes"].values()))["geometry"]
    output.mkdir(parents=True, exist_ok=False)
    profile_records, pair_records, family_summaries = [], [], {}
    for family in FAMILIES:
        scope = inputs["families"][family]
        plan, geometry = scope["plan"], scope["geometry"]
        control = next(j for j in plan["jobs"] if j["id"] == family + "-initial")
        initial = checkpoint_outputs(
            control["checkpoint"], family, plan["factor_references"], geometry
        )
        vectors, profiles = {}, {}
        for task in TASKS:
            _, job = inputs["owners"][family, task]
            values = checkpoint_outputs(
                job["checkpoint"], family, plan["factor_references"], geometry
            )
            vectors[task] = values
            profiles[task] = energy_profile(values, initial)
            profile_records.append(
                {
                    "family": family,
                    "task": task,
                    "checkpoint": job["checkpoint"],
                    "execution_plan": scope["reference"],
                    "measurement_configuration": scope["qualified_profile"],
                    "qualification_profile_evidence": scope["qualification_profile_evidence"],
                    "report_evidence": scope["report_refs"][job["id"]],
                    "initial_report_evidence": scope["report_refs"][control["id"]],
                    "selected_step": selected_step(job),
                    **profiles[task],
                }
            )
        transfer = {(c["source"], c["destination"]): c for c in cells if c["family"] == family}
        pairs = []
        for left, right in itertools.combinations(TASKS, 2):
            ld, rd = vectors[left] - initial, vectors[right] - initial
            lm, rm = profiles[left]["delta_rms"], profiles[right]["delta_rms"]
            raw = rms(vectors[left] - vectors[right])
            centered = rms(ld - rd)
            if abs(raw - centered) > 1e-12:
                raise ValueError("Shared-initialization pair-distance identity failed")
            ab, ba = transfer[left, right], transfer[right, left]
            pair = {
                "family": family,
                "left": left,
                "right": right,
                "raw_rmse": raw,
                "initialization_centered_rmse": centered,
                "pattern_rmse": None if lm == 0 or rm == 0 else rms(ld / lm - rd / rm),
                "absolute_delta_rms_difference": abs(lm - rm),
                "left_to_right_delta_initial": ab["delta_initial"],
                "right_to_left_delta_initial": ba["delta_initial"],
                "left_to_right_paired_ci95": ab["paired_initial"]["ci95"],
                "right_to_left_paired_ci95": ba["paired_initial"]["ci95"],
                "symmetric_mean_transfer_delta_initial": (ab["delta_initial"] + ba["delta_initial"])
                / 2,
                "absolute_transfer_asymmetry": abs(ab["delta_initial"] - ba["delta_initial"]),
            }
            pairs.append(pair)
        bios = next(
            p for p in pairs if {p["left"], p["right"]} == {"bios_gender", "bios_profession"}
        )
        others = [p for p in pairs if p is not bios and p["pattern_rmse"] is not None]
        family_summaries[family] = {
            "bios_pair": bios,
            "nonzero_pair_count": sum(p["pattern_rmse"] is not None for p in pairs),
            "other_nonzero_pair_pattern_distance_median": None
            if not others
            else float(np.median([p["pattern_rmse"] for p in others])),
            "bios_pattern_distance_rank_among_nonzero_pairs": None
            if bios["pattern_rmse"] is None
            else 1 + sum(p["pattern_rmse"] < bios["pattern_rmse"] for p in others),
            "no_op_tasks": [task for task in TASKS if profiles[task]["no_op"]],
            "associations": associations(pairs),
            "raw_vs_pattern_distance_spearman": correlation(
                average_ranks([p["raw_rmse"] for p in pairs if p["pattern_rmse"] is not None]),
                average_ranks([p["pattern_rmse"] for p in pairs if p["pattern_rmse"] is not None]),
            ),
        }
        pair_records.extend(pairs)
    for guard in inputs["basis_stat_guards"]:
        current = Path(guard["reference"]["path"]).stat()
        if any(getattr(current, key) != value for key, value in guard["stat"].items()):
            raise ValueError("Original basis stat changed during analysis; review required")
    for name, rows in (("profiles.jsonl", profile_records), ("pairs.jsonl", pair_records)):
        (output / name).write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    result = {
        "analysis_source": reference(__file__),
        "plan": inputs["plan_ref"],
        "execution_plans": inputs["execution_plans"],
        "evaluation_work": inputs["evaluation_work"],
        "basis_execution_plan": inputs["families"]["independent"]["reference"],
        "basis_stat_guards": inputs["basis_stat_guards"],
        "basis_guard_scope": "Fresh stat/read-only change guards under prior immutable qualification; no new factor hash pass.",
        "transfer_summary": reference(summary_path),
        "hypotheses": inputs["plan"]["exploratory_hypotheses"],
        "families": family_summaries,
        "geometry": {
            key: geometry[key]
            for key in ("layers", "target_count", "rank", "component_count", "model_spec")
        },
        "weighting": f"Equal weight per original component: {geometry['target_count']} matrices x {geometry['rank']} coordinates. "
        "All matrices have equal rank, so matrix, layer and projection dimension weights are balanced. "
        "No singular-value, activation or output-sensitivity weighting is used. "
        "Distances use CPU FP32 sigmoid outputs cast to float64. Pattern vectors divide initialization-centered "
        "changes by their RMS; no additional component-mean centering. Raw pairwise gate RMSE equals "
        "initialization-centered pair RMSE because the initialization is shared. Zero-change directions are undefined.",
        "profile_definition": f"Fractions of total squared initialization-centered change by {geometry['layers']} layers, "
        "three projections and four contiguous original-rank quartiles; entropy effective-unit counts "
        f"have uniform references {geometry['layers']}, 3 and 4. No-op fractions and effective counts are undefined.",
        "limits": "One Bios pair and one selected seed per task/family; no independent task-pair replication, "
        "clustering, semantic localization, causal attribution or robustness claim. "
        "Task settings mix differences in data, prompts, labels and objectives. "
        "Associations use learned transfer relative to initialization and do not choose checkpoints or tune an intervention.",
        "hypothesis_evidence": [
            "Bios similarity: a smaller normalized-pattern distance than the other-pair median supports the declared descriptive direction; a larger distance opposes it.",
            "Concentration: energy shares and entropy effective-unit counts near the uniform references oppose concentration; concentrated shares and fewer effective units support it descriptively.",
            "Magnitude versus pattern: compare raw and normalized distance ordering directly; ordering agreement weakens a claim of separation, while changed ordering shows that normalization matters here.",
            "Behavioral association: retain every declared Pearson/Spearman view; correlations near zero oppose a descriptive association here. Nonzero correlations cannot establish causality, significance or seed robustness.",
        ],
    }
    write_json(output / "summary.json", result)
    plot(pair_records, profile_records, output, geometry)
    lines = [
        "# Descriptive comparison of learned gate changes",
        "",
        (
            "The complete independent, cutoff and LoRA transfer grids were audited before this analysis. "
            "Only the two gate families have a common original spectral-coordinate representation."
        ),
        "",
        "| Family | Bios pattern distance | Other-pair median | Bios distance rank | No-op tasks |",
        "|---|---:|---:|---:|---|",
    ]
    for family, values in family_summaries.items():
        distance = values["bios_pair"]["pattern_rmse"]
        median = values["other_nonzero_pair_pattern_distance_median"]
        lines.append(
            f"| {family} | {distance if distance is not None else 'undefined'} | "
            f"{median if median is not None else 'undefined'} | "
            f"{values['bios_pattern_distance_rank_among_nonzero_pairs']} | "
            f"{', '.join(values['no_op_tasks']) or 'none'} |"
        )
    lines.extend(
        [
            "",
            result["weighting"],
            "",
            result["profile_definition"],
            "",
            result["limits"],
            "",
            (
                "The Bios ordering addresses the predeclared similarity direction descriptively; one pair cannot "
                "establish a dataset-domain cluster. Layer/projection/rank profiles distinguish concentrated from "
                "diffuse changes relative to the uniform references. Raw-versus-pattern distance rank agreement "
                "shows how much magnitude normalization changes the comparison. Full Pearson/Spearman associations "
                "with symmetric transfer and transfer asymmetry are retained in `summary.json`, including null or "
                "weak associations; they are not significance tests."
            ),
            "",
            (
                "See `profiles.jsonl` for magnitudes and concentration profiles, `pairs.jsonl` for all pairwise "
                "distances and both transfer directions, and the two PNG figures for descriptive views."
            ),
            "",
        ]
    )
    (output / "results.md").write_text("\n".join(lines))
    write_json(
        output / "artifacts.json",
        {
            name: reference(output / name)
            for name in (
                "summary.json",
                "profiles.jsonl",
                "pairs.jsonl",
                "distances.png",
                "profiles.png",
                "results.md",
            )
        },
    )
    return result


def plot(pairs, profiles, output, geometry):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 11), constrained_layout=True)
    for i, family in enumerate(FAMILIES):
        lookup = {frozenset((p["left"], p["right"])): p for p in pairs if p["family"] == family}
        no_ops = {p["task"] for p in profiles if p["family"] == family and p["no_op"]}
        for j, key in enumerate(("raw_rmse", "pattern_rmse")):
            matrix = np.full((8, 8), np.nan)
            for a, left in enumerate(TASKS):
                for b, right in enumerate(TASKS):
                    value = (
                        (0 if key == "raw_rmse" or left not in no_ops else None)
                        if a == b
                        else lookup[frozenset((left, right))][key]
                    )
                    matrix[a, b] = np.nan if value is None else value
            ax = axes[i, j]
            color = plt.get_cmap("viridis").copy()
            color.set_bad("#dddddd")
            image = ax.imshow(np.ma.masked_invalid(matrix), cmap=color, vmin=0)
            ax.set_title(f"{family}: {key}")
            ax.set_xticks(range(8), TASKS, rotation=65, ha="right")
            ax.set_yticks(range(8), TASKS)
            fig.colorbar(image, ax=ax, shrink=0.7)
    fig.savefig(output / "distances.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(17, 8), constrained_layout=True)
    for i, family in enumerate(FAMILIES):
        rows = {p["task"]: p for p in profiles if p["family"] == family}
        for j, (key, labels) in enumerate(
            (
                ("layer", list(range(geometry["layers"]))),
                ("projection", PROJECTIONS),
                (
                    "rank_quartile",
                    tuple(
                        f"{i * (geometry['rank'] // 4) + 1}–{(i + 1) * (geometry['rank'] // 4)}"
                        for i in range(4)
                    ),
                ),
            )
        ):
            matrix = np.array(
                [
                    [np.nan] * len(labels)
                    if rows[task]["squared_change_energy_share"][key] is None
                    else rows[task]["squared_change_energy_share"][key]
                    for task in TASKS
                ]
            )
            ax = axes[i, j]
            color = plt.get_cmap("magma").copy()
            color.set_bad("#dddddd")
            image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", vmin=0, cmap=color)
            ax.set_title(f"{family}: fraction of squared change by {key}")
            ax.set_yticks(range(8), TASKS)
            positions = (
                sorted(
                    set(range(0, geometry["layers"], max(1, geometry["layers"] // 7)))
                    | {geometry["layers"] - 1}
                )
                if j == 0
                else range(len(labels))
            )
            ax.set_xticks(positions, [labels[p] for p in positions], rotation=65 if j == 1 else 0)
            if j == 0:
                ax.set_xlabel(
                    f"Model layer (0–{geometry['layers'] - 1}); gray rows have no learned change"
                )
            fig.colorbar(image, ax=ax, shrink=0.7)
    fig.savefig(output / "profiles.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--transfer-summary", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    analyze(args.plan, args.transfer_summary, args.output)
