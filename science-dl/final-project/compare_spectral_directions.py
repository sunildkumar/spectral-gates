"""Compare saved independent gates, rank-1 LoRA, and LASER on original MLP SVDs.

Read the frozen transfer plan, the original model tensors and the historical
CounterFact LASER grid. Measure paired-direction weight changes and the
residual LoRA energy on CPU. Write reproducible numerical records without
loading a language model, training, or scoring any examples.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from analyze_transfer_gates import PROJECTIONS, average_ranks, correlation, normalized_gates
from intervention_geometry import MODEL_REVISION, TICKET025_IDENTITY
from qwen_gates import MODEL, _digest, _factor_digests
from supervised_tasks import TASKS, checked, write_json
from transfer_campaign import load_plan, reference

PATHS = tuple(f"model.layers.{layer}.mlp.{name}" for layer in range(28) for name in PROJECTIONS)
LASER_FRACTIONS = frozenset([0.01, 0.05, 0.1, 0.2, 0.6, 0.8, 0.9])


def signed_lora_diagonal(u, vh, a, b, scaling):
    """Project the rank-one update into paired SVD directions in float64."""
    left = u.T @ b
    right = vh @ a
    diagonal = scaling * left * right
    total = float(scaling**2 * np.dot(a, a) * np.dot(b, b))
    captured = float(np.dot(diagonal, diagonal))
    reduced = float(scaling**2 * np.dot(left, left) * np.dot(right, right))
    if captured > reduced * (1 + 2e-5) or reduced > total * (1 + 2e-5):
        raise ValueError("Projected energy exceeds the enclosing update energy")
    # Enforce the nested energy partition up to saved FP32 orthogonality error.
    reduced = min(total, reduced)
    captured = min(reduced, captured)
    return diagonal, total, reduced - captured, total - reduced


def cosine(left, right):
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.clip(np.dot(left, right) / denom, -1, 1)) if denom else None


def quartile_means(values):
    return np.mean(values.reshape(4, -1), axis=1).tolist()


def laser_overlap(attenuation, retained):
    """Compare a same-size most-attenuated mask with the archived suffix."""
    rank = len(attenuation)
    count = rank - retained
    if not 0 < count < rank:
        raise ValueError("Expected a strict, nonempty suffix")
    top = np.argsort(-attenuation, kind="stable")[:count]
    shared = int(np.count_nonzero(top >= retained))
    boundary = attenuation[top[-1]]
    return {
        "suppressed_count": count,
        "shared_count": shared,
        "recall": shared / count,
        "random_equal_count_recall": count / rank,
        "boundary_tied_components": int(np.count_nonzero(attenuation == boundary)),
    }


def laser_choices(archive):
    integrity = json.loads((archive / "archive.json").read_text())
    result_ref = reference(archive / "results.json")
    selection_ref = reference(archive / "selection.json")
    for ref in (result_ref, selection_ref):
        if ref["sha256"] != integrity["sha256"][Path(ref["path"]).name]:
            raise ValueError("Historical LASER archive hash mismatch")
    selection = json.loads(Path(selection_ref["path"]).read_text())
    if selection["revision"] != MODEL_REVISION or not selection["full_calibration"]:
        raise ValueError("Expected complete, pinned CounterFact calibration")
    rows = json.loads(Path(result_ref["path"]).read_text())
    baseline = next(row for row in rows if row["kind"] == "baseline")
    groups = {path: [] for path in PATHS}
    for row in rows:
        if row["kind"] == "intervention":
            groups[row["matrix"].removesuffix(".weight")].append(row)
    if len(rows) != 589 or any(
        len(group) != 7 or {row["fraction"] for row in group} != LASER_FRACTIONS
        for group in groups.values()
    ):
        raise ValueError("Expected all 588 verified historical LASER candidates")

    def selection_key(row):
        return -row["metrics"]["accuracy"], row["metrics"]["answer_cross_entropy_token_mean"]

    choices = {path: min(group, key=selection_key) for path, group in groups.items()}
    if (
        min(choices.values(), key=selection_key)["candidate_id"]
        != selection["selected"]["candidate_id"]
    ):
        raise ValueError("Historical LASER winner did not reproduce")
    return (
        choices,
        baseline["metrics"]["accuracy"],
        selection["selected"]["candidate_id"],
        [result_ref, selection_ref, reference(archive / "archive.json")],
    )


def checkpoint(plan, jobs, task, family):
    job = jobs[task, family]
    ref = job["checkpoint"]
    snapshot = torch.load(checked(ref), map_location="cpu", weights_only=True)
    selected = job.get("registry_entry")
    if selected:
        report = json.loads(checked(selected["report"]).read_text())
        if selected["selected"] != ref or report["selection"] != selected["selection"]:
            raise ValueError(f"Selected-checkpoint mismatch for {task} {family}")
    elif task != "initial":
        raise ValueError(f"Missing selected-checkpoint registry for {task} {family}")
    if family == "independent":
        if snapshot["version"] != 1 or snapshot["format"] != "referenced-original-factors":
            raise ValueError("Expected referenced original SVD factors")
        manifest = snapshot["manifest"]
        if manifest["model"] != MODEL or manifest["model_revision"] != MODEL_REVISION:
            raise ValueError("Unexpected independent-gate base")
        if (
            manifest["module_paths"] != list(PATHS)
            or set(snapshot["targets"]) != set(PATHS)
            or (selected and selected["factors"]["sources"] != plan["factor_references"])
        ):
            raise ValueError("Independent-gate target or factor coverage mismatch")
    else:
        if snapshot["version"] != 2 or snapshot["format"] != "qwen-mlp-peft-lora":
            raise ValueError("Expected selected PEFT LoRA checkpoint")
        identity = snapshot["manifest"]["adaptation_identity"]
        if (
            identity != selected["adaptation"]["identity"]
            or identity["model"] != MODEL
            or identity["revision"] != MODEL_REVISION
            or identity["rank"] != 1
            or identity["alpha"] != 1
            or identity["scaling"] != 1
            or [entry["module_path"] for entry in snapshot["manifest"]["targets"]] != list(PATHS)
            or set(snapshot["adapters"])
            != {f"{path}.lora_{letter}.weight" for path in PATHS for letter in ("A", "B")}
        ):
            raise ValueError("Unexpected LoRA identity, targets, or adapter tensors")
    return snapshot


def load_factor(ref, path, base):
    factor = torch.load(checked(ref), map_location="cpu", weights_only=True)
    manifest = factor["manifest"]
    if (
        factor["version"] != 1
        or manifest["model"] != MODEL
        or manifest["model_revision"] != MODEL_REVISION
        or manifest["module_paths"] != [path]
        or set(factor["targets"]) != {path}
    ):
        raise ValueError("Unexpected original factor checkpoint")
    entry = manifest["targets"][0]
    provenance = entry["provenance"]
    source_weight = base.get_tensor(f"{path}.weight").float()
    state = factor["targets"][path]["state_dict"]
    rank = min(source_weight.shape)
    if (
        entry["module_path"] != path
        or entry["shape"] != list(source_weight.shape)
        or provenance["source_weight_sha256"] != _digest(source_weight)
        or provenance["source_bias_sha256"] is not None
        or state.get("bias") is not None
        or provenance["factor_sha256"] != _factor_digests(state)
        or provenance["spectrum_scale"] != 1
        or rank != 1024
        or tuple(state["U"].shape) != (source_weight.shape[0], rank)
        or tuple(state["Vh"].shape) != (rank, source_weight.shape[1])
        or tuple(state["s"].shape) != (rank,)
    ):
        raise ValueError(f"Original factor and source-weight mismatch for {path}")
    u, s, vh = (state[name].double().numpy() for name in ("U", "s", "Vh"))
    if not (
        np.isfinite(u).all()
        and np.isfinite(s).all()
        and np.isfinite(vh).all()
        and np.all(s >= 0)
        and np.all(s[:-1] >= s[1:])
    ):
        raise ValueError(f"Invalid saved factors for {path}")
    return u, s, vh, entry


def gate_vector(snapshot, path, ref, factor):
    envelope = snapshot["targets"][path]
    entry = snapshot["manifest"]["targets"][PATHS.index(path)]
    if (
        envelope["formulation"] != "independent"
        or envelope["factor_reference"] != ref
        or any(entry[key] != factor[key] for key in ("module_path", "shape", "provenance"))
    ):
        raise ValueError(f"Gate checkpoint did not use the original factor for {path}")
    return normalized_gates(envelope, min(entry["shape"]))


def adapter_vectors(snapshot, path, factor):
    entry = snapshot["manifest"]["targets"][PATHS.index(path)]
    a, b = (snapshot["adapters"][f"{path}.lora_{name}.weight"] for name in ("A", "B"))
    m, n = factor["shape"]
    if (
        entry["shape"] != [m, n]
        or tuple(a.shape) != (1, n)
        or tuple(b.shape) != (m, 1)
        or a.dtype != torch.float32
        or b.dtype != torch.float32
        or not bool(a.isfinite().all())
        or not bool(b.isfinite().all())
    ):
        raise ValueError(f"Invalid LoRA weight or adapter shape for {path}")
    return a.flatten().double().numpy(), b.flatten().double().numpy()


def matrix_record(task, path, s, gate, initial, diagonal, total, mixed, complement):
    residual = mixed + complement
    attenuation = 1 - gate
    change = -attenuation * s
    learned = (gate - initial) * s
    return {
        "task": task,
        "matrix": path,
        "lora_update_squared_frobenius": total,
        "lora_residual_squared_frobenius": residual,
        "lora_mixed_in_reduced_basis_energy": mixed,
        "lora_outside_reduced_basis_energy": complement,
        "lora_outside_paired_energy_share": residual / total if total else None,
        "lora_outside_paired_norm_fraction": math.sqrt(residual / total) if total else None,
        "gate_learned_noop": bool(np.array_equal(initial, gate)),
        "gate_mean_attenuation_by_rank_quartile": quartile_means(attenuation),
        "lora_mean_signed_change_by_rank_quartile": quartile_means(diagonal),
        "fraction_lora_paired_coordinates_weakened": float(np.mean(diagonal < 0))
        if total
        else None,
        "gate_attenuation_rank_spearman": correlation(
            np.arange(len(s)), average_ranks(attenuation)
        ),
        "lora_gate_signed_cosine": cosine(diagonal, change),
        "lora_learned_gate_signed_cosine": cosine(diagonal, learned),
        "lora_gate_signed_spearman": correlation(average_ranks(diagonal), average_ranks(change)),
    }


def summarize(records, lasers):
    metrics = (
        "lora_outside_paired_energy_share",
        "lora_gate_signed_cosine",
        "lora_learned_gate_signed_cosine",
        "lora_gate_signed_spearman",
        "gate_attenuation_rank_spearman",
        "fraction_lora_paired_coordinates_weakened",
    )
    result = {"tasks": {}}
    for task in TASKS:
        group = [r for r in records if r["task"] == task]
        total = sum(r["lora_update_squared_frobenius"] for r in group)
        residual = sum(r["lora_residual_squared_frobenius"] for r in group)
        summary = {
            "matrices": len(group),
            "lora_zero_updates": sum(r["lora_update_squared_frobenius"] == 0 for r in group),
            "gate_learned_noops": sum(r["gate_learned_noop"] for r in group),
            "lora_pooled_outside_paired_energy_share": residual / total if total else None,
            "lora_pooled_mixed_in_reduced_basis_energy_share": (
                sum(r["lora_mixed_in_reduced_basis_energy"] for r in group) / total
                if total
                else None
            ),
            "lora_pooled_outside_reduced_basis_energy_share": (
                sum(r["lora_outside_reduced_basis_energy"] for r in group) / total
                if total
                else None
            ),
            "mean_gate_attenuation_by_rank_quartile": np.mean(
                [r["gate_mean_attenuation_by_rank_quartile"] for r in group], axis=0
            ).tolist(),
        }
        for metric in metrics:
            values = [r[metric] for r in group if r[metric] is not None]
            summary[metric] = {
                "median": float(np.median(values)) if values else None,
                "n": len(values),
            }
        result["tasks"][task] = summary
    result["laser"] = {}
    for label, group in (
        ("all_matrix_choices", lasers),
        ("strict_calibration_improvements", [r for r in lasers if r["accuracy_delta"] > 0]),
        ("global_archive_winner", [r for r in lasers if r["global_winner"]]),
    ):
        result["laser"][label] = {
            "matrices": len(group),
            "mean_recall": float(np.mean([r["recall"] for r in group])) if group else None,
            "mean_equal_count_random_recall": float(
                np.mean([r["random_equal_count_recall"] for r in group])
            )
            if group
            else None,
            "mean_recall_minus_random": float(
                np.mean([r["recall"] - r["random_equal_count_recall"] for r in group])
            )
            if group
            else None,
        }
    return result


def run(plan_path, laser_archive, output):
    plan = load_plan(plan_path)
    if (
        plan["identity_sha256"] != TICKET025_IDENTITY
        or plan["model"] != {"name": MODEL, "revision": MODEL_REVISION}
        or set(plan["factor_references"]) != set(PATHS)
    ):
        raise ValueError("Unexpected original Qwen3 transfer evidence")
    jobs = {(job["source"], job["family"]): job for job in plan["jobs"]}
    jobs["initial", "independent"] = next(
        job for job in plan["jobs"] if job["id"] == "independent-initial"
    )
    choices, baseline, winner, laser_refs = laser_choices(laser_archive)
    base_path = (
        Path(plan["model_cache"])
        / "hub"
        / "models--Qwen--Qwen3-0.6B-Base"
        / "snapshots"
        / MODEL_REVISION
        / "model.safetensors"
    )
    snapshots = {
        (task, family): checkpoint(plan, jobs, task, family)
        for task in TASKS
        for family in ("independent", "lora")
    }
    initial = checkpoint(plan, jobs, "initial", "independent")
    base_digests = {
        snapshots[task, "lora"]["manifest"]["adaptation_identity"]["base_sha256"] for task in TASKS
    }
    if len(base_digests) != 1:
        raise ValueError("LoRA fits disagree on frozen backbone identity")
    for task in TASKS:
        left = jobs[task, "independent"]["registry_entry"]["data"]
        right = jobs[task, "lora"]["registry_entry"]["data"]
        if any(left[role] != right[role] for role in ("fitting", "selection")):
            raise ValueError(f"Gate and LoRA task roles differ for {task}")

    records, lasers = [], []
    shape = (len(TASKS), len(PATHS), 1024)
    changes = np.empty(shape)
    learned = np.empty(shape)
    diagonals = np.empty(shape)
    spectra = np.empty(shape[1:])
    output.mkdir(parents=True, exist_ok=False)
    with safe_open(str(base_path), framework="pt", device="cpu") as base:
        for j, path in enumerate(PATHS):
            ref = plan["factor_references"][path]
            u, s, vh, factor = load_factor(ref, path, base)
            spectra[j] = s
            start = gate_vector(initial, path, ref, factor)
            for i, task in enumerate(TASKS):
                gate = gate_vector(snapshots[task, "independent"], path, ref, factor)
                adapter = snapshots[task, "lora"]
                a, b = adapter_vectors(adapter, path, factor)
                scaling = adapter["manifest"]["adaptation_identity"]["scaling"]
                diagonal, total, mixed, complement = signed_lora_diagonal(u, vh, a, b, scaling)
                changes[i, j] = (gate - 1) * s
                learned[i, j] = (gate - start) * s
                diagonals[i, j] = diagonal
                records.append(
                    matrix_record(task, path, s, gate, start, diagonal, total, mixed, complement)
                )
                if task == "counterfact":
                    choice = choices[path]
                    lasers.append(
                        {
                            "matrix": path,
                            "candidate": choice["candidate_id"],
                            "retained_rank": choice["retained_rank"],
                            "accuracy_delta": choice["metrics"]["accuracy"] - baseline,
                            "global_winner": choice["candidate_id"] == winner,
                            **laser_overlap(1 - gate, choice["retained_rank"]),
                        }
                    )

    for name, rows in (("direction-matrices.jsonl", records), ("laser-overlap.jsonl", lasers)):
        with (output / name).open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    np.savez_compressed(
        output / "direction-vectors.npz",
        tasks=TASKS,
        matrices=PATHS,
        singular_values=spectra,
        gates_minus_dense=changes,
        gates_minus_initial=learned,
        lora_paired=diagonals,
    )
    write_json(output / "summary.json", summarize(records, lasers))
    write_json(
        output / "provenance.json",
        {
            "model": plan["model"],
            "plan": reference(plan_path),
            "base": reference(base_path),
            "lora_backbone_identity": base_digests.pop(),
            "factors": plan["factor_references"],
            "laser": laser_refs,
            "numpy_version": np.__version__,
            "torch_version": str(torch.__version__),
            "source": reference(__file__),
            "checkpoints": [
                {
                    "task": task,
                    "family": family,
                    "checkpoint": job["checkpoint"],
                    "report": (job.get("registry_entry") or {}).get("report"),
                }
                for (task, family), job in jobs.items()
                if (task, family) in snapshots or (task, family) == ("initial", "independent")
            ],
            "outputs": [reference(path) for path in sorted(output.iterdir())],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--laser-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.plan, args.laser_archive, args.output)
