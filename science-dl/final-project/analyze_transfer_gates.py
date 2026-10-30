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
from supervised_campaign import write_json
from supervised_tasks import TASKS, checked
from transfer_campaign import content_digest, load_plan, reference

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


def checkpoint_outputs(ref, family, factors):
    snapshot = torch.load(checked(ref), map_location="cpu", weights_only=True)
    if snapshot.get("format") != "referenced-original-factors" or snapshot["version"] != 1:
        raise ValueError("Expected referenced-original-factor gate checkpoint")
    paths = [f"model.layers.{layer}.mlp.{proj}" for layer in range(28) for proj in PROJECTIONS]
    if snapshot["manifest"]["module_paths"] != paths or set(snapshot["targets"]) != set(paths):
        raise ValueError("Expected the same 84 ordered original MLP targets")
    entries = {entry["module_path"]: entry for entry in snapshot["manifest"]["targets"]}
    outputs = []
    for path in paths:
        envelope = snapshot["targets"][path]
        if envelope["formulation"] != family or envelope["factor_reference"] != factors[path]:
            raise ValueError("Gate family or original basis reference mismatch")
        rank = min(entries[path]["shape"])
        if rank != 1024 or entries[path]["provenance"]["spectrum_scale"] != 1:
            raise ValueError("Expected original unscaled rank-1024 bases")
        outputs.append(normalized_gates(envelope, rank))
    return np.stack(outputs)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def energy_profile(gates, initial):
    """Give every original component equal weight and retain no-op undefined shares."""
    delta = gates - initial
    energy = np.square(delta).reshape(28, 3, 1024)
    total = float(energy.sum())

    def shares(values):
        return None if total == 0 else (values / total).tolist()

    profiles = {
        "layer": shares(energy.sum(axis=(1, 2))),
        "projection": shares(energy.sum(axis=(0, 2))),
        "rank_quartile": shares(energy.reshape(84, 4, 256).sum(axis=(0, 2))),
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


def analyze(plan_path, summary_path, output):
    """Require the audited 192-cell report before inspecting learned gate patterns."""
    plan = load_plan(plan_path)
    summary_path, output = Path(summary_path), Path(output)
    artifacts = json.loads((summary_path.parent / "artifacts.json").read_text())
    if checked(artifacts["summary.json"]).resolve() != summary_path.resolve():
        raise ValueError("Completed report artifact mismatch")
    summary = json.loads(summary_path.read_text())
    if summary["selected_cells"] != 192 or summary["plan"] != reference(plan_path):
        raise ValueError("All three verified 8x8 transfer matrices are required")
    for ref in summary["reports"].values():
        report = json.loads(checked(ref).read_text())
        if (
            report["plan"] != plan["identity_sha256"]
            or not report["checks"]
            or not all(report["checks"].values())
        ):
            raise ValueError("Required scoring verification failed")
    if len(summary["reports"]) != 27:
        raise ValueError("Incomplete selected-model and shared-control reports")
    cells = [
        json.loads(line) for line in checked(artifacts["cells.jsonl"]).read_text().splitlines()
    ]
    expected = {
        (family, source, dest)
        for family in (*FAMILIES, "lora")
        for source in TASKS
        for dest in TASKS
    }
    if (
        len(cells) != 192
        or {(c["family"], c["source"], c["destination"]) for c in cells} != expected
    ):
        raise ValueError("Incomplete transfer cell archive")
    for ref in plan["factor_references"].values():
        checked(ref)
    output.mkdir(parents=True, exist_ok=False)
    profile_records, pair_records, family_summaries = [], [], {}
    for family in FAMILIES:
        control = next(j for j in plan["jobs"] if j["id"] == family + "-initial")
        initial = checkpoint_outputs(control["checkpoint"], family, plan["factor_references"])
        vectors, profiles = {}, {}
        for task in TASKS:
            job = next(j for j in plan["jobs"] if j["family"] == family and j["source"] == task)
            values = checkpoint_outputs(job["checkpoint"], family, plan["factor_references"])
            vectors[task] = values
            profiles[task] = energy_profile(values, initial)
            profile_records.append(
                {
                    "family": family,
                    "task": task,
                    "checkpoint": job["checkpoint"],
                    "selected_step": job["registry_entry"]["selection"]["step"],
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
    for name, rows in (("profiles.jsonl", profile_records), ("pairs.jsonl", pair_records)):
        (output / name).write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    result = {
        "analysis_source": reference(__file__),
        "plan": reference(plan_path),
        "transfer_summary": reference(summary_path),
        "hypotheses": plan["exploratory_hypotheses"],
        "families": family_summaries,
        "weighting": "Equal weight per original component: 84 matrices x 1024 coordinates. "
        "All matrices have equal rank, so matrix, layer and projection dimension weights are balanced. "
        "No singular-value, activation or output-sensitivity weighting is used. "
        "Distances use CPU FP32 sigmoid outputs cast to float64. Pattern vectors divide initialization-centered "
        "changes by their RMS; no additional component-mean centering. Raw pairwise gate RMSE equals "
        "initialization-centered pair RMSE because the initialization is shared. Zero-change directions are undefined.",
        "profile_definition": "Fractions of total squared initialization-centered change by 28 layers, "
        "three projections and four contiguous original-rank quartiles; entropy effective-unit counts "
        "have uniform references 28, 3 and 4. No-op fractions and effective counts are undefined.",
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
    plot(pair_records, profile_records, output)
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


def plot(pairs, profiles, output):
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
                ("layer", list(range(28))),
                ("projection", PROJECTIONS),
                ("rank_quartile", ("1–256", "257–512", "513–768", "769–1024")),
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
            positions = (0, 4, 8, 12, 16, 20, 24, 27) if j == 0 else range(len(labels))
            ax.set_xticks(positions, [labels[p] for p in positions], rotation=65 if j == 1 else 0)
            if j == 0:
                ax.set_xlabel("Model layer (0–27); gray rows have no learned change")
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
