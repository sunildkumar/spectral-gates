"""Measure independent gate movement hidden by near-one absolute heatmaps.

Compare saved GPU gate outputs at initialization, step 400 and step 956 in the
same original SVD coordinates. Compact checkpoint logits and immutable factor
references validate alignment; CPU sigmoid is a roundoff check, not a replacement
for the recorded outputs. Export exact gate arrays, distributions, per-matrix
summaries and explicitly clipped change heatmaps without model evaluation or SVD.
"""

import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MOVEMENT = 1e-4
QUANTILES = (0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def reference(path):
    return {"path": str(Path(path).resolve()), "sha256": digest(path)}


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def fraction(mask):
    return {"count": int(np.count_nonzero(mask)), "fraction": float(np.mean(mask))}


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "mean_absolute": float(np.abs(values).mean()),
        "quantiles_linear": dict(
            zip(map(str, QUANTILES), map(float, np.quantile(values, QUANTILES)), strict=True)
        ),
    }


def movement(delta):
    delta = np.asarray(delta, dtype=np.float64)
    return distribution(delta) | {
        "thresholds": {
            str(epsilon): {
                "up": fraction(delta > epsilon),
                "down": fraction(delta < -epsilon),
                "within": fraction(np.abs(delta) <= epsilon),
            }
            for epsilon in (0, 1e-6, MOVEMENT, 1e-3, 0.01, 0.05, 0.1)
        }
    }


def summarize_gates(gates, initial):
    return {
        "g": distribution(gates),
        "delta_from_nominal_099": distribution(gates - 0.99),
        "movement_from_actual_initial": movement(gates - initial),
        "below": {str(t): fraction(gates < t) for t in (0.9, 0.5, 0.1)},
        "near_one": {str(t): fraction(gates >= t) for t in (0.999, 0.9999, 1.0)},
    }


def load_states(root):
    parent, final = root / "independent-v1", root / "independent-first-pass-v1"
    files = {
        "initial": (parent / "initial-gates.pt", parent / "initial-profile.json"),
        "400": (parent / "checkpoint-400/gates.pt", parent / "final-profile.json"),
        "956": (final / "final/gates.pt", final / "final-profile.json"),
    }
    checkpoints, profiles, references = {}, {}, {}
    for name, (checkpoint, profile) in files.items():
        checkpoints[name] = torch.load(checkpoint, map_location="cpu", weights_only=True)
        profiles[name] = json.loads(profile.read_text())
        references[name] = {"checkpoint": reference(checkpoint), "profile": reference(profile)}
    manifest = checkpoints["initial"]["manifest"]
    paths = manifest["module_paths"]
    if len(paths) != 84 or any(c["manifest"] != manifest for c in checkpoints.values()):
        raise ValueError("States do not share the exact ordered original gate manifest")
    bases = {path: checkpoints["initial"]["targets"][path]["factor_reference"] for path in paths}
    matrices, roundoff = {}, {}
    for name in files:
        if list(profiles[name]["targets"]) != paths:
            raise ValueError("Profile matrix order differs from the checkpoint manifest")
        values, errors = [], []
        for path in paths:
            envelope = checkpoints[name]["targets"][path]
            profile = profiles[name]["targets"][path]
            logits = envelope["state_dict"]["gate_logits"]
            if (
                envelope["formulation"] != "independent"
                or envelope["factor_reference"] != bases[path]
                or tuple(logits.shape) != (1024,)
                or not torch.equal(logits, torch.tensor(profile["gate_logits"], dtype=logits.dtype))
            ):
                raise ValueError(f"Checkpoint/profile/basis mismatch: {name}, {path}")
            g = np.asarray(profile["gates"], dtype=np.float64)
            error = np.abs(torch.sigmoid(logits).double().numpy() - g)
            if np.max(error) > 2e-7 or not np.all((g >= 0) & (g <= 1)):
                raise ValueError("Recorded gate output differs from sigmoid beyond FP32 roundoff")
            values.append(g)
            errors.append(float(error.max()))
        matrices[name] = np.asarray(values)
        roundoff[name] = max(errors)
    if not np.all(matrices["initial"] == matrices["initial"][0, 0]):
        raise ValueError("Expected uniform original near-open initialization")
    if abs(matrices["initial"][0, 0] - 0.99) > 1e-6:
        raise ValueError("Unexpected initial gate value")
    for ref in bases.values():
        if digest(ref["path"]) != ref["sha256"]:
            raise ValueError("Original SVD factor bytes changed")
    parent_report = json.loads((parent / "report.json").read_text())
    final_report = json.loads((final / "report.json").read_text())
    runner400 = json.loads((parent / "checkpoint-400/runner.json").read_text())
    runner956 = json.loads((final / "final/runner.json").read_text())
    if (
        parent_report["status"] != "complete"
        or parent_report["final_step"] != 400
        or final_report["status"] != "complete"
        or final_report["final_step"] != 956
        or runner400["global_step"] != 400
        or runner956["global_step"] != 956
        or parent_report["factor_sources"] != bases
        or final_report["factor_sources"] != bases
    ):
        raise ValueError("Run/checkpoint identities do not match the named states")
    sources = {
        "states": references,
        "original_factors": bases,
        "parent_report": reference(parent / "report.json"),
        "continuation_report": reference(final / "report.json"),
        "parent_checkpoint_runner": reference(parent / "checkpoint-400/runner.json"),
        "final_runner": reference(final / "final/runner.json"),
        "continuation_lineage": reference(final / "lineage.json"),
        "executed_original_sources": parent_report["sources"],
        "executed_continuation_driver": final_report["continuation"]["driver"],
        "cpu_sigmoid_max_absolute_error": roundoff,
    }
    for name, sha in parent_report["sources"].items():
        if digest(parent / "executed-source" / name) != sha:
            raise ValueError("Original executed source archive changed")
    driver = final_report["continuation"]["driver"]
    if digest(final / "executed-continuation.py") != driver["sha256"]:
        raise ValueError("Executed continuation driver changed")
    return paths, matrices, sources


def plots(output, paths, states):
    initial, middle, final = (states[key] for key in ("initial", "400", "956"))
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for key, label in (("400", "Step 400"), ("956", "Step 956")):
        g = states[key].ravel()
        axes[0, 0].hist(g, bins=np.linspace(0, 1, 101), histtype="step", label=label)
        axes[0, 1].hist(
            g,
            bins=np.linspace(0.95, 1, 101),
            histtype="step",
            label=f"{label}: {np.count_nonzero(g < 0.95):,} below view",
        )
        delta = (states[key] - initial).ravel()
        axes[1, 0].hist(delta, bins=np.linspace(-0.8, 0.01, 163), histtype="step", label=label)
    change = (final - middle).ravel()
    axes[1, 1].hist(change, bins=np.linspace(-0.3, 0.16, 185), color="tab:purple")
    for axis, title, xlabel in (
        (axes[0, 0], "Actual gate outputs: full range", "g"),
        (axes[0, 1], "Gate outputs: near-one detail", "g (zoom)"),
        (axes[1, 0], "Change from initialization: full range", "g − g₀"),
        (axes[1, 1], "Additional continuation movement", "g₉₅₆ − g₄₀₀"),
    ):
        axis.set(title=title, xlabel=xlabel, ylabel="Gate count (log scale)", yscale="log")
        axis.grid(alpha=0.2)
    for axis in axes[0]:
        axis.axvline(0.99, color="black", linestyle=":", label="Initialization ≈ .99")
        axis.legend(fontsize=8)
    axes[1, 0].axvline(0, color="black", linestyle=":")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].axvline(0, color="black", linestyle=":")
    figure.suptitle("Independent FineWeb gates: small shifts and a suppression tail")
    figure.savefig(output / "distributions.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
    limit = 0.01
    for axis, values, title in zip(
        axes,
        (middle - initial, final - initial, final - middle),
        ("Step 400 − initial", "Step 956 − initial", "Step 956 − step 400"),
        strict=True,
    ):
        image = axis.imshow(values, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        low, high = int((values < -limit).sum()), int((values > limit).sum())
        axis.set(
            title=f"{title}\nclipped: {low:,} negative / {high:,} positive",
            xlabel="Original singular-component index (1–1024)",
        )
        axis.set_xticks([0, 255, 511, 767, 1023], ["1", "256", "512", "768", "1024"])
        ticks = list(range(0, 84, 6))
        axis.set_yticks(
            ticks,
            [paths[i].replace("model.layers.", "").replace(".mlp.", "/") for i in ticks],
            fontsize=8,
        )
    axes[0].set_ylabel("All 84 matrices; rows ordered layer × gate/up/down")
    figure.colorbar(image, ax=axes, label="Δg; symmetric linear zoom ±0.01", extend="both")
    figure.suptitle(
        "Gate changes: blue suppresses, red reopens; white ≈ no change\n"
        "Zoom exposes small adjustments; tails retain exact values in the archive"
    )
    figure.savefig(output / "change-heatmaps.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for projection in ("gate_proj", "up_proj", "down_proj"):
        indices = [i for i, path in enumerate(paths) if path.endswith("." + projection)]
        layers = [int(paths[i].split(".")[2]) for i in indices]
        change = final[indices] - initial[indices]
        line = axes[0].plot(
            layers, change.mean(axis=1), "o-", markersize=3, label=projection + ": mean"
        )
        axes[0].plot(
            layers,
            np.median(change, axis=1),
            "--",
            color=line[0].get_color(),
            label=projection + ": median",
        )
        axes[1].plot(
            layers, 100 * (final[indices] < 0.9).mean(axis=1), "o-", markersize=3, label=projection
        )
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set(title="Matrix means versus medians", ylabel="g₉₅₆ − g₀")
    axes[1].set(title="Substantially suppressed gates by matrix", ylabel="g < 0.9 (% of 1,024)")
    for axis in axes:
        axis.set(xlabel="Layer")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.savefig(output / "matrix-summaries.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths, states, sources = load_states(args.root)
    initial, final = states["initial"], states["956"]
    summary = {
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "matplotlib": matplotlib.__version__,
        },
        "gate_count": int(final.size),
        "matrices": len(paths),
        "components_per_matrix": 1024,
        "actual_initial_g": float(initial[0, 0]),
        "nominal_initial_g": 0.99,
        "practical_movement_deadband": MOVEMENT,
        "definitions": {
            "authoritative_g": "Saved GPU profile outputs; checkpoint logits match exactly.",
            "delta": "Float64 subtraction of exact stored gate values; nominal .99 also reported.",
            "up_down": "Strict Δg > +epsilon / Δg < -epsilon; unchanged is |Δg| <= epsilon.",
            "below": "Strict g < threshold; near-one is g >= .999; tighter view >= .9999.",
            "quantiles": "NumPy quantile, linear interpolation; matrices pooled equally by component.",
            "heatmap": "Linear symmetric ±.01 zoom; clipped counts stated in each panel.",
        },
        "states": {key: summarize_gates(g, initial) for key, g in states.items()},
        "400_to_956": movement(final - states["400"]),
        "sources": sources,
    }
    per_matrix = []
    for i, path in enumerate(paths):
        per_matrix.append(
            {
                "module_path": path,
                "states": {key: summarize_gates(g[i], initial[i]) for key, g in states.items()},
                "400_to_956": movement(final[i] - states["400"][i]),
            }
        )
    summary["matrices_moving_both_directions_over_deadband"] = sum(
        bool(np.any(final[i] - initial[i] > MOVEMENT) and np.any(final[i] - initial[i] < -MOVEMENT))
        for i in range(len(paths))
    )
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.output / "analysis-source.py")
    write_json(args.output / "summary.json", summary)
    (args.output / "per-matrix.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in per_matrix)
    )
    (args.output / "gate-values.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "module_path": path,
                    "components": 1024,
                    "g_initial": float(initial[i, 0]),
                    "g400": states["400"][i].tolist(),
                    "g956": final[i].tolist(),
                },
                allow_nan=False,
            )
            + "\n"
            for i, path in enumerate(paths)
        )
    )
    archive = [
        json.loads(line) for line in (args.output / "gate-values.jsonl").read_text().splitlines()
    ]
    for i, row in enumerate(archive):
        if (
            row["module_path"] != paths[i]
            or row["g_initial"] != float(initial[i, 0])
            or not np.array_equal(row["g400"], states["400"][i])
            or not np.array_equal(row["g956"], final[i])
        ):
            raise ValueError("Compact gate archive changed the exact underlying values")
    summary["gate_archive"] = reference(args.output / "gate-values.jsonl") | {
        "rows": len(archive),
        "exact_round_trip": True,
        "canonical_parsed_sha256": hashlib.sha256(
            json.dumps(archive, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "canonical_method": "UTF-8 json.dumps(parsed rows, sort_keys=True, separators=(',', ':'), allow_nan=False)",
    }
    write_json(args.output / "summary.json", summary)
    plots(args.output, paths, states)
    summary.update(
        status="complete",
        cuda_initialized=torch.cuda.is_initialized(),
        analysis_source=reference(args.output / "analysis-source.py"),
        figures={
            name: reference(args.output / name)
            for name in (
                "distributions.png",
                "change-heatmaps.png",
                "matrix-summaries.png",
            )
        },
    )
    write_json(args.output / "summary.json", summary)
    print(
        json.dumps(
            {
                "status": "complete",
                "g956": summary["states"]["956"],
                "400_to_956": summary["400_to_956"],
                "matrices_both_directions": summary[
                    "matrices_moving_both_directions_over_deadband"
                ],
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
