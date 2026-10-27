"""Plot fitting trajectories and separate check endpoints for Qwen gate recovery.

Read experiment reports and metrics for trajectories, or saved gate checkpoints
for profiles by singular-component rank against their known recovery targets.
No backbone or teacher cache is loaded. Check inputs appear only as initial/final markers because they
did not supply intermediate curves or checkpoint selection.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(run_dir, output):
    report = json.loads((run_dir / "report.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), constrained_layout=True)
    colors = ["#1565c0", "#d55e00"]
    for i, formulation in enumerate(("independent", "cutoff")):
        for j, objective in enumerate(("layer", "full")):
            axis = axes[i, j]
            selected = [
                (key, result)
                for key, result in report["recoveries"].items()
                if key.startswith(f"{formulation}-{objective}-")
            ]
            for color, (key, result) in zip(colors[: len(selected)], selected, strict=True):
                step = result["steps"]
                xs, ys = [0], [result["initial"]["fitting"]["nmse"]]
                for line in (run_dir / key / "metrics.jsonl").read_text().splitlines():
                    metric = json.loads(line)
                    if "validation/recovery/fitting_nmse" in metric:
                        xs.append(metric["validation/step"])
                        ys.append(metric["validation/recovery/fitting_nmse"])
                if xs[-1] == step:
                    ys[-1] = result["final"]["fitting"]["nmse"]
                else:
                    xs.append(step)
                    ys.append(result["final"]["fitting"]["nmse"])
                label = f"init {key.rsplit('-', 1)[-1]}"
                axis.semilogy(
                    xs, [max(value, 1e-15) for value in ys], color=color, label=f"{label}: fitting"
                )
                axis.scatter(
                    [0, step],
                    [max(result[state]["check"]["nmse"], 1e-15) for state in ("initial", "final")],
                    color=color,
                    marker="x",
                    s=60,
                    zorder=3,
                    label=f"{label}: check endpoints",
                )
            threshold = report["protocol"][f"{objective}_final_nmse"]
            axis.axhline(
                threshold,
                color="#555555",
                linestyle="--",
                linewidth=1,
                label="absolute NMSE requirement",
            )
            axis.set_title(f"{formulation.capitalize()} · {'projection' if j == 0 else 'logits'}")
            axis.set_xlabel("Optimizer updates")
            axis.set_ylabel("Squared-error sum / teacher energy")
            axis.grid(True, alpha=0.2)
            axis.legend(fontsize=7)
    fig.suptitle(
        "Known-target recovery on fixed FineWeb prefixes\n"
        "Both the absolute bound and ≥100× initial-error reduction are required"
    )
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_case(run_dir, output, key):
    """Show noisy update-window loss separately from full-fitting evaluations."""
    report = json.loads((run_dir / "report.json").read_text())
    result = report["recoveries"][key]
    records = [
        json.loads(line) for line in (run_dir / key / "metrics.jsonl").read_text().splitlines()
    ]
    train = [row for row in records if "train/loss" in row]
    validation = [row for row in records if "validation/recovery/fitting_nmse" in row]
    xs = [0] + [row["validation/step"] for row in validation]
    mse = [result["initial"]["fitting"]["mse"]] + [
        row["validation/recovery/fitting_mse"] for row in validation
    ]
    nmse = [result["initial"]["fitting"]["nmse"]] + [
        row["validation/recovery/fitting_nmse"] for row in validation
    ]
    objective = "full" if "-full-" in key else "layer"
    requirement = report["protocol"][f"{objective}_final_nmse"]
    reduction_required = report["protocol"].get("minimum_error_reduction")
    if reduction_required is not None:
        requirement = min(requirement, result["initial"]["fitting"]["nmse"] / reduction_required)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    left.semilogy(
        [row["train/step"] for row in train],
        [row["train/loss"] for row in train],
        color="#90caf9",
        linewidth=1.2,
        label="Training window: 8 documents",
    )
    left.semilogy(xs, mse, "o-", color="#1565c0", label="Full fitting split: 32 documents")
    left.set_ylabel("Mean squared error over valid logits")
    left.set_title("Raw objective")
    right.semilogy(xs, nmse, "o-", color="#1565c0", label="Fitting NMSE")
    right.scatter(
        [0, result["steps"]],
        [result[state]["check"]["nmse"] for state in ("initial", "final")],
        marker="x",
        s=70,
        color="#d55e00",
        zorder=3,
        label="Check: initial and final only",
    )
    right.axhline(
        requirement,
        color="#b2182b",
        linestyle="--",
        label=f"Fitting recovery target: {requirement:.2g}",
    )
    right.set_ylabel("Squared-error sum / teacher logit energy")
    right.set_title("Normalized error and recovery requirement")
    for axis in (left, right):
        axis.set_xlabel("Optimizer updates")
        axis.grid(True, alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle(
        f"{key} · absolute fitting NMSE bound "
        f"{report['protocol'][f'{objective}_final_nmse']:.2g}"
        + (
            f"; historical reduction requirement ≥{reduction_required}×"
            if reduction_required is not None
            else "; no initial-loss ratio"
        )
    )
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_parameters(run_dir, output, continuation=None):
    """Compare actual parameter trajectories against their known target values."""
    from math import fabs

    report = json.loads((run_dir / "report.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), constrained_layout=True)
    colors = ["#1565c0", "#d55e00"]
    prefix = "model.layers.0.mlp.gate_proj/"
    for column, formulation in enumerate(("cutoff", "independent")):
        selected = [
            (key, value)
            for key, value in report["recoveries"].items()
            if key.startswith(f"{formulation}-full-")
        ]
        for color, (key, result) in zip(colors, selected, strict=True):
            initial = result["initial_parameters"]
            parameters = [initial]
            steps = [0]
            for directory in [run_dir] + ([continuation] if continuation else []):
                path = directory / key / "metrics.jsonl"
                if not path.exists():
                    continue
                for line in path.read_text().splitlines():
                    row = json.loads(line)
                    if "train/step" not in row:
                        continue
                    steps.append(row["train/step"])
                    parameters.append(
                        {
                            "gate_mean": row[prefix + "gate_mean"],
                            "gate_min": row[prefix + "gate_min"],
                            "gate_max": row[prefix + "gate_max"],
                            **(
                                {"cutoff": row[prefix + "cutoff"]}
                                if formulation == "cutoff"
                                else {}
                            ),
                        }
                    )
            label = (
                f"start {initial['cutoff']:.2f}"
                if column == 0
                else (f"start {initial['gate_mean']:.2f}")
            )
            upper, lower = axes[0, column], axes[1, column]
            if column == 0:
                values = [row["cutoff"] for row in parameters]
                errors = [fabs(value - 615) for value in values]
                upper.plot(steps, values, color=color, label=label)
                lower.semilogy(
                    steps, [max(value, 1e-8) for value in errors], color=color, label=label
                )
            else:
                upper.plot(
                    steps,
                    [row["gate_mean"] for row in parameters],
                    color=color,
                    label=f"{label}: mean",
                )
                upper.fill_between(
                    steps,
                    [row["gate_min"] for row in parameters],
                    [row["gate_max"] for row in parameters],
                    color=color,
                    alpha=0.15,
                    label=f"{label}: min–max",
                )
                errors = [
                    max(fabs(row["gate_min"] - 0.5), fabs(row["gate_max"] - 0.5))
                    for row in parameters
                ]
                lower.semilogy(
                    steps, [max(value, 1e-8) for value in errors], color=color, label=label
                )
        target, tolerance = (615, 1) if column == 0 else (0.5, 0.01)
        axes[0, column].axhline(
            target, color="#333333", linestyle="--", label=f"Known target: {target}"
        )
        axes[0, column].axhspan(target - tolerance, target + tolerance, color="#009e73", alpha=0.18)
        axes[1, column].axhline(
            tolerance,
            color="#009e73",
            linestyle="--",
            label=f"Absolute error requirement: {tolerance}",
        )
    axes[0, 0].set_title("Single cutoff")
    axes[0, 0].set_ylabel("Cutoff in component units")
    axes[0, 1].set_title("1,024 independent gates")
    axes[0, 1].set_ylabel("Gate values (mean and full range)")
    axes[1, 0].set_ylabel("|cutoff − 615|")
    axes[1, 1].set_ylabel("Maximum |gate − 0.5| across all gates")
    for axis in axes.flat:
        axis.set_xlabel("Total optimizer updates")
        axis.grid(True, alpha=0.2)
        axis.legend(fontsize=7)
        if continuation:
            axis.axvline(200, color="#777777", linestyle=":", linewidth=1)
    fig.suptitle(
        "Recovery measured against known parameter values\n"
        "Dotted line: original 200-step budget; shading: parameter tolerance"
    )
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_followup_losses(run_dir, continuation, scaled, output, additional=()):
    """Compare fixed-input distillation error with gates during data expansion."""
    original = json.loads((run_dir / "report.json").read_text())
    continued = json.loads((continuation / "report.json").read_text())
    fig, (loss_axis, gate_axis) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    prefix = "model.layers.0.mlp.gate_proj/"
    for color, initial in zip(("#1565c0", "#d55e00"), (0.2, 0.8), strict=True):
        key = f"independent-full-{initial}"
        source = original["recoveries"][key]
        mse = {0: source["initial"]["fitting"]["mse"]}
        check = {0: source["initial"]["check"]["mse"]}
        gate_values = {0: (initial, initial, initial)}
        phases = [(run_dir, 0), (continuation, 0)]
        offset = continued["recoveries"][key]["steps"]
        boundaries = []
        for directory in (scaled, *additional):
            next_report = json.loads((directory / "report.json").read_text())
            next_result = next_report.get("recoveries", {}).get(key)
            if (directory / key / "metrics.jsonl").exists():
                boundaries.append(offset)
                phases.append((directory, offset))
            if next_result is not None:
                offset += next_result["steps"]
        for directory, offset in phases:
            report_path = directory / "report.json"
            report = json.loads(report_path.read_text())
            result = report.get("recoveries", {}).get(key)
            metrics = directory / key / "metrics.jsonl"
            if metrics.exists():
                for line in metrics.read_text().splitlines():
                    row = json.loads(line)
                    if "train/step" in row:
                        gate_values[row["train/step"] + offset] = tuple(
                            row[prefix + name] for name in ("gate_mean", "gate_min", "gate_max")
                        )
                    for field in (
                        "validation/recovery/fitting_mse",
                        "validation/original_fitting/mse",
                    ):
                        if field in row:
                            mse[row["validation/step"] + offset] = row[field]
            if result is not None:
                final = result.get("final")
                check[offset + result["steps"]] = (
                    final["check"]["mse"] if final is not None else result["check"]["mse"]
                )
        xs = sorted(mse)
        loss_axis.semilogy(
            xs,
            [mse[x] for x in xs],
            "o-",
            color=color,
            markersize=4,
            label=f"start {initial}: fitting",
        )
        loss_axis.scatter(
            list(check),
            list(check.values()),
            marker="x",
            s=50,
            color=color,
            label=f"start {initial}: check endpoints",
        )
        xs = sorted(gate_values)
        gate_axis.plot(
            xs, [gate_values[x][0] for x in xs], color=color, label=f"start {initial}: mean"
        )
        gate_axis.fill_between(
            xs,
            [gate_values[x][1] for x in xs],
            [gate_values[x][2] for x in xs],
            color=color,
            alpha=0.15,
            label=f"start {initial}: min–max",
        )
        for boundary in boundaries:
            for axis in (loss_axis, gate_axis):
                axis.axvline(boundary, color=color, linestyle=":", linewidth=1)
    loss_axis.set_title("Distillation loss on unchanged inputs")
    loss_axis.set_ylabel("Mean squared error over valid vocabulary logits")
    loss_axis.text(
        0.03,
        0.04,
        "Scalar cutoff control: fitting MSE ≈ 1.4×10⁻¹⁰",
        transform=loss_axis.transAxes,
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#dddddd"},
    )
    gate_axis.set_title("Independent gate values: identification diagnostic")
    gate_axis.set_ylabel("Gate values (mean and full range)")
    gate_axis.axhline(0.5, color="#333333", linestyle="--", label="Known gates: all 0.5")
    for axis in (loss_axis, gate_axis):
        axis.set_xlabel("Updates on the retained training trajectory")
        axis.grid(True, alpha=0.2)
        axis.legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "Independent-gate recovery: output error versus parameter values\n"
        "Dotted lines: expanded fitting data and fresh Adam state"
    )
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_gate_profiles(checkpoints, output):
    """Plot saved gates in descending singular-value order and export their values."""
    import hashlib

    import torch

    samples = []
    for path in checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        targets = saved["targets"]
        if len(targets) != 1:
            raise ValueError("Expected one gated matrix")
        name, envelope = next(iter(targets.items()))
        state = envelope["state_dict"]
        formulation = envelope["formulation"]
        metadata = {"formulation": formulation}
        if formulation == "independent":
            gates = state["gate_logits"].sigmoid().double()
            target = torch.full_like(gates, 0.5)
        elif formulation == "cutoff":
            rank = state["s"].numel()
            indices = torch.arange(1, rank + 1, dtype=state["s"].dtype)
            cutoff = (rank + 1) * state["gate_logits"].sigmoid()
            temperature = state["temperature"]
            gates = ((cutoff - indices) / temperature).sigmoid().double()
            target = ((0.6 * (rank + 1) - indices) / temperature).sigmoid().double()
            metadata.update(
                cutoff=cutoff.item(),
                known_cutoff=0.6 * (rank + 1),
                temperature=temperature.item(),
                target_values=target.tolist(),
            )
        else:
            raise ValueError("Unknown gate formulation")
        if not torch.isfinite(gates).all():
            raise ValueError("Expected finite gate values")
        samples.append(
            {
                **metadata,
                "checkpoint": str(path.resolve()),
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "module": name,
                "case": path.parents[1].name,
                "stage": path.parents[2].name,
                "values": gates.tolist(),
                "count": gates.numel(),
                "mean": gates.mean().item(),
                "rmse_from_target": (gates - target).square().mean().sqrt().item(),
                "within_0.01_of_target": int(((gates - target).abs() <= 0.01).sum()),
            }
        )
    if len({sample["count"] for sample in samples}) != 1:
        raise ValueError("Compare checkpoints with matching gate counts")
    if len({sample["formulation"] for sample in samples}) != 1:
        raise ValueError("Compare checkpoints with matching gate formulations")
    if samples[0]["formulation"] == "cutoff":
        plot_cutoff_profiles(samples, output)
        return
    count = samples[0]["count"]
    fig, axes = plt.subplots(
        len(samples),
        1,
        figsize=(12, 3.3 * len(samples)),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    for axis, sample, color in zip(
        axes[:, 0],
        samples,
        plt.rcParams["axes.prop_cycle"].by_key()["color"],
    ):
        axis.scatter(
            range(1, count + 1), sample["values"], color=color, s=8, alpha=0.7, label="Learned gᵢ"
        )
        start = sample["case"].rsplit("-", 1)[-1]
        axis.set_title(
            f"Start {start} — latest {sample['stage'].replace('nyu-ticket010-recovery-', '')} checkpoint"
        )
        axis.axhline(
            0.5, color="black", linestyle="--", linewidth=1.3, label="Known correct gᵢ = 0.5"
        )
        axis.set_xlim(1, count)
        axis.set_ylim(0, 1)
        axis.set_ylabel("Effective gate gᵢ")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=9, loc="upper left")
    axes[-1, 0].set_xlabel("Singular-component rank i (largest singular value first)")
    fig.suptitle("Learned gate values by singular-component rank")
    fig.savefig(output, dpi=170)
    plt.close(fig)
    output.with_suffix(".json").write_text(
        json.dumps(
            {"known_value": 0.5, "rank_order": "descending singular value", "samples": samples},
            indent=2,
        )
        + "\n"
    )


def plot_cutoff_profiles(samples, output):
    """Show the full smooth-prefix gates and magnify the learned transition."""
    count = samples[0]["count"]
    ranks = range(1, count + 1)
    fig, axes = plt.subplots(
        len(samples),
        2,
        figsize=(12, 3.4 * len(samples)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, sample, color in zip(
        axes,
        samples,
        plt.rcParams["axes.prop_cycle"].by_key()["color"],
    ):
        initial = sample["case"].rsplit("-", 1)[-1]
        for axis in row:
            axis.plot(
                ranks,
                sample["values"],
                color=color,
                linewidth=2,
                label=f"Learned c = {sample['cutoff']:.6f}",
            )
            axis.plot(
                ranks,
                sample["target_values"],
                color="black",
                linestyle="--",
                linewidth=1.5,
                label=f"Known c = {sample['known_cutoff']:g}",
            )
            axis.set_ylim(-0.03, 1.03)
            axis.set_ylabel("Effective gate gᵢ")
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
        row[0].set_xlim(1, count)
        row[0].set_title(f"Start cutoff fraction {initial}: full rank range")
        row[1].set_xlim(sample["known_cutoff"] - 15, sample["known_cutoff"] + 15)
        row[1].set_title(
            f"Transition detail — cutoff error {sample['cutoff'] - sample['known_cutoff']:+.6f}"
        )
    for axis in axes[-1]:
        axis.set_xlabel("Singular-component rank i (largest singular value first)")
    fig.suptitle(
        "Smooth cutoff recovery: learned gᵢ versus known target\n"
        f"gᵢ = sigmoid((c − i) / T), T = {samples[0]['temperature']:g}"
    )
    fig.savefig(output, dpi=170)
    plt.close(fig)
    output.with_suffix(".json").write_text(
        json.dumps({"rank_order": "descending singular value", "samples": samples}, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case", help="Plot one completed case instead of the four-panel comparison"
    )
    parser.add_argument(
        "--parameters",
        action="store_true",
        help="Plot parameter values and absolute errors against known targets",
    )
    parser.add_argument("--continuation-dir", type=Path)
    parser.add_argument("--scaled-dir", type=Path)
    parser.add_argument("--additional-scaled-dir", type=Path, action="append", default=[])
    parser.add_argument("--followup-losses", action="store_true")
    parser.add_argument(
        "--gate-profile-checkpoint",
        type=Path,
        action="append",
        help="Gate checkpoint; repeat to plot values by singular-component rank",
    )
    args = parser.parse_args()
    if args.gate_profile_checkpoint:
        plot_gate_profiles(args.gate_profile_checkpoint, args.output)
    elif args.followup_losses:
        if args.continuation_dir is None or args.scaled_dir is None:
            parser.error("--followup-losses requires --continuation-dir and --scaled-dir")
        plot_followup_losses(
            args.run_dir,
            args.continuation_dir,
            args.scaled_dir,
            args.output,
            args.additional_scaled_dir,
        )
    elif args.parameters:
        plot_parameters(args.run_dir, args.output, args.continuation_dir)
    elif args.case:
        plot_case(args.run_dir, args.output, args.case)
    else:
        plot(args.run_dir, args.output)


if __name__ == "__main__":
    main()
