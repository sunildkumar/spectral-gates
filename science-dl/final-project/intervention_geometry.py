"""Measure task-gate geometry separately for every original MLP matrix.

Reconstruct the eight selected task checkpoints with the transfer analysis
loader, then archive raw and RMS-normalized change geometry for all 168 fixed
matrix/family comparisons. Float64 NumPy SVD supplies feature-centered PCA;
exact componentwise RMSE remains the distance reference. Rendering consumes the
archived records and checks its artists against those records before saving.
No model forward pass, training, checkpoint selection or GPU use is involved.
"""

import argparse
import html
import itertools
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from analyze_transfer_gates import (
    FAMILIES,
    PROJECTIONS,
    average_ranks,
    checkpoint_outputs,
    correlation,
    target_geometry,
)
from supervised_tasks import TASKS, checked
from transfer_campaign import content_digest, load_plan, reference

MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
TICKET025_IDENTITY = "ead78d4e28a1d4788c5cef84824dfbe949f380bf68941ca6fa5ce3962b01cf4b"
SHORT = (
    "CF",
    "HotpotQA",
    "FEVER",
    "Bios gender",
    "Bios profession",
    "Epistemic",
    "WikidataQA",
    "TruthfulQA",
)


def dump(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def distances(points):
    """Pairwise Euclidean distances divided by sqrt(original component count)."""
    return np.sqrt(np.mean((points[:, None] - points[None, :]) ** 2, axis=2))


def geometry(points, labels, initial=None):
    """Archive centered PCA and exact distances, including empty/rank-zero cases.

    Scores in ``coordinates_rmse`` use Euclidean distance in plot space with
    the same units as componentwise RMSE in the original space. Loadings and
    means retain their ordinary PCA units. Ratios for coincident pairs and
    variance fractions for zero variance are explicitly undefined.
    """
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(labels) or not np.isfinite(x).all():
        raise ValueError("Expected finite aligned rows")
    n, d = x.shape
    # Center differences from one observed row to avoid subtracting nearly
    # equal order-one values when all normalized cutoff directions coincide.
    anchor = x[0] if n else np.zeros(d)
    shifted = x - anchor
    mean_offset = shifted.mean(axis=0) if n else np.zeros(d)
    mean = anchor + mean_offset
    centered = shifted - mean_offset
    if n:
        _, singular, loadings = np.linalg.svd(centered, full_matrices=False)
    else:
        singular, loadings = np.empty(0), np.empty((0, d))
    tolerance = (singular[0] * max(n, d) * np.finfo(float).eps) if n else 0.0
    svd_rank = int(np.count_nonzero(singular > tolerance))
    rank = min(max(n - 1, 0), svd_rank)
    # Zero unresolved axes rather than displaying roundoff as a direction.
    basis = np.zeros((2, d))
    basis[: min(2, rank)] = loadings[: min(2, rank)]
    coordinates = centered @ basis.T / np.sqrt(d)
    reconstructed = coordinates @ basis * np.sqrt(d)
    residual = centered - reconstructed
    exact = distances(x)
    projected = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=2)
    energies = singular**2
    total = float(energies.sum())
    spread = float(np.sqrt(np.mean(centered**2))) if n else None
    resolution = float(np.max(np.abs(x)) * max(n, d) * np.finfo(float).eps) if n else None
    fractions = (energies / total).tolist() if total else None
    pairs = []
    for a, b in itertools.combinations(range(n), 2):
        full, reduced = float(exact[a, b]), float(projected[a, b])
        pairs.append(
            {
                "left": labels[a],
                "right": labels[b],
                "exact_rmse": full,
                "projected_rmse": reduced,
                "lost_distance": full - reduced,
                "retained_ratio": reduced / full if full else None,
            }
        )
    neighbors = []
    for i, label in enumerate(labels):
        candidates = [j for j in range(n) if j != i]
        if not candidates:
            neighbors.append({"task": label, "full": [], "projected": [], "overlap": None})
            continue
        # Ties are retained; tolerance absorbs SVD orientation roundoff.
        full_min = min(exact[i, j] for j in candidates)
        reduced_min = min(projected[i, j] for j in candidates)
        full = [
            labels[j]
            for j in candidates
            if np.isclose(exact[i, j], full_min, rtol=1e-10, atol=1e-14)
        ]
        reduced = [
            labels[j]
            for j in candidates
            if np.isclose(projected[i, j], reduced_min, rtol=1e-10, atol=1e-14)
        ]
        neighbors.append(
            {
                "task": label,
                "full": full,
                "projected": reduced,
                "overlap": bool(set(full) & set(reduced)),
            }
        )
    ratios = [p["retained_ratio"] for p in pairs if p["retained_ratio"] is not None]
    return {
        "labels": list(labels),
        "points": x.tolist(),
        "mean": mean.tolist(),
        "centering_anchor": anchor.tolist(),
        "mean_offset": mean_offset.tolist(),
        "loadings_2d": basis.tolist(),
        "coordinates_rmse": coordinates.tolist(),
        "initial_coordinates_rmse": None
        if initial is None
        else (((initial - anchor) - mean_offset) @ basis.T / np.sqrt(d)).tolist(),
        "singular_values": singular.tolist(),
        "explained_variance": (energies / (n - 1)).tolist() if n > 1 else None,
        "variance_fractions": fractions,
        "numerical_rank": rank,
        "uncapped_svd_rank": svd_rank,
        "rank_tolerance": tolerance,
        "zero_variance": total == 0,
        "centered_rms_spread": spread,
        "conservative_float64_resolution": resolution,
        "near_roundoff_scale": None if n == 0 else spread <= resolution,
        "pc12_fraction": float(energies[: min(2, rank)].sum() / total) if total else None,
        "residual_variance_fraction": float(np.square(residual).sum() / total) if total else None,
        "reconstruction_rmse_by_task": np.sqrt(np.mean(residual**2, axis=1)).tolist(),
        "exact_distances_rmse": exact.tolist(),
        "projected_distances_rmse": projected.tolist(),
        "pairs": pairs,
        "distance_retention": {
            "minimum": min(ratios) if ratios else None,
            "median": float(np.median(ratios)) if ratios else None,
            "undefined_coincident_pairs": sum(p["retained_ratio"] is None for p in pairs),
        },
        "nearest": neighbors,
        "degeneracy": "no eligible directions"
        if n == 0
        else (
            "zero variance" if rank == 0 else ("rank one" if rank == 1 else "rank two or higher")
        ),
    }


def comparison(points, initial, family, layer, projection):
    delta = points - initial
    magnitudes = np.sqrt(np.mean(delta**2, axis=1))
    eligible = magnitudes > 0  # exact saved-output no-op, independently for each matrix
    labels = [task for task, ok in zip(TASKS, eligible) if ok]
    pattern = delta[eligible] / magnitudes[eligible, None]
    raw = geometry(points, TASKS, initial)
    normalized = geometry(pattern, labels)
    if not np.allclose(distances(points), distances(delta), rtol=1e-12, atol=1e-14):
        raise ValueError("Shared translation changed distances")
    raw_pairs = {(p["left"], p["right"]): p for p in raw["pairs"]}
    pairs = normalized["pairs"]
    bios = next(
        (p for p in pairs if {p["left"], p["right"]} == {"bios_gender", "bios_profession"}), None
    )
    others = [p["exact_rmse"] for p in pairs if p is not bios]
    median = float(np.median(others)) if others else None
    raw_order = [raw_pairs[p["left"], p["right"]]["exact_rmse"] for p in pairs]
    pattern_order = [p["exact_rmse"] for p in pairs]
    bios_views = {}
    for view, g in (("raw", raw), ("pattern", normalized)):
        bp = next(
            (
                p
                for p in g["pairs"]
                if {p["left"], p["right"]} == {"bios_gender", "bios_profession"}
            ),
            None,
        )
        other = [p["exact_rmse"] for p in g["pairs"] if p is not bp]
        md = float(np.median(other)) if other else None
        bios_views[view] = {
            "distance": None if bp is None else bp["exact_rmse"],
            "other_pair_median": md,
            "rank": None if bp is None else 1 + sum(x < bp["exact_rmse"] for x in other),
            "closer": None if bp is None or md is None else bp["exact_rmse"] < md,
        }
    return {
        "id": f"{family}-layer{layer:02d}-{projection}",
        "family": family,
        "layer": layer,
        "projection": projection,
        "module_path": f"model.layers.{layer}.mlp.{projection}",
        "initial": initial.tolist(),
        "change_rms": dict(zip(TASKS, magnitudes.tolist())),
        "no_op_tasks": [t for t, ok in zip(TASKS, eligible) if not ok],
        "raw": raw,
        "pattern": normalized,
        "hypotheses": {
            "bios_by_view": bios_views,
            "bios_pattern_rmse": None if bios is None else bios["exact_rmse"],
            "other_pattern_pair_median": median,
            "bios_pattern_pair_rank": None
            if bios is None
            else 1 + sum(x < bios["exact_rmse"] for x in others),
            "bios_closer_than_other_median": None
            if bios is None or median is None
            else bios["exact_rmse"] < median,
            "raw_pattern_distance_spearman": correlation(
                average_ranks(raw_order), average_ranks(pattern_order)
            ),
        },
    }


def load_inputs(plan_path):
    """Bind every task/coordinate to the frozen plan and original factor hashes."""
    plan = load_plan(plan_path)
    if plan["identity_sha256"] != TICKET025_IDENTITY:
        raise ValueError("Unexpected selected transfer plan")
    if plan["model"]["revision"] != MODEL_REVISION:
        raise ValueError("Unexpected model revision")
    paths = [f"model.layers.{layer}.mlp.{p}" for layer in range(28) for p in PROJECTIONS]
    if set(plan["factor_references"]) != set(paths):
        raise ValueError("Original coordinate coverage mismatch")
    refs = [reference(plan_path), *plan["factor_references"].values()]
    for ref in refs:
        checked(ref)
    checkpoint_geometry = target_geometry(plan)
    values, provenance = {}, []
    canonical = None
    for family in FAMILIES:
        jobs = [next(j for j in plan["jobs"] if j["id"] == family + "-initial")]
        jobs += [
            next(j for j in plan["jobs"] if j["family"] == family and j["source"] == t)
            for t in TASKS
        ]
        outputs = []
        for job in jobs:
            ref = job["checkpoint"]
            refs.append(ref)
            snapshot = torch.load(checked(ref), map_location="cpu", weights_only=True)
            manifest = snapshot["manifest"]
            if (
                manifest["model_revision"] != MODEL_REVISION
                or manifest["model"] != plan["model"]["name"]
            ):
                raise ValueError("Checkpoint model identity mismatch")
            coordinate_identity = [
                (e["module_path"], e["shape"], e["provenance"]) for e in manifest["targets"]
            ]
            if canonical is None:
                canonical = coordinate_identity
            elif canonical != coordinate_identity:
                raise ValueError("Ordered coordinate/factor provenance mismatch")
            selected = job.get("registry_entry")
            if selected:
                if (
                    selected["selected"] != ref
                    or selected["factors"]["sources"] != plan["factor_references"]
                ):
                    raise ValueError("Selected checkpoint/factor registry mismatch")
                report = json.loads(checked(selected["report"]).read_text())
                refs.append(selected["report"])
                if report["selection"] != selected["selection"]:
                    raise ValueError("Selected step identity mismatch")
            settings = {
                path: {
                    "version": snapshot["targets"][path]["version"],
                    "formulation": snapshot["targets"][path]["formulation"],
                    "temperature": float(snapshot["targets"][path]["state_dict"]["temperature"])
                    if family == "cutoff"
                    else None,
                    "cutoff_bound": float(
                        snapshot["targets"][path]["state_dict"].get("cutoff_bound", 1025)
                    )
                    if family == "cutoff"
                    else None,
                }
                for path in paths
            }
            if outputs and settings != provenance[-len(outputs)]["settings"]:
                raise ValueError("Task and initialization gate settings differ")
            outputs.append(
                checkpoint_outputs(ref, family, plan["factor_references"], checkpoint_geometry)
            )
            provenance.append(
                {
                    "family": family,
                    "task": job["source"],
                    "checkpoint": ref,
                    "selected_step": None if not selected else selected["selection"]["step"],
                    "settings": settings,
                }
            )
        values[family] = (outputs[0], np.stack(outputs[1:]))
    return plan, values, provenance, refs, canonical


def plot_record(record, output):
    """Render one fixed matrix and audit scatter, label and heatmap artists."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(17, 12), width_ratios=(1.35, 1))
    fig.subplots_adjust(left=0.06, right=0.94, top=0.88, bottom=0.18, hspace=0.65, wspace=0.22)
    fig.suptitle(
        f"Layer {record['layer']:02d} · {record['projection']} · {record['family']}\n"
        + (
            "Cutoff: one learned scalar per matrix (1024 constrained outputs)"
            if record["family"] == "cutoff"
            else "Independent: 1024 component gates per matrix"
        ),
        fontsize=17,
    )
    colors = plt.get_cmap("tab10").colors
    count = 0
    cell_text = []
    for row, view in enumerate(("raw", "pattern")):
        g = record[view]
        ax, heat = axes[row]
        xy = np.array(g["coordinates_rmse"]).reshape(-1, 2)
        labels = g["labels"]
        coords = xy.tolist()
        names = list(labels)
        if g["initial_coordinates_rmse"] is not None:
            coords.append(g["initial_coordinates_rmse"])
            names.append("initial")
        coords = np.array(coords).reshape(-1, 2)
        if len(coords):
            span = max(float(np.ptp(coords, axis=0).max()), 1e-7)
            center_y = (coords[:, 1].min() + coords[:, 1].max()) / 2
            ax.set_xlim(coords[:, 0].min() - 0.12 * span, coords[:, 0].max() + 1.8 * span)
            ax.set_ylim(center_y - 0.70 * span, center_y + 0.70 * span)
            ax.set_aspect("equal", adjustable="box")
            # A dedicated label column with sorted, fixed separated slots handles
            # coincident points without changing or jittering their coordinates.
            order = np.argsort(-coords[:, 1], kind="stable")
            for slot, i in enumerate(order):
                task = names[i]
                color = "black" if task == "initial" else colors[TASKS.index(task)]
                artist = ax.scatter(
                    *coords[i], s=48, c=[color], marker="x" if task == "initial" else "o", zorder=3
                )
                np.testing.assert_array_equal(artist.get_offsets()[0], coords[i])
                text = ax.annotate(
                    task,
                    xy=coords[i],
                    xytext=(0.57, 0.96 - slot * 0.105),
                    textcoords="axes fraction",
                    fontsize=10,
                    color=color,
                    va="center",
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.65},
                )
                assert text.get_text() == task
                np.testing.assert_array_equal(text.xy, coords[i])
                count += 1
        else:
            ax.text(0.05, 0.5, "No eligible nonzero change directions", transform=ax.transAxes)
        fraction = g["pc12_fraction"]
        fractions = g["variance_fractions"]
        pc = [0, 0] if fractions is None else (fractions + [0, 0])[:2]
        ax.set_title(
            f"{view.title()} PCA · rank {g['numerical_rank']} · {g['degeneracy']}\n"
            f"PC1 {pc[0]:.1%} / PC2 {pc[1]:.1%} · "
            f"total {'undefined' if fraction is None else f'{fraction:.1%}'}",
            fontsize=11,
            loc="left",
        )
        ax.set_xlabel("PC1 / √1024 (RMSE units)")
        ax.set_ylabel("PC2 / √1024 (RMSE units)")
        ax.ticklabel_format(axis="both", style="sci", scilimits=(-2, 2))
        spectrum = "undefined" if fractions is None else ", ".join(f"{x:.3f}" for x in fractions)
        retention = g["distance_retention"]
        low = retention["minimum"]
        residual = g["residual_variance_fraction"]
        ax.text(
            0,
            -0.30,
            f"Centered RMS spread: {g['centered_rms_spread']}; "
            f"near float64 roundoff scale: {g['near_roundoff_scale']}\nVariance fractions: "
            + spectrum
            + "\n"
            + f"Residual variance: {'undefined' if residual is None else f'{residual:.1%}'}; "
            + f"min pair retention: {'undefined' if low is None else f'{low:.1%}'}; "
            + f"coincident ratios undefined: {retention['undefined_coincident_pairs']}",
            transform=ax.transAxes,
            fontsize=8.5,
            va="top",
        )
        matrix = np.full((8, 8), np.nan)
        for i, left in enumerate(labels):
            for j, right in enumerate(labels):
                matrix[TASKS.index(left), TASKS.index(right)] = g["exact_distances_rmse"][i][j]
        cmap = plt.get_cmap("viridis").with_extremes(bad="#eeeeee")
        image = heat.imshow(np.ma.masked_invalid(matrix), vmin=0, cmap=cmap)
        np.testing.assert_array_equal(image.get_array().filled(np.nan), matrix)
        heat.set_xticks(range(8), SHORT, rotation=35, ha="right", fontsize=8)
        heat.set_yticks(range(8), SHORT, fontsize=8)
        vmax = np.nanmax(matrix) if np.isfinite(matrix).any() else 0
        annotation_scale = 10.0 ** np.floor(np.log10(vmax)) if vmax > 0 else 1.0
        heat.set_title(
            f"{view.title()} exact 1024D pairwise RMSE\n"
            f"Cell labels × {annotation_scale:.0e} (rounded)",
            fontsize=11,
        )
        for i in range(8):
            for j in range(8):
                value = matrix[i, j]
                scaled = value / annotation_scale
                text = (
                    "—"
                    if np.isnan(value)
                    else ("0" if value == 0 else ("<.01" if scaled < 0.005 else f"{scaled:.2f}"))
                )
                label = heat.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black" if np.isnan(value) or value > 0.55 * vmax else "white",
                )
                assert label.get_text() == text
                cell_text.append((heat, label))
                count += 1
        fig.colorbar(image, ax=heat, fraction=0.035, pad=0.02)
    rms = " · ".join(f"{t}: {record['change_rms'][t]:.3g}" for t in TASKS)
    fig.text(
        0.06,
        0.022,
        "Change RMS: "
        + rms
        + "\nPattern undefined (gray heatmap): "
        + (", ".join(record["no_op_tasks"]) or "none")
        + ". Independent axes per view/matrix; no common depth trajectory.",
        fontsize=9,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for panel, label in cell_text:
        cell_width = abs(
            panel.transData.transform((1, 0))[0] - panel.transData.transform((0, 0))[0]
        )
        cell_height = abs(
            panel.transData.transform((0, 1))[1] - panel.transData.transform((0, 0))[1]
        )
        box = label.get_window_extent(renderer)
        if box.width >= 0.95 * cell_width or box.height >= 0.95 * cell_height:
            raise ValueError(f"Overlapping heatmap annotation: {label.get_text()}")
    # Matplotlib instantiates tick Text objects outside the view interval but
    # does not draw them. Audit only ticks that are actually displayed.
    undrawn_ticks = set()
    for panel in fig.axes:
        for axis in (panel.xaxis, panel.yaxis):
            lower, upper = sorted(axis.get_view_interval())
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if not lower <= tick.get_loc() <= upper:
                    undrawn_ticks.update((tick.label1, tick.label2))
    for text in fig.findobj(matplotlib.text.Text):
        if text not in undrawn_ticks and text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
                raise ValueError(f"Clipped figure text: {text.get_text()}")
    fig.savefig(output, dpi=130)
    plt.close(fig)
    return {
        "id": record["id"],
        "checked_artists": count,
        "figure": reference(output),
        "record_digest": content_digest(record),
    }


def summarize(records):
    summaries = []
    for family in FAMILIES:
        for projection in PROJECTIONS:
            rows = [r for r in records if r["family"] == family and r["projection"] == projection]
            rho = [r["hypotheses"]["raw_pattern_distance_spearman"] for r in rows]
            fractions = {
                view: [
                    r[view]["pc12_fraction"] for r in rows if r[view]["pc12_fraction"] is not None
                ]
                for view in ("raw", "pattern")
            }
            summaries.append(
                {
                    "family": family,
                    "projection": projection,
                    "comparisons": len(rows),
                    "bios_closer": sum(
                        r["hypotheses"]["bios_closer_than_other_median"] is True for r in rows
                    ),
                    "bios_not_closer": sum(
                        r["hypotheses"]["bios_closer_than_other_median"] is False for r in rows
                    ),
                    "bios_undefined": sum(
                        r["hypotheses"]["bios_closer_than_other_median"] is None for r in rows
                    ),
                    "raw_pattern_spearman_median": float(
                        np.median([x for x in rho if x is not None])
                    )
                    if any(x is not None for x in rho)
                    else None,
                    "views": {
                        view: {
                            "pc12_fraction_range": [min(fractions[view]), max(fractions[view])]
                            if fractions[view]
                            else None,
                            "variance_defined_comparisons": len(fractions[view]),
                            "variance_undefined_comparisons": len(rows) - len(fractions[view]),
                            "near_roundoff_comparisons": sum(
                                r[view]["near_roundoff_scale"] is True for r in rows
                            ),
                            "nearest_overlap": sum(
                                n["overlap"] is True for r in rows for n in r[view]["nearest"]
                            ),
                            "nearest_no_overlap": sum(
                                n["overlap"] is False for r in rows for n in r[view]["nearest"]
                            ),
                        }
                        for view in ("raw", "pattern")
                    },
                }
            )
    return summaries


def navigation(records, output):
    """Portable index lists every comparison; each figure is a readable 4-panel page."""
    rows = []
    for layer in range(28):
        cells = [f"<th>{layer:02d}</th>"]
        for family in FAMILIES:
            for projection in PROJECTIONS:
                name = f"{family}-layer{layer:02d}-{projection}"
                cells.append(f'<td><a href="figures/{name}.png">PCA + distances</a></td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    headers = "".join(f"<th>{f}<br>{p}</th>" for f in FAMILIES for p in PROJECTIONS)
    output.joinpath("index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Task intervention geometry</title>'
        "<style>body{font:16px system-ui;margin:2em;max-width:1500px}table{border-collapse:collapse}"
        "td,th{padding:.6em;border:1px solid #bbb}a{color:#145aaa}</style>"
        "<h1>Task intervention geometry</h1><p>All 168 fixed comparisons, 336 views. "
        "Each page shows raw and pattern PCA and exact-distance heatmaps. "
        "Gray entries are undefined no-op directions. PCA coordinates are local to each view. "
        "Cutoff outputs share one learned scalar per matrix.</p>"
        '<p><a href="results.md">Results and method</a> · '
        '<a href="depth.jsonl">All depth / pair / neighbor records</a></p>'
        "<table><tr><th>Layer</th>" + headers + "</tr>" + "".join(rows) + "</table></html>"
    )
    output.joinpath("figure-index.md").write_text(
        "# Complete figure index\n\nEach link is one fixed layer/projection/family; raw and "
        "pattern scatterplots and heatmaps share a page.\n\n"
        + "\n".join(f"- [{html.escape(r['id'])}](figures/{r['id']}.png)" for r in records)
        + "\n"
    )


def run(plan_path, output):
    start, cpu = time.perf_counter(), time.process_time()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Set CUDA_VISIBLE_DEVICES='' for this CPU analysis")
    torch.set_num_threads(2)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source_files = (
        "intervention_geometry.py",
        "analyze_transfer_gates.py",
        "transfer_campaign.py",
        "spectral_gating.py",
        "uv.lock",
        "pyproject.toml",
    )
    (output / "sources").mkdir()
    for name in source_files:
        shutil.copyfile(Path(__file__).parent / name, output / "sources" / name)
    plan, values, provenance, refs, coordinate_identity = load_inputs(plan_path)
    config = {
        "tasks": list(TASKS),
        "families": FAMILIES,
        "projections": PROJECTIONS,
        "layers": list(range(28)),
        "rank": 1024,
        "solver": "numpy.linalg.svd full_matrices=False (LAPACK gesdd)",
        "precision": "saved CPU FP32 formula then float64",
        "centering": "across eligible task rows only",
        "feature_standardization": False,
        "pattern": "initialization-centered / per-row RMS; exact zero excluded",
        "distance": "componentwise RMSE; plotted PCA scores divided by sqrt(1024)",
        "rank_tolerance": "largest singular value * max(n,d) * float64 epsilon; "
        "capped by centered structural rank n-1; center row differences for stability",
        "determinism": "no random solver; two BLAS/torch threads; signs/orientations arbitrary",
        "hypotheses": [
            "Bios pattern pair vs all other eligible pairs",
            "nearest neighbors in exact and projected spaces across depth",
            "raw vs pattern pair-distance rank ordering",
        ],
    }
    dump(output / "config.json", config)
    dump(output / "coordinate-identity.json", coordinate_identity)
    jsonl(output / "checkpoints.jsonl", provenance)
    records = []
    for family in FAMILIES:
        initial, tasks = values[family]
        for layer in range(28):
            for j, projection in enumerate(PROJECTIONS):
                k = layer * 3 + j
                records.append(comparison(tasks[:, k], initial[k], family, layer, projection))
    expected = {(f, n, p) for f in FAMILIES for n in range(28) for p in PROJECTIONS}
    assert (
        len(records) == 168
        and {(r["family"], r["layer"], r["projection"]) for r in records} == expected
    )
    # One comparison per line retains full-precision arrays without scalar-per-line noise.
    jsonl(output / "geometry.jsonl", records)
    # Read back the archive for every figure; plots cannot accidentally use a separate calculation.
    archived = [json.loads(line) for line in (output / "geometry.jsonl").read_text().splitlines()]
    assert archived == records
    (output / "figures").mkdir()
    audits = [plot_record(r, output / "figures" / (r["id"] + ".png")) for r in archived]
    jsonl(output / "plot-audit.jsonl", audits)
    depth = []
    for r in records:
        depth.append(
            {
                "id": r["id"],
                "layer": r["layer"],
                "projection": r["projection"],
                "family": r["family"],
                "no_op_tasks": r["no_op_tasks"],
                "change_rms": r["change_rms"],
                "hypotheses": r["hypotheses"],
                **{
                    v: {
                        k: r[v][k]
                        for k in (
                            "pairs",
                            "nearest",
                            "numerical_rank",
                            "pc12_fraction",
                            "distance_retention",
                        )
                    }
                    for v in ("raw", "pattern")
                },
            }
        )
    jsonl(output / "depth.jsonl", depth)
    for ref in refs:
        checked(ref)
    import matplotlib

    result = {
        "plan": reference(plan_path),
        "plan_identity": plan["identity_sha256"],
        "config": reference(output / "config.json"),
        "sources": {name: reference(Path(__file__).parent / name) for name in source_files},
        "source_snapshot": {name: reference(output / "sources" / name) for name in source_files},
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "matplotlib": matplotlib.__version__,
            "numpy_build": np.show_config(mode="dicts"),
        },
        "thread_settings": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
            )
        },
        "comparisons": len(records),
        "views": len(records) * 2,
        "degeneracy_counts": {
            v: {
                state: sum(r[v]["degeneracy"] == state for r in records)
                for state in sorted({r[v]["degeneracy"] for r in records})
            }
            for v in ("raw", "pattern")
        },
        "no_op_matrix_counts": {
            f: {t: sum(t in r["no_op_tasks"] for r in records if r["family"] == f) for t in TASKS}
            for f in FAMILIES
        },
        "input_hashes_before_after_equal": True,
        "inputs": refs,
        "families_and_projections": summarize(records),
        "wall_seconds": time.perf_counter() - start,
        "process_cpu_seconds": time.process_time() - cpu,
    }
    dump(output / "summary.json", result)
    navigation(records, output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.plan, args.output)
