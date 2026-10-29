"""Compare individual task interventions jointly by matrix and task identity.

Each point retains one matrix's 1024 independent gate outputs for one selected
task checkpoint. Exact RMSE neighborhoods test whether matrix identity persists
across tasks; global PCA and exact t-SNE visualize those same observations.
No vectors are averaged or concatenated. Cross-matrix coordinates describe
spectral-rank profiles in different singular bases, not shared semantic features.
"""

import argparse
import itertools
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import sklearn
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from threadpoolctl import threadpool_info, threadpool_limits

from intervention_geometry import PROJECTIONS, TASKS, content_digest, dump, jsonl, reference
from supervised_tasks import checked

ARCHIVE_SHA = "31fa1567534af603f627a11afbedd75f8f1c93f9474a0ae32416859e5586688f"
PERPLEXITIES = (5, 15, 30)
SEEDS = (0, 1)


def exact_distances(x):
    return squareform(pdist(x, metric="euclidean")) / np.sqrt(x.shape[1])


def load_points(publication):
    """Keep every original vector, component order and task/matrix identity."""
    publication = Path(publication)
    manifest = json.loads((publication / "publication.json").read_text())
    ref = manifest["full_numeric_archive"]
    if ref["sha256"] != ARCHIVE_SHA:
        raise ValueError("Unexpected frozen numerical archive")
    checked(ref)
    jobs = [
        json.loads(line) for line in (publication / "checkpoints.jsonl").read_text().splitlines()
    ]
    jobs = {j["task"]: j for j in jobs if j["family"] == "independent"}
    for job in jobs.values():
        checked(job["checkpoint"])
    rows, raw, changes = [], [], []
    matrix_ids = set()
    with Path(ref["path"]).open() as source:
        for line in source:
            record = json.loads(line)
            if record["family"] != "independent":
                continue
            matrix = record["module_path"]
            matrix_ids.add((record["layer"], record["projection"]))
            if record["raw"]["labels"] != list(TASKS):
                raise ValueError("Original task row order mismatch")
            initial = np.asarray(record["initial"], dtype=np.float64)
            x = np.asarray(record["raw"]["points"], dtype=np.float64)
            if x.shape != (8, 1024) or initial.shape != (1024,):
                raise ValueError("Each intervention must retain exactly 1024 components")
            for i, task in enumerate(TASKS):
                vector = x[i].copy()
                delta = vector - initial
                magnitude = float(np.sqrt(np.mean(delta**2)))
                if magnitude != record["change_rms"][task]:
                    raise ValueError("Archived per-matrix change mismatch")
                rows.append(
                    {
                        "id": f"layer{record['layer']:02d}-{record['projection']}/{task}",
                        "task": task,
                        "layer": record["layer"],
                        "projection": record["projection"],
                        "matrix": matrix,
                        "change_rms": magnitude,
                        "no_op": magnitude == 0,
                        "selected_step": jobs[task]["selected_step"],
                        "checkpoint": jobs[task]["checkpoint"],
                        "source_record": record["id"],
                        "source_record_digest": content_digest(record),
                        "gate_vector_digest": content_digest(vector.tolist()),
                    }
                )
                raw.append(vector)
                changes.append(delta)
    expected = {(n, p) for n in range(28) for p in PROJECTIONS}
    if matrix_ids != expected or len(rows) != 672 or len({r["id"] for r in rows}) != 672:
        raise ValueError("Incomplete independent matrix/task coverage")
    raw, changes = np.stack(raw), np.stack(changes)
    if not np.isfinite(raw).all() or not ((raw >= 0) & (raw <= 1)).all():
        raise ValueError("Expected finite attenuation gate outputs")
    active = np.array([not r["no_op"] for r in rows])
    magnitudes = np.array([r["change_rms"] for r in rows])
    pattern = changes[active] / magnitudes[active, None]
    return rows, raw, pattern, active, ref


def neighbor_weights(distances, eligible, k):
    """Split boundary ties equally, preserving total neighbor weight k."""
    candidates = np.flatnonzero(eligible)
    k = min(k, len(candidates))
    weights = np.zeros(len(distances), dtype=np.float64)
    if not k:
        return weights
    threshold = np.partition(distances[candidates], k - 1)[k - 1]
    tied = eligible & np.isclose(distances, threshold, rtol=1e-10, atol=1e-14)
    closer = eligible & (distances < threshold) & ~tied
    weights[closer] = 1
    weights[tied] = (k - int(closer.sum())) / int(tied.sum())
    return weights


def neighborhoods(distances, rows):
    """Quantify matrix/task enrichment with explicit label-count baselines."""
    matrix = np.array([r["matrix"] for r in rows])
    task = np.array([r["task"] for r in rows])
    projection = np.array([r["projection"] for r in rows])
    outcomes = []
    for i, point in enumerate(rows):
        others = np.arange(len(rows)) != i
        for mode in ("all", "across_tasks", "across_tasks_same_projection"):
            eligible = others.copy()
            if mode != "all":
                eligible &= task != task[i]
            if mode.endswith("same_projection"):
                eligible &= projection == projection[i]
            for k in (1, 5):
                weights = neighbor_weights(distances[i], eligible, k)
                for label, values in (("matrix", matrix), ("task", task)):
                    if label == "task" and mode != "all":
                        continue
                    matches = values == values[i]
                    chance = float(matches[eligible].mean()) if eligible.any() else None
                    observed = (
                        float(weights[matches].sum() / weights.sum()) if weights.sum() else None
                    )
                    outcomes.append(
                        {
                            "id": point["id"],
                            "mode": mode,
                            "k": k,
                            "label": label,
                            "eligible_candidates": int(eligible.sum()),
                            "observed_share": observed,
                            "candidate_baseline": chance,
                            "enrichment": observed / chance if chance else None,
                        }
                    )
    summaries = []
    keys = sorted({(r["mode"], r["k"], r["label"]) for r in outcomes})
    for mode, k, label in keys:
        subset = [r for r in outcomes if (r["mode"], r["k"], r["label"]) == (mode, k, label)]
        observed = float(np.mean([r["observed_share"] for r in subset]))
        chance = float(np.mean([r["candidate_baseline"] for r in subset]))
        summaries.append(
            {
                "mode": mode,
                "k": k,
                "label": label,
                "points": len(subset),
                "observed_share": observed,
                "candidate_baseline": chance,
                "enrichment": observed / chance if chance else None,
            }
        )
    return outcomes, summaries


def pack_neighbors(rows):
    """Group statistics by point without dropping or recomputing any measurement."""
    return [
        {
            "id": point_id,
            "outcomes": [{k: v for k, v in row.items() if k != "id"} for row in group],
        }
        for point_id, group in itertools.groupby(rows, key=lambda r: r["id"])
    ]


def matrix_coherence(distances, rows):
    """Compare task pairs within a matrix to projection/task-pair matched pairs."""
    matrices = list(dict.fromkeys(r["matrix"] for r in rows))
    lookup = {(r["matrix"], r["task"]): i for i, r in enumerate(rows)}
    descriptors = {r["matrix"]: r for r in rows}
    results = []
    for matrix in matrices:
        meta = descriptors[matrix]
        tasks = [t for t in TASKS if (matrix, t) in lookup]
        records = []
        alternatives = [
            m
            for m in matrices
            if m != matrix and descriptors[m]["projection"] == meta["projection"]
        ]
        for left, right in itertools.combinations(tasks, 2):
            a, b = lookup[matrix, left], lookup[matrix, right]
            reference_values = []
            for other in alternatives:
                if (other, left) in lookup and (other, right) in lookup:
                    reference_values.extend(
                        (
                            distances[a, lookup[other, right]],
                            distances[lookup[other, left], b],
                        )
                    )
            within = float(distances[a, b])
            reference_values = np.asarray(reference_values)
            records.append(
                {
                    "left": left,
                    "right": right,
                    "within_rmse": within,
                    "matched_cross_matrix_mean": float(reference_values.mean()),
                    "matched_cross_matrix_median": float(np.median(reference_values)),
                    "matched_comparisons": len(reference_values),
                    "fraction_reference_larger": float(np.mean(reference_values > within)),
                }
            )
        within = float(np.mean([r["within_rmse"] for r in records]))
        cross = float(np.mean([r["matched_cross_matrix_mean"] for r in records]))
        results.append(
            {
                "matrix": matrix,
                "layer": meta["layer"],
                "projection": meta["projection"],
                "tasks": tasks,
                "pairs": records,
                "within_mean_rmse": within,
                "matched_cross_mean_rmse": cross,
                "within_to_cross_ratio": within / cross if cross else None,
                "within_smaller": within < cross,
            }
        )
    return results


def embedding_diagnostics(full, xy, rows):
    reduced = squareform(pdist(xy))
    overlap = []
    for i in range(len(rows)):
        eligible = np.arange(len(rows)) != i
        original = neighbor_weights(full[i], eligible, 5)
        projected = neighbor_weights(reduced[i], eligible, 5)
        overlap.append(float(np.minimum(original, projected).sum() / 5))
    _, enriched = neighborhoods(reduced, rows)
    return {
        "trustworthiness_k5": float(trustworthiness(full, xy, n_neighbors=5, metric="precomputed")),
        "tie_aware_neighbor_overlap_k5": float(np.mean(overlap)),
        "duplicate_full_space_pairs": int(np.count_nonzero(np.triu(full == 0, 1))),
        "embedded_label_neighborhoods": enriched,
        "limits": "t-SNE coordinates have arbitrary scale. Trustworthiness ranks can depend on "
        "ordering within duplicate-control ties; tie-aware overlap retains boundary ties.",
    }


def scatter(embedding, rows, destination):
    """Show all individual points twice with the same archived coordinates."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xy = np.asarray(embedding["coordinates"])
    assert xy.shape == (len(rows), 2)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    diagnostic = embedding["diagnostics"]
    fig.suptitle(
        f"{embedding['view'].title()} · {embedding['id']} · {len(rows)} separate interventions\n"
        f"Exact 5-neighbor overlap {diagnostic['tie_aware_neighbor_overlap_k5']:.1%} · "
        f"trustworthiness {diagnostic['trustworthiness_k5']:.3f}",
        fontsize=14,
    )
    markers = ("o", "^", "s")
    for j, ax in enumerate(axes):
        for p, marker in zip(PROJECTIONS, markers):
            if j == 0:
                selected = [
                    i for i, r in enumerate(rows) if r["projection"] == p and not r["no_op"]
                ]
                artist = ax.scatter(
                    *xy[selected].T,
                    c=[rows[i]["layer"] for i in selected],
                    cmap="viridis",
                    vmin=0,
                    vmax=27,
                    marker=marker,
                    s=23,
                    alpha=0.8,
                    linewidths=0.2,
                    edgecolors="white",
                    label=p,
                )
                np.testing.assert_array_equal(artist.get_offsets(), xy[selected])
            else:
                for t, task in enumerate(TASKS):
                    selected = [
                        i
                        for i, r in enumerate(rows)
                        if r["projection"] == p and r["task"] == task and not r["no_op"]
                    ]
                    if selected:
                        artist = ax.scatter(
                            *xy[selected].T,
                            c=[plt.get_cmap("tab10")(t)],
                            marker=marker,
                            s=23,
                            alpha=0.8,
                            linewidths=0.2,
                            edgecolors="white",
                            label=task if p == PROJECTIONS[0] else None,
                        )
                        np.testing.assert_array_equal(artist.get_offsets(), xy[selected])
        zeros = [i for i, r in enumerate(rows) if r["no_op"]]
        if zeros:
            artist = ax.scatter(
                *xy[zeros].T,
                c="#555555",
                marker="x",
                s=20,
                alpha=0.45,
                label=f"{len(zeros)} no-op controls",
            )
            np.testing.assert_array_equal(artist.get_offsets(), xy[zeros])
        ax.set_title(
            "Matrix identity: layer color + projection marker" if j == 0 else "Task identity"
        )
        ax.set_aspect("equal", adjustable="box")
        units = "RMSE units" if embedding["algorithm"] == "pca" else "arbitrary t-SNE units"
        ax.set_xlabel(f"Axis 1 ({units})")
        ax.set_ylabel(f"Axis 2 ({units})")
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3)
    fig.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(0, 27), cmap="viridis"),
        ax=axes[0],
        label="Layer",
        shrink=0.65,
    )
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return {
        "id": embedding["id"],
        "view": embedding["view"],
        "points": len(rows),
        "point_ids_digest": content_digest(embedding["point_ids"]),
        "coordinates_digest": content_digest(embedding["coordinates"]),
        "figure": reference(destination),
    }


def navigator(embeddings, metadata, destination):
    from matplotlib import colormaps, colors

    payload = json.dumps(
        {
            "embeddings": embeddings,
            "points": metadata,
            "layer_colors": [colors.to_hex(colormaps["viridis"](n / 27)) for n in range(28)],
        },
        allow_nan=False,
    )
    destination.write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Individual matrix interventions</title><style>
body{font:16px system-ui;margin:24px}canvas{border:1px solid #aaa;max-width:100%}
#tip{white-space:pre;background:#fff;border:1px solid #555;padding:8px;position:fixed;
pointer-events:none;display:none;font-size:13px}select{margin:8px}
</style><h1>Individual task/matrix interventions</h1>
<p>Every point remains one 1024-component intervention. Hover for its identity.
Both panels use the identical embedding. Matrix color denotes layer; shape denotes projection.
Raw no-op controls are gray crosses. t-SNE may separate identical controls.
Axes are local to each embedding. <a href="results.md">Results and exact-distance evidence</a>.</p>
Embedding <select id="setting"></select><br><canvas id="plot" width="1400" height="650"></canvas>
<div id="tip"></div><script>const DATA=REPLACE_DATA;
const select=document.getElementById('setting'),c=document.getElementById('plot'),
ctx=c.getContext('2d'),tip=document.getElementById('tip');let hits=[];
DATA.embeddings.forEach((e,i)=>{let o=document.createElement('option');o.value=i;
o.textContent=e.view+' / '+e.id;select.appendChild(o)});
const tasks=[...new Set(DATA.points.map(p=>p.task))],
taskColors=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f'];
function draw(){let e=DATA.embeddings[select.value||0];hits=[];ctx.clearRect(0,0,c.width,c.height);
let rows=e.point_ids.map(id=>DATA.points.find(p=>p.id===id)),xy=e.coordinates;
let xs=xy.map(p=>p[0]),ys=xy.map(p=>p[1]),loX=Math.min(...xs),hiX=Math.max(...xs),
loY=Math.min(...ys),hiY=Math.max(...ys),s=Math.min(580/Math.max(hiX-loX,1e-12),
500/Math.max(hiY-loY,1e-12)),mx=(loX+hiX)/2,my=(loY+hiY)/2;
for(let panel=0;panel<2;panel++){ctx.fillStyle='#111';ctx.font='18px system-ui';
ctx.fillText(panel?'Task identity':'Matrix identity: layer color / projection shape',panel*700+30,30);
rows.forEach((p,i)=>{let x=panel*700+350+(xy[i][0]-mx)*s,y=320-(xy[i][1]-my)*s;
ctx.fillStyle=p.no_op?'#555':panel?taskColors[tasks.indexOf(p.task)]:
DATA.layer_colors[p.layer];ctx.strokeStyle=ctx.fillStyle;ctx.beginPath();
if(p.no_op){ctx.moveTo(x-3,y-3);ctx.lineTo(x+3,y+3);ctx.moveTo(x-3,y+3);ctx.lineTo(x+3,y-3);ctx.stroke()}
else if(p.projection==='up_proj'){ctx.moveTo(x,y-4);ctx.lineTo(x-4,y+3);ctx.lineTo(x+4,y+3);ctx.closePath();ctx.fill()}
else if(p.projection==='down_proj')ctx.fillRect(x-3,y-3,6,6);
else{ctx.arc(x,y,3,0,2*Math.PI);ctx.fill()}hits.push({x,y,p})})}
ctx.font='13px system-ui';ctx.fillStyle='#222';ctx.fillText('Layer 0: purple → layer 27: yellow; gate ○ / up △ / down □',30,605);
tasks.forEach((t,i)=>{ctx.fillStyle=taskColors[i];ctx.fillText(t,730+(i%4)*160,590+Math.floor(i/4)*25)})}
select.onchange=draw;select.value=DATA.embeddings.findIndex(e=>e.view==='raw'&&e.id==='perplexity15-seed0');
draw();c.onmousemove=ev=>{let box=c.getBoundingClientRect(),
x=(ev.clientX-box.left)*c.width/box.width,y=(ev.clientY-box.top)*c.height/box.height;
let nearby=hits.filter(h=>Math.hypot(h.x-x,h.y-y)<8);
if(!nearby.length){tip.style.display='none';return}
tip.textContent=nearby.map(h=>h.p.id+' | step '+h.p.selected_step+' | ΔRMS '+h.p.change_rms.toPrecision(4)
+(h.p.no_op?' | NO-OP':'')).join('\\n');tip.style.left=Math.min(ev.clientX+12,innerWidth-480)+'px';
tip.style.top=Math.min(ev.clientY+12,innerHeight-150)+'px';tip.style.display='block'};
c.onmouseleave=()=>tip.style.display='none';</script></html>""".replace("REPLACE_DATA", payload)
    )


def run(publication, output, publish):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Set CUDA_VISIBLE_DEVICES=''")
    start, cpu = time.perf_counter(), time.process_time()
    output, publish = Path(output), Path(publish)
    output.mkdir(parents=True, exist_ok=False)
    publish.mkdir(parents=True, exist_ok=True)
    if (publish / "summary.json").exists():
        raise ValueError("Publication already exists")
    (output / "sources").mkdir()
    for name in ("matrix_identity_geometry.py", "pyproject.toml", "uv.lock"):
        shutil.copyfile(Path(__file__).parent / name, output / "sources" / name)
    rows, raw, pattern, active, source_ref = load_points(publication)
    active_rows = [r for r in rows if not r["no_op"]]
    config = {
        "input": source_ref,
        "family": "independent",
        "raw_points": len(raw),
        "pattern_points": len(pattern),
        "components_per_point": 1024,
        "perplexities": PERPLEXITIES,
        "initializations": SEEDS,
        "max_iter": 1000,
        "tsne": "exact; precomputed ordinary 1024D RMSE; random init; learning_rate=auto; "
        "early_exaggeration=12; no preliminary PCA; no feature standardization",
        "primary": "perplexity15-seed0",
        "threads": 2,
        "interpretation": "Across matrices these are spectral-rank profiles in distinct bases.",
    }
    dump(output / "config.json", config)
    jsonl(
        output / "points.jsonl",
        [
            {
                **r,
                "gates": raw[i].tolist(),
                "pattern": None
                if r["no_op"]
                else (pattern[list(np.flatnonzero(active)).index(i)].tolist()),
            }
            for i, r in enumerate(rows)
        ],
    )
    with (output / "points.jsonl").open() as archived:
        for i, line in enumerate(archived):
            point = json.loads(line)
            assert point["id"] == rows[i]["id"]
            np.testing.assert_array_equal(point["gates"], raw[i])
            assert content_digest(point["gates"]) == rows[i]["gate_vector_digest"]
    input_vector_digest = content_digest(raw.tolist())
    jsonl(publish / "points.jsonl", rows)
    embeddings, plot_audits, summaries = [], [], {}
    with threadpool_limits(limits=2):
        for view, x, members in (("raw", raw, rows), ("pattern", pattern, active_rows)):
            full = exact_distances(x)
            jsonl(
                output / f"distances-{view}.jsonl",
                [{"id": r["id"], "rmse": full[i].tolist()} for i, r in enumerate(members)],
            )
            active_distance = full[np.ix_(active, active)] if view == "raw" else full
            point_results, exact_summary = neighborhoods(active_distance, active_rows)
            coherence = matrix_coherence(active_distance, active_rows)
            jsonl(publish / f"neighbors-{view}.jsonl", pack_neighbors(point_results))
            jsonl(publish / f"matrix-coherence-{view}.jsonl", coherence)
            summaries[view] = {
                "exact_active_neighborhoods": exact_summary,
                "matrices_with_smaller_within_mean": sum(r["within_smaller"] for r in coherence),
                "matrices": len(coherence),
                "median_within_to_cross_ratio": float(
                    np.median([r["within_to_cross_ratio"] for r in coherence])
                ),
            }
            pca = PCA(n_components=2, svd_solver="full")
            coordinates = pca.fit_transform(x) / 32
            candidates = [
                (
                    "pca",
                    "pca",
                    coordinates,
                    {
                        "variance_fractions": pca.explained_variance_ratio_.tolist(),
                        "mean": pca.mean_.tolist(),
                        "loadings": pca.components_.tolist(),
                    },
                )
            ]
            for perplexity in PERPLEXITIES:
                for seed in SEEDS:
                    label = f"perplexity{perplexity}-seed{seed}"
                    print(f"{view}: {label}", flush=True)
                    estimator = TSNE(
                        n_components=2,
                        perplexity=perplexity,
                        max_iter=1000,
                        init="random",
                        random_state=seed,
                        metric="precomputed",
                        method="exact",
                        learning_rate="auto",
                        early_exaggeration=12,
                        n_jobs=2,
                    )
                    original_digest = content_digest(full.tolist())
                    coordinates = estimator.fit_transform(full.copy())
                    assert content_digest(full.tolist()) == original_digest
                    candidates.append(
                        (
                            label,
                            "tsne",
                            coordinates,
                            {
                                "perplexity": perplexity,
                                "random_state": seed,
                                "kl_divergence": float(estimator.kl_divergence_),
                                "iterations": int(estimator.n_iter_),
                            },
                        )
                    )
            for label, algorithm, xy, details in candidates:
                if not np.isfinite(xy).all():
                    raise ValueError("Nonfinite embedding")
                embedding = {
                    "id": label,
                    "view": view,
                    "algorithm": algorithm,
                    "point_ids": [r["id"] for r in members],
                    "coordinates": xy.tolist(),
                    "diagnostics": embedding_diagnostics(full, xy, members),
                    **details,
                }
                embeddings.append(embedding)
                (publish / "figures").mkdir(exist_ok=True)
                plot_audits.append(
                    scatter(embedding, members, publish / "figures" / f"{view}-{label}.png")
                )
    jsonl(output / "embeddings.jsonl", embeddings)
    compact = [{k: v for k, v in e.items() if k not in ("mean", "loadings")} for e in embeddings]
    jsonl(publish / "embeddings.jsonl", compact)
    jsonl(publish / "plot-audit.jsonl", plot_audits)
    navigator(compact, rows, publish / "index.html")
    checked(source_ref)
    assert content_digest(raw.tolist()) == input_vector_digest
    for checkpoint in {r["checkpoint"]["path"]: r["checkpoint"] for r in rows}.values():
        checked(checkpoint)
    result = {
        "config": config,
        "representations": summaries,
        "no_op_points": [r["id"] for r in rows if r["no_op"]],
        "raw_points": len(rows),
        "pattern_points": len(active_rows),
        "point_vectors_preserved": True,
        "source_archive_unchanged": True,
        "embeddings": len(embeddings),
        "software": {"numpy": np.__version__, "sklearn": sklearn.__version__},
        "thread_libraries": threadpool_info(),
        "wall_seconds": time.perf_counter() - start,
        "process_cpu_seconds": time.process_time() - cpu,
        "sources": {p.name: reference(p) for p in (output / "sources").iterdir()},
        "archive": str(output.resolve()),
    }
    dump(publish / "summary.json", result)
    dump(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-publication", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--publish", required=True)
    args = parser.parse_args()
    run(args.source_publication, args.output, args.publish)
