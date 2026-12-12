"""Measure coordinate-level agreement in saved Qwen gates without model scoring.

Validate selected and initial snapshots against the archived fit reports and a
shared ordered factor basis. Compare directional movement with within-matrix,
within-rank-band permutations, and export donor-only fold candidates.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from analyze_transfer_gates import PROJECTIONS, checkpoint_outputs
from intervention_geometry import MODEL_REVISION, TICKET025_IDENTITY
from qwen_gates import _digest as tensor_digest
from supervised_tasks import TASKS

PROTOCOL = {
    "attenuation_threshold": 0.05,
    "preservation_threshold": 0.005,
    "agreement_fraction": 0.75,
    "rank_bands": 4,
    "permutations": 199,
    "seed": 33034,
    "near_tie_relative_gap": 1e-5,
    "near_tie_rule": "Average signed changes over adjacent near-tie runs before thresholding; retain one unit per run, assigned by first rank.",
}


def file_ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def checked(ref):
    if file_ref(ref["path"]) != ref:
        raise ValueError(f"Artifact hash mismatch: {ref['path']}")
    return Path(ref["path"])


def read(path):
    return json.loads(path.read_text())


def load_inputs(root):
    plan_ref = file_ref(root / "ticket025/execution-v1/plan.json")
    plan = read(checked(plan_ref))
    identity = plan.pop("identity_sha256")
    encoded = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(encoded.encode()).hexdigest() != identity or identity != TICKET025_IDENTITY:
        raise ValueError("Unexpected original transfer plan")
    if plan["model"]["revision"] != MODEL_REVISION:
        raise ValueError("Unexpected model revision")
    followup = root / "scaling/truthfulqa-tf-followup-2026-11-01"
    case = "0.6B-independent-B1gpu4-r1"
    verdict_ref = file_ref(followup / f"029-audit/actual-native-{case}-r1/verdict.json")
    verdict = read(checked(verdict_ref))
    if verdict["verdict"] != "PASS_ACTUAL_NATIVE_FIT_OWN_SCOPE":
        raise ValueError("Expected accepted TruthfulQA T/F fit")
    tf_entry = read(checked(verdict["registry"]))
    if any(
        tf_entry[key] != verdict[other]
        for key, other in [
            ("selected", "selected_checkpoint"),
            ("report", "report"),
            ("selection", "selection"),
        ]
    ):
        raise ValueError("TruthfulQA registry disagrees with independent audit")
    historical = {
        job["source"]: job["registry_entry"]
        for job in plan["jobs"]
        if job.get("source") and job["family"] == "independent"
    }
    factors = plan["factor_references"]
    paths = [
        f"model.layers.{layer}.mlp.{projection}"
        for layer in range(28)
        for projection in PROJECTIONS
    ]
    if set(paths) != set(factors):
        raise ValueError("Unexpected basis coverage")
    provenance, selected, initial = [], [], []
    canonical = None
    for task in TASKS:
        entry = tf_entry if task == "truthfulqa" else historical[task]
        report = read(checked(entry["report"]))
        if (
            entry["task"] != task
            or entry["formulation"] != "independent"
            or report["status"] != "completed"
            or not all(report["checks"].values())
            or report["assessment_used_for_selection"]
            or report["selection"] != entry["selection"]
            or entry["factors"]["sources"] != factors
            or report["factors"]["sources"] != factors
        ):
            raise ValueError(f"{task}: incompatible fit, selection, or original factors")
        initial_ref = file_ref(Path(entry["report"]["path"]).with_name("initial-gates.pt"))
        for ref in (entry["selected"], initial_ref):
            snapshot = torch.load(checked(ref), map_location="cpu", weights_only=True)
            manifest = snapshot["manifest"]
            if (
                manifest["model_revision"] != MODEL_REVISION
                or manifest["model"] != plan["model"]["name"]
                or manifest["module_paths"] != paths
                or any(e["provenance"].get("diagnostic_only", False) for e in manifest["targets"])
            ):
                raise ValueError(f"{task}: incompatible checkpoint identity")
            coordinates = [
                (e["module_path"], e["shape"], e["provenance"]) for e in manifest["targets"]
            ]
            if canonical is None:
                canonical = coordinates
            if coordinates != canonical:
                raise ValueError(f"{task}: incompatible ordered basis")
            if ref == initial_ref and report.get("initial_parameters_sha256"):
                logits = torch.cat(
                    [snapshot["targets"][path]["state_dict"]["gate_logits"] for path in paths]
                )
                if tensor_digest(logits) != report["initial_parameters_sha256"]:
                    raise ValueError(f"{task}: initial parameter digest mismatch")
        selected.append(checkpoint_outputs(entry["selected"], "independent", factors))
        initial.append(checkpoint_outputs(initial_ref, "independent", factors))
        provenance.append(
            {
                "task": task,
                "report": entry["report"],
                "initial": initial_ref,
                "selected": entry["selected"],
                "step": entry["selection"]["step"],
            }
        )
    spectra = []
    for path, _, factor_provenance in canonical:
        snapshot = torch.load(
            checked(factors[path]), map_location="cpu", weights_only=True, mmap=True
        )
        state = snapshot["targets"][path]["state_dict"]
        if snapshot["manifest"]["targets"][0]["provenance"] != factor_provenance:
            raise ValueError(f"{path}: original factor provenance mismatch")
        spectrum = state["s"]
        if tensor_digest(spectrum) != factor_provenance["factor_sha256"]["s"]:
            raise ValueError(f"{path}: spectrum digest mismatch")
        spectrum = spectrum.double().numpy()
        if not np.isfinite(spectrum).all() or (spectrum < 0).any() or (np.diff(spectrum) > 0).any():
            raise ValueError(f"{path}: invalid original spectrum")
        spectra.append(spectrum)
    pins = {
        "transfer_plan": plan_ref,
        "truthfulqa_audit": verdict_ref,
        "truthfulqa_registry": verdict["registry"],
        "donors": provenance,
        "factors": factors,
    }
    return np.stack(selected), np.stack(initial), np.stack(spectra), pins


def rank_bands(rank):
    return np.minimum(np.arange(rank) * PROTOCOL["rank_bands"] // rank, PROTOCOL["rank_bands"] - 1)


def signed_moves(delta):
    return (delta >= PROTOCOL["preservation_threshold"]).astype(np.int8) - (
        delta <= -PROTOCOL["attenuation_threshold"]
    ).astype(np.int8)


def agreement(signed):
    """Count units with at least the declared fraction of donors in one direction."""
    quorum = math.ceil(signed.shape[0] * PROTOCOL["agreement_fraction"])
    return np.array(
        [(np.sum(signed == direction, axis=0) >= quorum).sum() for direction in (-1, 1)]
    )


def permuted_agreement(signed, rng):
    """Shuffle each donor independently within one fixed matrix/rank band."""
    result = np.zeros((PROTOCOL["permutations"], 2), dtype=np.int64)
    for index in range(len(result)):
        result[index] = agreement(np.stack([rng.permutation(row) for row in signed]))
    return result


def tied_blocks(spectrum):
    gaps = spectrum[:-1] - spectrum[1:]
    return np.r_[0, 1 + np.flatnonzero(gaps > PROTOCOL["near_tie_relative_gap"] * spectrum[:-1])]


def summarize(delta, spectra, *, grouped=False):
    rng = np.random.default_rng(PROTOCOL["seed"])
    bands = rank_bands(delta.shape[-1])
    matrices = []
    null_total = np.zeros((PROTOCOL["permutations"], 2), dtype=np.int64)
    observed_total = np.zeros(2, dtype=np.int64)
    for matrix, spectrum in enumerate(spectra):
        starts = tied_blocks(spectrum) if grouped else np.arange(len(spectrum))
        width = np.diff(np.r_[starts, len(spectrum)])
        changes = np.add.reduceat(delta[:, matrix, :], starts, axis=1) / width
        movements = signed_moves(changes)
        for band in range(PROTOCOL["rank_bands"]):
            signed = movements[:, bands[starts] == band]
            observed = agreement(signed)
            null = permuted_agreement(signed, rng)
            observed_total += observed
            null_total += null
            matrices.append(
                {
                    "layer": matrix // len(PROJECTIONS),
                    "projection": PROJECTIONS[matrix % len(PROJECTIONS)],
                    "band": band + 1,
                    "units": signed.shape[1],
                    "negative_by_task": (signed == -1).sum(axis=1).tolist(),
                    "positive_by_task": (signed == 1).sum(axis=1).tolist(),
                    "observed": observed.tolist(),
                    "null_mean": null.mean(axis=0).tolist(),
                    "null_95": np.quantile(null, [0.025, 0.975], axis=0).T.tolist(),
                }
            )
    return {
        "directions": ["attenuation", "preservation (increase from initialization)"],
        "units": sum(row["units"] for row in matrices),
        "observed": observed_total.tolist(),
        "null_mean": null_total.mean(axis=0).tolist(),
        "null_95": np.quantile(null_total, [0.025, 0.975], axis=0).T.tolist(),
        "upper_tail_monte_carlo": (
            (1 + (null_total >= observed_total).sum(axis=0)) / (1 + len(null_total))
        ).tolist(),
        "matrix_bands": matrices,
    }


def donor_folds(delta):
    # Apply the proposed 034 rule without reading the held-out task values.
    return np.stack(
        [
            np.median(np.maximum(-np.delete(delta, held_out, axis=0), 0), axis=0)
            for held_out in range(len(delta))
        ]
    )


def render(result, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["coordinates"]["matrix_bands"]
    excess = np.zeros((len(PROJECTIONS), 28))
    for row in rows:
        excess[PROJECTIONS.index(row["projection"]), row["layer"]] += (
            row["observed"][0] - row["null_mean"][0]
        )
    fig, ax = plt.subplots(figsize=(9, 2.6), layout="constrained")
    scale = max(1, np.abs(excess).max())
    view = ax.imshow(excess, aspect="auto", cmap="RdBu_r", vmin=-scale, vmax=scale)
    ax.set(
        yticks=range(len(PROJECTIONS)),
        yticklabels=PROJECTIONS,
        xlabel="Qwen3-0.6B layer",
        title="Shared attenuation above the rank-matched shuffle expectation",
    )
    fig.colorbar(view, ax=ax, label="Component count difference")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    selected, initial, spectra, pins = load_inputs(args.artifacts)
    delta = selected - initial
    folds = donor_folds(delta)
    output = args.output
    np.savez_compressed(
        output / "coordinates.npz",
        tasks=np.asarray(TASKS),
        selected=selected,
        initial=initial,
        delta=delta,
        spectra=spectra,
        donor_attenuation=folds,
    )
    signed = signed_moves(delta)
    summary = {
        "protocol": PROTOCOL,
        "tasks": list(TASKS),
        "shape": list(delta.shape),
        "model_revision": MODEL_REVISION,
        "numpy_version": np.__version__,
        "torch_version": str(torch.__version__),
        "inputs": pins,
        "coordinate_archive": file_ref(output / "coordinates.npz"),
        "coordinates": summarize(delta, spectra),
        "grouped_near_ties": summarize(delta, spectra, grouped=True),
        "leave_one_out": [
            {
                "held_out": task,
                "agreement": agreement(
                    np.delete(signed, i, axis=0).reshape(len(TASKS) - 1, -1)
                ).tolist(),
                "positive_median_attenuation": int(np.count_nonzero(folds[i])),
            }
            for i, task in enumerate(TASKS)
        ],
        "movement_by_task": [
            {
                "task": task,
                "attenuated": int((signed[i] == -1).sum()),
                "increased": int((signed[i] == 1).sum()),
            }
            for i, task in enumerate(TASKS)
        ],
    }
    render(summary, output / "shared-attenuation.png")
    summary["figure"] = file_ref(output / "shared-attenuation.png")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(output / "summary.json")


if __name__ == "__main__":
    main()
