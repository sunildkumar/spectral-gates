"""Freeze and evaluate the approved Ticket 037 union and 038 sparse gates."""

import argparse
from pathlib import Path

import numpy as np

from gate_evaluation import content_digest
from held_out_spectral_transfer import (
    DEVICE,
    INPUT_SHA,
    cached_provenance,
    randomized_weights,
    read,
    run,
    write_json,
)
from supervised_tasks import TASKS, checked
from transfer_campaign import reference

SEEDS = (37001, 37002, 37003, 37004)
FAMILIES = ("union-all", "union-held-out", "sparse-held-out")


def candidates(selected, initial, target):
    """Use a common ordered basis and exclude the destination from held-out rules."""
    eligible = np.arange(len(selected)) != target
    low = selected < 0.1
    decreases = initial[eligible] - selected[eligible]
    votes = decreases >= 0.05
    keep = votes.sum(axis=0) >= 4
    sparse = np.ones(selected.shape[1:], dtype=np.float32)
    if keep.any():
        qualifying = np.where(votes[:, keep], decreases[:, keep], np.nan)
        sparse[keep] = 1 - np.nanmedian(qualifying, axis=0)
    return {
        "union-all": (~low.any(axis=0)).astype(np.float32),
        "union-held-out": (~low[eligible].any(axis=0)).astype(np.float32),
        "sparse-held-out": sparse,
    }


def prepare(previous, output):
    source = reference(previous)
    old = read(checked(source))
    digest = old.pop("identity")
    if content_digest(old) != digest or old["device"] != DEVICE:
        raise ValueError("Unexpected Ticket 034 plan or worker device")
    if old["analysis"]["sha256"] != INPUT_SHA:
        raise ValueError("Expected pinned Ticket 033 cohort")
    summary = read(checked(old["analysis"]))
    if old["contract"] != read(checked(summary["inputs"]["transfer_plan"]))["contract"]:
        raise ValueError("Transfer contract differs from verified cohort")
    with np.load(checked(summary["coordinate_archive"]), allow_pickle=False) as archive:
        selected, initial, spectra = (archive[k] for k in ("selected", "initial", "spectra"))
        tasks = archive["tasks"].tolist()
    if (
        tasks != list(TASKS)
        or tasks != [fold["task"] for fold in old["folds"]]
        or selected.shape != initial.shape
        or selected.shape != (8, 84, 1024)
        or spectra.shape != (84, 1024)
        or not np.isfinite(spectra).all()
        or any(not np.all((v >= 0) & (v <= 1)) for v in (selected, initial))
        or int(np.any(selected < 0.1, axis=0).sum()) != 10_069
    ):
        raise ValueError("Unexpected cohort, coverage, weights, or union count")
    arrays, folds = {}, []
    for i, old_fold in enumerate(old["folds"]):
        task = tasks[i]
        donors = [t for t in tasks if t != task]
        if old_fold["donors"] != donors:
            raise ValueError("Ticket 034 donor exclusion differs")
        weights = {"open": np.ones_like(spectra, dtype=np.float32)}
        for name, gate in candidates(selected, initial, i).items():
            weights[name] = gate
            for seed in SEEDS:
                shuffled = randomized_weights(gate, seed)
                for actual, expected in zip(
                    np.split(shuffled, 4, axis=1), np.split(gate, 4, axis=1), strict=True
                ):
                    if not np.array_equal(np.sort(actual, axis=1), np.sort(expected, axis=1)):
                        raise ValueError("Control changed within-band gate weights")
                weights[f"{name}-random-{seed}"] = shuffled
        arrays.update({f"{task}/{name}": gate for name, gate in weights.items()})
        folds.append(
            {
                "task": task,
                "variant": old_fold["variant"],
                "donors": donors,
                "interventions": list(weights),
                "active_components": {
                    name: int(np.count_nonzero(weights[name] < 1)) for name in FAMILIES
                },
                "weighted_perturbation_norms": {
                    name: float(np.linalg.norm(((1 - gate.astype(np.float64)) * spectra).ravel()))
                    for name, gate in weights.items()
                },
            }
        )
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "folds.npz", **arrays)
    plan = {
        **old,
        "scope": "Ticket 037 all-task and held-out union; Ticket 038 held-out sparse majority",
        "reference_034": source,
        "weights": reference(output / "folds.npz"),
        "folds": folds,
        "random_seeds": list(SEEDS),
        "provenance": cached_provenance(),
    }
    plan["identity"] = content_digest(plan)
    write_json(output / "plan.json", plan)
    print(plan["identity"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("previous", type=Path)
    plan.add_argument("output", type=Path)
    worker = sub.add_parser("run")
    worker.add_argument("output", type=Path)
    worker.add_argument("approval")
    args = parser.parse_args()
    if args.command == "plan":
        prepare(args.previous, args.output)
    else:
        run(args.output, args.approval, job="ticket037-038-sparse-folds")


if __name__ == "__main__":
    main()
