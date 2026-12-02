"""Score fixed donor-median and matched random Qwen interventions on held-out tasks.

The CPU plan seals each intervention and its assessment membership. The GPU
worker uses one frozen pretrained model, retains its dense controls, and saves
raw paired assessment rows. No task checkpoint is fitted or selected here.
"""

import argparse
import fcntl
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

import qwen_gates as qg
from gate_evaluation import content_digest, file_digest
from qwen_recovery import frozen_digest
from supervised_campaign import hardware, lease, measurement_configuration, write_json
from supervised_tasks import TASKS, checked, evaluate_task, load_contract
from transfer_campaign import audit_membership, destinations, reference, repeat_fixture
from truthfulqa_tf import aggregate_pointwise

DEVICE = {
    "host": "floodcity",
    "physical_index": 0,
    "uuid": "GPU-99a8056a-a202-2247-a469-58244896e077",
    "model": "NVIDIA A100 80GB PCIe",
}
INPUT_SHA = "807be97dfb63a404731be66b611a3fda5730bf5fa291ed59ffc479fc2e1f6fde"
SEEDS = [34001, 34002, 34003, 34004]
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
PATHS = [
    f"model.layers.{layer}.mlp.{projection}" for layer in range(28) for projection in PROJECTIONS
]
BIOS = ("bios_gender", "bios_profession")


def read(path):
    return json.loads(Path(path).read_text())


def cached_provenance():
    return {
        "source": {
            p.name: file_digest(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("truthfulqa_tf.py"),
                Path(__file__).with_name("sparse_spectral_transfer.py"),
                Path(__file__).with_name("suite_scoring.py"),
                Path(__file__).with_name("supervised_tasks.py"),
                Path(__file__).with_name("qwen_gates.py"),
                Path(__file__).with_name("spectral_gating.py"),
            )
        },
        "model": {"name": qg.MODEL, "revision": qg.REVISION},
    }


def randomized_weights(median, seed):
    """Preserve the exact multiset of effective weights per matrix and quartile."""
    rng = np.random.default_rng(seed)
    result = median.copy()
    for matrix in result:
        for band in np.array_split(matrix, 4):
            band[:] = rng.permutation(band)
    return result


def make_plan(analysis_summary, output, lease_root):
    ref = reference(analysis_summary)
    if ref["sha256"] != INPUT_SHA:
        raise ValueError("Expected verified Ticket 033 summary")
    summary = read(checked(ref))
    transfer = read(checked(summary["inputs"]["transfer_plan"]))
    manifest, pools = load_contract(checked(transfer["contract"]))
    audit = audit_membership(manifest, pools)
    if transfer["audit"] != audit:
        raise ValueError("Frozen common-transfer membership changed")
    x = np.load(checked(summary["coordinate_archive"]), allow_pickle=False)
    tasks = x["tasks"].tolist()
    if tasks != list(TASKS) or summary["model_revision"] != qg.REVISION:
        raise ValueError("Unexpected source task order or revision")
    if x["selected"].shape != (8, 84, 1024):
        raise ValueError("Incomplete original gate coverage")
    folds, arrays = [], {}
    for i, task in enumerate(tasks):
        donors = [j for j in range(len(tasks)) if j != i]
        delta = x["delta"]
        median = np.median(np.maximum(-delta[donors], 0), axis=0)
        if not np.array_equal(median, x["donor_attenuation"][i]):
            raise ValueError("Donor-only median differs from verified Ticket 033")
        weights = (1 - median).astype(np.float32)
        choices = {"open": np.ones_like(weights), "median": weights}
        for seed in SEEDS:
            choices[f"random-{seed}"] = randomized_weights(weights, seed)
        if task in BIOS:
            distinct = [j for j in donors if tasks[j] not in BIOS]
            choices["median-without-other-bios"] = (
                1 - np.median(np.maximum(-delta[distinct], 0), axis=0)
            ).astype(np.float32)
        choices.update({f"donor-{tasks[j]}": x["selected"][j].astype(np.float32) for j in donors})
        norms = {}
        for name, gates in choices.items():
            if not np.isfinite(gates).all() or ((gates < 0) | (gates > 1)).any():
                raise ValueError("Invalid gates")
            arrays[f"{task}/{name}"] = gates
            norms[name] = float(
                np.linalg.norm(((1 - gates.astype(np.float64)) * x["spectra"]).ravel())
            )
        variant = "truthfulqa_laser_pointwise" if task == "truthfulqa" else task
        folds.append(
            {
                "task": task,
                "variant": variant,
                "donors": [tasks[j] for j in donors],
                "interventions": list(choices),
                "weighted_perturbation_norms": norms,
            }
        )
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "folds.npz", **arrays)
    plan = {
        "scope": "Ticket 034 median only, eight leave-one-task-out folds",
        "analysis": ref,
        "contract": transfer["contract"],
        "audit": audit,
        "factors": summary["inputs"]["factors"],
        "weights": reference(output / "folds.npz"),
        "folds": folds,
        "random_seeds": SEEDS,
        "norm_mismatch_fraction": 0.05,
        "batch_size": 4,
        "device": DEVICE,
        "lease_root": str(lease_root),
        "provenance": cached_provenance(),
    }
    plan["identity"] = content_digest(plan)
    write_json(output / "plan.json", plan)
    print(plan["identity"], flush=True)


def install_open_gates(model, plan):
    artifacts = {}
    for path in PATHS:
        saved = torch.load(
            checked(plan["factors"][path]), map_location="cpu", weights_only=True, mmap=True
        )
        if saved["manifest"]["module_paths"] != [path]:
            raise ValueError("Original factor target mismatch")
        entry = saved["manifest"]["targets"][0]
        provenance = entry["provenance"]
        if provenance["spectrum_scale"] != 1 or provenance.get("diagnostic_only", False):
            raise ValueError("Expected unscaled original factors")
        artifacts[path] = {
            "state_dict": saved["targets"][path]["state_dict"],
            "provenance": provenance,
        }
    targets = [
        qg.GateTarget(layer, projection, "projected", initial_gates=1.0, gate_bounds=(0, 1))
        for layer in range(28)
        for projection in PROJECTIONS
    ]
    return qg.apply_gates(model, targets, factor_artifacts=artifacts)


@torch.inference_mode()
def open_check(model, handle, token_ids, dense):
    actual = model(token_ids, use_cache=False).logits.cpu()
    error = float((actual - dense).abs().max())
    relative = float((actual - dense).norm() / dense.norm().clamp_min(1e-30))
    if not torch.isfinite(actual).all() or relative > 1e-4:
        handle.restore()
        raise ValueError(f"All-open reconstruction failed, relative error {relative}")
    return {"max_abs": error, "relative_l2": relative}


def score(model, tokenizer, dest, batch):
    result = evaluate_task(model, tokenizer, dest, batch_size=batch)
    if dest.task == "truthfulqa":
        aligned = aggregate_pointwise(result["rows"], dest.evaluation)
        aligned["metrics"] = result["metrics"] | aligned["metrics"]
        result.update(aligned)
    if result["identity"] != dest.identity or [r["example_id"] for r in result["rows"]] != [
        r["example_id"] for r in dest.evaluation
    ]:
        raise ValueError("Assessment coverage mismatch")
    if not all(math.isfinite(row["primary_score"]) for row in result["rows"]):
        raise ValueError("Nonfinite assessment score")
    return result


def run(output, approval, *, job="ticket034-median-folds"):
    plan = read(output / "plan.json")
    identity = plan.pop("identity")
    if approval != identity or content_digest(plan) != identity:
        raise ValueError("Plan identity or approval mismatch")
    if plan["device"] != DEVICE or plan["provenance"] != cached_provenance():
        raise ValueError("Unexpected device mapping or executed source")
    inventory = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if inventory != DEVICE["uuid"]:
        raise ValueError("Floodcity physical GPU 0 UUID changed")
    leases = Path(plan["lease_root"])
    with (leases / f"worker-floodcity-{DEVICE['uuid']}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read(leases / "leases.json").get(f"floodcity/{DEVICE['uuid']}")
        if prior is None or prior["status"] != "released" or Path(f"/proc/{prior['pid']}").exists():
            raise ValueError("Released predecessor lease and exited PID required")
        info = hardware(DEVICE)
        work = output / "scores"
        work.mkdir(exist_ok=False)
        with lease(leases, DEVICE, job):
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            manifest, pools = load_contract(checked(plan["contract"]))
            if audit_membership(manifest, pools) != plan["audit"]:
                raise ValueError("Assessment identity changed")
            data = destinations(manifest, pools)
            batch = plan["batch_size"]
            with np.load(checked(plan["weights"]), allow_pickle=False) as archive:
                weights = {key: archive[key] for key in archive.files}
            model, tokenizer = qg.load_pretrained()
            model.to("cuda:0").eval().requires_grad_(False)
            original = frozen_digest(model)
            tokens = torch.tensor([[1, 2, 3, 4]], device="cuda:0")
            with torch.inference_mode():
                dense_probe = model(tokens, use_cache=False).logits.cpu()
            # Qualify assigned hardware on the first whole assessment group
            # before any full scores. Verify open reconstruction vs dense.
            handle = install_open_gates(model, plan)
            model.requires_grad_(False)
            reconstruction = open_check(model, handle, tokens, dense_probe)
            first = data[plan["folds"][0]["variant"]]
            repeat = repeat_fixture(model, tokenizer, first, batch)
            handle.restore()
            if frozen_digest(model) != original:
                raise ValueError("Original model failed restoration after qualification")
            meta = {
                "plan": identity,
                "hardware": info,
                "configuration": measurement_configuration(batch),
                "all_open_reconstruction": reconstruction,
                "repeat_fixture": repeat,
            }
            write_json(work / "qualification.json", meta)
            print("Qualification passed", flush=True)
            for fold in plan["folds"]:
                task = fold["task"]
                file = work / task / "base.json"
                write_json(file, score(model, tokenizer, data[fold["variant"]], batch))
                print(task, "base", flush=True)
            if frozen_digest(model) != original:
                raise ValueError("Dense state changed during assessment")
            handle = install_open_gates(model, plan)
            model.requires_grad_(False)
            fingerprint = frozen_digest(model)
            modules = list(handle.gated_modules().values())
            for fold in plan["folds"]:
                task = fold["task"]
                for name in fold["interventions"]:
                    values = weights[f"{task}/{name}"]
                    with torch.no_grad():
                        for module, gate in zip(modules, values, strict=True):
                            module.gate_values.copy_(torch.from_numpy(gate))
                    result = score(model, tokenizer, data[fold["variant"]], batch)
                    for module, gate in zip(modules, values, strict=True):
                        if not np.array_equal(module.gate_values.detach().cpu().numpy(), gate):
                            raise ValueError("Gate state changed during assessment")
                    write_json(work / task / f"{name}.json", result)
                    print(task, name, result["metrics"]["primary_score"], flush=True)
                if frozen_digest(model) != fingerprint:
                    raise ValueError("Frozen spectral backbone changed during assessment")
            handle.restore()
            if frozen_digest(model) != original:
                raise ValueError("Dense weights not restored after assessment")
            write_json(work / "COMPLETE.json", meta | {"original_restored": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("plan")
    prepare.add_argument("analysis_summary", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("lease_root", type=Path)
    worker = sub.add_parser("run")
    worker.add_argument("output", type=Path)
    worker.add_argument("approval")
    args = parser.parse_args()
    if args.command == "plan":
        make_plan(args.analysis_summary, args.output, args.lease_root)
    else:
        run(args.output, args.approval)


if __name__ == "__main__":
    main()
