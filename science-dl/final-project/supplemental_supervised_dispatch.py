"""Run transferred tail jobs through an unchanged frozen campaign executor.

A hash-bound operational manifest assigns previously queued jobs to released
host/UUID workers. Shared queue reservations prevent the original fixed workers
from starting those jobs. Each worker holds its existing device lock, creates
exclusive logs, and calls the original executor with only its device override.
The original plan, scientific job configuration and source snapshot stay intact.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def checked(ref):
    path = Path(ref["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
        raise ValueError("Operational input bytes changed")
    return path


def load(path):
    manifest = json.loads(Path(path).read_text())
    content = {key: value for key, value in manifest.items() if key != "identity_sha256"}
    if digest(content) != manifest["identity_sha256"]:
        raise ValueError("Operational manifest identity mismatch")
    if Path(__file__).read_bytes() != checked(manifest["controller"]).read_bytes():
        raise ValueError("Use the frozen operational controller")
    plan = json.loads(checked(manifest["original_plan"]).read_text())
    if digest({k: v for k, v in plan.items() if k != "identity_sha256"}) != plan["identity_sha256"]:
        raise ValueError("Original scientific plan identity mismatch")
    if plan["identity_sha256"] != manifest["original_plan_identity_sha256"]:
        raise ValueError("Unexpected original plan")
    checked(plan["source_snapshot"])
    jobs = {job["id"]: job for job in plan["jobs"]}
    assigned = []
    for worker in manifest["workers"]:
        for job_id in worker["jobs"]:
            assigned.append(job_id)
            if digest(jobs[job_id]) != manifest["original_jobs"][job_id]["sha256"]:
                raise ValueError("Scientific job configuration changed")
            if jobs[job_id]["device"] != manifest["original_jobs"][job_id]["device"]:
                raise ValueError("Original device provenance changed")
    if len(assigned) != len(set(assigned)) or set(assigned) != set(manifest["original_jobs"]):
        raise ValueError("Duplicate or missing transferred job")
    return manifest, plan, jobs


def transition(root, job_id, manifest, worker, status):
    """Only the reserved transfer owner can claim or finish this job."""
    with (root / "queue.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "queue.json"
        queue = json.loads(path.read_text())
        item = queue["jobs"][job_id]
        expected = "reassigned" if status == "running" else "running"
        if (
            queue["plan"] != manifest["original_plan_identity_sha256"]
            or item["status"] != expected
            or item["operational_transfer"] != manifest["identity_sha256"]
            or item["execution_device"] != worker["device"]
        ):
            raise ValueError("Job transition does not belong to this reserved worker")
        if status == "running" and (
            Path(item["output"]).exists() or (root / "console" / f"{job_id}.txt").exists()
        ):
            raise ValueError("Transferred job already has output or a console log")
        item.update(status=status, updated_unix=time.time())
        temporary = path.with_name(f"queue.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(queue, indent=2) + "\n")
        temporary.replace(path)


def run_job(manifest, plan, jobs, worker, job_id):
    if job_id not in worker["jobs"]:
        raise ValueError("Job is not assigned to this operational worker")
    item = json.loads((Path(plan["artifact_root"]) / "queue.json").read_text())["jobs"][job_id]
    if (
        item["status"] != "running"
        or item["operational_transfer"] != manifest["identity_sha256"]
        or item["execution_device"] != worker["device"]
    ):
        raise ValueError("Transferred child has no matching queue claim")
    source = Path(plan["source_snapshot"]["path"]).parent
    sys.path.insert(0, str(source))
    from supervised_campaign import execute, verify_snapshot

    verify_snapshot(plan)
    result = execute(
        plan,
        jobs[job_id],
        mode="fit",
        approval=plan["identity_sha256"],
        wandb_mode="online",
        device=worker["device"],
    )
    if result["status"] != "completed":
        raise RuntimeError("Transferred fit did not complete")
    sidecar = Path(jobs[job_id]["output"]) / "operational-transfer.json"
    with sidecar.open("x") as stream:
        json.dump(
            {
                "manifest": manifest["identity_sha256"],
                "original_plan": manifest["original_plan"],
                "original_job_sha256": manifest["original_jobs"][job_id]["sha256"],
                "original_device": jobs[job_id]["device"],
                "execution_device": worker["device"],
            },
            stream,
            indent=2,
        )
        stream.write("\n")


def worker_run(manifest_path, manifest, plan, worker, index):
    root = Path(plan["artifact_root"])
    device = worker["device"]
    with (root / f"worker-{device['host']}-{device['uuid']}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for job_id in worker["jobs"]:
            occupied = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    device["uuid"],
                    "--query-compute-apps=pid",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=15,
            )
            if occupied.strip():
                raise RuntimeError("Released GPU is occupied; no job was claimed")
            transition(root, job_id, manifest, worker, "running")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = device["uuid"]
            with (root / "console" / f"{job_id}.txt").open("x") as stream:
                result = subprocess.run(
                    [
                        shutil.which("uv"),
                        "run",
                        "--no-sync",
                        "--locked",
                        "--with",
                        "pyarrow==19.0.1",
                        "--project",
                        str(Path(plan["source_snapshot"]["path"]).parent),
                        "python",
                        str(checked(manifest["controller"])),
                        "--manifest",
                        str(manifest_path.resolve()),
                        "--worker",
                        str(index),
                        "--job",
                        job_id,
                    ],
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            transition(
                root, job_id, manifest, worker, "completed" if result.returncode == 0 else "failed"
            )
            if result.returncode:
                raise RuntimeError(f"Transferred worker stopped at {job_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--job")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    manifest, plan, jobs = load(args.manifest)
    worker = manifest["workers"][args.worker]
    if args.validate_only:
        print(
            json.dumps({"verified_manifest": manifest["identity_sha256"], "jobs": worker["jobs"]})
        )
        return
    if socket.gethostname().split(".")[0].lower() != worker["device"]["host"]:
        raise ValueError("Operational worker belongs to another host")
    if args.job:
        run_job(manifest, plan, jobs, worker, args.job)
    else:
        worker_run(args.manifest, manifest, plan, worker, args.worker)


if __name__ == "__main__":
    main()
