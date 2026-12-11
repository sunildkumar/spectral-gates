"""Acquire Floodcity's four GPU leases together and supervise a joint fit."""

import argparse
import contextlib
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

DEVICES = (
    "GPU-99a8056a-a202-2247-a469-58244896e077",
    "GPU-f38c793b-d973-d002-d3fa-bf991b31a8c2",
    "GPU-8a91270a-7895-efc2-ee25-18d4439e055e",
    "GPU-92398c78-80cc-ead6-a07d-fd5a72dc152f",
)
HOST = "floodcity"
JOB = "036/4B-joint-distributed"


def query(fields):
    return subprocess.check_output(
        ["nvidia-smi", fields, "--format=csv,noheader,nounits"],
        text=True,
        timeout=30,
    ).strip()


def verify_empty():
    if socket.gethostname().split(".")[0] != HOST:
        raise ValueError("Joint fit must run on Floodcity")
    if (
        tuple(line.split(", ")[1] for line in query("--query-gpu=index,uuid").splitlines())
        != DEVICES
    ):
        raise ValueError("Physical GPU UUIDs do not match")
    if query("--query-compute-apps=pid"):
        raise RuntimeError("Floodcity already has GPU compute activity")


def record(path, data):
    temporary = path.with_suffix(f".{os.getpid()}.pending")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@contextlib.contextmanager
def leases(root, receipt):
    """Hold all worker locks and atomically acquire/release the shared ledger keys."""
    with contextlib.ExitStack() as stack:
        for uuid in DEVICES:
            lock = stack.enter_context((root / f"worker-{HOST}-{uuid}.lock").open("a+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        keys = [f"{HOST}/{uuid}" for uuid in DEVICES]
        path = root / "leases.json"
        ledger_lock = stack.enter_context((root / "leases.lock").open("a+"))

        def update(status):
            fcntl.flock(ledger_lock, fcntl.LOCK_EX)
            try:
                data = json.loads(path.read_text())
                if status == "active":
                    verify_empty()
                    previous = {key: data.get(key) for key in keys}
                    for key, entry in previous.items():
                        if entry is not None and (
                            entry["status"] != "released" or Path(f"/proc/{entry['pid']}").exists()
                        ):
                            raise RuntimeError(f"Prior lease needs release and process exit: {key}")
                    record(receipt / "lease-acquisition.json", previous)
                elif any(
                    data[key]["job"] != JOB or data[key]["pid"] != os.getpid() for key in keys
                ):
                    raise RuntimeError("Joint fit lost ownership of the lease ledger")
                for key in keys:
                    data[key] = {
                        "status": status,
                        "job": JOB,
                        "pid": os.getpid(),
                        "updated_unix": time.time(),
                    }
                record(path, data)
            finally:
                fcntl.flock(ledger_lock, fcntl.LOCK_UN)

        update("active")
        try:
            yield
            verify_empty()
        except BaseException as exc:
            record(receipt / "launch-failure.json", {"error": repr(exc), "pid": os.getpid()})
            update("failed_requires_review")
            raise
        else:
            update("released")
            record(
                receipt / "lease-release.json", {"host": HOST, "uuids": DEVICES, "pid": os.getpid()}
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("lease_root", type=Path)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    root = args.campaign.resolve(strict=True)
    output = root / "fit"
    output.mkdir(exist_ok=False)
    program = Path(__file__).with_name("joint_spectral_distributed.py").resolve()
    if not os.environ.get("UV_PROJECT_ENVIRONMENT"):
        raise ValueError("Use the approved locked, read-only runtime")
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": ",".join(DEVICES),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": str(args.base.resolve(strict=True)),
    }
    with leases(args.lease_root, output):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                str(len(DEVICES)),
                str(program),
                "run",
                str(root / "plan.json"),
                str(output),
            ],
            cwd=args.base,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
