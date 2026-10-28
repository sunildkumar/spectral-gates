"""Acquire explicit source files with durable hashes and serialized transfers.

Files remain outside Git. A root-local advisory lock serializes downloads across
adapter workers, and atomic publication keeps interrupted transfers distinguishable
from completed sources. Existing files require matching acquisition provenance.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import urllib.request
from pathlib import Path


def fetch_file(root, url, name, *, expected_sha256=None):
    """Return (local Path, provenance dict) for an explicit HTTPS source."""
    root = Path(root)
    if not url.startswith("https://") or Path(name).name != name:
        raise ValueError("Require HTTPS URL and basename")
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    sidecar = root / (name + ".source.json")
    with (root / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if not sidecar.exists():
                raise ValueError(f"Existing source has no provenance: {path}")
            source = json.loads(sidecar.read_text())
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if source["url"] != url or source["sha256"] != digest:
                raise ValueError("Cached source provenance mismatch")
        else:
            temporary = path.with_name(path.name + ".partial")
            if temporary.exists():
                raise ValueError(
                    f"Interrupted transfer retained; inspect before retry: {temporary}"
                )
            digest = hashlib.sha256()
            with (
                urllib.request.urlopen(url, timeout=60) as response,
                temporary.open("xb") as stream,
            ):
                expected_length = response.headers.get("Content-Length")
                source = {"url": url, "etag": response.headers.get("ETag")}
                size = 0
                while chunk := response.read(1 << 20):
                    stream.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            if expected_length is not None and size != int(expected_length):
                raise ValueError("Incomplete source transfer")
            source |= {"sha256": digest.hexdigest(), "bytes": size}
            if expected_sha256 is not None and source["sha256"] != expected_sha256:
                raise ValueError("Downloaded source hash differs from frozen expectation")
            sidecar.write_text(json.dumps(source, indent=2) + "\n")
            temporary.rename(path)
        if expected_sha256 is not None and source["sha256"] != expected_sha256:
            raise ValueError("Source hash differs from frozen expectation")
    return path, source
