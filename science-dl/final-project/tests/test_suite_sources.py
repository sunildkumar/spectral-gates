"""Verify that acquisition cannot mistake partial or changed bytes for sources."""

import io
from unittest.mock import patch

import pytest

from suite_sources import fetch_file


class Response(io.BytesIO):
    def __init__(self, body, length):
        super().__init__(body)
        self.headers = {"Content-Length": str(length), "ETag": '"fixture"'}


def test_acquisition_cache_hashes_and_conflicting_provenance(tmp_path):
    url = "https://example.invalid/source"
    with patch("urllib.request.urlopen", return_value=Response(b"abc", 3)):
        path, source = fetch_file(tmp_path, url, "data")
    assert source["bytes"] == 3
    assert fetch_file(tmp_path, url, "data")[1] == source
    path.write_bytes(b"abd")
    with pytest.raises(ValueError, match="provenance mismatch"):
        fetch_file(tmp_path, url, "data")


def test_partial_download_stays_unpublished(tmp_path):
    with (
        patch("urllib.request.urlopen", return_value=Response(b"abc", 4)),
        pytest.raises(ValueError, match="Incomplete"),
    ):
        fetch_file(tmp_path, "https://example.invalid/source", "data")
    assert not (tmp_path / "data").exists()
    assert (tmp_path / "data.partial").read_bytes() == b"abc"
    with pytest.raises(ValueError, match="Interrupted transfer"):
        fetch_file(tmp_path, "https://example.invalid/source", "data")
