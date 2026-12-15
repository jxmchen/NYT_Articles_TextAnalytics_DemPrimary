import hashlib
import json
from pathlib import Path

import httpx
import pytest

from primary_coverage.cache import DataIntegrityError, DownloadError, fetch, make_client

BODY = b"hello"
BODY_SHA = hashlib.sha256(BODY).hexdigest()


def client_for(handler: httpx.MockTransport) -> httpx.Client:
    return make_client(transport=handler)


def test_downloads_once_and_records_manifest_without_secrets(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=BODY)

    with client_for(httpx.MockTransport(handle)) as client:
        dest = tmp_path / "src" / "file.txt"
        for _ in range(2):
            fetch(
                client,
                "https://example.org/x",
                dest,
                params={"q": "1", "api-key": "SECRET"},
                secret_params=frozenset({"api-key"}),
                raw_dir=tmp_path,
            )
    assert len(calls) == 1
    assert calls[0].url.params["api-key"] == "SECRET"
    assert dest.read_bytes() == BODY
    manifest_text = (tmp_path / "MANIFEST.json").read_text()
    assert "SECRET" not in manifest_text
    entry = json.loads(manifest_text)["src/file.txt"]
    assert entry["params"] == {"q": "1"}
    assert entry["sha256"] == BODY_SHA


def test_refresh_downloads_again(tmp_path: Path) -> None:
    n = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        return httpx.Response(200, content=BODY)

    with client_for(httpx.MockTransport(handle)) as client:
        dest = tmp_path / "f"
        fetch(client, "https://example.org", dest, raw_dir=tmp_path)
        fetch(client, "https://example.org", dest, raw_dir=tmp_path, refresh=True)
    assert n == 2


def test_checksum_mismatch_is_refused_and_not_saved(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b"tampered"))
    with client_for(transport) as client, pytest.raises(DataIntegrityError):
        fetch(client, "https://example.org", tmp_path / "f", sha256=BODY_SHA, raw_dir=tmp_path)
    assert not (tmp_path / "f").exists()


def test_cached_file_is_verified(tmp_path: Path) -> None:
    dest = tmp_path / "f"
    dest.write_bytes(b"changed on disk")
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=BODY))
    with client_for(transport) as client, pytest.raises(DataIntegrityError):
        fetch(client, "https://example.org", dest, sha256=BODY_SHA, raw_dir=tmp_path)


def test_retries_server_errors_then_succeeds(tmp_path: Path) -> None:
    codes = iter([503, 429, 200])
    transport = httpx.MockTransport(lambda r: httpx.Response(next(codes), content=BODY))
    with client_for(transport) as client:
        fetch(client, "https://example.org", tmp_path / "f", raw_dir=tmp_path, backoff_s=0)
    assert (tmp_path / "f").read_bytes() == BODY


def test_client_error_fails_fast_without_leaking_the_key(tmp_path: Path) -> None:
    n = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        return httpx.Response(401)

    with client_for(httpx.MockTransport(handle)) as client, pytest.raises(DownloadError) as e:
        fetch(
            client,
            "https://example.org/x",
            tmp_path / "f",
            params={"api-key": "SECRET"},
            secret_params=frozenset({"api-key"}),
            raw_dir=tmp_path,
            backoff_s=0,
        )
    assert n == 1
    assert "SECRET" not in str(e.value)
    assert "401" in str(e.value)
    assert not (tmp_path / "f").exists()
