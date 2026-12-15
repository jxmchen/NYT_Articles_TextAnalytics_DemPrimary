"""Download-once file cache with checksums.

Every downloaded file is stored exactly as received under data/raw/, and
recorded in data/raw/MANIFEST.json with its source URL, size, SHA-256 and
download time. Later runs reuse the file instead of downloading again, so the
analysis is reproducible and free to re-run. Files with a pinned checksum are
verified every time they are used.

API keys are never written to disk: secret query parameters are left out of
the manifest, and error messages never include them.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import httpx

from .config import RAW_DIR, USER_AGENT


class DataIntegrityError(RuntimeError):
    """A cached or downloaded file doesn't match its pinned checksum."""


class DownloadError(RuntimeError):
    """A download failed after retries."""


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """An HTTP client with a descriptive User-Agent and sensible timeouts."""
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(60.0, connect=15.0),
        follow_redirects=True,
        transport=transport,
    )


def _manifest_path(raw_dir: Path) -> Path:
    return raw_dir / "MANIFEST.json"


def _load_manifest(raw_dir: Path) -> dict[str, dict[str, object]]:
    path = _manifest_path(raw_dir)
    if not path.exists():
        return {}
    data: dict[str, dict[str, object]] = json.loads(path.read_text())
    return data


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def _record(raw_dir: Path, dest: Path, url: str, public_params: Mapping[str, str]) -> None:
    manifest = _load_manifest(raw_dir)
    manifest[dest.relative_to(raw_dir).as_posix()] = {
        "url": url,
        "params": dict(sorted(public_params.items())),
        "bytes": dest.stat().st_size,
        "sha256": sha256_of(dest),
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _write_atomic(
        _manifest_path(raw_dir), (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    )


def fetch(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    params: Mapping[str, str] | None = None,
    secret_params: frozenset[str] = frozenset(),
    sha256: str | None = None,
    refresh: bool = False,
    raw_dir: Path = RAW_DIR,
    retries: int = 4,
    backoff_s: float = 2.0,
) -> Path:
    """Returns `dest`, downloading `url` into it only if it isn't cached yet.

    `secret_params` names query parameters (such as API keys) that are sent
    but never recorded. `sha256` pins the expected content.
    """
    params = dict(params or {})
    public_params = {k: v for k, v in params.items() if k not in secret_params}

    if dest.exists() and not refresh:
        if sha256 is not None and sha256_of(dest) != sha256:
            raise DataIntegrityError(f"{dest.name} doesn't match its pinned checksum")
        return dest

    last_problem = ""
    for attempt in range(retries + 1):
        try:
            response = client.get(url, params=params)
        except httpx.TransportError as e:
            last_problem = type(e).__name__
        else:
            if response.status_code == 200:
                content = response.content
                if sha256 is not None and hashlib.sha256(content).hexdigest() != sha256:
                    raise DataIntegrityError(f"download for {dest.name} doesn't match its checksum")
                _write_atomic(dest, content)
                _record(raw_dir, dest, url, public_params)
                return dest
            last_problem = f"HTTP {response.status_code}"
            # Client errors other than rate limiting won't fix themselves.
            if response.status_code < 500 and response.status_code != 429:
                break
        if attempt < retries:
            time.sleep(backoff_s * 2**attempt)
    # The URL alone is safe to show: secrets travel only in params.
    raise DownloadError(f"couldn't download {url} ({last_problem})")
