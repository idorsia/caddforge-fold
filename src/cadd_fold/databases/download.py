"""Resumable, segmented HTTP(S) downloads of large public archives.

Archives are written to ``<file>.part`` with positional writes from several
ranged connections; completed segments are recorded in ``<file>.part.json`` so
an interrupted download resumes at segment granularity. Only content bytes are
written (no timestamps or permissions), which is safe on CIFS/SMB. After the
size check the file is renamed into place, hashed once, and the digest is
stored in a ``<file>.sha256`` sidecar plus a ``<file>.download.json`` record.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from caddforge.core.filesystem import atomic_write_json

logger = logging.getLogger(__name__)

CHUNK_BYTES = 4 * 1024 * 1024
USER_AGENT = "caddforge-fold-databases"
RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class DownloadError(RuntimeError):
    """A download could not be completed or verified."""


@dataclass(frozen=True)
class RemoteFile:
    """Metadata of a remote file after redirects."""

    url: str
    resolved_url: str
    size: int | None
    accepts_ranges: bool
    etag: str | None
    last_modified: str | None


@dataclass(frozen=True)
class DownloadSettings:
    """Transfer settings."""

    connections: int = 8
    segment_bytes: int = 1024 * 1024 * 1024
    retries: int = 8
    timeout_seconds: float = 60.0


def _request(url: str, *, method: str = "GET", headers: dict[str, str] | None = None) -> urllib.request.Request:
    merged = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity", **(headers or {})}
    return urllib.request.Request(url, method=method, headers=merged)


def _retry_delay(attempt: int, error: Exception) -> float:
    if isinstance(error, urllib.error.HTTPError):
        retry_after = error.headers.get("Retry-After") if error.headers else None
        if retry_after and retry_after.isdigit():
            return min(float(retry_after), 300.0)
    return min(2.0**attempt, 120.0)


def _retryable(error: Exception) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in RETRY_STATUS
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError, OSError))


def probe(url: str, *, timeout: float = 60.0, retries: int = 4) -> RemoteFile:
    """Resolve redirects and read size, range support and validators.

    Raises:
        DownloadError: If the file is unavailable.
    """
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(_request(url, method="HEAD"), timeout=timeout) as response:
                headers = response.headers
                length = headers.get("Content-Length")
                return RemoteFile(
                    url=url,
                    resolved_url=response.geturl(),
                    size=int(length) if length and length.isdigit() else None,
                    accepts_ranges=headers.get("Accept-Ranges", "").lower() == "bytes",
                    etag=headers.get("ETag"),
                    last_modified=headers.get("Last-Modified"),
                )
        except Exception as error:  # noqa: BLE001 - classified below
            last = error
            if not _retryable(error) or attempt == retries:
                break
            time.sleep(_retry_delay(attempt, error))
    raise DownloadError(f"Cannot reach {url}: {last}")


def read_sidecar(path: Path) -> str | None:
    """Digest recorded in ``<path>.sha256``, if present."""
    sidecar = Path(f"{path}.sha256")
    if not sidecar.is_file():
        return None
    fields = sidecar.read_text(encoding="utf-8").split()
    return fields[0].lower() if fields else None


def hash_file(path: Path, progress: Callable[[int], None] | None = None) -> str:
    """SHA-256 of ``path`` with an optional byte-progress callback."""
    digest = hashlib.sha256()
    done = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
            done += len(block)
            if progress is not None:
                progress(done)
    return digest.hexdigest()


def record_verified(path: Path, digest: str, record: dict[str, object]) -> None:
    """Write the sidecar and download record for a verified file."""
    Path(f"{path}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    atomic_write_json(Path(f"{path}.download.json"), {**record, "sha256": digest, "size_bytes": path.stat().st_size})


class _Segments:
    """Thread-safe segment bookkeeping persisted next to the part file."""

    def __init__(self, state_path: Path, state: dict[str, object]):
        self.state_path = state_path
        self.state = state
        self.lock = threading.Lock()
        self.in_flight: dict[int, int] = {}

    @property
    def done(self) -> set[int]:
        return set(self.state["done"])  # type: ignore[arg-type]

    def completed(self, index: int) -> None:
        with self.lock:
            done = set(self.state["done"])  # type: ignore[arg-type]
            done.add(index)
            self.state["done"] = sorted(done)
            self.in_flight.pop(index, None)
            atomic_write_json(self.state_path, self.state)

    def progress(self, index: int, value: int) -> None:
        with self.lock:
            self.in_flight[index] = value

    def transferred(self, segment_bytes: int, size: int) -> int:
        with self.lock:
            done = sum(min(segment_bytes, size - index * segment_bytes) for index in self.state["done"])  # type: ignore[union-attr]
            return done + sum(self.in_flight.values())


def download(
    url: str,
    destination: Path,
    *,
    expected_size: int | None,
    settings: DownloadSettings,
    progress: Callable[[int, int | None], None] | None = None,
    poll_seconds: float = 5.0,
) -> dict[str, object]:
    """Download ``url`` to ``destination`` (resumable), without hashing.

    Args:
        url: Source URL.
        destination: Final file path; ``.part`` and ``.part.json`` are siblings.
        expected_size: Catalogue size; a different remote size is an error.
        settings: Transfer settings.
        progress: Called with (transferred bytes, total bytes) from this thread.
        poll_seconds: Progress reporting interval.

    Returns:
        dict: Download record (URL, resolved URL, validators, timestamps).

    Raises:
        DownloadError: On size mismatch or exhausted retries.
    """
    remote = probe(url, timeout=settings.timeout_seconds, retries=settings.retries)
    if expected_size is not None and remote.size is not None and remote.size != expected_size:
        raise DownloadError(
            f"{url} has {remote.size} bytes upstream but the catalogue expects {expected_size}; "
            "the upstream file changed: update the catalogue or declare a custom entry"
        )
    size = remote.size if remote.size is not None else expected_size
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(f"{destination.name}.part")
    state_path = destination.with_name(f"{destination.name}.part.json")
    started = datetime.now(timezone.utc).isoformat()
    if size is None or not remote.accepts_ranges:
        _single_stream(remote, part, settings, progress)
    else:
        _segmented(remote, size, part, state_path, settings, progress, poll_seconds)
    actual = part.stat().st_size
    if size is not None and actual != size:
        raise DownloadError(f"{destination.name}: downloaded {actual} bytes, expected {size}")
    os.replace(part, destination)
    state_path.unlink(missing_ok=True)
    return {
        "url": url,
        "resolved_url": remote.resolved_url,
        "etag": remote.etag,
        "last_modified": remote.last_modified,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def _load_state(state_path: Path, remote: RemoteFile, size: int, settings: DownloadSettings, part: Path) -> dict:
    fresh = {
        "url": remote.url,
        "size": size,
        "etag": remote.etag,
        "last_modified": remote.last_modified,
        "segment_bytes": settings.segment_bytes,
        "done": [],
    }
    if state_path.is_file() and part.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = None
        if (
            state
            and state.get("size") == size
            and state.get("etag") == remote.etag
            and state.get("segment_bytes") == settings.segment_bytes
            and part.stat().st_size == size
        ):
            logger.info("Resuming %s: %d segments complete", part.name, len(state.get("done", [])))
            return state
        logger.warning("Discarding incompatible partial download %s", part)
    part.unlink(missing_ok=True)
    with part.open("wb") as handle:
        handle.truncate(size)
    atomic_write_json(state_path, fresh)
    return fresh


def _segmented(
    remote: RemoteFile,
    size: int,
    part: Path,
    state_path: Path,
    settings: DownloadSettings,
    progress: Callable[[int, int | None], None] | None,
    poll_seconds: float,
) -> None:
    state = _load_state(state_path, remote, size, settings, part)
    segments = _Segments(state_path, state)
    count = (size + settings.segment_bytes - 1) // settings.segment_bytes
    pending = [index for index in range(count) if index not in segments.done]
    failure = threading.Event()
    descriptor = os.open(part, os.O_WRONLY)
    try:
        with ThreadPoolExecutor(max_workers=max(1, settings.connections)) as pool:
            futures: set[Future] = {
                pool.submit(_fetch_segment, remote, index, size, descriptor, settings, segments, failure)
                for index in pending
            }
            while futures:
                finished, futures = wait(futures, timeout=poll_seconds, return_when=FIRST_COMPLETED)
                for future in finished:
                    error = future.exception()
                    if error is not None:
                        failure.set()
                        for other in futures:
                            other.cancel()
                        raise DownloadError(f"{part.name}: {error}") from error
                if progress is not None:
                    progress(segments.transferred(settings.segment_bytes, size), size)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if len(segments.done) != count:
        raise DownloadError(f"{part.name}: {count - len(segments.done)} segments incomplete")


def _fetch_segment(
    remote: RemoteFile,
    index: int,
    size: int,
    descriptor: int,
    settings: DownloadSettings,
    segments: _Segments,
    failure: threading.Event,
) -> None:
    start = index * settings.segment_bytes
    end = min(size, start + settings.segment_bytes) - 1
    expected = end - start + 1
    last: Exception | None = None
    for attempt in range(settings.retries + 1):
        if failure.is_set():
            return
        written = 0
        segments.progress(index, 0)
        try:
            # Ranges go to the resolved URL; re-resolve once the link expires.
            url = remote.resolved_url if attempt < settings.retries else remote.url
            request = _request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=settings.timeout_seconds) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-{end}/"
                ):
                    raise DownloadError(f"server ignored the byte range for segment {index}")
                while written < expected:
                    if failure.is_set():
                        return
                    block = response.read(min(CHUNK_BYTES, expected - written))
                    if not block:
                        break
                    try:
                        os.pwrite(descriptor, block, start + written)
                    except OSError as error:
                        # Local storage failures (for example ENOSPC) are not transient.
                        raise DownloadError(f"cannot write {remote.url} segment {index}: {error}") from error
                    written += len(block)
                    segments.progress(index, written)
            if written != expected:
                raise ConnectionError(f"segment {index} truncated at {written} of {expected} bytes")
            # Record the segment only once its bytes are durable.
            os.fdatasync(descriptor)
            segments.completed(index)
            return
        except DownloadError:
            raise
        except Exception as error:  # noqa: BLE001 - retried below
            last = error
            if not _retryable(error) or attempt == settings.retries:
                break
            delay = _retry_delay(attempt, error)
            logger.warning("Segment %d of %s failed (%s); retrying in %.0fs", index, remote.url, error, delay)
            time.sleep(delay)
    raise DownloadError(f"segment {index} failed after {settings.retries + 1} attempts: {last}")


def _single_stream(
    remote: RemoteFile,
    part: Path,
    settings: DownloadSettings,
    progress: Callable[[int, int | None], None] | None,
) -> None:
    """Fallback for servers without range support or a known size (restarts on failure)."""
    last: Exception | None = None
    for attempt in range(settings.retries + 1):
        try:
            with (
                urllib.request.urlopen(_request(remote.resolved_url), timeout=settings.timeout_seconds) as response,
                part.open("wb") as handle,
            ):
                written = 0
                for block in iter(lambda: response.read(CHUNK_BYTES), b""):
                    handle.write(block)
                    written += len(block)
                    if progress is not None:
                        progress(written, remote.size)
                handle.flush()
                os.fsync(handle.fileno())
            return
        except Exception as error:  # noqa: BLE001 - retried below
            last = error
            if not _retryable(error) or attempt == settings.retries:
                break
            time.sleep(_retry_delay(attempt, error))
    raise DownloadError(f"Download of {remote.url} failed: {last}")
